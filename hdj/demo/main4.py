"""
arm_to_elite_tracking.py

运行流程：
  阶段1  仅相机+可视化，机械臂不连接
  阶段2  完成校准后按 [c] 连接机械臂，进入跟随模式
  阶段3  按 [p] 随时暂停/恢复跟随，按 [q] 退出

键盘一览：
  b  提示校准说明
  s  保存校准（手臂自然伸直时按）
  c  校准完成后连接机械臂并开始跟随
  p  暂停 / 恢复跟随
  q  退出

核心改动（相比上一版）：
  1. 臂长用起来：参考灵巧手余弦定理，用校准时大臂长(a)和小臂长(b)作固定边，
     实时测量肩→腕距离(c)，用余弦定理求肘关节弯曲角，再映射到机械臂关节空间。
     这样角度计算不受人离相机远近影响（与灵巧手 get_finger_bend_angle 思路完全一致）。

  2. 肩膀实时更新：不再把校准时的肩膀3D坐标固定下来当参考原点。
     每帧用实时肩膀坐标计算腕相对肩的位移向量，再用校准时的臂长做归一化，
     消除不同人臂长差异对映射范围的影响。

  3. 坐标系对齐修正：
     相机坐标系 → 机械臂基坐标系
       X(右)  →  Z(下)   ← 相机X对应机械臂Z（取负，相机右=机械臂前下方）
       Y(下)  →  Z(下)   ← 相机Y对应机械臂Z
       Z(前)  →  X(前)   ← 相机Z(深度/前)对应机械臂X(前)
     具体：
       robot_X =  camera_Z   (相机往深处 = 机械臂往前)
       robot_Y = -camera_X   (相机往右   = 机械臂往左的反向，即Y减小)
       robot_Z = -camera_Y   (相机往下   = 机械臂往上的反向，即Z减小)
     注意：用户要求机械臂Z朝下，因此 robot_Z = +camera_Y
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
import math
import time
import threading
from collections import deque

# ============================================================
# Elite SDK（延迟连接，不在启动时初始化）
# ============================================================
elt             = None
ROBOT_AVAILABLE = False

def connect_robot():
    """校准完成后手动调用，连接并初始化机械臂"""
    global elt, ROBOT_AVAILABLE
    try:
        from Elite_FTSensor_lib.my_elt_ctrl import MyEltCtrl
        elt = MyEltCtrl()
        if elt.conSuc:
            elt.init_elt(end_tool_len=0, tool_num=1)
            pose = elt.getRobotPose()
            print("[Elite] 连接成功，当前位姿：", pose)
            print("[Elite] 移动到起始位姿...")
            elt.move_elt(START_POSE, speed=10)
            time.sleep(2.0)
            ROBOT_AVAILABLE = True
            return True
        else:
            print("[Elite] 连接失败")
            elt = None
            return False
    except Exception as e:
        print(f"[Elite] 连接异常: {e}")
        elt = None
        return False

# ============================================================
# 参数配置
# ============================================================
WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}
START_POSE = [-500.0, -2.976, 433.184, -3.08, 0, -2.21]

MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

# ============================================================
# MediaPipe Pose 初始化
# ============================================================
BaseOptions           = mp.tasks.BaseOptions
PoseLandmarker        = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = PoseLandmarker.create_from_options(options)

RIGHT_SHOULDER = 12
RIGHT_ELBOW    = 14
RIGHT_WRIST    = 16
RIGHT_ARM      = [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]

# ============================================================
# 程序阶段
# ============================================================
PHASE_CAMERA_ONLY = "仅相机预览"
PHASE_FOLLOWING   = "跟随中"

# ============================================================
# 全局状态
# ============================================================
phase            = PHASE_CAMERA_ONLY
tracking_running = True
paused           = False
robot_cmd_lock   = threading.Lock()
robot_cmd_shared = {"target_pose": None, "elbow_angle": None}

# 校准数据
# 改动1：增加 arm_length / forearm_length 并真正使用
# 改动2：去掉 shoulder_origin 作为固定参考原点，肩膀改为实时取
calibration = {
    "arm_length":     None,   # 大臂真实长度（肩→肘，m），校准时手臂伸直测量
    "forearm_length": None,   # 小臂真实长度（肘→腕，m），校准时手臂伸直测量
    "total_length":   None,   # 大臂+小臂总长（m），手臂完全伸直时肩→腕距离
    "robot_ref_pose": None,   # 校准时机械臂末端位姿（mm/rad）
    "saved":          False,
}

SMOOTH_WIN   = 6
smooth_pos   = deque(maxlen=SMOOTH_WIN)
smooth_elbow = deque(maxlen=SMOOTH_WIN)

# ============================================================
# 工具函数
# ============================================================

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def get_depth_at_pixel(depth_frame, x, y, radius=2):
    """
    取像素 (x,y) 附近 radius 范围内所有有效深度均值。
    深度相机在边缘/高反光处会产生 0 值无效像素，
    取 5×5 区域均值既过滤坏点又平滑噪声。
    """
    w, h = depth_frame.width, depth_frame.height
    x1, x2 = max(0, x - radius), min(w - 1, x + radius)
    y1, y2 = max(0, y - radius), min(h - 1, y + radius)
    depths = [
        depth_frame.get_distance(px, py)
        for py in range(y1, y2 + 1)
        for px in range(x1, x2 + 1)
        if depth_frame.get_distance(px, py) > 0
    ]
    return float(np.mean(depths)) if depths else 0.0


def pixel_to_3d(depth_frame, intrin, lx_norm, ly_norm, radius=2):
    """归一化坐标 + 深度 → 相机坐标系 3D 点（单位 m）"""
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def smooth(buf, val):
    buf.append(val)
    return np.mean(buf, axis=0)


# ============================================================
# 改动1+2：用余弦定理 + 实时肩膀 计算肘关节弯曲角
# 完全参照灵巧手 get_finger_bend_angle 的思路：
#   校准时测量固定边 a（大臂）和 b（小臂）的真实物理长度
#   每帧实时测量第三边 c（肩→腕的真实距离）
#   余弦定理求肘角：cos(θ) = (a²+b²-c²) / (2ab)
# 优势：θ 只依赖三边比例，不受人离相机远近影响
# ============================================================

def calc_elbow_angle_cosine(shoulder_3d, wrist_3d):
    """
    用余弦定理计算肘关节弯曲角（度）。

    三角形三边：
      a = 大臂长（肩→肘，校准时固定值，单位 m）
      b = 小臂长（肘→腕，校准时固定值，单位 m）
      c = 肩→腕实时距离（每帧实时测量，单位 m）

    余弦定理求肘角 θ（肩-肘-腕夹角）：
      c² = a² + b² - 2ab·cos(θ)
      → cos(θ) = (a² + b² - c²) / (2ab)

    返回：肘角（度），0°=完全弯曲，180°=完全伸直
    """
    if not calibration["saved"]:
        return None

    a = calibration["arm_length"]      # 大臂，固定
    b = calibration["forearm_length"]  # 小臂，固定

    # c：实时肩→腕真实距离（3D欧氏距离，单位 m）
    c = float(np.linalg.norm(wrist_3d - shoulder_3d))

    # 限制 c 在三角形合法范围内，防止余弦值超出[-1,1]
    c = clamp(c, abs(a - b) + 1e-6, a + b - 1e-6)

    denom = 2.0 * a * b
    if denom < 1e-9:
        return 180.0

    cos_theta = (a**2 + b**2 - c**2) / denom
    cos_theta = clamp(cos_theta, -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


# ============================================================
# 改动2：用实时肩膀位置 + 臂长归一化 计算腕部相对位移
# 不再把校准时肩膀坐标固定下来：
#   每帧取当前肩膀 3D 坐标作为起点
#   腕相对肩的位移向量 / total_length → 归一化位移（无量纲，范围约[-1,1]）
#   再乘以 SCALE（mm）→ 机械臂位移量（mm）
# 优势：
#   - 肩膀自然晃动不影响映射（每帧重新以当前肩膀为原点）
#   - 用 total_length 归一化消除不同人臂长差异
# ============================================================

# 坐标系对齐（根据实际运动现象修正）：
#
# 相机坐标系          机械臂基坐标系（X→前, Y→左, Z→上）
#   X → 右       →    Y → 左    robot_Y = -camera_X  （相机往右 = 机械臂Y减小）
#   Y → 下       →    Z → 上    robot_Z = -camera_Y  （相机往下 = 机械臂Z减小，Z朝上）
#   Z → 前(深)   →    X → 前    robot_X = +camera_Z  （相机往深处 = 机械臂X增大）
#
# 上一版 robot_Z = +camera_Y 导致Z轴反向 → 修正为 robot_Z = -camera_Y
#
# 矩阵形式（robot_vec = T_CAM2ROBOT @ camera_vec）：
#   robot_X =  0*cx + 0*cy + 1*cz
#   robot_Y = -1*cx + 0*cy + 0*cz
#   robot_Z =  0*cx - 1*cy + 0*cz
#
# ★ 如果运动后某轴方向仍然反了，把对应行符号取反即可：
#   robot_X 反了 → 改为 [ 0,  0, -1]
#   robot_Y 反了 → 改为 [+1,  0,  0]
#   robot_Z 反了 → 改为 [ 0, +1,  0]
T_CAM2ROBOT = np.array([
    [ 0.0,  0.0,  1.0],   # robot_X = +camera_Z  (相机往深处 → 机械臂往前)
    [-1.0,  0.0,  0.0],   # robot_Y = -camera_X  (相机往右   → 机械臂往左的反向)
    [ 0.0, -1.0,  0.0],   # robot_Z = -camera_Y  (相机往下   → 机械臂往上，Z朝上修正)
])

# 机械臂运动幅度缩放（mm）
# 含义：手腕移动 total_length（约0.5~0.7m）时，机械臂移动 SCALE mm
SCALE = 400.0


def arm_to_robot_pose(shoulder_3d, elbow_3d, wrist_3d):
    """
    人臂三点（相机坐标系，m）→ Elite 目标位姿（mm / rad）

    步骤：
      1. 以【实时】肩膀为原点，计算腕部相对位移向量（相机坐标系，m）
      2. 用校准时测量的 total_length（大臂+小臂）做归一化，得到无量纲比例
      3. 乘以 SCALE（mm）得到机械臂坐标系下的目标位移（mm）
      4. 叠加到机械臂校准基准位姿上，限位后输出
    """
    ref_pose = (np.array(calibration["robot_ref_pose"], dtype=float)
                if calibration["saved"] else np.array(START_POSE, dtype=float))

    total_len = calibration["total_length"] if calibration["saved"] else 0.6

    # 步骤1：实时腕-肩位移（相机坐标系，m）
    delta_cam = wrist_3d - shoulder_3d          # 每帧都用实时肩膀，不固定

    # 步骤2：归一化（消除不同人臂长差异）
    delta_normalized = delta_cam / total_len    # 无量纲，范围约 [-1, 1]

    # 步骤3：坐标系转换 + 缩放到 mm
    delta_robot_mm = T_CAM2ROBOT @ delta_normalized * SCALE

    # 步骤4：叠加基准位姿 + 安全限位
    target_xyz    = ref_pose[:3] + delta_robot_mm
    target_xyz[0] = clamp(target_xyz[0], *WORKSPACE_LIMIT["x"])
    target_xyz[1] = clamp(target_xyz[1], *WORKSPACE_LIMIT["y"])
    target_xyz[2] = clamp(target_xyz[2], *WORKSPACE_LIMIT["z"])

    # 末端朝向固定（保持校准时姿态）
    return np.concatenate([target_xyz, ref_pose[3:]])


# ============================================================
# 校准
# ============================================================

def save_calibration(shoulder_3d, elbow_3d, wrist_3d):
    """
    保存校准数据（手臂自然伸直时按 s）。

    测量内容：
      arm_length     = 肩→肘真实物理距离（大臂，m）
      forearm_length = 肘→腕真实物理距离（小臂，m）
      total_length   = arm_length + forearm_length（手臂完全伸直时肩→腕距离，m）

    这三个值全部是相机坐标系下的欧氏距离（单位 m），
    和灵巧手校准时测量指骨段长度完全相同的思路。
    """
    arm_len      = float(np.linalg.norm(elbow_3d - shoulder_3d))
    forearm_len  = float(np.linalg.norm(wrist_3d - elbow_3d))
    total_len    = arm_len + forearm_len

    calibration["arm_length"]     = arm_len
    calibration["forearm_length"] = forearm_len
    calibration["total_length"]   = total_len
    calibration["robot_ref_pose"] = (
        list(elt.getRobotPose()) if (ROBOT_AVAILABLE and elt) else list(START_POSE)
    )
    calibration["saved"] = True

    print(f"[Calib] 校准已保存")
    print(f"        大臂: {arm_len*1000:.1f}mm  "
          f"小臂: {forearm_len*1000:.1f}mm  "
          f"总长: {total_len*1000:.1f}mm")
    print(f"        机械臂基准: {[f'{v:.1f}' for v in calibration['robot_ref_pose']]}")


# ============================================================
# 可视化
# ============================================================

def draw_arm(image, pts_2d, pts_3d, elbow_angle):
    colors = {RIGHT_SHOULDER: (0, 255, 0),
              RIGHT_ELBOW:    (0, 165, 255),
              RIGHT_WRIST:    (0, 0, 255)}
    labels = {RIGHT_SHOULDER: "Shoulder",
              RIGHT_ELBOW:    "Elbow",
              RIGHT_WRIST:    "Wrist"}

    for i, j in [(RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST)]:
        if i in pts_2d and j in pts_2d:
            cv2.line(image, pts_2d[i], pts_2d[j], (200, 200, 200), 2)

    for idx in RIGHT_ARM:
        if idx not in pts_2d:
            continue
        px, py = pts_2d[idx]
        cv2.circle(image, (px, py), 9, colors[idx], -1)
        lbl = (f"{labels[idx]} ({pts_3d[idx][0]*1000:.0f},"
               f"{pts_3d[idx][1]*1000:.0f},{pts_3d[idx][2]*1000:.0f})mm"
               if idx in pts_3d else labels[idx])
        cv2.putText(image, lbl, (px + 12, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors[idx], 1)

    if elbow_angle is not None and RIGHT_ELBOW in pts_2d:
        ex, ey = pts_2d[RIGHT_ELBOW]
        cv2.putText(image, f"Elbow: {elbow_angle:.1f}deg",
                    (ex - 20, ey + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


def draw_hud(image, elbow_angle, target_pose, shoulder_3d, wrist_3d):
    """左上角状态栏"""
    calib_str = "已保存 ✓" if calibration["saved"] else "未校准"

    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    lines = [
        (f"阶段: {phase}", phase_color),
        (f"校准: {calib_str}", (0, 255, 255)),
        (f"机械臂: {'在线' if ROBOT_AVAILABLE else '离线'}", (0, 255, 255)),
    ]

    if phase == PHASE_CAMERA_ONLY:
        if not calibration["saved"]:
            lines.append(("→ 手臂完全伸直后按 [s] 保存校准", (200, 200, 0)))
        else:
            lines.append(("→ 校准完成！按 [c] 连接机械臂并开始跟随", (0, 255, 80)))
    else:
        if paused:
            lines.append(("→ 已暂停，按 [p] 恢复跟随", (0, 165, 255)))
        else:
            lines.append(("→ 跟随中，按 [p] 暂停", (0, 255, 80)))

    lines.append(("b:校准说明  s:保存校准  c:连接机械臂  p:暂停  q:退出",
                  (160, 160, 160)))

    if elbow_angle is not None:
        lines.append((f"肘角(余弦定理): {elbow_angle:.1f}°", (0, 255, 255)))

    # 显示实时肩→腕归一化位移（调试用）
    if shoulder_3d is not None and wrist_3d is not None and calibration["saved"]:
        delta = wrist_3d - shoulder_3d
        norm  = np.linalg.norm(delta) / calibration["total_length"]
        lines.append((f"腕-肩距/臂长: {norm:.2f}  "
                      f"Δ({delta[0]*1000:.0f},{delta[1]*1000:.0f},{delta[2]*1000:.0f})mm",
                      (180, 180, 0)))

    if target_pose is not None and ROBOT_AVAILABLE:
        lines.append((f"目标: ({target_pose[0]:.0f},{target_pose[1]:.0f},"
                       f"{target_pose[2]:.0f})mm", (0, 255, 255)))

    for i, (txt, color) in enumerate(lines):
        cv2.putText(image, txt, (15, 28 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


# ============================================================
# 机械臂控制线程
# ============================================================

def robot_thread_func():
    global tracking_running
    INTERVAL  = 0.10
    SPEED     = 8
    DEAD_ZONE = 2.0
    last_xyz  = None

    # 轴方向文字标签，用于打印可读的运动方向
    # 机械臂基坐标系：X→前, Y→左, Z→下
    AXIS_LABELS = {
        0: ("前(+X)", "后(-X)"),   # X轴正负方向
        1: ("左(+Y)", "右(-Y)"),   # Y轴正负方向
        2: ("下(+Z)", "上(-Z)"),   # Z轴正负方向
    }

    while tracking_running:
        if ROBOT_AVAILABLE and phase == PHASE_FOLLOWING and not paused:
            with robot_cmd_lock:
                cmd = dict(robot_cmd_shared)
            target = cmd.get("target_pose")
            if target is not None:
                curr_xyz = target[:3]
                move_dist = (np.linalg.norm(curr_xyz - last_xyz)
                             if last_xyz is not None else float('inf'))

                if move_dist > DEAD_ZONE:
                    try:
                        elt.move_elt(target.tolist(), speed=SPEED)

                        # ---- 实时打印运动信息 ----
                        if last_xyz is not None:
                            diff = curr_xyz - last_xyz          # 各轴位移（mm）

                            # 找出位移最大的主方向
                            main_axis = int(np.argmax(np.abs(diff)))
                            main_dist = diff[main_axis]
                            direction = (AXIS_LABELS[main_axis][0]
                                         if main_dist >= 0
                                         else AXIS_LABELS[main_axis][1])

                            # 各轴分量字符串（带符号，正为正方向）
                            dx, dy, dz = diff
                            axes_str = (
                                f"ΔX={dx:+.1f}mm "
                                f"ΔY={dy:+.1f}mm "
                                f"ΔZ={dz:+.1f}mm"
                            )

                            print(
                                f"[Robot] 主方向: {direction:8s} | "
                                f"总距离: {move_dist:6.1f}mm | "
                                f"{axes_str} | "
                                f"当前位置: ({curr_xyz[0]:.1f}, "
                                f"{curr_xyz[1]:.1f}, {curr_xyz[2]:.1f})mm"
                            )

                        last_xyz = curr_xyz.copy()
                    except Exception as e:
                        print(f"[Robot] move_elt 失败: {e}")

        time.sleep(INTERVAL)

    print("[Robot] 机械臂控制线程退出")


# ============================================================
# 主跟踪函数
# ============================================================

def tracking_thread_func():
    global tracking_running, paused, phase

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    profile      = pipeline.start(config)
    align        = rs.align(rs.stream.color)
    depth_intrin = (profile.get_stream(rs.stream.depth)
                    .as_video_stream_profile().get_intrinsics())

    frame_ts_ms   = 0
    fps           = 30
    calib_pending = False

    print("[Camera] RealSense 已启动，开始预览")
    print("[提示] 手臂完全伸直后按 [s] 校准，校准后按 [c] 连接机械臂")

    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            display_img = color_image.copy()

            frame_rgb   = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            mp_image    = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame_ts_ms += int(1000 / fps)
            result      = landmarker.detect_for_video(mp_image, frame_ts_ms)

            pts_2d             = {}
            pts_3d             = {}
            elbow_angle_smooth = None
            target_pose_disp   = None
            shoulder_disp      = None
            wrist_disp         = None

            if result.pose_landmarks:
                for pose_landmarks in result.pose_landmarks:

                    valid = True
                    for idx in RIGHT_ARM:
                        lm = pose_landmarks[idx]
                        if lm.visibility < 0.5:
                            valid = False
                            break
                        p3d, p2d = pixel_to_3d(
                            depth_frame, depth_intrin, lm.x, lm.y, radius=2)
                        pts_2d[idx] = p2d
                        if p3d is not None:
                            pts_3d[idx] = p3d

                    if not valid or len(pts_3d) < 3:
                        continue

                    shoulder = pts_3d[RIGHT_SHOULDER]   # 实时肩膀
                    elbow    = pts_3d[RIGHT_ELBOW]
                    wrist    = pts_3d[RIGHT_WRIST]

                    # 校准保存
                    if calib_pending:
                        save_calibration(shoulder, elbow, wrist)
                        calib_pending = False

                    # ---- 改动1：余弦定理求肘角（使用校准时测量的固定臂长）----
                    elbow_raw = calc_elbow_angle_cosine(shoulder, wrist)
                    if elbow_raw is not None:
                        elbow_angle_smooth = float(smooth(smooth_elbow, elbow_raw))

                    # ---- 改动2：腕部位置用实时肩膀做平滑（而非固定校准原点）----
                    # smooth_pos 平滑的是腕部3D坐标本身，减肩膀在 arm_to_robot_pose 里实时做
                    wrist_smooth = smooth(smooth_pos, wrist)

                    shoulder_disp = shoulder
                    wrist_disp    = np.array(wrist_smooth)

                    # 跟随阶段写入目标位姿
                    if phase == PHASE_FOLLOWING and not paused:
                        tp = arm_to_robot_pose(shoulder, elbow, wrist_disp)
                        with robot_cmd_lock:
                            robot_cmd_shared["target_pose"] = tp
                            robot_cmd_shared["elbow_angle"] = elbow_angle_smooth
                        target_pose_disp = tp

                    draw_arm(display_img, pts_2d, pts_3d, elbow_angle_smooth)

            draw_hud(display_img, elbow_angle_smooth, target_pose_disp,
                     shoulder_disp, wrist_disp)

            d_arr = np.asanyarray(depth_frame.get_data())
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)

            cv2.imshow("Arm Tracking", display_img)
            cv2.imshow("Depth Map",    depth_colormap)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                tracking_running = False

            elif key == ord('b'):
                print("[Calib] 请将手臂完全水平伸直，保持静止，然后按 [s] 保存校准")
                print("        校准时测量大臂和小臂的真实物理长度，用于余弦定理计算肘角")

            elif key == ord('s'):
                if len(pts_3d) == 3:
                    calib_pending = True
                    print("[Calib] 下一帧将保存校准...")
                else:
                    print("[Calib] 未检测到完整手臂关键点，请确保肩/肘/腕都在画面中")

            elif key == ord('c'):
                if not calibration["saved"]:
                    print("[提示] 请先完成校准（按 [s]），再按 [c] 连接机械臂")
                elif ROBOT_AVAILABLE:
                    phase = PHASE_FOLLOWING
                    print("[提示] 机械臂已连接，开始跟随")
                else:
                    print("[Elite] 正在连接机械臂...")
                    ok = connect_robot()
                    if ok:
                        phase = PHASE_FOLLOWING
                        print("[Elite] 机械臂已连接，开始跟随！")
                    else:
                        print("[Elite] 连接失败，请检查 SDK 和网络连接")

            elif key == ord('p'):
                if phase == PHASE_FOLLOWING:
                    paused = not paused
                    print(f"[Main] {'暂停跟随' if paused else '恢复跟随'}")
                else:
                    print("[提示] 请先按 [c] 连接机械臂后再使用暂停功能")

    except Exception as e:
        print(f"[Tracking] 异常: {e}")
        import traceback; traceback.print_exc()
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("[Tracking] 已退出")


# ============================================================
# 主函数
# ============================================================

def main():
    global tracking_running

    print("=" * 60)
    print("  手臂跟随 → Elite 机械臂控制")
    print("  流程：手臂伸直按[s]校准 → 按[c]连接机械臂 → 开始跟随")
    print("=" * 60)

    r_thread = threading.Thread(target=robot_thread_func, daemon=True)
    r_thread.start()

    tracking_thread_func()

    tracking_running = False
    r_thread.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()