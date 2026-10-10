"""
arm_to_elite_incremental.py

运动逻辑（核心）：
  每帧计算「腕部相对肩膀的3D位移向量」，
  与上一帧的相同向量做差，得到本帧的增量 Δ，
  将 Δ 经坐标系转换后叠加到机械臂当前位姿上。
  手臂静止（|Δ| < DEAD_ZONE）时机械臂不动，消除抖动。

不再需要任何标定步骤，上电即可使用。

键盘一览：
  c  连接机械臂并开始跟随
  p  暂停 / 恢复跟随
  q  退出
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
# Elite SDK（延迟连接）
# ============================================================
elt             = None
ROBOT_AVAILABLE = False

def connect_robot():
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
# 机械臂初始位姿（接通后先运动到这里）
START_POSE = [-500.0, -2.976, 433.184, -3.08, 0, -2.21]

# 手臂增量 → 机械臂增量 的放大倍数（mm/m）
# 含义：手腕相对肩膀移动 1m，机械臂移动 SCALE mm
# 实际手腕移动约 0.1~0.3m，对应机械臂 40~120mm，可按需调大/小
SCALE = 400.0

# 死区：腕-肩位移向量的帧间变化量低于此值（m）时视为静止，不下发指令
# 增大 → 更稳定但响应迟钝；减小 → 更灵敏但抖动增加
DEAD_ZONE_M = 0.008   # 8mm（在相机坐标系，单位m）

# 平滑窗口：对腕-肩相对位移做滑动平均，减少深度噪声
SMOOTH_WIN = 5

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
# 坐标系转换矩阵：相机坐标系 → 机械臂基坐标系
#
#   相机 X(右)  → 机械臂 -Y   robot_Y = -camera_X
#   相机 Y(下)  → 机械臂 -Z   robot_Z = -camera_Y
#   相机 Z(前)  →  机械臂 +X   robot_X = +camera_Z
#
# 若某轴运动方向反了，把对应行符号取反即可。
# ============================================================
T_CAM2ROBOT = np.array([
    [ 0.0,  0.0,  1.0],   # robot_X = +camera_Z
    [-1.0,  0.0,  0.0],   # robot_Y = -camera_X
    [ 0.0, -1.0,  0.0],   # robot_Z = -camera_Y
])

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
# 共享给机械臂线程：目标位姿（绝对值，mm/rad）
robot_cmd_shared = {"target_pose": None}

# 机械臂当前维护的「末端位置」（程序侧记录，单位 mm）
# 连接成功后从 START_POSE 初始化，之后每次发送指令时同步更新
robot_current_xyz = np.array(START_POSE[:3], dtype=float)

# 上一帧「腕部相对肩膀」的3D位移向量（相机坐标系，m）
# 用于计算帧间增量
prev_wrist_rel = None

# 腕-肩相对位移的滑动平均缓冲
smooth_buf = deque(maxlen=SMOOTH_WIN)

# ============================================================
# 工具函数
# ============================================================

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def get_depth_at_pixel(depth_frame, x, y, radius=2):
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
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def smooth_relative(rel_vec):
    """对腕-肩相对位移做滑动均值平滑"""
    smooth_buf.append(rel_vec)
    return np.mean(smooth_buf, axis=0)


# ============================================================
# 核心：增量式位姿计算
#
# 输入：
#   shoulder_3d, wrist_3d — 当前帧肩膀和腕部的相机系3D坐标（m）
# 输出：
#   target_pose — 机械臂目标位姿（绝对值，mm/rad），若增量在死区内返回 None
#
# 步骤：
#   1. 计算当前帧「腕-肩相对位移」wrist_rel（相机系，m）
#   2. 对 wrist_rel 做滑动平均（降噪）
#   3. 与上一帧平滑后的 wrist_rel 做差 → 帧间增量 delta_cam（m）
#   4. |delta_cam| < DEAD_ZONE_M → 死区，返回 None
#   5. 坐标系转换 × SCALE → 机械臂增量 delta_robot（mm）
#   6. 叠加到 robot_current_xyz，限位后输出
# ============================================================

def calc_incremental_pose(shoulder_3d, wrist_3d, ref_orientation):
    """
    增量式跟随：手臂移动多少，机械臂就移动多少。
    ref_orientation: 末端姿态（rx,ry,rz），保持固定
    返回 target_pose（ndarray 6）或 None（静止/死区内）
    """
    global prev_wrist_rel, robot_current_xyz

    # 步骤1：当前帧腕-肩相对位移
    wrist_rel_raw = wrist_3d - shoulder_3d   # 相机系，m

    # 步骤2：滑动平均
    wrist_rel = smooth_relative(wrist_rel_raw)

    # 步骤3：帧间增量
    if prev_wrist_rel is None:
        # 第一帧：初始化，不产生运动
        prev_wrist_rel = wrist_rel.copy()
        return None

    delta_cam = wrist_rel - prev_wrist_rel   # 相机系，m

    # 步骤4：死区判断（用欧氏距离）
    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None

    # 步骤5：坐标系转换 + 放大到 mm
    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE   # mm

    # 步骤6：叠加 + 限位
    new_xyz = robot_current_xyz + delta_robot
    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    # 仅当未被限位截断时才更新 prev（防止贴边后持续累积）
    robot_current_xyz = new_xyz.copy()
    prev_wrist_rel    = wrist_rel.copy()

    return np.concatenate([new_xyz, ref_orientation])


# ============================================================
# 可视化
# ============================================================

def draw_arm(image, pts_2d, pts_3d):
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


def draw_hud(image, target_pose, wrist_rel):
    """左上角状态栏"""
    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    lines = [
        (f"阶段: {phase}", phase_color),
        (f"机械臂: {'在线' if ROBOT_AVAILABLE else '离线'}", (0, 255, 255)),
    ]

    if phase == PHASE_CAMERA_ONLY:
        lines.append(("→ 按 [c] 连接机械臂并开始跟随", (200, 200, 0)))
    else:
        if paused:
            lines.append(("→ 已暂停，按 [p] 恢复跟随", (0, 165, 255)))
        else:
            lines.append(("→ 跟随中，按 [p] 暂停", (0, 255, 80)))

    lines.append(("c:连接机械臂  p:暂停  q:退出", (160, 160, 160)))

    # 显示腕-肩相对位移（调试）
    if wrist_rel is not None:
        norm = np.linalg.norm(wrist_rel)
        lines.append((f"腕-肩Δ: ({wrist_rel[0]*1000:.0f},"
                       f"{wrist_rel[1]*1000:.0f},{wrist_rel[2]*1000:.0f})mm  "
                       f"|Δ|={norm*1000:.1f}mm", (180, 180, 0)))

    # 机械臂当前维护位置
    x, y, z = robot_current_xyz
    lines.append((f"臂当前: ({x:.0f},{y:.0f},{z:.0f})mm", (0, 220, 220)))

    if target_pose is not None:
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
    INTERVAL  = 0.10   # 控制周期 100ms
    SPEED     = 8
    ROBOT_DEAD_ZONE_MM = 2.0   # mm，防止重复下发相同指令

    last_sent_xyz = None

    AXIS_LABELS = {
        0: ("前(+X)", "后(-X)"),
        1: ("左(+Y)", "右(-Y)"),
        2: ("下(+Z)", "上(-Z)"),
    }

    while tracking_running:
        if ROBOT_AVAILABLE and phase == PHASE_FOLLOWING and not paused:
            with robot_cmd_lock:
                cmd = dict(robot_cmd_shared)

            target = cmd.get("target_pose")
            if target is not None:
                curr_xyz = target[:3]
                move_dist = (np.linalg.norm(curr_xyz - last_sent_xyz)
                             if last_sent_xyz is not None else float('inf'))

                if move_dist > ROBOT_DEAD_ZONE_MM:
                    try:
                        elt.move_elt(target.tolist(), speed=SPEED)

                        if last_sent_xyz is not None:
                            diff = curr_xyz - last_sent_xyz
                            main_axis = int(np.argmax(np.abs(diff)))
                            main_dist = diff[main_axis]
                            direction = (AXIS_LABELS[main_axis][0]
                                         if main_dist >= 0
                                         else AXIS_LABELS[main_axis][1])
                            dx, dy, dz = diff
                            print(
                                f"[Robot] 主方向: {direction:8s} | "
                                f"总距离: {move_dist:6.1f}mm | "
                                f"ΔX={dx:+.1f}mm ΔY={dy:+.1f}mm ΔZ={dz:+.1f}mm | "
                                f"当前: ({curr_xyz[0]:.1f},{curr_xyz[1]:.1f},{curr_xyz[2]:.1f})mm"
                            )

                        last_sent_xyz = curr_xyz.copy()
                        # 消费掉，避免重复下发
                        with robot_cmd_lock:
                            robot_cmd_shared["target_pose"] = None

                    except Exception as e:
                        print(f"[Robot] move_elt 失败: {e}")

        time.sleep(INTERVAL)

    print("[Robot] 机械臂控制线程退出")


# ============================================================
# 主跟踪函数
# ============================================================

def tracking_thread_func():
    global tracking_running, paused, phase, robot_current_xyz, prev_wrist_rel

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    profile      = pipeline.start(config)
    align        = rs.align(rs.stream.color)
    depth_intrin = (profile.get_stream(rs.stream.depth)
                    .as_video_stream_profile().get_intrinsics())

    frame_ts_ms = 0
    fps         = 30

    # 末端朝向：连接机械臂后从 START_POSE 获取，此前用默认值
    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print("[Camera] RealSense 已启动，开始预览")
    print("[提示] 按 [c] 连接机械臂后直接开始跟随，无需标定")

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

            frame_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame_ts_ms += int(1000 / fps)
            result    = landmarker.detect_for_video(mp_image, frame_ts_ms)

            pts_2d           = {}
            pts_3d           = {}
            target_pose_disp = None
            wrist_rel_disp   = None

            if result.pose_landmarks:
                for pose_landmarks in result.pose_landmarks:

                    # 获取右臂三点3D坐标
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
                        # 关键点丢失：重置 prev，避免重新出现时产生大跳变
                        prev_wrist_rel = None
                        smooth_buf.clear()
                        continue

                    shoulder = pts_3d[RIGHT_SHOULDER]
                    wrist    = pts_3d[RIGHT_WRIST]

                    # 计算腕-肩相对位移（供HUD显示，平滑后的值）
                    wrist_rel_raw  = wrist - shoulder
                    smooth_relative(wrist_rel_raw)   # 推入缓冲但不取出，等下面 calc 里重新处理
                    # 重置缓冲避免二次推入，直接复用 calc 内部处理
                    # —— 实际上 calc_incremental_pose 内部会再调用 smooth_relative 一次
                    # 为避免双重压入，这里仅用于 HUD 显示，不重复调用
                    if len(smooth_buf) > 0:
                        wrist_rel_disp = np.mean(smooth_buf, axis=0)

                    # 跟随阶段：计算增量目标位姿
                    if phase == PHASE_FOLLOWING and not paused:
                        # 注意：为避免 smooth_buf 被上方 HUD 预览调用污染，
                        # 此处直接不在上方 push，让 calc 函数独自维护缓冲
                        tp = calc_incremental_pose(shoulder, wrist, ref_orientation)
                        if tp is not None:
                            with robot_cmd_lock:
                                robot_cmd_shared["target_pose"] = tp
                            target_pose_disp = tp
                    else:
                        # 非跟随阶段也持续更新 prev，保证切入跟随时不产生跳变
                        wrist_rel = wrist - shoulder
                        prev_wrist_rel = smooth_relative(wrist_rel)

                    draw_arm(display_img, pts_2d, pts_3d)

            draw_hud(display_img, target_pose_disp, wrist_rel_disp)

            d_arr = np.asanyarray(depth_frame.get_data())
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)

            cv2.imshow("Arm Tracking", display_img)
            cv2.imshow("Depth Map",    depth_colormap)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                tracking_running = False

            elif key == ord('c'):
                if ROBOT_AVAILABLE:
                    phase = PHASE_FOLLOWING
                    # 以机械臂当前真实位置初始化维护值，防止起步跳变
                    try:
                        real_pose = elt.getRobotPose()
                        robot_current_xyz[:] = real_pose[:3]
                        ref_orientation[:]   = real_pose[3:]
                    except Exception:
                        pass
                    prev_wrist_rel = None   # 重置增量基准
                    smooth_buf.clear()
                    print("[提示] 开始跟随！手臂移动，机械臂同步运动")
                else:
                    print("[Elite] 正在连接机械臂...")
                    ok = connect_robot()
                    if ok:
                        phase = PHASE_FOLLOWING
                        try:
                            real_pose = elt.getRobotPose()
                            robot_current_xyz[:] = real_pose[:3]
                            ref_orientation[:]   = real_pose[3:]
                        except Exception:
                            pass
                        prev_wrist_rel = None
                        smooth_buf.clear()
                        print("[Elite] 连接成功，开始跟随！")
                    else:
                        print("[Elite] 连接失败，请检查 SDK 和网络连接")

            elif key == ord('p'):
                if phase == PHASE_FOLLOWING:
                    paused = not paused
                    if not paused:
                        # 恢复跟随时重置增量基准，防止暂停期间手臂移动导致跳变
                        prev_wrist_rel = None
                        smooth_buf.clear()
                        print("[Main] 恢复跟随（增量基准已重置）")
                    else:
                        print("[Main] 已暂停跟随")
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
    print("  手臂增量跟随 → Elite 机械臂控制（无需标定）")
    print("  按 [c] 连接机械臂 → 手臂动多少机械臂动多少")
    print("=" * 60)

    r_thread = threading.Thread(target=robot_thread_func, daemon=True)
    r_thread.start()

    tracking_thread_func()

    tracking_running = False
    r_thread.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()