"""
arm_to_elite_tracking.py

RealSense 相机 → MediaPipe 手臂关键点 → Elite 机械臂跟随运动

Elite SDK 接口（来自用户提供代码）：
    from Elite_FTSensor_lib.my_elt_ctrl import MyEltCtrl
    elt = MyEltCtrl()
    elt.init_elt(end_tool_len=0, tool_num=1)
    elt.move_elt(pose, speed=10)
    pose 格式：[x(mm), y(mm), z(mm), rx(rad), ry(rad), rz(rad)]

键盘控制：
    q  退出
    p  暂停 / 恢复
    b  提示校准（举起手臂后按 s）
    s  保存校准（记录当前肩膀位置为基准原点）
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
# Elite 机械臂 SDK 接入（使用用户提供的真实接口）
# ============================================================
try:
    from Elite_FTSensor_lib.my_elt_ctrl import MyEltCtrl

    elt = MyEltCtrl()
    if elt.conSuc:
        elt.init_elt(end_tool_len=0, tool_num=1)
        result = elt.getRobotPose()
        print("[Elite] 机械臂连接成功，当前位姿：", result)
        ROBOT_AVAILABLE = True
    else:
        print("[Elite] 机械臂连接失败，进入仅可视化模式")
        elt = None
        ROBOT_AVAILABLE = False

except Exception as e:
    print(f"[Elite] SDK 导入/初始化失败（仅可视化模式）: {e}")
    elt = None
    ROBOT_AVAILABLE = False

# ============================================================
# 机械臂安全工作空间限制（单位 mm，根据实际工况修改）
# ============================================================
WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}

# 机械臂起始/参考位姿（单位 mm / rad），与用户代码保持一致
START_POSE = [-426.847, -301.081, 186.670, 3.14, 0.0, -1.57]

# ============================================================
# MediaPipe Pose 初始化
# ============================================================
# ↓ 修改为你的 pose_landmarker_full.task 实际路径
MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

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

# MediaPipe Pose 左臂关键点索引
LEFT_SHOULDER = 11
LEFT_ELBOW    = 13
LEFT_WRIST    = 15
LEFT_ARM      = [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]

# ============================================================
# 全局状态
# ============================================================
tracking_running = True
paused           = False
robot_cmd_lock   = threading.Lock()

# 线程间共享的目标位姿（单位 mm / rad，与 Elite SDK 一致）
robot_cmd_shared = {
    "target_pose": None,   # [x, y, z, rx, ry, rz]
    "elbow_angle": None,   # 肘关节角度（度，仅用于显示）
}

# 校准数据：按 s 时记录肩膀 3D 坐标（相机坐标系，单位 m）
calibration = {
    "shoulder_origin": None,
    "arm_length":      None,   # 大臂长（肩→肘，m）
    "forearm_length":  None,   # 小臂长（肘→腕，m）
    "robot_ref_pose":  None,   # 校准时机械臂末端位姿（mm/rad）
    "saved":           False,
}

# 平滑滤波（滑动均值，防抖）
SMOOTH_WIN   = 6
smooth_pos   = deque(maxlen=SMOOTH_WIN)   # 腕部 3D 位置
smooth_elbow = deque(maxlen=SMOOTH_WIN)   # 肘角

# ============================================================
# 工具函数
# ============================================================

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def get_depth_at_pixel(depth_frame, x, y, radius=2):
    """
    在像素 (x,y) 附近 radius 范围内取有效深度均值（来自 main0.py get_depth_average）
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
    """
    归一化坐标 (landmark.x, landmark.y) + 深度 → 3D 真实坐标（m，相机坐标系）
    返回: (np.array([x,y,z]) | None,  (x_px, y_px))
    """
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def angle_3pts(a, b, c):
    """三点 a-b-c 在 b 处的夹角（度），余弦定理"""
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if n < 1e-9:
        return 0.0
    return math.degrees(math.acos(np.clip(np.dot(ba, bc) / n, -1.0, 1.0)))


def smooth(buf, val):
    """向滑动窗口加入新值，返回均值"""
    buf.append(val)
    return np.mean(buf, axis=0)


# ============================================================
# 坐标映射：相机 3D → 机械臂目标位姿
# ============================================================

def arm_to_robot_pose(shoulder_3d, elbow_3d, wrist_3d):
    """
    将人臂三点（相机坐标系，单位 m）→ Elite 机械臂目标位姿（单位 mm / rad）

    映射策略：
      1. 以校准时肩膀为参考原点，计算腕部相对位移（m）
      2. 坐标系转换（相机坐标系 → 机械臂基坐标系）
      3. 按 SCALE 缩放后叠加到机械臂参考位姿上（mm）
      4. 末端朝向固定为校准时姿态，保持稳定

    ★ T_CAM2ROBOT 需根据相机实际安装方向标定后修改。
      下方给出相机朝向机械臂正前方、Y 轴朝下的常见 eye-to-hand 示例。
    ★ SCALE 根据实际工作空间大小调整（默认人臂 0.5m 对应机械臂移动 300mm）。
    """
    SCALE = 600.0   # m → mm 的缩放倍率，按实际调整

    # 相机坐标系(X右,Y下,Z前) → 机械臂基坐标系(X前,Y左,Z上)
    T_CAM2ROBOT = np.array([
        [ 0.0,  0.0,  1.0],
        [-1.0,  0.0,  0.0],
        [ 0.0, -1.0,  0.0],
    ])

    # 参考肩点
    ref_shoulder = (calibration["shoulder_origin"]
                    if calibration["saved"] and calibration["shoulder_origin"] is not None
                    else shoulder_3d)

    # 机械臂参考位姿
    ref_pose = (np.array(calibration["robot_ref_pose"], dtype=float)
                if calibration["saved"] and calibration["robot_ref_pose"] is not None
                else np.array(START_POSE, dtype=float))

    # 腕部相对肩部位移（m，相机坐标系） → 转换并缩放（mm）
    delta_cam      = wrist_3d - ref_shoulder
    delta_robot_mm = T_CAM2ROBOT @ delta_cam * SCALE

    # 目标位置（mm）
    target_xyz    = ref_pose[:3] + delta_robot_mm
    target_xyz[0] = clamp(target_xyz[0], *WORKSPACE_LIMIT["x"])
    target_xyz[1] = clamp(target_xyz[1], *WORKSPACE_LIMIT["y"])
    target_xyz[2] = clamp(target_xyz[2], *WORKSPACE_LIMIT["z"])

    # 末端朝向保持参考位姿
    target_rot = ref_pose[3:]

    return np.concatenate([target_xyz, target_rot])


# ============================================================
# 校准
# ============================================================

def save_calibration(shoulder_3d, elbow_3d, wrist_3d):
    """
    保存校准数据（手臂自然伸直时按 s）。
    记录肩膀 3D 坐标、大臂/小臂长度、当前机械臂末端位姿。
    同 eye_to_hand_ds_12 save_calibration 存段长的思路。
    """
    calibration["shoulder_origin"] = shoulder_3d.copy()
    calibration["arm_length"]      = float(np.linalg.norm(elbow_3d - shoulder_3d))
    calibration["forearm_length"]  = float(np.linalg.norm(wrist_3d - elbow_3d))

    if ROBOT_AVAILABLE and elt is not None:
        try:
            calibration["robot_ref_pose"] = list(elt.getRobotPose())
        except Exception:
            calibration["robot_ref_pose"] = list(START_POSE)
    else:
        calibration["robot_ref_pose"] = list(START_POSE)

    calibration["saved"] = True
    print(f"[Calib] 校准已保存  "
          f"大臂: {calibration['arm_length']*1000:.1f}mm  "
          f"小臂: {calibration['forearm_length']*1000:.1f}mm  "
          f"机械臂基准: {[f'{v:.1f}' for v in calibration['robot_ref_pose']]}")


# ============================================================
# 可视化
# ============================================================

def draw_arm(image, pts_2d, pts_3d, elbow_angle):
    """在图像上绘制手臂骨骼、关键点和信息"""
    colors = {LEFT_SHOULDER: (0, 255, 0),
              LEFT_ELBOW:    (0, 165, 255),
              LEFT_WRIST:    (0, 0, 255)}
    labels = {LEFT_SHOULDER: "Shoulder",
              LEFT_ELBOW:    "Elbow",
              LEFT_WRIST:    "Wrist"}

    for i, j in [(LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST)]:
        if i in pts_2d and j in pts_2d:
            cv2.line(image, pts_2d[i], pts_2d[j], (200, 200, 200), 2)

    for idx in LEFT_ARM:
        if idx not in pts_2d:
            continue
        px, py = pts_2d[idx]
        cv2.circle(image, (px, py), 9, colors[idx], -1)
        if idx in pts_3d:
            p   = pts_3d[idx]
            txt = f"{labels[idx]} ({p[0]*1000:.0f},{p[1]*1000:.0f},{p[2]*1000:.0f})mm"
        else:
            txt = labels[idx]
        cv2.putText(image, txt, (px + 12, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors[idx], 1)

    if elbow_angle is not None and LEFT_ELBOW in pts_2d:
        ex, ey = pts_2d[LEFT_ELBOW]
        cv2.putText(image, f"Elbow: {elbow_angle:.1f}deg",
                    (ex - 20, ey + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)


# ============================================================
# 机械臂控制线程
# ============================================================

def robot_thread_func():
    """
    独立线程：读取 robot_cmd_shared → 调用 elt.move_elt() 发送指令。
    发送频率 ~10Hz，死区过滤（位移变化 < 2mm 不发送）。
    """
    global tracking_running
    INTERVAL  = 0.10   # 发送间隔（s）
    SPEED     = 8      # move_elt speed 参数
    DEAD_ZONE = 2.0    # 位移死区（mm）

    last_xyz = None

    while tracking_running:
        with robot_cmd_lock:
            cmd = dict(robot_cmd_shared)

        target = cmd.get("target_pose")

        if target is not None and not paused:
            curr_xyz = target[:3]
            if last_xyz is None or np.linalg.norm(curr_xyz - last_xyz) > DEAD_ZONE:
                pose_list = target.tolist()
                if ROBOT_AVAILABLE and elt is not None:
                    try:
                        elt.move_elt(pose_list, speed=SPEED)
                        last_xyz = curr_xyz.copy()
                    except Exception as e:
                        print(f"[Robot] move_elt 失败: {e}")
                else:
                    x, y, z    = pose_list[:3]
                    rx, ry, rz = [math.degrees(v) for v in pose_list[3:]]
                    print(f"[Robot][仿真] pos=({x:.1f},{y:.1f},{z:.1f})mm  "
                          f"rot=({rx:.1f},{ry:.1f},{rz:.1f})deg")
                    last_xyz = curr_xyz.copy()

        time.sleep(INTERVAL)

    print("[Robot] 机械臂控制线程退出")


# ============================================================
# 主跟踪线程
# ============================================================

def tracking_thread_func():
    """
    感知线程：RealSense → MediaPipe → 3D 坐标 → 平滑 → 写入 robot_cmd_shared
    """
    global tracking_running, paused

    # ---- RealSense 初始化 ----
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

    # 机械臂先移动到起始位姿
    if ROBOT_AVAILABLE and elt is not None:
        print("[Elite] 移动到起始位姿...")
        elt.move_elt(START_POSE, speed=10)
        time.sleep(2.0)

    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())   # BGR
            display_img = color_image.copy()

            # ---- MediaPipe 推理 ----
            frame_rgb   = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            mp_image    = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame_ts_ms += int(1000 / fps)
            result      = landmarker.detect_for_video(mp_image, frame_ts_ms)

            pts_2d             = {}
            pts_3d             = {}
            elbow_angle_smooth = None

            if result.pose_landmarks:
                for pose_landmarks in result.pose_landmarks:

                    # ---- 三关键点 3D 坐标 ----
                    valid = True
                    for idx in LEFT_ARM:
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

                    shoulder = pts_3d[LEFT_SHOULDER]
                    elbow    = pts_3d[LEFT_ELBOW]
                    wrist    = pts_3d[LEFT_WRIST]

                    # ---- 校准 ----
                    if calib_pending:
                        save_calibration(shoulder, elbow, wrist)
                        calib_pending = False

                    # ---- 肘关节角度 ----
                    elbow_raw          = angle_3pts(shoulder, elbow, wrist)
                    elbow_angle_smooth = float(smooth(smooth_elbow, elbow_raw))

                    # ---- 腕部位置平滑 ----
                    wrist_smooth = smooth(smooth_pos, wrist)

                    # ---- 目标位姿 → 写入共享变量 ----
                    if not paused:
                        target_pose = arm_to_robot_pose(
                            shoulder, elbow, np.array(wrist_smooth))
                        with robot_cmd_lock:
                            robot_cmd_shared["target_pose"] = target_pose
                            robot_cmd_shared["elbow_angle"] = elbow_angle_smooth

                    draw_arm(display_img, pts_2d, pts_3d, elbow_angle_smooth)

            # ---- HUD ----
            hud = [
                "q:退出  p:暂停/恢复  b:提示校准  s:保存校准",
                f"校准: {'已保存' if calibration['saved'] else '未校准（建议先按b后按s）'}",
                f"机械臂: {'在线' if ROBOT_AVAILABLE else '离线(仅打印位姿)'}",
            ]
            if paused:
                hud.append("[ PAUSED ] 按 p 恢复")
            if elbow_angle_smooth is not None:
                hud.append(f"肘角: {elbow_angle_smooth:.1f} deg")
            with robot_cmd_lock:
                tp = robot_cmd_shared.get("target_pose")
            if tp is not None:
                hud.append(f"目标: ({tp[0]:.0f},{tp[1]:.0f},{tp[2]:.0f})mm")

            for i, txt in enumerate(hud):
                cv2.putText(display_img, txt, (15, 28 + i * 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

            d_arr = np.asanyarray(depth_frame.get_data())
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)

            cv2.imshow("Arm Tracking → Elite Robot", display_img)
            cv2.imshow("Depth Map", depth_colormap)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                tracking_running = False
            elif key == ord('p'):
                paused = not paused
                print(f"[Main] {'暂停' if paused else '恢复运行'}")
            elif key == ord('b'):
                print("[Calib] 请将手臂自然伸直，然后按 's' 保存校准")
            elif key == ord('s'):
                calib_pending = True

    except Exception as e:
        print(f"[Tracking] 异常: {e}")
        import traceback; traceback.print_exc()
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("[Tracking] 追踪线程退出")


# ============================================================
# 主函数
# ============================================================

def main():
    global tracking_running

    print("=" * 60)
    print("  手臂跟随 → Elite 机械臂控制")
    print("  b: 提示校准   s: 保存校准   p: 暂停/恢复   q: 退出")
    print("=" * 60)

    # r_thread = threading.Thread(target=robot_thread_func, daemon=True)
    # r_thread.start()

    tracking_thread_func()

    # tracking_running = False
    # r_thread.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()