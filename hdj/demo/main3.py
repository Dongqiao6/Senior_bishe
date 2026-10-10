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

性能：能动但是很屎，没用上标定时的大小臂长度，而且方向老怪了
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
ROBOT_AVAILABLE = False   # 连接后才变 True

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

# ↓ 修改为你的 pose_landmarker_full.task 实际路径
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
# 程序阶段枚举
# ============================================================
PHASE_CAMERA_ONLY = "仅相机预览"   # 阶段1：仅看画面，随时可校准
PHASE_FOLLOWING   = "跟随中"       # 阶段2：已连接机械臂，正在跟随

# ============================================================
# 全局状态
# ============================================================
phase            = PHASE_CAMERA_ONLY
tracking_running = True
paused           = False
robot_cmd_lock   = threading.Lock()
robot_cmd_shared = {"target_pose": None, "elbow_angle": None}

calibration = {
    "shoulder_origin": None,
    "arm_length":      None,
    "forearm_length":  None,
    "robot_ref_pose":  None,
    "saved":           False,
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
    取像素 (x,y) 附近 radius 范围内所有有效深度值的均值。
    原因：深度相机在边缘/高反光处会产生值为 0 的无效像素，
    单点取深度可能直接得到 0 导致 3D 坐标错误；
    取周围 5×5 区域的均值既过滤了坏点，又平滑了深度噪声。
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
    """归一化坐标 + 深度 → 相机坐标系 3D 点（m）"""
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def angle_3pts(a, b, c):
    """余弦定理求 b 处夹角（度）"""
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if n < 1e-9:
        return 0.0
    return math.degrees(math.acos(np.clip(np.dot(ba, bc) / n, -1.0, 1.0)))


def smooth(buf, val):
    buf.append(val)
    return np.mean(buf, axis=0)


# ============================================================
# 坐标映射
# ============================================================

def arm_to_robot_pose(shoulder_3d, elbow_3d, wrist_3d):
    """
    人臂三点（相机坐标系，m）→ Elite 目标位姿（mm / rad）

    T_CAM2ROBOT：相机(X右,Y下,Z前) → 机械臂基坐标(X前,Y左,Z上)
    SCALE：人臂位移(m) → 机械臂位移(mm) 的缩放，按工作空间调整
    """
    SCALE       = 600.0
    T_CAM2ROBOT = np.array([
        [ 0.0,  0.0,  1.0],
        [-1.0,  0.0,  0.0],
        [ 0.0, -1.0,  0.0],
    ])

    ref_shoulder = (calibration["shoulder_origin"]
                    if calibration["saved"] else shoulder_3d)
    ref_pose     = (np.array(calibration["robot_ref_pose"], dtype=float)
                    if calibration["saved"] else np.array(START_POSE, dtype=float))

    delta_mm   = T_CAM2ROBOT @ (wrist_3d - ref_shoulder) * SCALE
    target_xyz = ref_pose[:3] + delta_mm
    target_xyz[0] = clamp(target_xyz[0], *WORKSPACE_LIMIT["x"])
    target_xyz[1] = clamp(target_xyz[1], *WORKSPACE_LIMIT["y"])
    target_xyz[2] = clamp(target_xyz[2], *WORKSPACE_LIMIT["z"])

    return np.concatenate([target_xyz, ref_pose[3:]])


# ============================================================
# 校准
# ============================================================

def save_calibration(shoulder_3d, elbow_3d, wrist_3d):
    calibration["shoulder_origin"] = shoulder_3d.copy()
    calibration["arm_length"]      = float(np.linalg.norm(elbow_3d - shoulder_3d))
    calibration["forearm_length"]  = float(np.linalg.norm(wrist_3d - elbow_3d))
    # 校准时如果已连接机械臂则取当前末端位姿，否则用 START_POSE
    calibration["robot_ref_pose"]  = (
        list(elt.getRobotPose()) if (ROBOT_AVAILABLE and elt) else list(START_POSE)
    )
    calibration["saved"] = True
    print(f"[Calib] 校准已保存  "
          f"大臂: {calibration['arm_length']*1000:.1f}mm  "
          f"小臂: {calibration['forearm_length']*1000:.1f}mm")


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


def draw_hud(image, elbow_angle, target_pose):
    """左上角状态栏"""
    calib_str = "已保存 ✓" if calibration["saved"] else "未校准"

    # 阶段颜色：仅预览=黄，跟随=绿，暂停=橙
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

    # 操作提示（根据阶段动态变化）
    if phase == PHASE_CAMERA_ONLY:
        if not calibration["saved"]:
            lines.append(("→ 手臂伸直后按 [s] 保存校准", (200, 200, 0)))
        else:
            lines.append(("→ 校准完成！按 [c] 连接机械臂并开始跟随", (0, 255, 80)))
    else:
        if paused:
            lines.append(("→ 已暂停，按 [p] 恢复跟随", (0, 165, 255)))
        else:
            lines.append(("→ 跟随中，按 [p] 暂停", (0, 255, 80)))

    lines += [
        ("b:校准说明  s:保存校准  c:连接机械臂  p:暂停  q:退出",
         (160, 160, 160)),
    ]

    if elbow_angle is not None:
        lines.append((f"肘角: {elbow_angle:.1f}°", (0, 255, 255)))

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

    while tracking_running:
        if ROBOT_AVAILABLE and phase == PHASE_FOLLOWING and not paused:
            with robot_cmd_lock:
                cmd = dict(robot_cmd_shared)
            target = cmd.get("target_pose")
            if target is not None:
                curr_xyz = target[:3]
                if last_xyz is None or np.linalg.norm(curr_xyz - last_xyz) > DEAD_ZONE:
                    try:
                        elt.move_elt(target.tolist(), speed=SPEED)
                        last_xyz = curr_xyz.copy()
                    except Exception as e:
                        print(f"[Robot] move_elt 失败: {e}")
        time.sleep(INTERVAL)

    print("[Robot] 机械臂控制线程退出")


# ============================================================
# 主跟踪函数（主线程运行，含 imshow）
# ============================================================

def tracking_thread_func():
    global tracking_running, paused, phase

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

    print("[Camera] RealSense 已启动，开始预览")
    print("[提示] 请先观察画面，手臂伸直后按 [s] 校准，校准后按 [c] 连接机械臂")

    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            # ---- 图像获取 ----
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
            target_pose_disp   = None

            if result.pose_landmarks:
                for pose_landmarks in result.pose_landmarks:

                    # 获取三关键点 3D 坐标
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

                    shoulder = pts_3d[RIGHT_SHOULDER]
                    elbow    = pts_3d[RIGHT_ELBOW]
                    wrist    = pts_3d[RIGHT_WRIST]

                    # 校准保存
                    if calib_pending:
                        save_calibration(shoulder, elbow, wrist)
                        calib_pending = False

                    # 肘角计算
                    elbow_raw          = angle_3pts(shoulder, elbow, wrist)
                    elbow_angle_smooth = float(smooth(smooth_elbow, elbow_raw))

                    # 腕部平滑
                    wrist_smooth = smooth(smooth_pos, wrist)

                    # 跟随阶段才计算并写入目标位姿
                    if phase == PHASE_FOLLOWING and not paused:
                        tp = arm_to_robot_pose(
                            shoulder, elbow, np.array(wrist_smooth))
                        with robot_cmd_lock:
                            robot_cmd_shared["target_pose"] = tp
                            robot_cmd_shared["elbow_angle"] = elbow_angle_smooth
                        target_pose_disp = tp

                    draw_arm(display_img, pts_2d, pts_3d, elbow_angle_smooth)

            # ---- HUD ----
            draw_hud(display_img, elbow_angle_smooth, target_pose_disp)

            # ---- 深度图 ----
            d_arr = np.asanyarray(depth_frame.get_data())
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)

            # ---- 显示 ----
            cv2.imshow("Arm Tracking", display_img)
            cv2.imshow("Depth Map",    depth_colormap)

            # ---- 键盘 ----
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                tracking_running = False

            elif key == ord('b'):
                print("[Calib] 请将手臂自然伸直，保持静止，然后按 [s] 保存校准")

            elif key == ord('s'):
                # 任何阶段都可以重新校准
                if len(pts_3d) == 3:
                    calib_pending = True
                    print("[Calib] 下一帧将保存校准...")
                else:
                    print("[Calib] 未检测到完整手臂关键点，请确保肩/肘/腕都在画面中")

            elif key == ord('c'):
                # 连接机械臂并进入跟随模式
                if not calibration["saved"]:
                    print("[提示] 请先完成校准（按 [s]），再按 [c] 连接机械臂")
                elif ROBOT_AVAILABLE:
                    print("[提示] 机械臂已连接，直接开始跟随")
                    phase = PHASE_FOLLOWING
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
    print("  流程：先预览校准 → 按[c]连接机械臂 → 开始跟随")
    print("=" * 60)

    # 机械臂控制线程（后台守护线程，连接前空转）
    r_thread = threading.Thread(target=robot_thread_func, daemon=True)
    r_thread.start()

    # 主线程运行视觉+imshow
    tracking_thread_func()

    tracking_running = False
    r_thread.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()