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
import time
import threading
from collections import deque
from PIL import ImageFont, ImageDraw, Image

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
START_POSE   = [-500.0, -2.976, 433.184, -3.08, 0, -2.21]
SCALE        = 400.0     # mm/m，手腕移动1m → 机械臂移动400mm
DEAD_ZONE_M  = 0.008     # m，帧间变化小于8mm视为静止
SMOOTH_WIN   = 5         # 滑动平均窗口

MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

# ============================================================
# 中文字体（PIL）—— 自动搜索系统字体，找不到则用默认字体
# ============================================================
_FONT_PATHS = [
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]
_pil_font = None
for _fp in _FONT_PATHS:
    if os.path.exists(_fp):
        try:
            _pil_font = ImageFont.truetype(_fp, 20)
            print(f"[Font] 已加载中文字体: {_fp}")
            break
        except Exception:
            pass
if _pil_font is None:
    _pil_font = ImageFont.load_default()
    print("[Font] 未找到中文字体，使用默认字体（中文可能显示为方块）")


def put_cn_lines(img_bgr, lines, start_x=15, start_y=10, line_h=28):
    """
    用 PIL 在 OpenCV 图像上批量绘制支持中文的多行文字。
    lines: [(text_str, (B,G,R)), ...]
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw    = ImageDraw.Draw(pil_img)
    for i, (txt, color_bgr) in enumerate(lines):
        # PIL 用 RGB，OpenCV 用 BGR，需要转换
        r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
        draw.text((start_x, start_y + i * line_h), txt,
                  font=_pil_font, fill=(r, g, b))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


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
#   相机 X(右) → 机械臂 -Y
#   相机 Y(下) → 机械臂 -Z
#   相机 Z(前) → 机械臂 +X
# 若某轴运动方向反了，把对应行符号取反即可。
# ============================================================
T_CAM2ROBOT = np.array([
    [ 0.0,  0.0,  -1.0],# 相机Z朝前对应机械臂X朝前
    [1.0,  0.0,  0.0],#Y轴反了，机械臂Y朝左，因此相机X朝右对应机械臂Y朝左
    [ 0.0, -1.0,  0.0],# Z轴反了，机械臂Z朝下，因此相机Y朝下对应机械臂Z朝下
])

# ============================================================
# 程序阶段
# ============================================================
PHASE_CAMERA_ONLY = "仅相机预览"
PHASE_FOLLOWING   = "跟随中"

# ============================================================
# 全局状态
# ============================================================
phase             = PHASE_CAMERA_ONLY
tracking_running  = True
paused            = False
robot_cmd_lock    = threading.Lock()
robot_cmd_shared  = {"target_pose": None}
robot_current_xyz = np.array(START_POSE[:3], dtype=float)
prev_wrist_rel    = None
smooth_buf        = deque(maxlen=SMOOTH_WIN)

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
    """腕-肩相对位移滑动均值平滑"""
    smooth_buf.append(rel_vec)
    return np.mean(smooth_buf, axis=0)


# ============================================================
# 核心：增量式位姿计算
# 返回 (target_pose, delta_cam_mm, delta_robot_mm) 或 (None, None, None)
# ============================================================

def calc_incremental_pose(shoulder_3d, wrist_3d, ref_orientation):
    global prev_wrist_rel, robot_current_xyz

    # 1. 当前帧腕-肩相对位移（相机系，m）并平滑
    wrist_rel = smooth_relative(wrist_3d - shoulder_3d)

    # 2. 第一帧初始化，不产生运动
    if prev_wrist_rel is None:
        prev_wrist_rel = wrist_rel.copy()
        return None, None, None

    # 3. 帧间增量
    delta_cam = wrist_rel - prev_wrist_rel      # 相机系，m

    # 4. 死区：增量过小则视为静止
    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None, None, None

    # 5. 坐标系转换 + 放大到 mm
    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE   # mm

    # 6. 叠加 + 限位
    new_xyz    = robot_current_xyz + delta_robot
    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    robot_current_xyz = new_xyz.copy()
    prev_wrist_rel    = wrist_rel.copy()

    # delta_cam_mm 供打印，乘1000转mm
    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot


# ============================================================
# 可视化
# ============================================================

def draw_arm(image, pts_2d, pts_3d):
    """绘制骨架和关节坐标（英文/数字，直接用 cv2）"""
    colors = {
        RIGHT_SHOULDER: (0, 255,   0),
        RIGHT_ELBOW:    (0, 165, 255),
        RIGHT_WRIST:    (0,   0, 255),
    }
    labels = {
        RIGHT_SHOULDER: "Shoulder",
        RIGHT_ELBOW:    "Elbow",
        RIGHT_WRIST:    "Wrist",
    }
    for i, j in [(RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST)]:
        if i in pts_2d and j in pts_2d:
            cv2.line(image, pts_2d[i], pts_2d[j], (200, 200, 200), 2)

    for idx in RIGHT_ARM:
        if idx not in pts_2d:
            continue
        px, py = pts_2d[idx]
        cv2.circle(image, (px, py), 9, colors[idx], -1)
        if idx in pts_3d:
            lbl = (f"{labels[idx]} "
                   f"({pts_3d[idx][0]*1000:.0f},"
                   f"{pts_3d[idx][1]*1000:.0f},"
                   f"{pts_3d[idx][2]*1000:.0f})mm")
        else:
            lbl = labels[idx]
        cv2.putText(image, lbl, (px + 12, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors[idx], 1)
    return image


def draw_hud(image, target_pose, wrist_rel_smooth):
    """
    左上角 HUD：用 PIL 渲染中文，彻底解决乱码问题。
    wrist_rel_smooth: 当前平滑后腕-肩相对位移（相机系，m），可为 None
    """
    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    robot_status = "在线" if ROBOT_AVAILABLE else "离线"

    lines = [
        (f"阶段: {phase}",            phase_color),
        (f"机械臂: {robot_status}",   (0, 255, 255)),
    ]

    if phase == PHASE_CAMERA_ONLY:
        lines.append(("-> 按 [c] 连接机械臂并开始跟随", (200, 200, 0)))
    elif paused:
        lines.append(("-> 已暂停，按 [p] 恢复跟随",     (0, 165, 255)))
    else:
        lines.append(("-> 跟随中，按 [p] 暂停",         (0, 255, 80)))

    lines.append(("c:连接机械臂  p:暂停  q:退出", (160, 160, 160)))

    # 腕-肩相对位移（调试）
    if wrist_rel_smooth is not None:
        mag = np.linalg.norm(wrist_rel_smooth)
        lines.append((
            f"腕-肩位移: "
            f"({wrist_rel_smooth[0]*1000:.0f},"
            f"{wrist_rel_smooth[1]*1000:.0f},"
            f"{wrist_rel_smooth[2]*1000:.0f})mm  "
            f"|合计|={mag*1000:.1f}mm",
            (180, 180, 0)
        ))

    # 机械臂程序侧维护的当前位置
    x, y, z = robot_current_xyz
    lines.append((f"臂当前位置: ({x:.0f}, {y:.0f}, {z:.0f})mm", (0, 220, 220)))

    if target_pose is not None:
        lines.append((
            f"目标位置: "
            f"({target_pose[0]:.0f}, {target_pose[1]:.0f}, {target_pose[2]:.0f})mm",
            (0, 255, 255)
        ))

    return put_cn_lines(image, lines, start_x=15, start_y=10, line_h=28)


# ============================================================
# 机械臂控制线程
# ============================================================

def robot_thread_func():
    global tracking_running
    INTERVAL           = 0.10   # s
    SPEED              = 15
    
    ROBOT_DEAD_ZONE_MM = 2.0    # mm，防止重复下发

    last_sent_xyz = None
    AXIS_LABELS   = {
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
                curr_xyz  = target[:3]
                move_dist = (np.linalg.norm(curr_xyz - last_sent_xyz)
                             if last_sent_xyz is not None else float('inf'))

                if move_dist > ROBOT_DEAD_ZONE_MM:
                    try:
                        elt.move_elt(target.tolist(), speed=SPEED)

                        if last_sent_xyz is not None:
                            diff      = curr_xyz - last_sent_xyz
                            main_axis = int(np.argmax(np.abs(diff)))
                            direction = (AXIS_LABELS[main_axis][0]
                                         if diff[main_axis] >= 0
                                         else AXIS_LABELS[main_axis][1])
                            dx, dy, dz = diff
                            print(
                                f"[Robot]  主方向: {direction:8s} | "
                                f"步距: {move_dist:6.1f}mm | "
                                f"dX={dx:+6.1f} dY={dy:+6.1f} dZ={dz:+6.1f}mm | "
                                f"当前: ({curr_xyz[0]:.1f}, "
                                f"{curr_xyz[1]:.1f}, {curr_xyz[2]:.1f})mm"
                            )

                        last_sent_xyz = curr_xyz.copy()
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

    frame_ts_ms     = 0
    fps             = 30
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

            frame_rgb   = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            mp_image    = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame_ts_ms += int(1000 / fps)
            result      = landmarker.detect_for_video(mp_image, frame_ts_ms)

            pts_2d           = {}
            pts_3d           = {}
            target_pose_disp = None
            wrist_rel_disp   = None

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
                        # 关键点丢失：重置，防止重新出现时跳变
                        prev_wrist_rel = None
                        smooth_buf.clear()
                        continue

                    shoulder = pts_3d[RIGHT_SHOULDER]
                    wrist    = pts_3d[RIGHT_WRIST]

                    # HUD 展示用：平滑后的腕-肩相对位移
                    if len(smooth_buf) > 0:
                        wrist_rel_disp = np.mean(smooth_buf, axis=0)

                    if phase == PHASE_FOLLOWING and not paused:
                        tp, dc_mm, dr_mm = calc_incremental_pose(
                            shoulder, wrist, ref_orientation)

                        if tp is not None:
                            # ── 终端打印原始增量 ─────────────────────────────
                            print(
                                f"[Increment]  "
                                f"相机系(mm): "
                                f"cx={dc_mm[0]:+7.2f}  "
                                f"cy={dc_mm[1]:+7.2f}  "
                                f"cz={dc_mm[2]:+7.2f}   ||   "
                                f"机械臂(mm): "
                                f"rx={dr_mm[0]:+7.2f}  "
                                f"ry={dr_mm[1]:+7.2f}  "
                                f"rz={dr_mm[2]:+7.2f}"
                            )
                            # ─────────────────────────────────────────────────
                            with robot_cmd_lock:
                                robot_cmd_shared["target_pose"] = tp
                            target_pose_disp = tp
                    else:
                        # 非跟随阶段持续更新 prev，切入时无跳变
                        prev_wrist_rel = smooth_relative(wrist - shoulder)

                    display_img = draw_arm(display_img, pts_2d, pts_3d)

            # HUD（PIL 渲染，支持中文）
            display_img = draw_hud(display_img, target_pose_disp, wrist_rel_disp)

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
                    try:
                        real_pose = elt.getRobotPose()
                        robot_current_xyz[:] = real_pose[:3]
                        ref_orientation[:]   = real_pose[3:]
                    except Exception:
                        pass
                    prev_wrist_rel = None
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
    print("  手臂增量跟随 -> Elite 机械臂控制（无需标定）")
    print("  按 [c] 连接机械臂 -> 手臂动多少机械臂动多少")
    print("=" * 60)

    r_thread = threading.Thread(target=robot_thread_func, daemon=True)
    r_thread.start()

    tracking_thread_func()

    tracking_running = False
    r_thread.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()