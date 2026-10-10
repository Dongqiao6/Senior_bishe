"""
arm_to_elite_incremental.py  (四线程版)

线程架构：
  Thread-1  realsense_capture_thread  — 实时读取 RealSense RGBD 帧，存入共享缓冲
  Thread-2  pose_detect_thread        — 每隔 POSE_INTERVAL_S 秒取一帧，调用 MediaPipe，
                                         计算增量位姿，写入机械臂指令队列
  Thread-3  robot_control_thread      — 实时从指令队列取目标位姿，随时打断上一动作，
                                         执行下一条
  Thread-4  robot_monitor_thread      — 实时读取机械臂当前位置，若单步位移超过
                                         SAFETY_LIMIT_XYZ 则拦截指令（安全保护）

键盘一览（主线程）：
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
# ★ 静态配置变量（易于修改）
# ============================================================

# Thread-2：Pose 检测间隔（秒），改这一个数字即可调整采样率
POSE_INTERVAL_S: float = 0.3

# Thread-4：安全保护 — 单次指令与实际位置之差超过此值则拦截（mm）
SAFETY_LIMIT_XYZ = np.array([300.0, 300.0, 300.0])   # X / Y / Z 各轴限制

# RealSense 分辨率 / 帧率
RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

# 机械臂控制
WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}
START_POSE   = [-500.0, -2.976, 433.184, -3.08, 0, -2.21]
SCALE        = 400.0      # mm/m
DEAD_ZONE_M  = 0.008      # m
SMOOTH_WIN   = 5

ROBOT_CONTROL_INTERVAL_S = 0.05   # Thread-3 循环间隔（秒）
ROBOT_MONITOR_INTERVAL_S = 0.10   # Thread-4 循环间隔（秒）
ROBOT_SPEED              = 20

MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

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
# 中文字体（PIL）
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
    print("[Font] 未找到中文字体，使用默认字体")


def put_cn_lines(img_bgr, lines, start_x=15, start_y=10, line_h=28):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw    = ImageDraw.Draw(pil_img)
    for i, (txt, color_bgr) in enumerate(lines):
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

# 坐标系转换矩阵
T_CAM2ROBOT = np.array([
    [ 0.0,  0.0, -1.0],
    [ 1.0,  0.0,  0.0],
    [ 0.0, -1.0,  0.0],
])

# ============================================================
# 程序阶段常量
# ============================================================
PHASE_CAMERA_ONLY = "仅相机预览"
PHASE_FOLLOWING   = "跟随中"

# ============================================================
# ★ 线程间共享状态（带锁）
# ============================================================

# --- Thread-1 → Thread-2：最新一帧 RGBD ---
class LatestFrame:
    """无损丢帧缓冲：始终只保存最新帧"""
    def __init__(self):
        self._lock  = threading.Lock()
        self._frame = None          # (color_image_bgr, depth_frame, timestamp_ms)

    def put(self, color_bgr, depth_frame, ts_ms):
        with self._lock:
            self._frame = (color_bgr, depth_frame, ts_ms)

    def get(self):
        """返回最新帧并清空，若无帧则返回 None"""
        with self._lock:
            f = self._frame
            self._frame = None
            return f

latest_frame = LatestFrame()

# --- Thread-2 → Thread-3：目标位姿指令（队列，深度=1，始终用最新指令）---
class LatestCmd:
    """只保留最新一条指令，实现「随时打断」"""
    def __init__(self):
        self._lock = threading.Lock()
        self._cmd  = None           # np.ndarray [x,y,z,rx,ry,rz] 或 None

    def put(self, pose: np.ndarray):
        with self._lock:
            self._cmd = pose.copy()

    def get(self):
        with self._lock:
            c = self._cmd
            self._cmd = None
            return c

latest_cmd = LatestCmd()

# --- Thread-4 → Thread-3：机械臂实际位置（安全保护用）---
class RobotActualPose:
    def __init__(self):
        self._lock = threading.Lock()
        self._pose = np.array(START_POSE[:3], dtype=float)

    def update(self, xyz: np.ndarray):
        with self._lock:
            self._pose[:] = xyz

    def get(self) -> np.ndarray:
        with self._lock:
            return self._pose.copy()

robot_actual_pose = RobotActualPose()

# --- 全局状态（主线程 + 多线程读写，用简单 volatile bool）---
tracking_running  = True
phase             = PHASE_CAMERA_ONLY
paused            = False

robot_current_xyz = np.array(START_POSE[:3], dtype=float)
prev_wrist_rel    = None
smooth_buf        = deque(maxlen=SMOOTH_WIN)
pose_state_lock   = threading.Lock()    # 保护 robot_current_xyz / prev_wrist_rel / smooth_buf

# 显示共享（Thread-2 写，主线程读）
disp_lock          = threading.Lock()
disp_color_img     = None
disp_pts_2d        = {}
disp_pts_3d        = {}
disp_target_pose   = None
disp_wrist_rel     = None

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
    smooth_buf.append(rel_vec)
    return np.mean(smooth_buf, axis=0)

def calc_incremental_pose(shoulder_3d, wrist_3d, ref_orientation):
    """
    计算增量位姿，并增加奇异点防御逻辑
    """
    global prev_wrist_rel, robot_current_xyz

    # --- 1. 获取平滑后的手腕相对肩膀位移 ---
    wrist_rel = smooth_relative(wrist_3d - shoulder_3d)

    if prev_wrist_rel is None:
        prev_wrist_rel = wrist_rel.copy()
        return None, None, None

    # --- 2. 计算相机系增量 ---
    delta_cam = wrist_rel - prev_wrist_rel

    # 死区过滤：微小抖动不移动
    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None, None, None

    # --- 3. 转换到机器人坐标系增量 ---
    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE

    # --- 4. 预测新位置 ---
    new_xyz = robot_current_xyz + delta_robot

    # --- 5. ★ 奇异点防御（Shoulder Singularity Prevention） ---
    # 计算水平面（XY面）上到机器人中心轴的距离
    # 工业机器人通常在 R < 150mm 区域容易报肩部奇异
    dist_from_center = np.sqrt(new_xyz[0]**2 + new_xyz[1]**2)
    SAFE_RADIUS = 160.0  # 安全半径 160mm
    
    # 在奇异点检查处增加一行打印，方便你观察
    if dist_from_center < SAFE_RADIUS:
        # 只在控制台偶尔提醒，避免刷屏
        if time.time() % 2 < 0.1: 
            print(f"[Singularity] 距离中心{dist_from_center:.1f}mm < {SAFE_RADIUS}mm，指令已跳过")
        return None, None, None

    # --- 6. 工作空间边界限制 ---
    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    # --- 7. 更新状态并返回 ---
    robot_current_xyz = new_xyz.copy()
    prev_wrist_rel    = wrist_rel.copy()

    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot

# ============================================================
# 可视化
# ============================================================

def draw_arm(image, pts_2d, pts_3d):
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
    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    robot_status  = "在线" if ROBOT_AVAILABLE else "离线"
    actual_xyz    = robot_actual_pose.get()

    lines = [
        (f"阶段: {phase}",                                  phase_color),
        (f"机械臂: {robot_status}",                         (0, 255, 255)),
        (f"Pose采样间隔: {POSE_INTERVAL_S:.2f}s",           (160, 200, 160)),
    ]

    if phase == PHASE_CAMERA_ONLY:
        lines.append(("-> 按 [c] 连接机械臂并开始跟随",     (200, 200, 0)))
    elif paused:
        lines.append(("-> 已暂停，按 [p] 恢复跟随",         (0, 165, 255)))
    else:
        lines.append(("-> 跟随中，按 [p] 暂停",             (0, 255, 80)))

    lines.append(("c:连接机械臂  p:暂停  q:退出",           (160, 160, 160)))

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

    with pose_state_lock:
        x, y, z = robot_current_xyz
    lines.append((f"程序侧位置: ({x:.0f}, {y:.0f}, {z:.0f})mm",       (0, 220, 220)))
    lines.append((f"机械臂实际: ({actual_xyz[0]:.0f}, {actual_xyz[1]:.0f}, {actual_xyz[2]:.0f})mm",
                  (100, 220, 255)))

    if target_pose is not None:
        lines.append((
            f"目标位置: "
            f"({target_pose[0]:.0f}, {target_pose[1]:.0f}, {target_pose[2]:.0f})mm",
            (0, 255, 255)
        ))

    return put_cn_lines(image, lines, start_x=15, start_y=10, line_h=28)


# ============================================================
# Thread-1：实时读取 RealSense
# ============================================================

def realsense_capture_thread():
    """
    以最高速度读取 RealSense 帧，将最新帧写入 latest_frame。
    每帧数据只保留最新，Thread-2 按自己节奏取用。
    """
    global tracking_running

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, RS_WIDTH, RS_HEIGHT, rs.format.z16,  RS_FPS)
    config.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)

    profile      = pipeline.start(config)
    align        = rs.align(rs.stream.color)
    depth_intrin = (profile.get_stream(rs.stream.depth)
                    .as_video_stream_profile().get_intrinsics())

    # 把 intrinsics 共享给 Thread-2
    global shared_depth_intrin
    shared_depth_intrin = depth_intrin

    ts_ms = 0
    print("[Thread-1] RealSense 采集线程启动")
    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames(timeout_ms=2000)
            aligned = align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_bgr = np.asanyarray(color_frame.get_data())
            ts_ms    += int(1000 / RS_FPS)

            latest_frame.put(color_bgr, depth_frame, ts_ms)

    except Exception as e:
        print(f"[Thread-1] 异常: {e}")
        import traceback; traceback.print_exc()
    finally:
        pipeline.stop()
        print("[Thread-1] RealSense 采集线程退出")

shared_depth_intrin = None  # 由 Thread-1 初始化后只读，无需加锁


# ============================================================
# Thread-2：MediaPipe Pose 检测（每 POSE_INTERVAL_S 秒一次）
# ============================================================

def pose_detect_thread():
    """
    每隔 POSE_INTERVAL_S 秒从 latest_frame 取最新帧，
    调用 MediaPipe 检测，计算增量位姿，写入 latest_cmd。
    """
    global tracking_running, prev_wrist_rel, disp_color_img
    global disp_pts_2d, disp_pts_3d, disp_target_pose, disp_wrist_rel

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print(f"[Thread-2] Pose 检测线程启动，采样间隔 {POSE_INTERVAL_S}s")

    while tracking_running:
        t_start = time.time()

        # 等待 Thread-1 就绪
        if shared_depth_intrin is None:
            time.sleep(0.05)
            continue

        frame = latest_frame.get()
        if frame is None:
            time.sleep(0.01)
            continue

        color_bgr, depth_frame, ts_ms = frame
        display_img = color_bgr.copy()

        frame_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result    = landmarker.detect_for_video(mp_image, ts_ms)

        pts_2d          = {}
        pts_3d          = {}
        target_pose_out = None
        wrist_rel_out   = None

        if result.pose_landmarks:
            for pose_landmarks in result.pose_landmarks:

                valid = True
                for idx in RIGHT_ARM:
                    lm = pose_landmarks[idx]
                    if lm.visibility < 0.5:
                        valid = False
                        break
                    p3d, p2d = pixel_to_3d(
                        depth_frame, shared_depth_intrin, lm.x, lm.y, radius=2)
                    pts_2d[idx] = p2d
                    if p3d is not None:
                        pts_3d[idx] = p3d

                if not valid or len(pts_3d) < 3:
                    with pose_state_lock:
                        prev_wrist_rel = None
                        smooth_buf.clear()
                    continue

                shoulder = pts_3d[RIGHT_SHOULDER]
                wrist    = pts_3d[RIGHT_WRIST]

                with pose_state_lock:
                    if len(smooth_buf) > 0:
                        wrist_rel_out = np.mean(smooth_buf, axis=0)

                if phase == PHASE_FOLLOWING and not paused:
                    with pose_state_lock:
                        tp, dc_mm, dr_mm = calc_incremental_pose(
                            shoulder, wrist, ref_orientation)

                    if tp is not None:
                        print(
                            f"[Increment] "
                            f"相机系(mm): cx={dc_mm[0]:+7.2f} cy={dc_mm[1]:+7.2f} cz={dc_mm[2]:+7.2f}  ||  "
                            f"机械臂(mm): rx={dr_mm[0]:+7.2f} ry={dr_mm[1]:+7.2f} rz={dr_mm[2]:+7.2f}"
                        )
                        latest_cmd.put(tp)
                        target_pose_out = tp
                else:
                    # 非跟随阶段持续更新 prev，切入时无跳变
                    with pose_state_lock:
                        prev_wrist_rel = smooth_relative(wrist - shoulder)

                display_img = draw_arm(display_img, pts_2d, pts_3d)

        # 更新显示共享变量
        with disp_lock:
            disp_color_img   = display_img
            disp_pts_2d      = pts_2d
            disp_pts_3d      = pts_3d
            disp_target_pose = target_pose_out
            disp_wrist_rel   = wrist_rel_out

        # 精确等待到下一个采样点
        elapsed = time.time() - t_start
        sleep_t = POSE_INTERVAL_S - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    print("[Thread-2] Pose 检测线程退出")


# ============================================================
# Thread-3：实时机械臂控制（随时打断上一动作）
# ============================================================

def robot_control_thread():
    """
    以 ROBOT_CONTROL_INTERVAL_S 频率轮询 latest_cmd。
    每次有新指令时：
      1. 先调用安全检查（对比 Thread-4 读到的实际位置）
      2. 直接下发新目标（Elite SDK 的 move_elt 会覆盖上一条，实现打断）
    """
    global tracking_running

    AXIS_LABELS = {
        0: ("前(+X)", "后(-X)"),
        1: ("左(+Y)", "右(-Y)"),
        2: ("下(+Z)", "上(-Z)"),
    }
    last_sent_xyz = None

    print("[Thread-3] 机械臂控制线程启动")

    while tracking_running:
        if ROBOT_AVAILABLE and phase == PHASE_FOLLOWING and not paused:
            cmd = latest_cmd.get()
            if cmd is not None:
                target_xyz = cmd[:3]

                # ── 安全保护：对比机械臂实际位置 ──────────────────────
                actual_xyz = robot_actual_pose.get()
                diff_abs   = np.abs(target_xyz - actual_xyz)
                if np.any(diff_abs > SAFETY_LIMIT_XYZ):
                    print(f"[Safety] ⚠️ 指令拦截！偏差过大。目标:{target_xyz[:3]} 实际:{actual_xyz}")
                    
                    with pose_state_lock:
                        # 1. 将程序坐标同步为“真实的”物理坐标
                        robot_current_xyz[:] = actual_xyz
                        # 2. 关键：重置增量参考点！迫使 MediaPipe 重新计算手势增量
                        prev_wrist_rel = None
                        smooth_buf.clear()
                        
                    print("[Safety] 已重置坐标系参考点，请重新挥手触发移动。")
                    time.sleep(0.5) 
                    continue
                # if np.any(diff_abs > SAFETY_LIMIT_XYZ):
                #     over_axes = np.where(diff_abs > SAFETY_LIMIT_XYZ)[0]
                #     axis_names = ["X", "Y", "Z"]
                #     msg = ", ".join(
                #         f"{axis_names[a]}轴偏差 {diff_abs[a]:.1f}mm > {SAFETY_LIMIT_XYZ[a]:.0f}mm"
                #         for a in over_axes
                #     )
                #     print(f"[Safety] ⚠️  指令被拦截！{msg}  "
                #           f"目标=({target_xyz[0]:.1f},{target_xyz[1]:.1f},{target_xyz[2]:.1f})  "
                #           f"实际=({actual_xyz[0]:.1f},{actual_xyz[1]:.1f},{actual_xyz[2]:.1f})")
                #     # 同步程序侧位置到实际位置，防止持续累计偏差
                #     with pose_state_lock:
                #         robot_current_xyz[:] = actual_xyz
                #     time.sleep(ROBOT_CONTROL_INTERVAL_S)
                #     continue
                # ──────────────────────────────────────────────────────

                try:
                    # 直接下发，Elite SDK 内部会打断上一条运动
                    elt.move_elt(cmd.tolist(), speed=ROBOT_SPEED)

                    if last_sent_xyz is not None:
                        diff      = target_xyz - last_sent_xyz
                        move_dist = np.linalg.norm(diff)
                        main_axis = int(np.argmax(np.abs(diff)))
                        direction = (AXIS_LABELS[main_axis][0]
                                     if diff[main_axis] >= 0
                                     else AXIS_LABELS[main_axis][1])
                        dx, dy, dz = diff
                        print(
                            f"[Robot]  主方向: {direction:8s} | "
                            f"步距: {move_dist:6.1f}mm | "
                            f"dX={dx:+6.1f} dY={dy:+6.1f} dZ={dz:+6.1f}mm | "
                            f"目标: ({target_xyz[0]:.1f}, {target_xyz[1]:.1f}, {target_xyz[2]:.1f})mm"
                        )

                    last_sent_xyz = target_xyz.copy()

                except Exception as e:
                    print(f"[Thread-3] move_elt 失败: {e}")

        time.sleep(ROBOT_CONTROL_INTERVAL_S)

    print("[Thread-3] 机械臂控制线程退出")


# ============================================================
# Thread-4：实时读取机械臂实际位置（安全保护）
# ============================================================

def robot_monitor_thread():
    global tracking_running
    print("[Thread-4] 机械臂位置监控线程启动")

    while tracking_running:
        if ROBOT_AVAILABLE and elt is not None:
            try:
                pose = elt.getRobotPose()
                # --- 修改处：检查 pose 是否为列表且长度足够 ---
                if isinstance(pose, list) and len(pose) >= 6:
                    robot_actual_pose.update(np.array(pose[:3], dtype=float))
                    print(f"[Debug] 原始返回位姿数据: {pose}")
                else:
                    # 如果是整数，说明是错误码或状态码，这里打印出来方便排查
                    # print(f"[Thread-4] 等待有效位姿数据，当前返回: {pose
                    pass
                # ------------------------------------------
            except Exception as e:
                print(f"[Thread-4] getRobotPose 异常: {e}")
        time.sleep(ROBOT_MONITOR_INTERVAL_S)


# ============================================================
# 主线程：显示 + 键盘
# ============================================================

def main():
    global tracking_running, paused, phase
    global robot_current_xyz, prev_wrist_rel

    print("=" * 60)
    print("  手臂增量跟随 -> Elite 机械臂控制（四线程版）")
    print(f"  Pose 采样间隔: {POSE_INTERVAL_S}s  安全限位: {SAFETY_LIMIT_XYZ}mm")
    print("  按 [c] 连接机械臂  [p] 暂停  [q] 退出")
    print("=" * 60)

    # 启动四个工作线程
    t1 = threading.Thread(target=realsense_capture_thread, name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=pose_detect_thread,       name="T2-Pose",      daemon=True)
    t3 = threading.Thread(target=robot_control_thread,     name="T3-Control",   daemon=True)
    t4 = threading.Thread(target=robot_monitor_thread,     name="T4-Monitor",   daemon=True)

    t1.start()
    t2.start()
    t3.start()
    t4.start()

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print("[Main] 显示线程运行中，等待相机就绪...")

    try:
        while tracking_running:
            # 取最新显示数据
            with disp_lock:
                display_img  = disp_color_img
                target_pose  = disp_target_pose
                wrist_rel    = disp_wrist_rel

            if display_img is None:
                time.sleep(0.03)
                continue

            display_img = draw_hud(display_img, target_pose, wrist_rel)

            # 深度图（从最新帧取）
            frame = latest_frame.get()
            if frame is not None:
                d_arr = np.asanyarray(frame[1].get_data())
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)
                cv2.imshow("Depth Map", depth_colormap)
                # 把帧放回（主线程只读深度图，不消费）
                latest_frame.put(frame[0], frame[1], frame[2])

            cv2.imshow("Arm Tracking", display_img)
            key = cv2.waitKey(1) & 0xFF

            # ── 键盘处理 ────────────────────────────────────────────
            if key == ord('q'):
                tracking_running = False

            elif key == ord('c'):
                if ROBOT_AVAILABLE:
                    phase = PHASE_FOLLOWING
                    try:
                        real_pose = elt.getRobotPose()
                        with pose_state_lock:
                            robot_current_xyz[:] = real_pose[:3]
                        ref_orientation[:] = real_pose[3:]
                        robot_actual_pose.update(np.array(real_pose[:3]))
                    except Exception:
                        pass
                    with pose_state_lock:
                        prev_wrist_rel = None
                        smooth_buf.clear()
                    print("[Main] 开始跟随！")
                else:
                    print("[Elite] 正在连接机械臂...")
                    ok = connect_robot()
                    if ok:
                        phase = PHASE_FOLLOWING
                        try:
                            real_pose = elt.getRobotPose()
                            with pose_state_lock:
                                robot_current_xyz[:] = real_pose[:3]
                            ref_orientation[:] = real_pose[3:]
                            robot_actual_pose.update(np.array(real_pose[:3]))
                        except Exception:
                            pass
                        with pose_state_lock:
                            prev_wrist_rel = None
                            smooth_buf.clear()
                        print("[Elite] 连接成功，开始跟随！")
                    else:
                        print("[Elite] 连接失败，请检查 SDK 和网络连接")

            elif key == ord('p'):
                if phase == PHASE_FOLLOWING:
                    paused = not paused
                    if not paused:
                        with pose_state_lock:
                            prev_wrist_rel = None
                            smooth_buf.clear()
                        print("[Main] 恢复跟随（增量基准已重置）")
                    else:
                        print("[Main] 已暂停跟随")
                else:
                    print("[提示] 请先按 [c] 连接机械臂后再使用暂停功能")

    except KeyboardInterrupt:
        print("[Main] 用户中断")
    finally:
        tracking_running = False
        cv2.destroyAllWindows()

    # 等待线程退出
    for t in [t1, t2, t3, t4]:
        t.join(timeout=3)
    print("[Main] 程序结束")

if __name__ == "__main__":
    main()

    #机械臂报错说肩部奇异