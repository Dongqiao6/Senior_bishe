"""
hand_gesture_to_elite.py  （四线程版 · 手势控制）

改动说明（相对 arm_to_elite_incremental.py）：
  ① 将 MediaPipe Pose → MediaPipe GestureRecognizer
  ② 控制量来源：手部关键点 0（手腕）的三维坐标帧间变化量
     原来：wrist_3d - shoulder_3d 的帧间增量
     现在：landmark[0] 的帧间三维坐标增量（同一相机坐标系）
  ③ 保留原有手势可视化（骨架、包围盒、手势标签、信息面板）
  ④ 其余线程架构、安全保护、键盘控制全部不变

线程架构：
  Thread-1  realsense_capture_thread  — 实时读取 RealSense RGBD 帧
  Thread-2  gesture_detect_thread     — 每隔 POSE_INTERVAL_S 秒取一帧，
                                         调用 GestureRecognizer，
                                         以关键点0坐标增量驱动机械臂
  Thread-3  robot_control_thread      — 实时从指令队列取目标位姿，随时打断
  Thread-4  robot_monitor_thread      — 读取机械臂实际位置，安全保护

键盘：
  c  连接机械臂并开始跟随
  p  暂停 / 恢复跟随
  q  退出
"""

import sys, os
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
# ★ 静态配置
# ============================================================
POSE_INTERVAL_S     : float = 0.3        # 手势检测间隔（秒）
SAFETY_LIMIT_XYZ            = np.array([300.0, 300.0, 300.0])  # 安全限位 mm

RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}
START_POSE   = [-500.0, -2.976, 433.184, -3.08, 0, -2.21]
SCALE        = 400.0      # mm/m —— 相机坐标增量 → 机械臂增量的放大倍数
DEAD_ZONE_M  = 0.008      # m    —— 低于此值视为抖动，不移动
SMOOTH_WIN   = 5          # 平滑窗口大小

ROBOT_CONTROL_INTERVAL_S = 0.05
ROBOT_MONITOR_INTERVAL_S = 0.10
ROBOT_SPEED              = 20

# GestureRecognizer 模型路径
MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/gesture_recognizer.task"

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
]
_pil_font_normal = None
_pil_font_small  = None
for _fp in _FONT_PATHS:
    if os.path.exists(_fp):
        try:
            _pil_font_normal = ImageFont.truetype(_fp, 20)
            _pil_font_small  = ImageFont.truetype(_fp, 16)
            print(f"[Font] 已加载中文字体: {_fp}")
            break
        except Exception:
            pass
if _pil_font_normal is None:
    _pil_font_normal = ImageFont.load_default()
    _pil_font_small  = ImageFont.load_default()
    print("[Font] 未找到中文字体，使用默认字体")


def put_text_rgb(rgb_img: np.ndarray, text: str, pos,
                 font=None, color=(255, 255, 255)) -> np.ndarray:
    """在 RGB numpy 数组上用 PIL 渲染中文，返回新数组。"""
    if font is None:
        font = _pil_font_normal
    pil = Image.fromarray(rgb_img)
    ImageDraw.Draw(pil).text(pos, text, font=font, fill=color)
    return np.array(pil)


def put_cn_lines_bgr(img_bgr, lines, start_x=15, start_y=10, line_h=28):
    """在 BGR numpy 上批量写中文行，返回 BGR numpy。"""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for i, (txt, color_bgr) in enumerate(lines):
        r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
        draw.text((start_x, start_y + i * line_h), txt,
                  font=_pil_font_normal, fill=(r, g, b))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ============================================================
# MediaPipe GestureRecognizer 初始化
# ============================================================
BaseOptions              = mp.tasks.BaseOptions
GestureRecognizer        = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode        = mp.tasks.vision.RunningMode

gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,                           # 只跟踪第一只手
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
recognizer = GestureRecognizer.create_from_options(gesture_options)

# ============================================================
# 手部骨架可视化定义
# ============================================================
THUMB         = [0, 1, 2, 3, 4]
INDEX_FINGER  = [0, 5, 6, 7, 8]
MIDDLE_FINGER = [0, 9, 10, 11, 12]
RING_FINGER   = [0, 13, 14, 15, 16]
PINKY         = [0, 17, 18, 19, 20]
PALM          = [0, 5, 9, 13, 17, 0]
FINGERS       = [THUMB, INDEX_FINGER, MIDDLE_FINGER, RING_FINGER, PINKY]

FINGER_COLORS_BGR = [
    (255, 128,   0),   # 大拇指
    (  0, 255,   0),   # 食指
    (255,   0, 255),   # 中指
    (255, 255,   0),   # 无名指
    (  0, 180, 255),   # 小指
]

HAND_COLORS_BGR = {
    "Left":  (255, 100, 100),
    "Right": (100, 100, 255),
}

GESTURE_DISPLAY = {
    "None":        ("无手势",     ""),
    "Closed_Fist": ("握拳",       "✊"),
    "Open_Palm":   ("张开手掌",   "🖐"),
    "Pointing_Up": ("指向上方",   "☝"),
    "Thumb_Down":  ("大拇指朝下", "👎"),
    "Thumb_Up":    ("大拇指朝上", "👍"),
    "Victory":     ("剪刀手",     "✌"),
    "ILoveYou":    ("我爱你",     "🤟"),
}

# BGR 颜色（用于 cv2 绘制）
GESTURE_COLORS_BGR = {
    "None":        (120, 120, 120),
    "Closed_Fist": (  0,  80, 220),
    "Open_Palm":   (  0, 200,  80),
    "Pointing_Up": ( 30, 200, 200),
    "Thumb_Down":  (  0,  50, 200),
    "Thumb_Up":    (  0, 180, 255),
    "Victory":     (200,   0, 200),
    "ILoveYou":    (200,  80, 255),
}

# 坐标系转换矩阵（与原代码保持一致）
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
# 线程间共享状态
# ============================================================

class LatestFrame:
    def __init__(self):
        self._lock  = threading.Lock()
        self._frame = None

    def put(self, color_bgr, depth_frame, ts_ms):
        with self._lock:
            self._frame = (color_bgr, depth_frame, ts_ms)

    def get(self):
        with self._lock:
            f = self._frame
            self._frame = None
            return f

latest_frame = LatestFrame()


class LatestCmd:
    def __init__(self):
        self._lock = threading.Lock()
        self._cmd  = None

    def put(self, pose: np.ndarray):
        with self._lock:
            self._cmd = pose.copy()

    def get(self):
        with self._lock:
            c = self._cmd
            self._cmd = None
            return c

latest_cmd = LatestCmd()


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

# 全局状态
tracking_running  = True
phase             = PHASE_CAMERA_ONLY
paused            = False

robot_current_xyz  = np.array(START_POSE[:3], dtype=float)
# ★ 关键变量：上一帧手腕关键点0的三维坐标（相机坐标系，单位 m）
prev_wrist0_3d     = None
smooth_buf         = deque(maxlen=SMOOTH_WIN)
pose_state_lock    = threading.Lock()

# 显示共享
disp_lock         = threading.Lock()
disp_color_img    = None
disp_target_pose  = None
disp_wrist0_3d    = None
disp_gesture_name = "None"
disp_gesture_conf = 0.0

shared_depth_intrin = None

# ============================================================
# 工具函数
# ============================================================

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def get_depth_at_pixel(depth_frame, x, y, radius=2):
    w = depth_frame.get_width()
    h = depth_frame.get_height()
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
    """归一化坐标 → 三维点（相机坐标系，m）"""
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def smooth_delta(delta_vec):
    """对增量向量做滑动平均平滑"""
    smooth_buf.append(delta_vec)
    return np.mean(smooth_buf, axis=0)


def calc_incremental_pose_from_wrist0(wrist0_3d_curr, ref_orientation):
    """
    ★ 核心改动：
      输入：本帧手腕关键点0的三维坐标（相机坐标系，m）
      输出：新的机械臂目标位姿 / 相机系增量 / 机械臂系增量
            （与原 calc_incremental_pose 接口保持一致）
    """
    global prev_wrist0_3d, robot_current_xyz

    if prev_wrist0_3d is None:
        prev_wrist0_3d = wrist0_3d_curr.copy()
        return None, None, None

    # 1. 计算手腕0在相机坐标系下的帧间位移
    delta_cam_raw = wrist0_3d_curr - prev_wrist0_3d

    # 2. 平滑
    delta_cam = smooth_delta(delta_cam_raw)

    # 3. 死区过滤
    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None, None, None

    # 4. 转换到机械臂坐标系并放大
    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE

    # 5. 预测新位置
    new_xyz = robot_current_xyz + delta_robot

    # 6. 奇异点防御（肩部奇异：距中心轴过近）
    dist_from_center = np.sqrt(new_xyz[0] ** 2 + new_xyz[1] ** 2)
    SAFE_RADIUS = 160.0
    if dist_from_center < SAFE_RADIUS:
        if time.time() % 2 < 0.1:
            print(f"[Singularity] 距中心 {dist_from_center:.1f}mm < {SAFE_RADIUS}mm，跳过指令")
        return None, None, None

    # 7. 工作空间边界限制
    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    # 8. 更新状态
    robot_current_xyz  = new_xyz.copy()
    prev_wrist0_3d     = wrist0_3d_curr.copy()

    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot

# ============================================================
# 手部骨架可视化（BGR 图）
# ============================================================

def draw_hand_skeleton_bgr(image, hand_landmarks, h, w):
    """绘制手部骨架，返回关键点像素坐标字典"""
    points = {}
    for idx, lm in enumerate(hand_landmarks):
        points[idx] = (int(lm.x * w), int(lm.y * h))

    # 手掌连线
    for i in range(len(PALM) - 1):
        p1, p2 = PALM[i], PALM[i + 1]
        if p1 in points and p2 in points:
            cv2.line(image, points[p1], points[p2], (180, 180, 180), 2)

    # 手指骨架
    for finger_pts, color in zip(FINGERS, FINGER_COLORS_BGR):
        for i in range(len(finger_pts) - 1):
            p1, p2 = finger_pts[i], finger_pts[i + 1]
            if p1 in points and p2 in points:
                cv2.line(image, points[p1], points[p2], color, 3)

    # 关键点
    for idx, (x, y) in points.items():
        r = 8 if idx in [4, 8, 12, 16, 20] else 5
        cv2.circle(image, (x, y), r, (255, 255, 255), -1)
        cv2.circle(image, (x, y), r, (60, 60, 60), 1)

    # 特别标注关键点 0（控制点，用醒目颜色）
    if 0 in points:
        cv2.circle(image, points[0], 11, (0, 255, 255), 2)   # 黄色圆圈
        cv2.circle(image, points[0], 4,  (0, 255, 255), -1)

    return points


def get_bounding_box(points_dict, w, h, padding=18):
    xs = [p[0] for p in points_dict.values()]
    ys = [p[1] for p in points_dict.values()]
    return (max(0, min(xs) - padding), max(0, min(ys) - padding),
            min(w, max(xs) + padding), min(h, max(ys) + padding))


def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=12, thickness=2):
    cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    cv2.ellipse(img, (x1+radius, y1+radius), (radius,radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius,radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius,radius),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius,radius),   0, 0, 90, color, thickness)


def draw_gesture_annotation(image_bgr, x1, y1, x2,
                             gesture_name, score, hand_label):
    """在包围盒上方绘制手势标签（用 PIL 支持中文）"""
    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1 = f"{hand_label}  {zh_name}  ({gesture_name})"
    line2 = f"conf: {score:.2f}"
    g_color_bgr = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))

    box_h = 44
    box_w = max(len(line1) * 12, 220)
    lx    = max(0, x1)
    ly    = max(box_h + 4, y1 - 4)

    # 半透明背景
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (lx, ly - box_h), (lx + box_w, ly), g_color_bgr, -1)
    cv2.addWeighted(overlay, 0.55, image_bgr, 0.45, 0, image_bgr)

    # PIL 写中文
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    draw.text((lx + 6, ly - box_h + 4),  line1,
              font=_pil_font_normal, fill=(255, 255, 255))
    draw.text((lx + 6, ly - 18),         line2,
              font=_pil_font_small,  fill=(200, 255, 200))
    image_bgr[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_hand_info_panel(image_bgr, hand_label, gesture_name, gesture_conf,
                         wrist0_3d, depth_m, target_pose):
    """右侧信息面板（手势 + 控制量）"""
    h_img, w_img, _ = image_bgr.shape
    panel_x = w_img - 290

    # 背景
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (panel_x - 8, 10), (w_img - 10, h_img - 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.45, image_bgr, 0.55, 0, image_bgr)

    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    g_color_bgr = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))

    lines = [
        ("[ 手势控制面板 ]",             (180, 220, 255)),
        (f"手: {hand_label}",            HAND_COLORS_BGR.get(hand_label, (200,200,200))),
        (f"手势: {zh_name}",             g_color_bgr),
        (f"类别: {gesture_name}",        (220, 220, 220)),
        (f"置信度: {gesture_conf:.2f}",  (200, 255, 200)),
    ]
    if wrist0_3d is not None:
        lines.append((f"控制点0: ({wrist0_3d[0]*1000:.0f},"
                       f"{wrist0_3d[1]*1000:.0f},"
                       f"{wrist0_3d[2]*1000:.0f}) mm", (0, 255, 200)))
    if depth_m > 0:
        lines.append((f"深度: {depth_m:.3f} m", (100, 255, 200)))
    if target_pose is not None:
        lines.append((f"目标: ({target_pose[0]:.0f},"
                       f"{target_pose[1]:.0f},"
                       f"{target_pose[2]:.0f}) mm", (0, 255, 255)))

    return put_cn_lines_bgr(image_bgr, lines,
                             start_x=panel_x, start_y=14, line_h=26)


# ============================================================
# HUD（左上角状态）
# ============================================================

def draw_hud(image_bgr, target_pose, wrist0_3d):
    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    robot_status = "在线" if ROBOT_AVAILABLE else "离线"
    actual_xyz   = robot_actual_pose.get()
    with pose_state_lock:
        x, y, z = robot_current_xyz

    lines = [
        (f"阶段: {phase}",                                     phase_color),
        (f"机械臂: {robot_status}",                            (0, 255, 255)),
        (f"采样间隔: {POSE_INTERVAL_S:.2f}s",                  (160, 200, 160)),
        (f"控制量: 关键点0三维坐标增量",                       (200, 200,   0)),
        ("c:连接机械臂  p:暂停  q:退出",                       (160, 160, 160)),
        (f"程序侧位置: ({x:.0f}, {y:.0f}, {z:.0f}) mm",        (0, 220, 220)),
        (f"机械臂实际: ({actual_xyz[0]:.0f},"
         f"{actual_xyz[1]:.0f},{actual_xyz[2]:.0f}) mm",       (100, 220, 255)),
    ]
    if target_pose is not None:
        lines.append((f"目标位置: ({target_pose[0]:.0f},"
                       f"{target_pose[1]:.0f},"
                       f"{target_pose[2]:.0f}) mm",            (0, 255, 255)))
    if wrist0_3d is not None:
        lines.append((f"当前控制点: ({wrist0_3d[0]*1000:.0f},"
                       f"{wrist0_3d[1]*1000:.0f},"
                       f"{wrist0_3d[2]*1000:.0f}) mm",         (180, 180, 0)))

    return put_cn_lines_bgr(image_bgr, lines, start_x=15, start_y=10, line_h=28)


# ============================================================
# Thread-1：RealSense 采集
# ============================================================

def realsense_capture_thread():
    global tracking_running, shared_depth_intrin

    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, RS_WIDTH, RS_HEIGHT, rs.format.z16,  RS_FPS)
    config.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)

    profile             = pipeline.start(config)
    align               = rs.align(rs.stream.color)
    shared_depth_intrin = (profile.get_stream(rs.stream.depth)
                           .as_video_stream_profile().get_intrinsics())

    ts_ms = 0
    print("[Thread-1] RealSense 采集线程启动")
    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames(timeout_ms=2000)
            aligned = align.process(frames)
            df      = aligned.get_depth_frame()
            cf      = aligned.get_color_frame()
            if not df or not cf:
                continue
            color_bgr = np.asanyarray(cf.get_data())
            ts_ms    += int(1000 / RS_FPS)
            latest_frame.put(color_bgr, df, ts_ms)
    except Exception as e:
        print(f"[Thread-1] 异常: {e}")
        import traceback; traceback.print_exc()
    finally:
        pipeline.stop()
        print("[Thread-1] 退出")


# ============================================================
# Thread-2：手势检测 + 控制量计算
# ============================================================

def gesture_detect_thread():
    global tracking_running, prev_wrist0_3d
    global disp_color_img, disp_target_pose, disp_wrist0_3d
    global disp_gesture_name, disp_gesture_conf

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print(f"[Thread-2] 手势检测线程启动，采样间隔 {POSE_INTERVAL_S}s")

    while tracking_running:
        t_start = time.time()

        if shared_depth_intrin is None:
            time.sleep(0.05)
            continue

        frame = latest_frame.get()
        if frame is None:
            time.sleep(0.01)
            continue

        color_bgr, depth_frame, ts_ms = frame
        display_img = color_bgr.copy()
        h_img, w_img, _ = display_img.shape

        # RGB 转换用于 MediaPipe
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_rgb)
        result    = recognizer.recognize_for_video(mp_image, ts_ms)

        target_pose_out  = None
        wrist0_3d_out    = None
        gesture_name_out = "None"
        gesture_conf_out = 0.0

        if result.hand_landmarks:
            # 取第一只手
            hand_lm    = result.hand_landmarks[0]
            handedness = result.handedness[0]
            gestures   = result.gestures[0] if result.gestures else []

            hand_label = handedness[0].display_name

            # ── 可视化 ──────────────────────────────────────────
            points_2d = draw_hand_skeleton_bgr(display_img, hand_lm, h_img, w_img)
            x1, y1, x2, y2 = get_bounding_box(points_2d, w_img, h_img)
            h_color_bgr = HAND_COLORS_BGR.get(hand_label, (200, 200, 200))
            draw_rounded_rect(display_img, x1, y1, x2, y2, h_color_bgr)

            if gestures:
                gesture_name_out = gestures[0].category_name
                gesture_conf_out = gestures[0].score
                draw_gesture_annotation(display_img, x1, y1, x2,
                                        gesture_name_out, gesture_conf_out, hand_label)

            # ── 获取关键点 0 的三维坐标 ─────────────────────────
            lm0 = hand_lm[0]
            wrist0_3d, _ = pixel_to_3d(
                depth_frame, shared_depth_intrin, lm0.x, lm0.y, radius=2)

            # 深度（面板用）
            wx_px = clamp(int(lm0.x * depth_frame.get_width()),  0, depth_frame.get_width()  - 1)
            wy_px = clamp(int(lm0.y * depth_frame.get_height()), 0, depth_frame.get_height() - 1)
            depth_m = depth_frame.get_distance(wx_px, wy_px)

            if wrist0_3d is not None:
                wrist0_3d_out = wrist0_3d.copy()

                if phase == PHASE_FOLLOWING and not paused:
                    with pose_state_lock:
                        tp, dc_mm, dr_mm = calc_incremental_pose_from_wrist0(
                            wrist0_3d, ref_orientation)

                    if tp is not None:
                        print(
                            f"[Increment] "
                            f"相机系(mm): cx={dc_mm[0]:+7.2f} cy={dc_mm[1]:+7.2f} cz={dc_mm[2]:+7.2f}  ||  "
                            f"机械臂(mm): rx={dr_mm[0]:+7.2f} ry={dr_mm[1]:+7.2f} rz={dr_mm[2]:+7.2f}"
                        )
                        latest_cmd.put(tp)
                        target_pose_out = tp
                else:
                    # 非跟随阶段持续更新参考点，切入时无跳变
                    with pose_state_lock:
                        prev_wrist0_3d = wrist0_3d.copy()
                        smooth_buf.clear()

            # 绘制右侧信息面板
            display_img = draw_hand_info_panel(
                display_img, hand_label, gesture_name_out, gesture_conf_out,
                wrist0_3d_out, depth_m, target_pose_out)

        else:
            # 未检测到手：重置参考点
            with pose_state_lock:
                prev_wrist0_3d = None
                smooth_buf.clear()

        # 更新显示共享
        with disp_lock:
            disp_color_img    = display_img
            disp_target_pose  = target_pose_out
            disp_wrist0_3d    = wrist0_3d_out
            disp_gesture_name = gesture_name_out
            disp_gesture_conf = gesture_conf_out

        elapsed = time.time() - t_start
        sleep_t = POSE_INTERVAL_S - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    print("[Thread-2] 退出")


# ============================================================
# Thread-3：机械臂控制（随时打断）
# ============================================================

def robot_control_thread():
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
                actual_xyz = robot_actual_pose.get()
                diff_abs   = np.abs(target_xyz - actual_xyz)

                if np.any(diff_abs > SAFETY_LIMIT_XYZ):
                    print(f"[Safety] ⚠️ 指令拦截！目标:{target_xyz}  实际:{actual_xyz}")
                    with pose_state_lock:
                        robot_current_xyz[:] = actual_xyz
                        prev_wrist0_3d = None
                        smooth_buf.clear()
                    print("[Safety] 已重置参考点，请重新移动手部触发控制。")
                    time.sleep(0.5)
                    continue

                try:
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
                            f"[Robot]  主方向:{direction:8s} | 步距:{move_dist:6.1f}mm | "
                            f"dX={dx:+6.1f} dY={dy:+6.1f} dZ={dz:+6.1f}mm | "
                            f"目标:({target_xyz[0]:.1f},{target_xyz[1]:.1f},{target_xyz[2]:.1f})mm"
                        )
                    last_sent_xyz = target_xyz.copy()
                except Exception as e:
                    print(f"[Thread-3] move_elt 失败: {e}")

        time.sleep(ROBOT_CONTROL_INTERVAL_S)

    print("[Thread-3] 退出")


# ============================================================
# Thread-4：机械臂位置监控
# ============================================================

def robot_monitor_thread():
    global tracking_running
    print("[Thread-4] 机械臂位置监控线程启动")
    while tracking_running:
        if ROBOT_AVAILABLE and elt is not None:
            try:
                pose = elt.getRobotPose()
                if isinstance(pose, list) and len(pose) >= 6:
                    robot_actual_pose.update(np.array(pose[:3], dtype=float))
            except Exception as e:
                print(f"[Thread-4] getRobotPose 异常: {e}")
        time.sleep(ROBOT_MONITOR_INTERVAL_S)

    print("[Thread-4] 退出")


# ============================================================
# 主线程：显示 + 键盘
# ============================================================

def main():
    global tracking_running, paused, phase
    global robot_current_xyz, prev_wrist0_3d

    print("=" * 60)
    print("  手势控制 -> Elite 机械臂（四线程版）")
    print("  控制量: MediaPipe 手部关键点0 三维坐标帧间增量")
    print(f"  Pose 采样间隔: {POSE_INTERVAL_S}s  安全限位: {SAFETY_LIMIT_XYZ} mm")
    print("  按 [c] 连接机械臂  [p] 暂停  [q] 退出")
    print("=" * 60)

    t1 = threading.Thread(target=realsense_capture_thread, name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=gesture_detect_thread,    name="T2-Gesture",   daemon=True)
    t3 = threading.Thread(target=robot_control_thread,     name="T3-Control",   daemon=True)
    t4 = threading.Thread(target=robot_monitor_thread,     name="T4-Monitor",   daemon=True)

    t1.start(); t2.start(); t3.start(); t4.start()

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print("[Main] 等待相机就绪...")

    try:
        while tracking_running:
            with disp_lock:
                display_img  = disp_color_img
                target_pose  = disp_target_pose
                wrist0_3d    = disp_wrist0_3d

            if display_img is None:
                time.sleep(0.03)
                continue

            # HUD 叠加
            display_img = draw_hud(display_img, target_pose, wrist0_3d)

            # 深度图
            frame = latest_frame.get()
            if frame is not None:
                d_arr = np.asanyarray(frame[1].get_data())
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)
                cv2.imshow("Depth Map", depth_colormap)
                latest_frame.put(frame[0], frame[1], frame[2])

            cv2.imshow("Hand Gesture Robot Control", display_img)
            key = cv2.waitKey(1) & 0xFF

            # ── 键盘 ────────────────────────────────────────────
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
                        prev_wrist0_3d = None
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
                            prev_wrist0_3d = None
                            smooth_buf.clear()
                        print("[Elite] 连接成功，开始跟随！")
                    else:
                        print("[Elite] 连接失败，请检查 SDK 和网络")

            elif key == ord('p'):
                if phase == PHASE_FOLLOWING:
                    paused = not paused
                    if not paused:
                        with pose_state_lock:
                            prev_wrist0_3d = None
                            smooth_buf.clear()
                        print("[Main] 恢复跟随（参考点已重置）")
                    else:
                        print("[Main] 已暂停跟随")
                else:
                    print("[提示] 请先按 [c] 连接机械臂")

    except KeyboardInterrupt:
        print("[Main] 用户中断")
    finally:
        tracking_running = False
        cv2.destroyAllWindows()

    for t in [t1, t2, t3, t4]:
        t.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()