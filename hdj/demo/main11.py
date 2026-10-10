"""
hand_gesture_to_elite_with_gripper_v2.py  （五线程版 · 手势控制 + 夹爪 + 腕部旋转）

在五线程版基础上的改动：
  ① 新增腕部旋转检测 —— 通过 关键点0（腕）→ 关键点9（中指根）向量在图像平面的偏转角
     计算腕部 Roll 角增量，映射到机械臂末端关节（第6轴）旋转
  ② 增量式控制：只有腕部"转动了多少"才影响关节，静止握持不会累积误差
  ③ 新增配置常量：WRIST_ROT_SCALE / WRIST_ROT_DEAD_ZONE_DEG / WRIST_ROT_LIMIT 等
  ④ HUD 和信息面板新增末端关节角度显示

线程架构：
  Thread-1  realsense_capture_thread  — 实时读取 RealSense RGBD 帧
  Thread-2  gesture_detect_thread     — 手势识别 + 机械臂/夹爪控制量计算 + 腕部旋转
  Thread-3  robot_control_thread      — 实时从指令队列取目标位姿，随时打断
  Thread-4  robot_monitor_thread      — 读取机械臂实际位置，安全保护
  Thread-5  gripper_control_thread    — 执行夹爪开合指令（串口通信）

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

SAFE_RADIUS = 50.0

# ============================================================
# ★ 夹爪配置
# ============================================================
GRIPPER_PORT           = '/dev/ttyUSB0'   # 串口号，自动扫描可用口
GRIPPER_BAUDRATE       = 115200
GRIPPER_OPEN_POS       = 1000             # 张开手掌 → 夹爪张开位置 (0-1000)
GRIPPER_CLOSE_POS      = 465              # 握拳     → 夹爪收紧位置 (0-1000)
GRIPPER_MOVE_SPEED     = 10               # 每步移动的位置增量（渐进移动）
GRIPPER_STEP_INTERVAL  = 0.02             # 渐进移动的步进间隔（秒）
GESTURE_CONFIRM_FRAMES = 3               # 连续确认帧数，防抖

# ============================================================
# ★ 腕部旋转 → 末端关节（第6轴）配置
# ============================================================
WRIST_ROT_ENABLE        = True      # 是否启用腕部旋转控制
WRIST_ROT_SCALE         = 1.2       # 旋转放大倍数（手腕转1° → 关节转1.2°）
WRIST_ROT_DEAD_ZONE_DEG = 2.0       # 死区（°），低于此值不动
WRIST_ROT_SMOOTH_WIN    = 5         # 平滑窗口（帧数）
WRIST_ROT_LIMIT         = (-180.0, 180.0)  # 末端关节限位（°），按实际机械臂调整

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
    if font is None:
        font = _pil_font_normal
    pil = Image.fromarray(rgb_img)
    ImageDraw.Draw(pil).text(pos, text, font=font, fill=color)
    return np.array(pil)


def put_cn_lines_bgr(img_bgr, lines, start_x=15, start_y=10, line_h=28):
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
    num_hands=1,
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
    (255, 128,   0),
    (  0, 255,   0),
    (255,   0, 255),
    (255, 255,   0),
    (  0, 180, 255),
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

# 哪些手势会触发夹爪动作
GRIPPER_GESTURE_MAP = {
    "Closed_Fist": GRIPPER_CLOSE_POS,   # 握拳 → 收紧
    "Open_Palm":   GRIPPER_OPEN_POS,    # 张开手掌 → 张开
}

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


class LatestGripperCmd:
    """
    夹爪指令共享状态。
    put() 存入目标位置；get() 取出并清空（None 表示无新指令）。
    同时对外暴露 current_target，供 HUD 显示当前夹爪目标。
    """
    def __init__(self):
        self._lock          = threading.Lock()
        self._cmd           = None       # 待执行的目标位置
        self.current_target = None       # 最近一次已下发的目标（用于显示）
        self.current_pos    = -1         # 夹爪实际位置（由 Thread-5 更新）

    def put(self, target_pos: int):
        with self._lock:
            self._cmd           = int(target_pos)
            self.current_target = int(target_pos)

    def get(self):
        with self._lock:
            c = self._cmd
            self._cmd = None
            return c

    def update_pos(self, pos: int):
        with self._lock:
            self.current_pos = pos

    def get_pos(self):
        with self._lock:
            return self.current_pos

latest_gripper_cmd = LatestGripperCmd()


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
prev_wrist0_3d     = None
smooth_buf         = deque(maxlen=SMOOTH_WIN)
pose_state_lock    = threading.Lock()

# ★ 腕部旋转共享状态
wrist_rot_smooth_buf = deque(maxlen=WRIST_ROT_SMOOTH_WIN)
prev_wrist_roll_deg  = None           # 上一帧腕部 Roll 角（用于增量计算）
robot_joint6_angle   = START_POSE[5]  # 程序侧维护的末端关节角度（度）
wrist_rot_lock       = threading.Lock()

# 显示共享
disp_lock            = threading.Lock()
disp_color_img       = None
disp_target_pose     = None
disp_wrist0_3d       = None
disp_gesture_name    = "None"
disp_gesture_conf    = 0.0
disp_wrist_roll_deg  = None           # ★ 新增：当前腕部Roll角（用于HUD显示）
disp_joint6_angle    = START_POSE[5]  # ★ 新增：当前末端关节角度（用于HUD显示）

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
    x_px  = clamp(int(lx_norm * intrin.width),  0, intrin.width  - 1)
    y_px  = clamp(int(ly_norm * intrin.height), 0, intrin.height - 1)
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None, (x_px, y_px)
    p3d = rs.rs2_deproject_pixel_to_point(intrin, [x_px, y_px], depth)
    return np.array(p3d, dtype=float), (x_px, y_px)


def smooth_delta(delta_vec):
    smooth_buf.append(delta_vec)
    return np.mean(smooth_buf, axis=0)


def calc_incremental_pose_from_wrist0(wrist0_3d_curr, ref_orientation):
    global prev_wrist0_3d, robot_current_xyz

    if prev_wrist0_3d is None:
        prev_wrist0_3d = wrist0_3d_curr.copy()
        return None, None, None

    delta_cam_raw = wrist0_3d_curr - prev_wrist0_3d
    delta_cam     = smooth_delta(delta_cam_raw)

    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None, None, None

    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE
    new_xyz     = robot_current_xyz + delta_robot

    dist_from_center = np.sqrt(new_xyz[0] ** 2 + new_xyz[1] ** 2)
    
    if dist_from_center < SAFE_RADIUS:
        if time.time() % 2 < 0.1:
            print(f"[Singularity] 距中心 {dist_from_center:.1f}mm < {SAFE_RADIUS}mm，跳过指令")
        return None, None, None

    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    robot_current_xyz  = new_xyz.copy()
    prev_wrist0_3d     = wrist0_3d_curr.copy()

    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot


# ============================================================
# ★ 腕部旋转计算函数
# ============================================================

def calc_wrist_roll_deg(hand_landmarks) -> float:
    """
    计算手腕旋转角度（Roll）。

    使用 关键点0（wrist）→ 关键点9（middle_finger_mcp）向量
    在图像平面内相对于"向上"方向的夹角。

    坐标系说明（图像平面，Y 轴向下）：
      手掌垂直朝上  → roll ≈   0°
      顺时针旋转    → roll 为正值
      逆时针旋转    → roll 为负值
    返回角度（度），范围 [-180, 180]；向量过短时返回 None。
    """
    lm0 = hand_landmarks[0]   # wrist
    lm9 = hand_landmarks[9]   # middle_finger_mcp

    dx = lm9.x - lm0.x
    dy = lm9.y - lm0.y       # 图像 Y 轴向下

    # 向量长度过短（手折叠或不在画面中）→ 无效
    vec_len = np.sqrt(dx ** 2 + dy ** 2)
    if vec_len < 0.05:
        return None

    # atan2(dx, -dy)：以"向上(−Y方向)"为 0°，顺时针为正
    roll_rad = np.arctan2(dx, -dy)
    return float(np.degrees(roll_rad))


def calc_joint6_from_wrist_roll(roll_deg_curr: float):
    """
    基于腕部 Roll 角增量，计算新的末端关节（第6轴）角度。

    采用增量式：只有腕部"转动了多少"才影响关节角，
    静止握持不会持续累积误差。

    返回新角度（度），或 None（无需更新，在死区内）。
    """
    global prev_wrist_roll_deg, robot_joint6_angle

    if prev_wrist_roll_deg is None:
        prev_wrist_roll_deg = roll_deg_curr
        return None

    delta_raw = roll_deg_curr - prev_wrist_roll_deg

    # 处理角度跨越 ±180° 的跳变（unwrap）
    if delta_raw > 180:
        delta_raw -= 360
    elif delta_raw < -180:
        delta_raw += 360

    # 平滑滤波
    wrist_rot_smooth_buf.append(delta_raw)
    delta_smooth = float(np.mean(wrist_rot_smooth_buf))

    # 死区判断
    if abs(delta_smooth) < WRIST_ROT_DEAD_ZONE_DEG:
        # 死区内不移动，但更新参考帧（防止死区内缓慢漂移累积）
        prev_wrist_roll_deg = roll_deg_curr
        return None

    # 放大并限位
    delta_joint = delta_smooth * WRIST_ROT_SCALE
    new_angle   = robot_joint6_angle + delta_joint
    new_angle   = clamp(new_angle, *WRIST_ROT_LIMIT)

    robot_joint6_angle  = new_angle
    prev_wrist_roll_deg = roll_deg_curr
    return new_angle


def draw_wrist_rotation_indicator(image_bgr, hand_landmarks, h_img, w_img, roll_deg):
    """
    在腕部位置绘制旋转角度指示器（圆弧 + 角度文字）。
    """
    if roll_deg is None:
        return image_bgr

    lm0  = hand_landmarks[0]
    cx   = int(lm0.x * w_img)
    cy   = int(lm0.y * h_img)
    r    = 28  # 指示圆半径

    # 绘制基准圆
    cv2.circle(image_bgr, (cx, cy), r, (80, 80, 80), 1, cv2.LINE_AA)

    # 绘制旋转方向指针（从腕部指向中指根方向的向量）
    lm9 = hand_landmarks[9]
    dx  = lm9.x - lm0.x
    dy  = lm9.y - lm0.y
    vec_len = np.sqrt(dx ** 2 + dy ** 2) + 1e-9
    nx, ny  = dx / vec_len, dy / vec_len
    ex = int(cx + nx * r)
    ey = int(cy + ny * r)
    cv2.arrowedLine(image_bgr, (cx, cy), (ex, ey),
                    (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.35)

    # 绘制角度文字
    text = f"{roll_deg:+.1f}°"
    cv2.putText(image_bgr, text, (cx - 28, cy + r + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    return image_bgr


# ============================================================
# 手部骨架可视化
# ============================================================

def draw_hand_skeleton_bgr(image, hand_landmarks, h, w):
    points = {}
    for idx, lm in enumerate(hand_landmarks):
        points[idx] = (int(lm.x * w), int(lm.y * h))

    for i in range(len(PALM) - 1):
        p1, p2 = PALM[i], PALM[i + 1]
        if p1 in points and p2 in points:
            cv2.line(image, points[p1], points[p2], (180, 180, 180), 2)

    for finger_pts, color in zip(FINGERS, FINGER_COLORS_BGR):
        for i in range(len(finger_pts) - 1):
            p1, p2 = finger_pts[i], finger_pts[i + 1]
            if p1 in points and p2 in points:
                cv2.line(image, points[p1], points[p2], color, 3)

    for idx, (x, y) in points.items():
        r = 8 if idx in [4, 8, 12, 16, 20] else 5
        cv2.circle(image, (x, y), r, (255, 255, 255), -1)
        cv2.circle(image, (x, y), r, (60, 60, 60), 1)

    if 0 in points:
        cv2.circle(image, points[0], 11, (0, 255, 255), 2)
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
    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1 = f"{hand_label}  {zh_name}  ({gesture_name})"
    line2 = f"conf: {score:.2f}"
    g_color_bgr = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))

    box_h = 44
    box_w = max(len(line1) * 12, 220)
    lx    = max(0, x1)
    ly    = max(box_h + 4, y1 - 4)

    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (lx, ly - box_h), (lx + box_w, ly), g_color_bgr, -1)
    cv2.addWeighted(overlay, 0.55, image_bgr, 0.45, 0, image_bgr)

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    draw.text((lx + 6, ly - box_h + 4), line1,
              font=_pil_font_normal, fill=(255, 255, 255))
    draw.text((lx + 6, ly - 18), line2,
              font=_pil_font_small,  fill=(200, 255, 200))
    image_bgr[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_hand_info_panel(image_bgr, hand_label, gesture_name, gesture_conf,
                         wrist0_3d, depth_m, target_pose,
                         roll_deg=None, joint6_angle=None):
    h_img, w_img, _ = image_bgr.shape
    panel_x = w_img - 290

    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (panel_x - 8, 10), (w_img - 10, h_img - 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.45, image_bgr, 0.55, 0, image_bgr)

    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    g_color_bgr = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))

    # 夹爪触发提示
    gripper_hint = ""
    if gesture_name == "Closed_Fist":
        gripper_hint = f"→ 夹爪收紧({GRIPPER_CLOSE_POS})"
    elif gesture_name == "Open_Palm":
        gripper_hint = f"→ 夹爪张开({GRIPPER_OPEN_POS})"

    gripper_target = latest_gripper_cmd.current_target
    gripper_pos    = latest_gripper_cmd.get_pos()

    lines = [
        ("[ 手势控制面板 ]",                        (180, 220, 255)),
        (f"手: {hand_label}",                       HAND_COLORS_BGR.get(hand_label, (200,200,200))),
        (f"手势: {zh_name}",                        g_color_bgr),
        (f"类别: {gesture_name}",                   (220, 220, 220)),
        (f"置信度: {gesture_conf:.2f}",             (200, 255, 200)),
    ]
    if gripper_hint:
        lines.append((gripper_hint,                 (0, 220, 255)))
    if gripper_target is not None:
        lines.append((f"夹爪目标: {gripper_target}", (0, 255, 200)))
    if gripper_pos >= 0:
        lines.append((f"夹爪实位: {gripper_pos}",   (100, 255, 180)))

    # ★ 腕部旋转信息
    if WRIST_ROT_ENABLE:
        roll_str  = f"{roll_deg:+.1f}°" if roll_deg is not None else "---"
        j6_str    = f"{joint6_angle:.2f}°" if joint6_angle is not None else "---"
        lines.append((f"腕部Roll: {roll_str}",      (200, 160, 255)))
        lines.append((f"末端关节J6: {j6_str}",      (180, 130, 255)))

    if wrist0_3d is not None:
        lines.append((f"控制点0: ({wrist0_3d[0]*1000:.0f},"
                       f"{wrist0_3d[1]*1000:.0f},"
                       f"{wrist0_3d[2]*1000:.0f}) mm", (0, 255, 200)))
    if depth_m > 0:
        lines.append((f"深度: {depth_m:.3f} m",    (100, 255, 200)))
    if target_pose is not None:
        lines.append((f"目标: ({target_pose[0]:.0f},"
                       f"{target_pose[1]:.0f},"
                       f"{target_pose[2]:.0f}) mm",    (0, 255, 255)))

    return put_cn_lines_bgr(image_bgr, lines, start_x=panel_x, start_y=14, line_h=26)


# ============================================================
# HUD
# ============================================================

def draw_hud(image_bgr, target_pose, wrist0_3d):
    if phase == PHASE_CAMERA_ONLY:
        phase_color = (0, 220, 220)
    elif paused:
        phase_color = (0, 165, 255)
    else:
        phase_color = (0, 255, 80)

    robot_status  = "在线" if ROBOT_AVAILABLE else "离线"
    actual_xyz    = robot_actual_pose.get()
    gripper_pos   = latest_gripper_cmd.get_pos()
    gripper_tgt   = latest_gripper_cmd.current_target

    with pose_state_lock:
        x, y, z = robot_current_xyz

    with wrist_rot_lock:
        j6  = robot_joint6_angle
        j6_en = WRIST_ROT_ENABLE

    lines = [
        (f"阶段: {phase}",                                     phase_color),
        (f"机械臂: {robot_status}",                            (0, 255, 255)),
        (f"采样间隔: {POSE_INTERVAL_S:.2f}s",                  (160, 200, 160)),
        (f"控制量: 关键点0三维坐标增量 + 腕部旋转",           (200, 200,   0)),
        ("c:连接机械臂  p:暂停  q:退出",                       (160, 160, 160)),
        (f"程序侧位置: ({x:.0f}, {y:.0f}, {z:.0f}) mm",        (0, 220, 220)),
        (f"机械臂实际: ({actual_xyz[0]:.0f},"
         f"{actual_xyz[1]:.0f},{actual_xyz[2]:.0f}) mm",       (100, 220, 255)),
        (f"夹爪目标: {gripper_tgt if gripper_tgt is not None else '-'}  "
         f"实位: {gripper_pos if gripper_pos >= 0 else '-'}",  (0, 200, 160)),
    ]

    # ★ 末端关节角度
    if j6_en:
        lines.append((f"末端关节(J6): {j6:.2f}°  "
                       f"[限位 {WRIST_ROT_LIMIT[0]:.0f}~{WRIST_ROT_LIMIT[1]:.0f}°]",
                       (200, 160, 255)))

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
# Thread-2：手势检测 + 控制量计算 + 夹爪手势识别 + 腕部旋转
# ============================================================

def gesture_detect_thread():
    global tracking_running, prev_wrist0_3d
    global disp_color_img, disp_target_pose, disp_wrist0_3d
    global disp_gesture_name, disp_gesture_conf
    global disp_wrist_roll_deg, disp_joint6_angle

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    # 夹爪手势防抖状态
    gripper_gesture_buf    = deque(maxlen=GESTURE_CONFIRM_FRAMES)
    last_confirmed_gesture = None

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

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_rgb)
        result    = recognizer.recognize_for_video(mp_image, ts_ms)

        target_pose_out  = None
        wrist0_3d_out    = None
        gesture_name_out = "None"
        gesture_conf_out = 0.0
        roll_deg_out     = None   # ★
        joint6_out       = None   # ★

        if result.hand_landmarks:
            hand_lm    = result.hand_landmarks[0]
            handedness = result.handedness[0]
            gestures   = result.gestures[0] if result.gestures else []

            hand_label = handedness[0].display_name

            points_2d = draw_hand_skeleton_bgr(display_img, hand_lm, h_img, w_img)
            x1, y1, x2, y2 = get_bounding_box(points_2d, w_img, h_img)
            h_color_bgr = HAND_COLORS_BGR.get(hand_label, (200, 200, 200))
            draw_rounded_rect(display_img, x1, y1, x2, y2, h_color_bgr)

            if gestures:
                gesture_name_out = gestures[0].category_name
                gesture_conf_out = gestures[0].score
                draw_gesture_annotation(display_img, x1, y1, x2,
                                        gesture_name_out, gesture_conf_out, hand_label)

            # ── 夹爪手势防抖逻辑 ──────────────────────────────────
            gripper_gesture_this = (
                gesture_name_out if gesture_name_out in GRIPPER_GESTURE_MAP else None
            )
            gripper_gesture_buf.append(gripper_gesture_this)

            if (len(gripper_gesture_buf) == GESTURE_CONFIRM_FRAMES
                    and len(set(gripper_gesture_buf)) == 1
                    and gripper_gesture_this is not None
                    and gripper_gesture_this != last_confirmed_gesture):
                target_pos = GRIPPER_GESTURE_MAP[gripper_gesture_this]
                latest_gripper_cmd.put(target_pos)
                last_confirmed_gesture = gripper_gesture_this
                print(f"[Gripper] 手势切换: → {gripper_gesture_this}  "
                      f"目标位置={target_pos}")
            # ─────────────────────────────────────────────────────

            # ── ★ 腕部旋转检测 ────────────────────────────────────
            if WRIST_ROT_ENABLE:
                roll_deg = calc_wrist_roll_deg(hand_lm)
                if roll_deg is not None:
                    roll_deg_out = roll_deg
                    # 绘制旋转指示器
                    display_img = draw_wrist_rotation_indicator(
                        display_img, hand_lm, h_img, w_img, roll_deg)
            # ─────────────────────────────────────────────────────

            # ── 获取关键点 0 三维坐标（用于机械臂 XYZ 控制）────────
            lm0 = hand_lm[0]
            wrist0_3d, _ = pixel_to_3d(
                depth_frame, shared_depth_intrin, lm0.x, lm0.y, radius=2)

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
                        # ★ 融合腕部旋转 → 末端关节
                        if WRIST_ROT_ENABLE and roll_deg_out is not None:
                            with wrist_rot_lock:
                                new_j6 = calc_joint6_from_wrist_roll(roll_deg_out)
                            if new_j6 is not None:
                                tp[5] = new_j6
                                joint6_out = new_j6
                                print(f"[WristRot] roll={roll_deg_out:+.1f}°  "
                                      f"joint6={new_j6:.2f}°")
                        else:
                            # 无旋转更新时，读取当前值写入 tp 保持连续
                            with wrist_rot_lock:
                                tp[5] = robot_joint6_angle

                        print(
                            f"[Increment] "
                            f"相机系(mm): cx={dc_mm[0]:+7.2f} cy={dc_mm[1]:+7.2f} cz={dc_mm[2]:+7.2f}  ||  "
                            f"机械臂(mm): rx={dr_mm[0]:+7.2f} ry={dr_mm[1]:+7.2f} rz={dr_mm[2]:+7.2f}"
                        )
                        latest_cmd.put(tp)
                        target_pose_out = tp
                else:
                    with pose_state_lock:
                        prev_wrist0_3d = wrist0_3d.copy()
                        smooth_buf.clear()
                    # 非跟随状态：持续更新腕部旋转参考角，避免恢复时发生角度跳变
                    if WRIST_ROT_ENABLE and roll_deg_out is not None:
                        with wrist_rot_lock:
                            prev_wrist_roll_deg = roll_deg_out
                            wrist_rot_smooth_buf.clear()

            # 读取最新 joint6 用于面板显示
            with wrist_rot_lock:
                joint6_out = robot_joint6_angle

            display_img = draw_hand_info_panel(
                display_img, hand_label, gesture_name_out, gesture_conf_out,
                wrist0_3d_out, depth_m, target_pose_out,
                roll_deg=roll_deg_out, joint6_angle=joint6_out)

        else:
            # ── 未检测到手：重置所有参考状态 ─────────────────────
            with pose_state_lock:
                prev_wrist0_3d = None
                smooth_buf.clear()

            # ★ 重置腕部旋转参考（手重新进入视野后从新基准开始）
            with wrist_rot_lock:
                prev_wrist_roll_deg = None
                wrist_rot_smooth_buf.clear()

            gripper_gesture_buf.clear()
            last_confirmed_gesture = None

        with disp_lock:
            disp_color_img    = display_img
            disp_target_pose  = target_pose_out
            disp_wrist0_3d    = wrist0_3d_out
            disp_gesture_name = gesture_name_out
            disp_gesture_conf = gesture_conf_out
            disp_wrist_roll_deg = roll_deg_out   # ★
            with wrist_rot_lock:
                disp_joint6_angle = robot_joint6_angle  # ★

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
                    # ★ 同步重置腕部旋转参考
                    with wrist_rot_lock:
                        prev_wrist_roll_deg = None
                        wrist_rot_smooth_buf.clear()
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
                            f"目标:({target_xyz[0]:.1f},{target_xyz[1]:.1f},{target_xyz[2]:.1f})mm | "
                            f"J6={cmd[5]:.2f}°"  # ★ 打印末端关节角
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
# Thread-5：夹爪控制线程
# ============================================================

def gripper_control_thread():
    """
    独立线程负责所有夹爪串口通信，避免阻塞手势检测或机械臂控制。

    逻辑：
      1. 初始化时尝试连接夹爪，失败则打印警告并继续运行（不影响主功能）。
      2. 主循环：轮询 latest_gripper_cmd，有新目标则渐进移动到目标位置。
      3. 渐进移动：每步移动 GRIPPER_MOVE_SPEED 个单位，步间延时
         GRIPPER_STEP_INTERVAL 秒，途中若有新指令立刻打断。
      4. 定期查询当前位置并写回 latest_gripper_cmd.current_pos，供 HUD 显示。
    """
    global tracking_running

    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        print("[Thread-5] 未找到 pyserial，夹爪线程退出")
        return

    class _GripperCtrl:
        def __init__(self, port, baudrate=115200, timeout=0.01):
            self.ser        = serial.Serial(port, baudrate, timeout=timeout)
            self.gripper_id = 1
            self._scan_id()

        def _scan_id(self):
            for i in range(1, 255):
                if self._getid(i) == 7:
                    self.gripper_id = i
                    break

        def _data2bytes(self, data):
            if data == -1:
                return [0xff, 0xff]
            return [data & 0xff, (data >> 8) & 0xff]

        def _num2str(self, num):
            return bytes.fromhex(f"{num:02x}")

        def _checknum(self, data, length):
            return sum(data[2:length]) & 0xff

        def _getid(self, i):
            datanum = 0x05
            b = [0xEB, 0x90, i, datanum, 0x12] + self._data2bytes(1000) + self._data2bytes(0)
            b.append(self._checknum(b, datanum + 4))
            self.ser.write(b''.join([self._num2str(x) for x in b]))
            return len(self.ser.read(7))

        def _send(self, b, expected):
            self.ser.write(b''.join([self._num2str(x) for x in b]))
            return self.ser.read(expected)

        def set_open_limit(self, max_open, min_open):
            datanum = 0x05
            b = ([0xEB, 0x90, self.gripper_id, datanum, 0x12]
                 + self._data2bytes(max_open) + self._data2bytes(min_open))
            b.append(self._checknum(b, datanum + 4))
            self._send(b, 7)

        def move_to(self, target):
            target = int(clamp(target, 0, 1000))
            datanum = 0x03
            b = ([0xEB, 0x90, self.gripper_id, datanum, 0x54]
                 + self._data2bytes(target))
            b.append(self._checknum(b, datanum + 4))
            self._send(b, 7)

        def get_position(self):
            datanum = 0x01
            b = [0xEB, 0x90, self.gripper_id, datanum, 0xD9]
            b.append(self._checknum(b, datanum + 4))
            resp = self._send(b, 8)
            if len(resp) < 8:
                return -1
            return resp[5] + (resp[6] << 8)

        def close(self):
            if self.ser.is_open:
                self.ser.close()

    def _find_port():
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if not ports:
            return None
        if GRIPPER_PORT in ports:
            return GRIPPER_PORT
        return ports[0]

    gripper = None
    port    = _find_port()
    if port is None:
        print("[Thread-5] 未找到可用串口，夹爪功能不可用")
    else:
        try:
            gripper = _GripperCtrl(port, GRIPPER_BAUDRATE)
            gripper.set_open_limit(1000, 0)
            print(f"[Thread-5] 夹爪连接成功，端口={port}，ID={gripper.gripper_id}")
        except Exception as e:
            print(f"[Thread-5] 夹爪连接失败: {e}，夹爪功能不可用")
            gripper = None

    current_pos = -1

    print("[Thread-5] 夹爪控制线程启动")
    while tracking_running:
        cmd_target = latest_gripper_cmd.get()

        if cmd_target is None or gripper is None:
            if gripper is not None:
                try:
                    pos = gripper.get_position()
                    if pos >= 0:
                        current_pos = pos
                        latest_gripper_cmd.update_pos(current_pos)
                except Exception:
                    pass
            time.sleep(0.1)
            continue

        if current_pos < 0 and gripper is not None:
            try:
                current_pos = gripper.get_position()
            except Exception:
                current_pos = cmd_target

        start_pos = max(0, current_pos)
        direction = 1 if cmd_target > start_pos else -1
        step      = GRIPPER_MOVE_SPEED * direction

        print(f"[Thread-5] 开始移动: {start_pos} → {cmd_target}  step={step}")

        pos = start_pos
        while tracking_running:
            new_cmd = latest_gripper_cmd.get()
            if new_cmd is not None:
                cmd_target = new_cmd
                direction  = 1 if cmd_target > pos else -1
                step       = GRIPPER_MOVE_SPEED * direction
                print(f"[Thread-5] 指令被打断，新目标={cmd_target}")

            remaining = cmd_target - pos
            if abs(remaining) <= GRIPPER_MOVE_SPEED:
                pos = cmd_target
            else:
                pos += step

            try:
                gripper.move_to(pos)
                current_pos = pos
                latest_gripper_cmd.update_pos(current_pos)
            except Exception as e:
                print(f"[Thread-5] move_to 异常: {e}")
                break

            if pos == cmd_target:
                print(f"[Thread-5] 到达目标位置 {cmd_target}")
                break

            time.sleep(GRIPPER_STEP_INTERVAL)

    if gripper is not None:
        gripper.close()
    print("[Thread-5] 退出")


# ============================================================
# 主线程：显示 + 键盘
# ============================================================

def main():
    global tracking_running, paused, phase
    global robot_current_xyz, prev_wrist0_3d
    global prev_wrist_roll_deg, robot_joint6_angle

    print("=" * 70)
    print("  手势控制 -> Elite 机械臂 + 夹爪 + 腕部旋转（五线程版 v2）")
    print("  XYZ控制: MediaPipe 手部关键点0 三维坐标帧间增量")
    print(f"  旋转控制: 腕部Roll角增量 → 末端关节J6  "
          f"放大={WRIST_ROT_SCALE}x  死区={WRIST_ROT_DEAD_ZONE_DEG}°")
    print(f"  夹爪: 握拳={GRIPPER_CLOSE_POS}  张开手掌={GRIPPER_OPEN_POS}")
    print(f"  防抖帧数: {GESTURE_CONFIRM_FRAMES}  串口: {GRIPPER_PORT}")
    print(f"  Pose 采样间隔: {POSE_INTERVAL_S}s  安全限位: {SAFETY_LIMIT_XYZ} mm")
    print("  按 [c] 连接机械臂  [p] 暂停  [q] 退出")
    print("=" * 70)

    t1 = threading.Thread(target=realsense_capture_thread,  name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=gesture_detect_thread,     name="T2-Gesture",   daemon=True)
    t3 = threading.Thread(target=robot_control_thread,      name="T3-Control",   daemon=True)
    t4 = threading.Thread(target=robot_monitor_thread,      name="T4-Monitor",   daemon=True)
    t5 = threading.Thread(target=gripper_control_thread,    name="T5-Gripper",   daemon=True)

    t1.start(); t2.start(); t3.start(); t4.start(); t5.start()

    ref_orientation = np.array(START_POSE[3:], dtype=float)

    print("[Main] 等待相机就绪...")

    try:
        while tracking_running:
            with disp_lock:
                display_img = disp_color_img
                target_pose = disp_target_pose
                wrist0_3d   = disp_wrist0_3d

            if display_img is None:
                time.sleep(0.03)
                continue

            display_img = draw_hud(display_img, target_pose, wrist0_3d)

            frame = latest_frame.get()
            if frame is not None:
                d_arr = np.asanyarray(frame[1].get_data())
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)
                cv2.imshow("Depth Map", depth_colormap)
                latest_frame.put(frame[0], frame[1], frame[2])

            cv2.imshow("Hand Gesture Robot Control", display_img)
            key = cv2.waitKey(1) & 0xFF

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
                        # ★ 同步末端关节角到机械臂实际值
                        with wrist_rot_lock:
                            robot_joint6_angle  = real_pose[5]
                            prev_wrist_roll_deg = None
                            wrist_rot_smooth_buf.clear()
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
                            # ★ 同步末端关节角到机械臂实际值
                            with wrist_rot_lock:
                                robot_joint6_angle  = real_pose[5]
                                prev_wrist_roll_deg = None
                                wrist_rot_smooth_buf.clear()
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
                        # ★ 恢复跟随时重置腕部旋转参考，避免暂停期间角度漂移
                        with wrist_rot_lock:
                            prev_wrist_roll_deg = None
                            wrist_rot_smooth_buf.clear()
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

    for t in [t1, t2, t3, t4, t5]:
        t.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()