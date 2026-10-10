"""
hand_gesture_to_elite_with_gripper_v5_record_dual.py
（六线程版 · 双手分工 + 夹爪 + 左手大拇指控制第六关节 + 双相机录制）

★ 本版核心修复（参考 test_rs2.py）：
  【问题根因】原版 Thread-1 和 Thread-6 均未指定设备序列号，
  pyrealsense2 会把同一台设备分配给两个 pipeline，导致 D455 图像
  始终为空或与 D435 重复，看不到 D455 画面。

  【修复方案】程序启动时先用 rs.context().query_devices() 枚举所有
  已接入设备（与 test_rs2.py 完全相同的方式），根据型号名称中是否
  包含"D435"/"D455"自动匹配序列号，再通过 config.enable_device(serial)
  明确指定给各自的 pipeline，确保两路相机完全独立。

★ 其余功能（均完整保留）：
  · 四路画面实时合并为单一 Quad View 2×2 拼接窗口
      左上：D435 彩色（含手势骨架+HUD）
      右上：D435 深度伪彩色
      左下：D455 彩色原始画面
      右下：D455 深度伪彩色
  · 四路视频以原始分辨率独立录制，按递增序号命名：
      recordings/435_color_N.mp4 / 435_depth_N.mp4
      recordings/455_color_N.mp4 / 455_depth_N.mp4
  · D455 录制修复：立即 .copy() 脱离 RealSense 帧缓冲
  · v5 全部 bug 修复（旋转模式指令隔离等）保持不变

键盘：
  c  连接机械臂并开始跟随
  p  暂停 / 恢复跟随
  q  退出
"""

import sys, os, re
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
POSE_INTERVAL_S  = 0.033
SAFETY_LIMIT_XYZ = np.array([400.0, 400.0, 400.0])

RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}
START_POSE   = [-513.69, 92.136, 450.903, -3.08, 0, -2.21]
SCALE        = 500.0
DEAD_ZONE_M  = 0.005
SMOOTH_WIN   = 3

ROBOT_CONTROL_INTERVAL_S = 0.033
ROBOT_MONITOR_INTERVAL_S = 0.15
ROBOT_SPEED              = 20

MODEL_PATH  = r"/home/yanglab/下载/hdj/pose_task/gesture_recognizer.task"
SAFE_RADIUS = 50.0  # mm

# ============================================================
# ★ 拼接预览配置
# ============================================================
TILE_W = 960   # 每格显示宽度
TILE_H = 540   # 每格显示高度

TILE_LABELS = {
    "tl": "D435 Color (Control)",
    "tr": "D435 Depth",
    "bl": "D455 Color (Record)",
    "br": "D455 Depth",
}

# ============================================================
# ★ 视频录制配置
# ============================================================
RECORD_VIDEO      = True
RECORD_OUTPUT_DIR = "./recordings"
RECORD_FPS        = 30.0
RECORD_COLOR      = True
RECORD_DEPTH      = True
RECORD_455_COLOR  = True
RECORD_455_DEPTH  = True

# ============================================================
# ★ D455 配置
# ============================================================
D455_WIDTH  = 1280
D455_HEIGHT = 720
D455_FPS    = 30

# ============================================================
# ★ 夹爪配置
# ============================================================
GRIPPER_PORT           = '/dev/ttyUSB0'
GRIPPER_BAUDRATE       = 115200
GRIPPER_OPEN_POS       = 1000
GRIPPER_CLOSE_POS      = 465
GRIPPER_MOVE_SPEED     = 20
GRIPPER_STEP_INTERVAL  = 0.02
GESTURE_CONFIRM_FRAMES = 3

ROBOT_CONTROL_HAND   = "Right"
GRIPPER_CONTROL_HAND = "Left"

J6_SENSITIVITY = 4.0
J6_LIMIT       = (-3.14, 3.14)

# ============================================================
# ★ 双相机序列号（程序启动时自动枚举填入，无需手动修改）
# ============================================================
D435_SERIAL = None   # 由 enumerate_cameras() 自动赋值
D455_SERIAL = None   # 由 enumerate_cameras() 自动赋值


def enumerate_cameras():
    """
    参考 test_rs2.py：枚举所有已连接 RealSense 设备，
    按型号名称自动匹配 D435 / D455 序列号。
    支持：
      · 只接一台相机：自动作为 D435 使用，D455 功能禁用
      · 接两台相机：按名称自动区分
    """
    global D435_SERIAL, D455_SERIAL

    ctx     = rs.context()
    devices = ctx.query_devices()
    count   = len(devices)
    print(f"[Camera] 检测到 {count} 个 RealSense 设备")

    if count == 0:
        print("[Camera] ⚠️  未找到任何 RealSense 设备，程序退出。")
        sys.exit(1)

    found_435 = []
    found_455 = []
    found_other = []

    for dev in devices:
        serial = dev.get_info(rs.camera_info.serial_number)
        name   = dev.get_info(rs.camera_info.name)
        print(f"[Camera]   → {name}  序列号: {serial}")

        name_upper = name.upper()
        if "D435" in name_upper:
            found_435.append((serial, name))
        elif "D455" in name_upper:
            found_455.append((serial, name))
        else:
            found_other.append((serial, name))

    # 优先按型号名分配
    if found_435:
        D435_SERIAL = found_435[0][0]
        print(f"[Camera] D435 → 序列号 {D435_SERIAL}  ({found_435[0][1]})")
    if found_455:
        D455_SERIAL = found_455[0][0]
        print(f"[Camera] D455 → 序列号 {D455_SERIAL}  ({found_455[0][1]})")

    # 若型号名无法区分（如两台都叫 "Intel RealSense"），按顺序分配
    if D435_SERIAL is None and (found_other or found_455 or found_435):
        all_devs = found_435 + found_455 + found_other
        D435_SERIAL = all_devs[0][0]
        print(f"[Camera] 无法按型号区分，第1台作为 D435 → {D435_SERIAL}")
        if len(all_devs) >= 2:
            D455_SERIAL = all_devs[1][0]
            print(f"[Camera] 第2台作为 D455 → {D455_SERIAL}")

    if D455_SERIAL is None:
        print("[Camera] ⚠️  未检测到 D455，D455 相关功能（录制/显示）将禁用。")

    print(f"[Camera] 最终分配：D435={D435_SERIAL}  D455={D455_SERIAL}")


# ============================================================
# Elite SDK（延迟连接）
# ============================================================
elt               = None
ROBOT_AVAILABLE   = False
robot_initialized = False


def connect_robot():
    global elt, ROBOT_AVAILABLE, robot_initialized
    try:
        from Elite_FTSensor_lib.my_elt_ctrl import MyEltCtrl
        elt = MyEltCtrl()
        if elt.conSuc:
            with elt_sdk_lock:
                elt.init_elt(end_tool_len=0, tool_num=1)
                pose = elt.getRobotPose()
            print("[Elite] 连接成功，当前位姿：", pose)
            if not robot_initialized:
                print("[Elite] 首次连接，移动到起始位姿...")
                with elt_sdk_lock:
                    elt.move_elt(START_POSE, speed=10)
                time.sleep(2.0)
                robot_initialized = True
            else:
                print("[Elite] 已连接，保持当前位置")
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
# ★ 录制序号工具
# ============================================================
def get_next_record_index(output_dir):
    if not os.path.isdir(output_dir):
        return 1
    pattern = re.compile(r'(?:435|455)_(?:color|depth)_(\d+)\.mp4$', re.IGNORECASE)
    max_idx  = 0
    for fname in os.listdir(output_dir):
        m = pattern.match(fname)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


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


def put_cn_lines_bgr(img_bgr, lines, start_x=15, start_y=10, line_h=28):
    rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for i, (txt, color_bgr) in enumerate(lines):
        r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
        draw.text((start_x, start_y + i * line_h), txt,
                  font=_pil_font_normal, fill=(r, g, b))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ============================================================
# ★ MediaPipe GestureRecognizer
# ============================================================
BaseOptions              = mp.tasks.BaseOptions
GestureRecognizer        = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode        = mp.tasks.vision.RunningMode

gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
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
    (255, 128,   0), (  0, 255,   0), (255,   0, 255),
    (255, 255,   0), (  0, 180, 255),
]
HAND_COLORS_BGR = {"Left": (255, 100, 100), "Right": (100, 100, 255)}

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
GRIPPER_GESTURE_MAP = {
    "Closed_Fist": GRIPPER_CLOSE_POS,
    "Open_Palm":   GRIPPER_OPEN_POS,
}
GESTURE_COLORS_BGR = {
    "None":        (120, 120, 120), "Closed_Fist": (  0,  80, 220),
    "Open_Palm":   (  0, 200,  80), "Pointing_Up": ( 30, 200, 200),
    "Thumb_Down":  (  0,  50, 200), "Thumb_Up":    (  0, 180, 255),
    "Victory":     (200,   0, 200), "ILoveYou":    (200,  80, 255),
}

T_CAM2ROBOT = np.array([
    [ 0.0,  0.0, -1.0],
    [ 1.0,  0.0,  0.0],
    [ 0.0, -1.0,  0.0],
])

PHASE_CAMERA_ONLY = "仅相机预览"
PHASE_FOLLOWING   = "跟随中"


# ============================================================
# ★ 拼接窗口构建
# ============================================================

def _make_placeholder(label):
    img = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
    cv2.putText(img, label,        (20, TILE_H // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2)
    cv2.putText(img, "waiting...", (20, TILE_H // 2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 1)
    return img


def _tile(frame, label):
    if frame is None:
        return _make_placeholder(label)
    tile = cv2.resize(frame, (TILE_W, TILE_H), interpolation=cv2.INTER_LINEAR)
    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (len(label) * 10 + 16, 28), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, tile, 0.45, 0, tile)
    cv2.putText(tile, label, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 220, 255), 1, cv2.LINE_AA)
    return tile


def build_quad_view(tl, tr, bl, br):
    """2×2 拼接，格间 2px 灰色分隔线。"""
    sep_v = np.full((TILE_H, 2, 3), 160, dtype=np.uint8)
    sep_h = np.full((2, TILE_W * 2 + 2, 3), 160, dtype=np.uint8)
    row_top = np.hstack([_tile(tl, TILE_LABELS["tl"]), sep_v, _tile(tr, TILE_LABELS["tr"])])
    row_bot = np.hstack([_tile(bl, TILE_LABELS["bl"]), sep_v, _tile(br, TILE_LABELS["br"])])
    return np.vstack([row_top, sep_h, row_bot])


# ============================================================
# 线程间共享状态
# ============================================================

class LatestFrame:
    """D435 帧（控制用）"""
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


class Latest455Frame:
    """
    D455 帧（录制+显示用）。
    存入时立即 .copy() 脱离 RealSense 内部帧缓冲，
    防止 VideoWriter 写入时底层内存已失效（视频花屏/全黑）。
    """
    def __init__(self):
        self._lock       = threading.Lock()
        self._color_bgr  = None
        self._depth_cmap = None

    def put(self, color_bgr, depth_cmap):
        with self._lock:
            self._color_bgr  = color_bgr.copy()
            self._depth_cmap = depth_cmap.copy()

    def get(self):
        with self._lock:
            c = self._color_bgr.copy()  if self._color_bgr  is not None else None
            d = self._depth_cmap.copy() if self._depth_cmap is not None else None
            return c, d

latest_455_frame = Latest455Frame()


class LatestCmd:
    def __init__(self):
        self._lock  = threading.Lock()
        self._items = deque(maxlen=3)

    def put(self, pose, cmd_type="pose"):
        with self._lock:
            self._items.append((pose.copy(), cmd_type))

    def get(self):
        with self._lock:
            return self._items.popleft() if self._items else None

    def clear_pose(self):
        with self._lock:
            keep = [(p, t) for p, t in self._items if t != "pose"]
            self._items.clear()
            self._items.extend(keep)

    def clear_all(self):
        with self._lock:
            self._items.clear()

latest_cmd = LatestCmd()


class LatestGripperCmd:
    def __init__(self):
        self._lock          = threading.Lock()
        self._cmd           = None
        self.current_target = None
        self.current_pos    = -1

    def put(self, target_pos):
        with self._lock:
            self._cmd = self.current_target = int(target_pos)

    def get(self):
        with self._lock:
            c = self._cmd; self._cmd = None; return c

    def update_pos(self, pos):
        with self._lock: self.current_pos = pos

    def get_pos(self):
        with self._lock: return self.current_pos

latest_gripper_cmd = LatestGripperCmd()


class RobotActualPose:
    def __init__(self):
        self._lock = threading.Lock()
        self._pose = np.array(START_POSE[:3], dtype=float)

    def update(self, xyz):
        with self._lock: self._pose[:] = xyz

    def get(self):
        with self._lock: return self._pose.copy()

robot_actual_pose = RobotActualPose()


class RobotActualFullPose:
    def __init__(self):
        self._lock = threading.Lock()
        self._pose = np.array(START_POSE, dtype=float)

    def update(self, pose):
        with self._lock: self._pose[:] = pose

    def get(self):
        with self._lock: return self._pose.copy()

robot_actual_full_pose = RobotActualFullPose()


class SharedOrientation:
    def __init__(self):
        self._lock = threading.Lock()
        self._ori  = np.array(START_POSE[3:], dtype=float)

    def update(self, ori):
        with self._lock: self._ori[:] = ori[:3]

    def get(self):
        with self._lock: return self._ori.copy()

shared_orientation = SharedOrientation()


elt_sdk_lock = threading.Lock()

thumb_up_mode_active = False
thumb_up_initial_y   = None
thumb_up_initial_j6  = None
thumb_up_mode_lock   = threading.Lock()

tracking_running  = True
phase             = PHASE_CAMERA_ONLY
paused            = False

robot_current_xyz  = np.array(START_POSE[:3], dtype=float)
prev_wrist0_3d     = None
smooth_buf         = deque(maxlen=SMOOTH_WIN)
pose_state_lock    = threading.Lock()

disp_lock              = threading.Lock()
disp_color_img         = None
disp_target_pose       = None
disp_wrist0_3d         = None
disp_gesture_name      = "None"
disp_gesture_conf      = 0.0
disp_left_gesture_name = "None"
disp_left_gesture_conf = 0.0

shared_depth_intrin = None


# ============================================================
# 工具函数
# ============================================================

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))


def get_depth_at_pixel(depth_frame, x, y, radius=2):
    w  = depth_frame.get_width()
    h  = depth_frame.get_height()
    x1 = max(0, x - radius); x2 = min(w - 1, x + radius)
    y1 = max(0, y - radius); y2 = min(h - 1, y + radius)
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

    delta_cam = smooth_delta(wrist0_3d_curr - prev_wrist0_3d)
    if np.linalg.norm(delta_cam) < DEAD_ZONE_M:
        return None, None, None

    delta_robot = T_CAM2ROBOT @ delta_cam * SCALE
    new_xyz     = robot_current_xyz + delta_robot

    dist_from_center = np.sqrt(new_xyz[0] ** 2 + new_xyz[1] ** 2)
    if dist_from_center < SAFE_RADIUS:
        if time.time() % 2 < 0.1:
            print(f"[Singularity] ⚠️  接近奇异位置！ 离基座={dist_from_center:.2f}mm")
        return None, None, None

    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    robot_current_xyz = new_xyz.copy()
    prev_wrist0_3d    = wrist0_3d_curr.copy()
    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot


# ============================================================
# 手部骨架可视化
# ============================================================

def draw_hand_skeleton_bgr(image, hand_landmarks, h, w):
    points = {idx: (int(lm.x * w), int(lm.y * h)) for idx, lm in enumerate(hand_landmarks)}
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
        cv2.circle(image, points[0],  4, (0, 255, 255), -1)
    return points


def get_bounding_box(points_dict, w, h, padding=18):
    xs = [p[0] for p in points_dict.values()]
    ys = [p[1] for p in points_dict.values()]
    return (max(0, min(xs)-padding), max(0, min(ys)-padding),
            min(w, max(xs)+padding), min(h, max(ys)+padding))


def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=12, thickness=2):
    cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    cv2.ellipse(img, (x1+radius, y1+radius), (radius,radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius,radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius,radius),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius,radius),   0, 0, 90, color, thickness)


def draw_gesture_annotation(image_bgr, x1, y1, x2, gesture_name, score, hand_label, role_label=""):
    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1 = f"{hand_label}[{role_label}]  {zh_name}  ({gesture_name})"
    line2 = f"conf: {score:.2f}"
    g_color = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))
    box_h = 44; box_w = max(len(line1) * 12, 260)
    lx = max(0, x1); ly = max(box_h + 4, y1 - 4)
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (lx, ly - box_h), (lx + box_w, ly), g_color, -1)
    cv2.addWeighted(overlay, 0.55, image_bgr, 0.45, 0, image_bgr)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb); draw = ImageDraw.Draw(pil)
    draw.text((lx+6, ly-box_h+4), line1, font=_pil_font_normal, fill=(255,255,255))
    draw.text((lx+6, ly-18),      line2, font=_pil_font_small,  fill=(200,255,200))
    image_bgr[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_hand_info_panel(image_bgr, right_hand_info, left_hand_info, target_pose):
    h_img, w_img, _ = image_bgr.shape
    panel_x = w_img - 300
    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (panel_x-8, 10), (w_img-10, h_img-10), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.45, image_bgr, 0.55, 0, image_bgr)

    gripper_target = latest_gripper_cmd.current_target
    gripper_pos    = latest_gripper_cmd.get_pos()
    lines = [("[ 手势控制面板 ]", (180,220,255))]

    if right_hand_info:
        rg = right_hand_info["gesture_name"]; rc = right_hand_info["gesture_conf"]
        rw = right_hand_info["wrist0_3d"];    rd = right_hand_info["depth_m"]
        zh_r, _ = GESTURE_DISPLAY.get(rg, (rg, ""))
        lines += [
            ("── 右手（控制机械臂）──",           (100,180,255)),
            (f"手势: {zh_r} ({rg})",               GESTURE_COLORS_BGR.get(rg,(200,200,200))),
            (f"置信度: {rc:.2f}",                  (200,255,200)),
        ]
        if rw is not None:
            lines.append((f"控制点: ({rw[0]*1000:.0f},{rw[1]*1000:.0f},{rw[2]*1000:.0f}) mm", (0,255,200)))
        if rd > 0:
            lines.append((f"深度: {rd:.3f} m", (100,255,200)))
        if target_pose is not None:
            lines.append((f"目标: ({target_pose[0]:.0f},{target_pose[1]:.0f},{target_pose[2]:.0f}) mm", (0,255,255)))
    else:
        lines.append(("── 右手：未检测到 ──", (100,100,180)))

    if left_hand_info:
        lg = left_hand_info["gesture_name"]; lc = left_hand_info["gesture_conf"]
        lw = left_hand_info["wrist0_3d"];    ld = left_hand_info["depth_m"]
        zh_l, _ = GESTURE_DISPLAY.get(lg, (lg, ""))
        gripper_hint = (f"→ 夹爪收紧({GRIPPER_CLOSE_POS})" if lg == "Closed_Fist" else
                        f"→ 夹爪张开({GRIPPER_OPEN_POS})"  if lg == "Open_Palm"   else
                        "→ 进入旋转模式（控制第六关节）"    if lg == "Thumb_Up"    else "")
        lines += [
            ("── 左手（控制夹爪/旋转）──",        (255,160,80)),
            (f"手势: {zh_l} ({lg})",               GESTURE_COLORS_BGR.get(lg,(200,200,200))),
            (f"置信度: {lc:.2f}",                  (200,255,200)),
        ]
        if gripper_hint:
            lines.append((gripper_hint, (0,220,255)))
        if lw is not None:
            lines.append((f"左手腕: ({lw[0]*1000:.0f},{lw[1]*1000:.0f},{lw[2]*1000:.0f}) mm", (255,200,100)))
        if ld > 0:
            lines.append((f"深度: {ld:.3f} m", (200,200,100)))
    else:
        lines.append(("── 左手：未检测到 ──", (180,100,100)))

    lines += [("── 夹爪状态 ──", (160,255,160))]
    if gripper_target is not None:
        lines.append((f"夹爪目标: {gripper_target}", (0,255,200)))
    if gripper_pos >= 0:
        lines.append((f"夹爪实位: {gripper_pos}", (100,255,180)))
    return put_cn_lines_bgr(image_bgr, lines, start_x=panel_x, start_y=14, line_h=26)


# ============================================================
# HUD
# ============================================================

def draw_hud(image_bgr, target_pose, wrist0_3d, rec_index=None):
    phase_color = ((0,220,220) if phase == PHASE_CAMERA_ONLY else
                   (0,165,255) if paused else (0,255,80))
    robot_status = "在线" if ROBOT_AVAILABLE else "离线"
    actual_xyz   = robot_actual_pose.get()
    gripper_pos  = latest_gripper_cmd.get_pos()
    gripper_tgt  = latest_gripper_cmd.current_target
    with thumb_up_mode_lock:
        mode_active = thumb_up_mode_active
    with pose_state_lock:
        x, y, z = robot_current_xyz
    cur_ori = shared_orientation.get()

    lines = [
        (f"阶段: {phase}",                                            phase_color),
        (f"机械臂: {robot_status}",                                   (0,255,255)),
        (f"采样间隔: {POSE_INTERVAL_S*1000:.0f}ms  SCALE={SCALE:.0f}", (160,200,160)),
        ("右手=机械臂控制  左手=夹爪/旋转",                           (200,200,0)),
        ("c:连接机械臂  p:暂停  q:退出",                              (160,160,160)),
        (f"程序侧位置: ({x:.0f}, {y:.0f}, {z:.0f}) mm",               (0,220,220)),
        (f"机械臂实际: ({actual_xyz[0]:.0f},{actual_xyz[1]:.0f},{actual_xyz[2]:.0f}) mm",
         (100,220,255)),
        (f"夹爪目标: {gripper_tgt if gripper_tgt is not None else '-'}  "
         f"实位: {gripper_pos if gripper_pos >= 0 else '-'}",         (0,200,160)),
        (f"参考姿态(J6): {np.degrees(cur_ori[2]):.1f}°",              (180,180,80)),
    ]
    if target_pose is not None:
        lines.append((f"目标位置: ({target_pose[0]:.0f},{target_pose[1]:.0f},{target_pose[2]:.0f}) mm",
                      (0,255,255)))
    if wrist0_3d is not None:
        lines.append((f"右手控制点: ({wrist0_3d[0]*1000:.0f},{wrist0_3d[1]*1000:.0f},{wrist0_3d[2]*1000:.0f}) mm",
                      (180,180,0)))
    if mode_active:
        j6_deg = np.degrees(robot_actual_full_pose.get()[5])
        lines.append((f"【左手旋转模式】 J6 = {j6_deg:.1f}°", (255,200,0)))
    if RECORD_VIDEO:
        idx_str = f"#{rec_index}" if rec_index is not None else ""
        lines.append((f"● REC {idx_str}  四路录制 (D435+D455)", (0,0,220)))
    d455_status = D455_SERIAL if D455_SERIAL else "未接入"
    lines.append((f"D435:{D435_SERIAL}  D455:{d455_status}", (120,120,120)))
    return put_cn_lines_bgr(image_bgr, lines, start_x=15, start_y=10, line_h=28)


# ============================================================
# ★ Thread-1：D435 采集（控制用）
#   使用 enumerate_cameras() 已确定的 D435_SERIAL
# ============================================================

def realsense_capture_thread():
    global tracking_running, shared_depth_intrin

    pipeline = rs.pipeline()
    config   = rs.config()

    # ★ 核心修复：明确指定 D435 序列号，与 D455 pipeline 互不干扰
    if D435_SERIAL:
        config.enable_device(D435_SERIAL)
        print(f"[Thread-1] D435 pipeline 绑定序列号: {D435_SERIAL}")
    else:
        print("[Thread-1] ⚠️  D435_SERIAL 为空，使用默认设备（可能冲突）")

    config.enable_stream(rs.stream.depth, RS_WIDTH, RS_HEIGHT, rs.format.z16,  RS_FPS)
    config.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)

    profile             = pipeline.start(config)
    align               = rs.align(rs.stream.color)
    shared_depth_intrin = (profile.get_stream(rs.stream.depth)
                           .as_video_stream_profile().get_intrinsics())
    ts_ms = 0
    print("[Thread-1] D435 采集线程启动")
    try:
        while tracking_running:
            frames  = pipeline.wait_for_frames(timeout_ms=2000)
            aligned = align.process(frames)
            df = aligned.get_depth_frame()
            cf = aligned.get_color_frame()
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
# ★ Thread-6：D455 采集（录制+显示用）
#   使用 enumerate_cameras() 已确定的 D455_SERIAL
# ============================================================

def d455_capture_thread():
    """
    独立采集 D455 帧。
    ★ 修复1：config.enable_device(D455_SERIAL) 确保抓取正确的物理设备。
    ★ 修复2：立即 .copy() 脱离 RealSense 帧缓冲，防止录制写入脏数据。
    若 D455 未接入（D455_SERIAL=None），线程打印提示后自动退出。
    """
    global tracking_running

    if D455_SERIAL is None:
        print("[Thread-6] D455 序列号未找到，线程退出（D455 相关功能不可用）")
        return

    pipeline = rs.pipeline()
    config   = rs.config()

    # ★ 核心修复：明确指定 D455 序列号
    config.enable_device(D455_SERIAL)
    print(f"[Thread-6] D455 pipeline 绑定序列号: {D455_SERIAL}")

    config.enable_stream(rs.stream.color, D455_WIDTH, D455_HEIGHT, rs.format.bgr8, D455_FPS)
    config.enable_stream(rs.stream.depth, D455_WIDTH, D455_HEIGHT, rs.format.z16,  D455_FPS)

    try:
        pipeline.start(config)
        align = rs.align(rs.stream.color)
        print("[Thread-6] D455 采集线程启动")
    except Exception as e:
        print(f"[Thread-6] D455 启动失败: {e}")
        return

    try:
        while tracking_running:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                continue
            aligned = align.process(frames)
            df = aligned.get_depth_frame()
            cf = aligned.get_color_frame()
            if not df or not cf:
                continue

            # ★ 修复2：立即 copy，彻底脱离 RealSense 帧缓冲
            color_bgr  = np.asanyarray(cf.get_data()).copy()
            d_arr      = np.asanyarray(df.get_data()).copy()
            depth_cmap = cv2.applyColorMap(
                cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)

            latest_455_frame.put(color_bgr, depth_cmap)

    except Exception as e:
        print(f"[Thread-6] 异常: {e}")
        import traceback; traceback.print_exc()
    finally:
        pipeline.stop()
        print("[Thread-6] 退出")


# ============================================================
# Thread-2：手势检测 + 控制量计算
# ============================================================

def gesture_detect_thread():
    global tracking_running, prev_wrist0_3d
    global disp_color_img, disp_target_pose, disp_wrist0_3d
    global disp_gesture_name, disp_gesture_conf
    global disp_left_gesture_name, disp_left_gesture_conf
    global thumb_up_mode_active, thumb_up_initial_y, thumb_up_initial_j6

    left_gesture_buf = deque(maxlen=GESTURE_CONFIRM_FRAMES)
    last_confirmed_left_gesture = None

    print(f"[Thread-2] 手势检测线程启动，{1/POSE_INTERVAL_S:.0f}Hz")

    while tracking_running:
        t_start = time.time()

        if shared_depth_intrin is None:
            time.sleep(0.01); continue

        frame = latest_frame.get()
        if frame is None:
            time.sleep(0.005); continue

        color_bgr, depth_frame, ts_ms = frame
        display_img = color_bgr.copy()
        h_img, w_img, _ = display_img.shape

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB))
        result   = recognizer.recognize_for_video(mp_image, ts_ms)

        target_pose_out = wrist0_3d_out = None
        gesture_name_out = left_gesture_name_out = "None"
        gesture_conf_out = left_gesture_conf_out = 0.0
        right_hand_info = left_hand_info = None
        right_hand_present_this = False

        for hand_idx in range(len(result.hand_landmarks)):
            hand_lm    = result.hand_landmarks[hand_idx]
            handedness = result.handedness[hand_idx]
            gestures   = result.gestures[hand_idx] if result.gestures else []

            hand_label = handedness[0].display_name
            role_label = ("机械臂"    if hand_label == ROBOT_CONTROL_HAND   else
                          "夹爪/旋转" if hand_label == GRIPPER_CONTROL_HAND else "未分配")

            points_2d = draw_hand_skeleton_bgr(display_img, hand_lm, h_img, w_img)
            x1, y1, x2, y2 = get_bounding_box(points_2d, w_img, h_img)
            draw_rounded_rect(display_img, x1, y1, x2, y2,
                              HAND_COLORS_BGR.get(hand_label, (200,200,200)))

            cur_gesture_name = gestures[0].category_name if gestures else "None"
            cur_gesture_conf = gestures[0].score         if gestures else 0.0
            draw_gesture_annotation(display_img, x1, y1, x2,
                                    cur_gesture_name, cur_gesture_conf, hand_label, role_label)

            lm0     = hand_lm[0]
            p3d, _  = pixel_to_3d(depth_frame, shared_depth_intrin, lm0.x, lm0.y)
            wx_px   = clamp(int(lm0.x * depth_frame.get_width()),  0, depth_frame.get_width()-1)
            wy_px   = clamp(int(lm0.y * depth_frame.get_height()), 0, depth_frame.get_height()-1)
            depth_m = depth_frame.get_distance(wx_px, wy_px)

            if hand_label == ROBOT_CONTROL_HAND:
                right_hand_present_this = True
                gesture_name_out = cur_gesture_name
                gesture_conf_out = cur_gesture_conf
                right_hand_info  = {"label": hand_label, "gesture_name": cur_gesture_name,
                                    "gesture_conf": cur_gesture_conf, "wrist0_3d": p3d, "depth_m": depth_m}
                with thumb_up_mode_lock:
                    rotation_mode = thumb_up_mode_active
                if not rotation_mode and p3d is not None:
                    wrist0_3d_out = p3d.copy()
                    if phase == PHASE_FOLLOWING and not paused:
                        ref_orientation = shared_orientation.get()
                        with pose_state_lock:
                            tp, dc_mm, dr_mm = calc_incremental_pose_from_wrist0(p3d, ref_orientation)
                        if tp is not None:
                            print(f"[Increment] 相机系(mm): cx={dc_mm[0]:+7.2f} cy={dc_mm[1]:+7.2f} cz={dc_mm[2]:+7.2f}"
                                  f"  ||  机械臂(mm): rx={dr_mm[0]:+7.2f} ry={dr_mm[1]:+7.2f} rz={dr_mm[2]:+7.2f}")
                            latest_cmd.put(tp, "pose")
                            target_pose_out = tp
                    else:
                        with pose_state_lock:
                            prev_wrist0_3d = p3d.copy(); smooth_buf.clear()

            elif hand_label == GRIPPER_CONTROL_HAND:
                left_gesture_name_out = cur_gesture_name
                left_gesture_conf_out = cur_gesture_conf
                left_hand_info = {"label": hand_label, "gesture_name": cur_gesture_name,
                                  "gesture_conf": cur_gesture_conf, "wrist0_3d": p3d, "depth_m": depth_m}

                ck = cur_gesture_name if cur_gesture_name in {"Closed_Fist","Open_Palm","Thumb_Up"} else None
                left_gesture_buf.append(ck)
                confirmed = (left_gesture_buf[0]
                             if len(left_gesture_buf) == GESTURE_CONFIRM_FRAMES
                                and len(set(left_gesture_buf)) == 1 else None)

                if confirmed is not None and confirmed != last_confirmed_left_gesture:
                    if confirmed in GRIPPER_GESTURE_MAP:
                        latest_gripper_cmd.put(GRIPPER_GESTURE_MAP[confirmed])
                        print(f"[Gripper] 确认: {confirmed} → {GRIPPER_GESTURE_MAP[confirmed]}")
                        with thumb_up_mode_lock:
                            if thumb_up_mode_active:
                                thumb_up_mode_active = False
                                thumb_up_initial_y = thumb_up_initial_j6 = None
                                _f = robot_actual_full_pose.get()
                                shared_orientation.update(_f[3:])
                        with pose_state_lock:
                            prev_wrist0_3d = None; smooth_buf.clear()
                    elif confirmed == "Thumb_Up" and p3d is not None:
                        with thumb_up_mode_lock:
                            if not thumb_up_mode_active:
                                thumb_up_initial_y  = lm0.y
                                _f = robot_actual_full_pose.get()
                                thumb_up_initial_j6 = _f[5]
                                thumb_up_mode_active = True
                                print(f"[Mode] 进入旋转模式，J6={np.degrees(thumb_up_initial_j6):.1f}°")
                        latest_cmd.clear_pose()
                        with pose_state_lock:
                            prev_wrist0_3d = None; smooth_buf.clear()
                    last_confirmed_left_gesture = confirmed

                if confirmed is None and last_confirmed_left_gesture is not None:
                    with thumb_up_mode_lock:
                        if thumb_up_mode_active:
                            thumb_up_mode_active = False
                            thumb_up_initial_y = thumb_up_initial_j6 = None
                            _f = robot_actual_full_pose.get()
                            shared_orientation.update(_f[3:])
                            print(f"[Mode] 退出旋转模式，J6={np.degrees(_f[5]):.1f}°")
                    with pose_state_lock:
                        prev_wrist0_3d = None; smooth_buf.clear()
                    last_confirmed_left_gesture = None

                with thumb_up_mode_lock:
                    rotation_mode = thumb_up_mode_active
                    init_y  = thumb_up_initial_y
                    init_j6 = thumb_up_initial_j6

                if rotation_mode and cur_gesture_name == "Thumb_Up" and p3d is not None:
                    target_j6 = clamp(init_j6 + (lm0.y - init_y) * J6_SENSITIVITY,
                                      J6_LIMIT[0], J6_LIMIT[1])
                    tp2 = robot_actual_full_pose.get().copy()
                    tp2[5] = target_j6
                    latest_cmd.put(tp2, "j6")
                    target_pose_out = tp2

        if not right_hand_present_this:
            with pose_state_lock:
                prev_wrist0_3d = None; smooth_buf.clear()

        if left_hand_info is None:
            left_gesture_buf.clear()
            last_confirmed_left_gesture = None
            with thumb_up_mode_lock:
                if thumb_up_mode_active:
                    thumb_up_mode_active = False
                    thumb_up_initial_y = thumb_up_initial_j6 = None
                    _f = robot_actual_full_pose.get()
                    shared_orientation.update(_f[3:])
                    print(f"[Mode] 退出旋转模式（手消失），J6={np.degrees(_f[5]):.1f}°")
                    with pose_state_lock:
                        prev_wrist0_3d = None; smooth_buf.clear()

        display_img = draw_hand_info_panel(display_img, right_hand_info, left_hand_info, target_pose_out)

        with disp_lock:
            disp_color_img         = display_img
            disp_target_pose       = target_pose_out
            disp_wrist0_3d         = wrist0_3d_out
            disp_gesture_name      = gesture_name_out
            disp_gesture_conf      = gesture_conf_out
            disp_left_gesture_name = left_gesture_name_out
            disp_left_gesture_conf = left_gesture_conf_out

        elapsed = time.time() - t_start
        sleep_t = POSE_INTERVAL_S - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    print("[Thread-2] 退出")


# ============================================================
# Thread-3：机械臂控制
# ============================================================

def robot_control_thread():
    global tracking_running

    AXIS_LABELS = {0:("前(+X)","后(-X)"), 1:("左(+Y)","右(-Y)"), 2:("下(+Z)","上(-Z)")}
    last_sent_xyz = None

    print("[Thread-3] 机械臂控制线程启动")
    while tracking_running:
        if ROBOT_AVAILABLE and phase == PHASE_FOLLOWING and not paused:
            item = latest_cmd.get()
            if item is not None:
                cmd, cmd_type = item
                with thumb_up_mode_lock:
                    cur_rotation_mode = thumb_up_mode_active
                if cur_rotation_mode and cmd_type == "pose":
                    time.sleep(ROBOT_CONTROL_INTERVAL_S); continue

                target_xyz = cmd[:3]
                actual_xyz = robot_actual_pose.get()
                diff_abs   = np.abs(target_xyz - actual_xyz)

                if np.any(diff_abs > SAFETY_LIMIT_XYZ):
                    actual_full = robot_actual_full_pose.get()
                    if (np.any(np.abs(actual_full[:3]) > 1500.0) or
                            np.any(np.abs(np.degrees(actual_full[3:])) > 400.0)):
                        time.sleep(ROBOT_CONTROL_INTERVAL_S); continue
                    print(f"[Safety] ⚠️  指令拦截！ diff=({diff_abs[0]:.1f},{diff_abs[1]:.1f},{diff_abs[2]:.1f}) mm")
                    with pose_state_lock:
                        robot_current_xyz[:] = actual_xyz
                        prev_wrist0_3d = None; smooth_buf.clear()
                    time.sleep(0.5); continue

                try:
                    with elt_sdk_lock:
                        elt.move_elt(cmd.tolist(), speed=ROBOT_SPEED)
                    if last_sent_xyz is not None:
                        diff      = target_xyz - last_sent_xyz
                        move_dist = np.linalg.norm(diff)
                        main_axis = int(np.argmax(np.abs(diff)))
                        direction = AXIS_LABELS[main_axis][0 if diff[main_axis] >= 0 else 1]
                        print(f"[Robot]  {direction:8s} | {move_dist:6.1f}mm | "
                              f"dX={diff[0]:+6.1f} dY={diff[1]:+6.1f} dZ={diff[2]:+6.1f}mm")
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

    _print_interval = 1.0; _last_print_time = 0.0
    XYZ_MAX = 1500.0; ROT_MAX_DEG = 400.0; _bad_count = 0

    while tracking_running:
        if ROBOT_AVAILABLE and elt is not None:
            try:
                if not elt_sdk_lock.acquire(timeout=0.02):
                    time.sleep(0.02); continue
                try:
                    pose = elt.getRobotPose()
                finally:
                    elt_sdk_lock.release()

                if isinstance(pose, list) and len(pose) >= 6:
                    pose_arr = np.array(pose[:6], dtype=float)
                    x, y, z, rx, ry, rz = pose_arr
                    xyz_ok = abs(x)<XYZ_MAX and abs(y)<XYZ_MAX and abs(z)<XYZ_MAX
                    rot_ok = (abs(np.degrees(rx))<ROT_MAX_DEG and
                              abs(np.degrees(ry))<ROT_MAX_DEG and
                              abs(np.degrees(rz))<ROT_MAX_DEG)
                    if not xyz_ok or not rot_ok:
                        _bad_count += 1
                        print(f"[Thread-4] ⚠️  脏数据（第{_bad_count}次）已丢弃")
                        time.sleep(ROBOT_MONITOR_INTERVAL_S); continue
                    _bad_count = 0
                    robot_actual_pose.update(pose_arr[:3])
                    robot_actual_full_pose.update(pose_arr)
                    now = time.time()
                    if now - _last_print_time >= _print_interval:
                        _last_print_time = now
                        with pose_state_lock:
                            px, py, pz = robot_current_xyz
                        print(f"[Monitor] X={x:+8.2f} Y={y:+8.2f} Z={z:+8.2f} mm | "
                              f"Rz={np.degrees(rz):+.2f}° | 程序侧=({px:.1f},{py:.1f},{pz:.1f})")
            except Exception as e:
                print(f"[Thread-4] 异常: {e}")
        time.sleep(ROBOT_MONITOR_INTERVAL_S)

    print("[Thread-4] 退出")


# ============================================================
# Thread-5：夹爪控制线程
# ============================================================

def gripper_control_thread():
    global tracking_running

    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        print("[Thread-5] 未找到 pyserial，夹爪线程退出"); return

    class _GripperCtrl:
        def __init__(self, port, baudrate=115200, timeout=0.01):
            self.ser = serial.Serial(port, baudrate, timeout=timeout)
            self.gripper_id = 1; self._scan_id()

        def _scan_id(self):
            for i in range(1, 255):
                if self._getid(i) == 7:
                    self.gripper_id = i; break

        def _data2bytes(self, data):
            return [0xff,0xff] if data==-1 else [data&0xff,(data>>8)&0xff]

        def _num2str(self, num): return bytes.fromhex(f"{num:02x}")
        def _checknum(self, data, length): return sum(data[2:length]) & 0xff

        def _getid(self, i):
            d=0x05; b=[0xEB,0x90,i,d,0x12]+self._data2bytes(1000)+self._data2bytes(0)
            b.append(self._checknum(b,d+4))
            self.ser.write(b''.join([self._num2str(x) for x in b]))
            return len(self.ser.read(7))

        def _send(self, b, expected):
            self.ser.reset_input_buffer()
            self.ser.write(b''.join([self._num2str(x) for x in b]))
            return self.ser.read(expected)

        def set_open_limit(self, max_open, min_open):
            d=0x05; b=([0xEB,0x90,self.gripper_id,d,0x12]
                       +self._data2bytes(max_open)+self._data2bytes(min_open))
            b.append(self._checknum(b,d+4)); self._send(b,7)

        def move_to(self, target):
            target=int(clamp(target,0,1000)); d=0x03
            b=([0xEB,0x90,self.gripper_id,d,0x54]+self._data2bytes(target))
            b.append(self._checknum(b,d+4)); self._send(b,7)

        def get_position(self):
            d=0x01; b=[0xEB,0x90,self.gripper_id,d,0xD9]
            b.append(self._checknum(b,d+4)); resp=self._send(b,8)
            if len(resp)!=8: return -1
            if (sum(resp[2:7])&0xFF)!=resp[7]: return -1
            return resp[5]+(resp[6]<<8)

        def close(self):
            if self.ser.is_open: self.ser.close()

    def _find_port():
        ports=[p.device for p in serial.tools.list_ports.comports()]
        if not ports: return None
        return GRIPPER_PORT if GRIPPER_PORT in ports else ports[0]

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
            print(f"[Thread-5] 夹爪连接失败: {e}"); gripper = None

    current_pos = -1
    print("[Thread-5] 夹爪控制线程启动")

    while tracking_running:
        cmd_target = latest_gripper_cmd.get()
        if cmd_target is None or gripper is None:
            if gripper is not None:
                try:
                    pos = gripper.get_position()
                    if pos >= 0:
                        current_pos = pos; latest_gripper_cmd.update_pos(current_pos)
                except Exception:
                    pass
            time.sleep(0.1); continue

        if current_pos < 0:
            try: current_pos = gripper.get_position()
            except Exception: current_pos = cmd_target

        start_pos = max(0, current_pos)
        direction = 1 if cmd_target > start_pos else -1
        step      = GRIPPER_MOVE_SPEED * direction
        print(f"[Thread-5] 开始移动: {start_pos} → {cmd_target}")

        pos = start_pos
        while tracking_running:
            new_cmd = latest_gripper_cmd.get()
            if new_cmd is not None:
                cmd_target = new_cmd
                direction  = 1 if cmd_target > pos else -1
                step       = GRIPPER_MOVE_SPEED * direction

            remaining = cmd_target - pos
            pos = cmd_target if abs(remaining) <= GRIPPER_MOVE_SPEED else pos + step

            try:
                gripper.move_to(pos); current_pos = pos
                latest_gripper_cmd.update_pos(current_pos)
            except Exception as e:
                print(f"[Thread-5] move_to 异常: {e}"); break

            if pos == cmd_target:
                print(f"[Thread-5] 到达 {cmd_target}"); break
            time.sleep(GRIPPER_STEP_INTERVAL)

    if gripper is not None: gripper.close()
    print("[Thread-5] 退出")


# ============================================================
# 工具：安全写帧
# ============================================================

def _safe_write(writer, frame, target_w, target_h):
    if frame is None or writer is None:
        return
    if frame.shape[1] != target_w or frame.shape[0] != target_h:
        frame = cv2.resize(frame, (target_w, target_h))
    writer.write(frame)


# ============================================================
# 主线程：拼接预览 + 四路录制 + 键盘
# ============================================================

def main():
    global tracking_running, paused, phase
    global robot_current_xyz, prev_wrist0_3d

    # ★ 最先枚举相机，确保序列号在启动线程前已确定
    enumerate_cameras()

    print("=" * 70)
    print("  手势控制 -> Elite 机械臂 + 夹爪  （六线程·双相机·拼接预览版）")
    print(f"  D435({D435_SERIAL}) 控制机械臂+夹爪")
    print(f"  D455({D455_SERIAL}) 独立录制实验过程")
    print(f"  ★ 预览: Quad View ({TILE_W*2+2}×{TILE_H*2+2}px)")
    print(f"    左上:D435彩色(HUD)  右上:D435深度  左下:D455彩色  右下:D455深度")
    print(f"  ★ 录制: {RECORD_OUTPUT_DIR}/  →  435/455_color/depth_N.mp4")
    print(f"  按 [c] 连接机械臂  [p] 暂停  [q] 退出")
    print("=" * 70)

    t1 = threading.Thread(target=realsense_capture_thread, name="T1-D435",    daemon=True)
    t2 = threading.Thread(target=gesture_detect_thread,    name="T2-Gesture", daemon=True)
    t3 = threading.Thread(target=robot_control_thread,     name="T3-Control", daemon=True)
    t4 = threading.Thread(target=robot_monitor_thread,     name="T4-Monitor", daemon=True)
    t5 = threading.Thread(target=gripper_control_thread,   name="T5-Gripper", daemon=True)
    t6 = threading.Thread(target=d455_capture_thread,      name="T6-D455",    daemon=True)

    t1.start(); t2.start(); t3.start(); t4.start(); t5.start(); t6.start()

    # ── 录制初始化 ────────────────────────────────────────
    vw_435_color = vw_435_depth = vw_455_color = vw_455_depth = None
    path_435_color = path_435_depth = path_455_color = path_455_depth = None

    if RECORD_VIDEO:
        os.makedirs(RECORD_OUTPUT_DIR, exist_ok=True)
        rec_idx = get_next_record_index(RECORD_OUTPUT_DIR)
        fourcc  = cv2.VideoWriter_fourcc(*'mp4v')

        if RECORD_COLOR:
            path_435_color = os.path.join(RECORD_OUTPUT_DIR, f"435_color_{rec_idx}.mp4")
            vw_435_color   = cv2.VideoWriter(path_435_color, fourcc, RECORD_FPS, (RS_WIDTH, RS_HEIGHT))
            print(f"[Record] 435 彩色 → {path_435_color}")
        if RECORD_DEPTH:
            path_435_depth = os.path.join(RECORD_OUTPUT_DIR, f"435_depth_{rec_idx}.mp4")
            vw_435_depth   = cv2.VideoWriter(path_435_depth, fourcc, RECORD_FPS, (RS_WIDTH, RS_HEIGHT))
            print(f"[Record] 435 深度 → {path_435_depth}")
        if RECORD_455_COLOR and D455_SERIAL:
            path_455_color = os.path.join(RECORD_OUTPUT_DIR, f"455_color_{rec_idx}.mp4")
            vw_455_color   = cv2.VideoWriter(path_455_color, fourcc, RECORD_FPS, (D455_WIDTH, D455_HEIGHT))
            print(f"[Record] 455 彩色 → {path_455_color}")
        if RECORD_455_DEPTH and D455_SERIAL:
            path_455_depth = os.path.join(RECORD_OUTPUT_DIR, f"455_depth_{rec_idx}.mp4")
            vw_455_depth   = cv2.VideoWriter(path_455_depth, fourcc, RECORD_FPS, (D455_WIDTH, D455_HEIGHT))
            print(f"[Record] 455 深度 → {path_455_depth}")
    else:
        rec_idx = None

    print("[Main] 等待相机就绪...")

    # 跨帧缓存（防止取帧空档时拼接窗口出现黑格闪烁）
    last_435_color_hud  = None
    last_435_depth_cmap = None
    last_455_color      = None
    last_455_depth      = None

    cv2.namedWindow("Quad View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Quad View", TILE_W * 2 + 2, TILE_H * 2 + 2)

    try:
        while tracking_running:
            # ── D435 彩色（含手势标注） ───────────────────
            with disp_lock:
                display_img = disp_color_img
                target_pose = disp_target_pose
                wrist0_3d   = disp_wrist0_3d

            if display_img is not None:
                display_img = draw_hud(display_img, target_pose, wrist0_3d, rec_index=rec_idx)
                last_435_color_hud = display_img

            # ── D435 深度 ─────────────────────────────────
            frame_435 = latest_frame.get()
            if frame_435 is not None:
                d_arr = np.asanyarray(frame_435[1].get_data())
                last_435_depth_cmap = cv2.applyColorMap(
                    cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)
                latest_frame.put(frame_435[0], frame_435[1], frame_435[2])

            # ── D455 帧 ───────────────────────────────────
            c455, d455 = latest_455_frame.get()
            if c455 is not None:
                last_455_color = c455
            if d455 is not None:
                last_455_depth = d455

            # ── ★ 拼接并显示 ─────────────────────────────
            quad = build_quad_view(
                tl=last_435_color_hud,
                tr=last_435_depth_cmap,
                bl=last_455_color,
                br=last_455_depth,
            )
            cv2.imshow("Quad View", quad)

            # ── ★ 四路原始分辨率独立录制 ─────────────────
            if RECORD_VIDEO:
                _safe_write(vw_435_color, last_435_color_hud,  RS_WIDTH,   RS_HEIGHT)
                _safe_write(vw_435_depth, last_435_depth_cmap, RS_WIDTH,   RS_HEIGHT)
                _safe_write(vw_455_color, last_455_color,      D455_WIDTH, D455_HEIGHT)
                _safe_write(vw_455_depth, last_455_depth,      D455_WIDTH, D455_HEIGHT)

            # ── 键盘 ─────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                tracking_running = False

            elif key == ord('c'):
                if ROBOT_AVAILABLE:
                    phase = PHASE_FOLLOWING
                    try:
                        with elt_sdk_lock:
                            real_pose = elt.getRobotPose()
                        with pose_state_lock:
                            robot_current_xyz[:] = real_pose[:3]
                        shared_orientation.update(np.array(real_pose[3:6]))
                        robot_actual_pose.update(np.array(real_pose[:3]))
                        robot_actual_full_pose.update(np.array(real_pose[:6]))
                    except Exception:
                        pass
                    with pose_state_lock:
                        prev_wrist0_3d = None; smooth_buf.clear()
                    print("[Main] 开始跟随！")
                else:
                    print("[Elite] 正在连接机械臂...")
                    ok = connect_robot()
                    if ok:
                        phase = PHASE_FOLLOWING
                        try:
                            with elt_sdk_lock:
                                real_pose = elt.getRobotPose()
                            with pose_state_lock:
                                robot_current_xyz[:] = real_pose[:3]
                            shared_orientation.update(np.array(real_pose[3:6]))
                            robot_actual_pose.update(np.array(real_pose[:3]))
                            robot_actual_full_pose.update(np.array(real_pose[:6]))
                        except Exception:
                            pass
                        with pose_state_lock:
                            prev_wrist0_3d = None; smooth_buf.clear()
                        print("[Elite] 连接成功，开始跟随！")
                    else:
                        print("[Elite] 连接失败，请检查 SDK 和网络")

            elif key == ord('p'):
                if phase == PHASE_FOLLOWING:
                    paused = not paused
                    if not paused:
                        with pose_state_lock:
                            prev_wrist0_3d = None; smooth_buf.clear()
                        print("[Main] 恢复跟随（参考点已重置）")
                    else:
                        print("[Main] 已暂停跟随")
                else:
                    print("[提示] 请先按 [c] 连接机械臂")

            if last_435_color_hud is None:
                time.sleep(0.02)

    except KeyboardInterrupt:
        print("[Main] 用户中断")
    finally:
        tracking_running = False
        cv2.destroyAllWindows()

        if RECORD_VIDEO:
            for writer, path, label in [
                (vw_435_color, path_435_color, "435 彩色"),
                (vw_435_depth, path_435_depth, "435 深度"),
                (vw_455_color, path_455_color, "455 彩色"),
                (vw_455_depth, path_455_depth, "455 深度"),
            ]:
                if writer is not None:
                    writer.release()
                    print(f"[Record] {label} 已保存: {path}")

    for t in [t1, t2, t3, t4, t5, t6]:
        t.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()