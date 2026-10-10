"""
hand_gesture_to_elite_with_gripper_v5_record.py  （五线程版 · 双手分工 + 夹爪 + 左手大拇指控制第六关节）

★ record 版新增：
  在原 v5 基础上新增视频录制功能：
  ① 彩色处理结果视频（含手势骨架、标注框、HUD 信息面板）
  ② 深度图伪彩色视频（JET 色映射）
  相关配置见"视频录制配置"区块，将 RECORD_VIDEO 设为 False 可关闭录制。

★ v5 Bug修复（基于 v4）：
  修复：进入左手旋转模式时，机械臂位置仍然跟随右手移动的问题。

  根本原因分析：
    ① LatestCmd 是队列，切换为旋转模式时队列里可能有右手遗留的位置指令，
       Thread-3 继续取出执行，导致机械臂位置乱动。
    ② 旋转模式下左手每帧向队列写 J6 指令，但右手若同帧也写入位置指令，
       两者无法在 Thread-3 侧区分，可能交错执行。
    ③ 进入旋转模式时没有重置右手参考点，退出时右手接管会产生一次跳变。

  修复方案：
    ① LatestCmd 每条指令携带 cmd_type 字段（"pose" / "j6"），Thread-3 执行前
       检查类型，旋转模式激活时忽略所有 "pose" 类型指令。
    ② 进入旋转模式时，立即调用 latest_cmd.clear_pose() 清空队列中全部
       "pose" 类型指令，并重置右手参考点（prev_wrist0_3d = None）。
    ③ 退出旋转模式时同样重置右手参考点，防止位置跳变（v3 已有此逻辑保留）。

★ v4 优化改动（基于 v3，保留）：
  ① POSE_INTERVAL_S    0.1s  → 0.033s（10Hz → 30Hz），大幅消除停顿感
  ② ROBOT_CONTROL_INTERVAL_S 0.05s → 0.033s，控制线程同步提速
  ③ ROBOT_MONITOR_INTERVAL_S 0.10s → 0.15s，降低监控线程锁竞争频率
  ④ SMOOTH_WIN         5     → 3，减少平均延迟
  ⑤ DEAD_ZONE_M        0.008 → 0.005，提升手部响应灵敏度
  ⑥ SCALE              400   → 600（运动幅度增大 50%，可按需调整）
  ⑦ Thread-4 抢锁 timeout 从 0.04s 降为 0.02s，失败后短睡避免 CPU 空转
  ⑧ SAFETY_LIMIT_XYZ 从 300 放大为 400，配合更大 SCALE 避免误触拦截

  Thread-1  realsense_capture_thread  — 实时读取 RealSense RGBD 帧
  Thread-2  gesture_detect_thread     — 手势识别 + 控制量计算（含旋转模式）
  Thread-3  robot_control_thread      — 实时从指令队列取目标位姿，随时打断
  Thread-4  robot_monitor_thread      — 读取机械臂实际位姿（完整6维）
  Thread-5  gripper_control_thread    — 执行夹爪开合指令

键盘：
  c  连接机械臂并开始跟随
  p  暂停 / 恢复跟随
  q  退出
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import queue
import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
import time
import threading
import datetime
from collections import deque
from PIL import ImageFont, ImageDraw, Image

# ============================================================
# ★ 静态配置
# ============================================================
POSE_INTERVAL_S     : float = 0.033      # ★ v4: 30Hz（原 0.1s / 10Hz）
SAFETY_LIMIT_XYZ            = np.array([400.0, 400.0, 400.0])  # ★ v4: 300→400，配合大SCALE

RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

WORKSPACE_LIMIT = {
    "x": (-600.0, 600.0),
    "y": (-600.0, 200.0),
    "z": (  50.0, 600.0),
}
START_POSE   = [-513.69, 92.136, 450.903, -3.08, 0, -2.21]
SCALE        = 500.0      # ★ v4: 400→600  mm/m，运动幅度增大50%（可调至700/800）
DEAD_ZONE_M  = 0.005      # ★ v4: 0.008→0.005  m，更灵敏
SMOOTH_WIN   = 3          # ★ v4: 5→3，减少平均延迟

ROBOT_CONTROL_INTERVAL_S = 0.033   # ★ v4: 0.05→0.033，30Hz
ROBOT_MONITOR_INTERVAL_S = 0.15    # ★ v4: 0.10→0.15，降低锁竞争
ROBOT_SPEED              = 20

# GestureRecognizer 模型路径
MODEL_PATH = r"/home/yanglab/下载/hdj/pose_task/gesture_recognizer.task"

SAFE_RADIUS = 50.0  # mm —— 离机械臂基座中心过近时不执行移动指令，避免奇异位姿

# ============================================================
# ★ 视频录制配置
# ============================================================
RECORD_VIDEO       = True              # 设为 False 则完全不录制
RECORD_OUTPUT_DIR  = "./recordings"    # 录制文件保存目录（不存在则自动创建）
RECORD_FPS         = 30.0             # 录制帧率
RECORD_COLOR       = True             # 是否保存彩色处理结果视频（含骨架/HUD）
RECORD_DEPTH       = True             # 是否保存深度伪彩色视频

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

# ★ 控制分工
ROBOT_CONTROL_HAND   = "Right"
GRIPPER_CONTROL_HAND = "Left"

# ★ 第六关节旋转控制（左手 Thumb_Up）
J6_SENSITIVITY = 4.0
J6_LIMIT       = (-3.14, 3.14)

# ============================================================
# Elite SDK（延迟连接）
# ============================================================
elt             = None
ROBOT_AVAILABLE = False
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
# ★ MediaPipe GestureRecognizer 初始化（双手）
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

GRIPPER_GESTURE_MAP = {
    "Closed_Fist": GRIPPER_CLOSE_POS,
    "Open_Palm":   GRIPPER_OPEN_POS,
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


# ★ v5：LatestCmd 携带 cmd_type，区分位置指令和旋转指令
class LatestCmd:
    """
    带类型的指令队列（最多缓存3条）。

    put(pose, cmd_type)  写入指令，队列满时丢弃最旧。
    get()                非阻塞取出一条，返回 (pose, cmd_type) 或 None。
    clear_pose()         清空队列中所有 "pose" 类型指令（进入旋转模式时调用）。
    clear_all()          清空整个队列。
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._items = deque(maxlen=3)

    def put(self, pose: np.ndarray, cmd_type: str = "pose"):
        with self._lock:
            self._items.append((pose.copy(), cmd_type))

    def get(self):
        with self._lock:
            if not self._items:
                return None
            return self._items.popleft()

    def clear_pose(self):
        """清空队列中所有位置类指令，保留 j6 指令。"""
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


class RobotActualFullPose:
    def __init__(self):
        self._lock = threading.Lock()
        self._pose = np.array(START_POSE, dtype=float)

    def update(self, pose: np.ndarray):
        with self._lock:
            self._pose[:] = pose

    def get(self) -> np.ndarray:
        with self._lock:
            return self._pose.copy()

robot_actual_full_pose = RobotActualFullPose()


# ★ v3/v4：共享参考姿态（rx, ry, rz）
class SharedOrientation:
    def __init__(self):
        self._lock = threading.Lock()
        self._ori  = np.array(START_POSE[3:], dtype=float)

    def update(self, ori: np.ndarray):
        with self._lock:
            self._ori[:] = ori[:3]

    def get(self) -> np.ndarray:
        with self._lock:
            return self._ori.copy()

shared_orientation = SharedOrientation()


# ★ Elite SDK 单连接非线程安全，所有 SDK 调用必须串行
elt_sdk_lock = threading.Lock()


thumb_up_mode_active = False
thumb_up_initial_y   = None
thumb_up_initial_j6  = None
thumb_up_mode_lock   = threading.Lock()


# 全局状态
tracking_running  = True
phase             = PHASE_CAMERA_ONLY
paused            = False

robot_current_xyz  = np.array(START_POSE[:3], dtype=float)
prev_wrist0_3d     = None
smooth_buf         = deque(maxlen=SMOOTH_WIN)
pose_state_lock    = threading.Lock()

# 显示共享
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
            print(
                f"[Singularity] ⚠️  接近奇异位置！\n"
                f"              new_xyz=({new_xyz[0]:+.2f}, {new_xyz[1]:+.2f}, {new_xyz[2]:+.2f}) mm\n"
                f"              离基座中心={dist_from_center:.2f}mm < SAFE_RADIUS={SAFE_RADIUS}mm\n"
                f"              当前robot_current_xyz=({robot_current_xyz[0]:+.2f},"
                f"{robot_current_xyz[1]:+.2f},{robot_current_xyz[2]:+.2f})\n"
                f"              delta_robot=({delta_robot[0]:+.2f},{delta_robot[1]:+.2f},{delta_robot[2]:+.2f}) mm"
            )
        return None, None, None

    new_xyz[0] = clamp(new_xyz[0], *WORKSPACE_LIMIT["x"])
    new_xyz[1] = clamp(new_xyz[1], *WORKSPACE_LIMIT["y"])
    new_xyz[2] = clamp(new_xyz[2], *WORKSPACE_LIMIT["z"])

    robot_current_xyz  = new_xyz.copy()
    prev_wrist0_3d     = wrist0_3d_curr.copy()

    return np.concatenate([new_xyz, ref_orientation]), delta_cam * 1000.0, delta_robot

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
                             gesture_name, score, hand_label, role_label=""):
    zh_name, _ = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1 = f"{hand_label}[{role_label}]  {zh_name}  ({gesture_name})"
    line2 = f"conf: {score:.2f}"
    g_color_bgr = GESTURE_COLORS_BGR.get(gesture_name, (200, 200, 200))

    box_h = 44
    box_w = max(len(line1) * 12, 260)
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


def draw_hand_info_panel(image_bgr,
                         right_hand_info,
                         left_hand_info,
                         target_pose):
    h_img, w_img, _ = image_bgr.shape
    panel_x = w_img - 300

    overlay = image_bgr.copy()
    cv2.rectangle(overlay, (panel_x - 8, 10), (w_img - 10, h_img - 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.45, image_bgr, 0.55, 0, image_bgr)

    gripper_target = latest_gripper_cmd.current_target
    gripper_pos    = latest_gripper_cmd.get_pos()

    lines = [("[ 手势控制面板 ]", (180, 220, 255))]

    if right_hand_info:
        rg   = right_hand_info["gesture_name"]
        rc   = right_hand_info["gesture_conf"]
        rw   = right_hand_info["wrist0_3d"]
        rd   = right_hand_info["depth_m"]
        zh_r, _ = GESTURE_DISPLAY.get(rg, (rg, ""))
        lines += [
            ("── 右手（控制机械臂）──",             (100, 180, 255)),
            (f"手势: {zh_r} ({rg})",                 GESTURE_COLORS_BGR.get(rg, (200,200,200))),
            (f"置信度: {rc:.2f}",                    (200, 255, 200)),
        ]
        if rw is not None:
            lines.append((f"控制点: ({rw[0]*1000:.0f},"
                           f"{rw[1]*1000:.0f},"
                           f"{rw[2]*1000:.0f}) mm",  (0, 255, 200)))
        if rd > 0:
            lines.append((f"深度: {rd:.3f} m",       (100, 255, 200)))
        if target_pose is not None:
            lines.append((f"目标: ({target_pose[0]:.0f},"
                           f"{target_pose[1]:.0f},"
                           f"{target_pose[2]:.0f}) mm", (0, 255, 255)))
    else:
        lines.append(("── 右手：未检测到 ──",        (100, 100, 180)))

    if left_hand_info:
        lg   = left_hand_info["gesture_name"]
        lc   = left_hand_info["gesture_conf"]
        lw   = left_hand_info["wrist0_3d"]
        ld   = left_hand_info["depth_m"]
        zh_l, _ = GESTURE_DISPLAY.get(lg, (lg, ""))

        if lg == "Closed_Fist":
            gripper_hint = f"→ 夹爪收紧({GRIPPER_CLOSE_POS})"
        elif lg == "Open_Palm":
            gripper_hint = f"→ 夹爪张开({GRIPPER_OPEN_POS})"
        elif lg == "Thumb_Up":
            gripper_hint = "→ 进入旋转模式（控制第六关节）"
        else:
            gripper_hint = ""

        lines += [
            ("── 左手（控制夹爪/旋转）──",          (255, 160,  80)),
            (f"手势: {zh_l} ({lg})",                 GESTURE_COLORS_BGR.get(lg, (200,200,200))),
            (f"置信度: {lc:.2f}",                    (200, 255, 200)),
        ]
        if gripper_hint:
            lines.append((gripper_hint,              (0, 220, 255)))
        if lw is not None:
            lines.append((f"左手腕: ({lw[0]*1000:.0f},"
                           f"{lw[1]*1000:.0f},"
                           f"{lw[2]*1000:.0f}) mm",  (255, 200, 100)))
        if ld > 0:
            lines.append((f"深度: {ld:.3f} m",       (200, 200, 100)))
    else:
        lines.append(("── 左手：未检测到 ──",        (180, 100, 100)))

    lines += [
        ("── 夹爪状态 ──",                           (160, 255, 160)),
    ]
    if gripper_target is not None:
        lines.append((f"夹爪目标: {gripper_target}", (0, 255, 200)))
    if gripper_pos >= 0:
        lines.append((f"夹爪实位: {gripper_pos}",   (100, 255, 180)))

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

    with thumb_up_mode_lock:
        mode_active = thumb_up_mode_active

    with pose_state_lock:
        x, y, z = robot_current_xyz

    cur_ori = shared_orientation.get()

    lines = [
        (f"阶段: {phase}",                                          phase_color),
        (f"机械臂: {robot_status}",                                 (0, 255, 255)),
        (f"采样间隔: {POSE_INTERVAL_S*1000:.0f}ms  SCALE={SCALE:.0f}", (160, 200, 160)),
        ("右手=机械臂控制  左手=夹爪/旋转",                         (200, 200,   0)),
        ("c:连接机械臂  p:暂停  q:退出",                            (160, 160, 160)),
        (f"程序侧位置: ({x:.0f}, {y:.0f}, {z:.0f}) mm",             (0, 220, 220)),
        (f"机械臂实际: ({actual_xyz[0]:.0f},"
         f"{actual_xyz[1]:.0f},{actual_xyz[2]:.0f}) mm",            (100, 220, 255)),
        (f"夹爪目标: {gripper_tgt if gripper_tgt is not None else '-'}  "
         f"实位: {gripper_pos if gripper_pos >= 0 else '-'}",       (0, 200, 160)),
        (f"参考姿态(J6): {np.degrees(cur_ori[2]):.1f}°",            (180, 180, 80)),
    ]
    if target_pose is not None:
        lines.append((f"目标位置: ({target_pose[0]:.0f},"
                       f"{target_pose[1]:.0f},"
                       f"{target_pose[2]:.0f}) mm",                 (0, 255, 255)))
    if wrist0_3d is not None:
        lines.append((f"右手控制点: ({wrist0_3d[0]*1000:.0f},"
                       f"{wrist0_3d[1]*1000:.0f},"
                       f"{wrist0_3d[2]*1000:.0f}) mm",              (180, 180, 0)))

    if mode_active:
        full_pose = robot_actual_full_pose.get()
        j6_deg = np.degrees(full_pose[5])
        lines.append((f"【左手旋转模式】 J6 = {j6_deg:.1f}°",        (255, 200, 0)))

    # ★ record：在 HUD 左下角显示录制状态指示
    if RECORD_VIDEO:
        rec_color = (0, 0, 220)   # 红色提示正在录制
        lines.append(("● REC 录制中",                               rec_color))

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
# ★ Thread-2：手势检测 + 控制量计算（双手分工 + 左手旋转模式）
# ============================================================

def gesture_detect_thread():
    global tracking_running, prev_wrist0_3d
    global disp_color_img, disp_target_pose, disp_wrist0_3d
    global disp_gesture_name, disp_gesture_conf
    global disp_left_gesture_name, disp_left_gesture_conf
    global thumb_up_mode_active, thumb_up_initial_y, thumb_up_initial_j6

    left_gesture_buf = deque(maxlen=GESTURE_CONFIRM_FRAMES)
    last_confirmed_left_gesture = None

    print(f"[Thread-2] 手势检测线程启动，采样间隔 {POSE_INTERVAL_S*1000:.0f}ms（{1/POSE_INTERVAL_S:.0f}Hz）")
    print(f"[Thread-2] 分工：右手={ROBOT_CONTROL_HAND} 控机械臂  "
          f"左手={GRIPPER_CONTROL_HAND} 控夹爪/旋转")

    while tracking_running:
        t_start = time.time()

        if shared_depth_intrin is None:
            time.sleep(0.01)
            continue

        frame = latest_frame.get()
        if frame is None:
            time.sleep(0.005)
            continue

        color_bgr, depth_frame, ts_ms = frame
        display_img = color_bgr.copy()
        h_img, w_img, _ = display_img.shape

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_rgb)
        result    = recognizer.recognize_for_video(mp_image, ts_ms)

        target_pose_out       = None
        wrist0_3d_out         = None
        gesture_name_out      = "None"
        gesture_conf_out      = 0.0
        left_gesture_name_out = "None"
        left_gesture_conf_out = 0.0
        right_hand_info       = None
        left_hand_info        = None
        right_hand_present_this = False

        for hand_idx in range(len(result.hand_landmarks)):
            hand_lm    = result.hand_landmarks[hand_idx]
            handedness = result.handedness[hand_idx]
            gestures   = result.gestures[hand_idx] if result.gestures else []

            hand_label = handedness[0].display_name

            if hand_label == ROBOT_CONTROL_HAND:
                role_label = "机械臂"
            elif hand_label == GRIPPER_CONTROL_HAND:
                role_label = "夹爪/旋转"
            else:
                role_label = "未分配"

            points_2d   = draw_hand_skeleton_bgr(display_img, hand_lm, h_img, w_img)
            x1, y1, x2, y2 = get_bounding_box(points_2d, w_img, h_img)
            h_color_bgr = HAND_COLORS_BGR.get(hand_label, (200, 200, 200))
            draw_rounded_rect(display_img, x1, y1, x2, y2, h_color_bgr)

            if gestures:
                cur_gesture_name = gestures[0].category_name
                cur_gesture_conf = gestures[0].score
            else:
                cur_gesture_name = "None"
                cur_gesture_conf = 0.0

            draw_gesture_annotation(display_img, x1, y1, x2,
                                    cur_gesture_name, cur_gesture_conf,
                                    hand_label, role_label)

            lm0     = hand_lm[0]
            p3d, _  = pixel_to_3d(depth_frame, shared_depth_intrin, lm0.x, lm0.y, radius=2)
            wx_px   = clamp(int(lm0.x * depth_frame.get_width()),  0, depth_frame.get_width()  - 1)
            wy_px   = clamp(int(lm0.y * depth_frame.get_height()), 0, depth_frame.get_height() - 1)
            depth_m = depth_frame.get_distance(wx_px, wy_px)

            # ════════════════════════════════════════════════
            # ★ 右手 → 机械臂位置控制
            # ════════════════════════════════════════════════
            if hand_label == ROBOT_CONTROL_HAND:
                right_hand_present_this = True
                gesture_name_out = cur_gesture_name
                gesture_conf_out = cur_gesture_conf

                right_hand_info = {
                    "label":        hand_label,
                    "gesture_name": cur_gesture_name,
                    "gesture_conf": cur_gesture_conf,
                    "wrist0_3d":    p3d,
                    "depth_m":      depth_m,
                }

                with thumb_up_mode_lock:
                    rotation_mode = thumb_up_mode_active

                if not rotation_mode and p3d is not None:
                    wrist0_3d_out = p3d.copy()

                    if phase == PHASE_FOLLOWING and not paused:
                        ref_orientation = shared_orientation.get()

                        with pose_state_lock:
                            tp, dc_mm, dr_mm = calc_incremental_pose_from_wrist0(
                                p3d, ref_orientation)

                        if tp is not None:
                            print(
                                f"[Increment] "
                                f"相机系(mm): cx={dc_mm[0]:+7.2f} cy={dc_mm[1]:+7.2f} cz={dc_mm[2]:+7.2f}  ||  "
                                f"机械臂(mm): rx={dr_mm[0]:+7.2f} ry={dr_mm[1]:+7.2f} rz={dr_mm[2]:+7.2f}"
                            )
                            latest_cmd.put(tp, "pose")
                            target_pose_out = tp
                    else:
                        with pose_state_lock:
                            prev_wrist0_3d = p3d.copy()
                            smooth_buf.clear()

            # ════════════════════════════════════════════════
            # ★ 左手 → 夹爪控制 / 旋转模式控制（统一防抖）
            # ════════════════════════════════════════════════
            elif hand_label == GRIPPER_CONTROL_HAND:
                left_gesture_name_out = cur_gesture_name
                left_gesture_conf_out = cur_gesture_conf

                left_hand_info = {
                    "label":        hand_label,
                    "gesture_name": cur_gesture_name,
                    "gesture_conf": cur_gesture_conf,
                    "wrist0_3d":    p3d,
                    "depth_m":      depth_m,
                }

                control_gestures = {"Closed_Fist", "Open_Palm", "Thumb_Up"}
                gesture_key = cur_gesture_name if cur_gesture_name in control_gestures else None

                left_gesture_buf.append(gesture_key)

                if (len(left_gesture_buf) == GESTURE_CONFIRM_FRAMES
                        and len(set(left_gesture_buf)) == 1):
                    confirmed = left_gesture_buf[0]
                else:
                    confirmed = None

                if confirmed is not None and confirmed != last_confirmed_left_gesture:
                    if confirmed in GRIPPER_GESTURE_MAP:
                        target_pos = GRIPPER_GESTURE_MAP[confirmed]
                        latest_gripper_cmd.put(target_pos)
                        print(f"[Gripper] 左手手势确认: → {confirmed} 目标位置={target_pos}")
                        with thumb_up_mode_lock:
                            if thumb_up_mode_active:
                                thumb_up_mode_active = False
                                thumb_up_initial_y = None
                                thumb_up_initial_j6 = None
                                _cur_full = robot_actual_full_pose.get()
                                shared_orientation.update(_cur_full[3:])
                                print(f"[Mode] 退出左手旋转模式（夹爪指令覆盖），"
                                      f"已同步姿态 J6={np.degrees(_cur_full[5]):.1f}°")
                        with pose_state_lock:
                            prev_wrist0_3d = None
                            smooth_buf.clear()

                    elif confirmed == "Thumb_Up":
                        if p3d is not None:
                            with thumb_up_mode_lock:
                                if not thumb_up_mode_active:
                                    thumb_up_initial_y = lm0.y
                                    full_pose = robot_actual_full_pose.get()
                                    thumb_up_initial_j6 = full_pose[5]
                                    thumb_up_mode_active = True
                                    print(f"[Mode] 进入左手旋转模式，初始 J6 = {np.degrees(thumb_up_initial_j6):.1f}°")
                            # ★ v5 关键修复①：进入旋转模式时立即清除队列中残留的右手位置指令
                            latest_cmd.clear_pose()
                            # ★ v5 关键修复②：重置右手参考点
                            with pose_state_lock:
                                prev_wrist0_3d = None
                                smooth_buf.clear()
                            print("[Mode] 已清空位置指令队列并重置右手参考点")

                    last_confirmed_left_gesture = confirmed

                if confirmed is None and last_confirmed_left_gesture is not None:
                    with thumb_up_mode_lock:
                        if thumb_up_mode_active:
                            thumb_up_mode_active = False
                            thumb_up_initial_y = None
                            thumb_up_initial_j6 = None
                            _cur_full = robot_actual_full_pose.get()
                            shared_orientation.update(_cur_full[3:])
                            print(f"[Mode] 退出左手旋转模式（无控制手势），"
                                  f"已同步姿态 J6={np.degrees(_cur_full[5]):.1f}°")
                    with pose_state_lock:
                        prev_wrist0_3d = None
                        smooth_buf.clear()
                    last_confirmed_left_gesture = None

                with thumb_up_mode_lock:
                    rotation_mode = thumb_up_mode_active
                    init_y  = thumb_up_initial_y
                    init_j6 = thumb_up_initial_j6

                if rotation_mode and cur_gesture_name == "Thumb_Up" and p3d is not None:
                    delta_y  = lm0.y - init_y
                    delta_j6 = delta_y * J6_SENSITIVITY
                    target_j6 = clamp(init_j6 + delta_j6, J6_LIMIT[0], J6_LIMIT[1])

                    current_full = robot_actual_full_pose.get()
                    target_pose  = current_full.copy()
                    target_pose[5] = target_j6

                    latest_cmd.put(target_pose, "j6")
                    target_pose_out = target_pose

                    if time.time() % 1 < 0.1:
                        print(f"[J6] delta_y={delta_y:.3f} → delta_j6={np.degrees(delta_j6):.1f}°, "
                              f"target_j6={np.degrees(target_j6):.1f}°")

        # ── 右手消失处理 ──────────────────────────────────
        if not right_hand_present_this:
            with pose_state_lock:
                prev_wrist0_3d = None
                smooth_buf.clear()

        # ── 左手消失处理 ──────────────────────────────────
        if left_hand_info is None:
            left_gesture_buf.clear()
            last_confirmed_left_gesture = None
            with thumb_up_mode_lock:
                if thumb_up_mode_active:
                    thumb_up_mode_active = False
                    thumb_up_initial_y = None
                    thumb_up_initial_j6 = None
                    _cur_full = robot_actual_full_pose.get()
                    shared_orientation.update(_cur_full[3:])
                    print(f"[Mode] 退出左手旋转模式（手消失），"
                          f"已同步姿态 J6={np.degrees(_cur_full[5]):.1f}°")
                    with pose_state_lock:
                        prev_wrist0_3d = None
                        smooth_buf.clear()

        # ── 更新显示共享变量 ──────────────────────────────
        display_img = draw_hand_info_panel(
            display_img, right_hand_info, left_hand_info, target_pose_out)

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
            item = latest_cmd.get()
            if item is not None:
                cmd, cmd_type = item

                # ★ v5 核心修复：旋转模式激活时，忽略所有右手产生的位置指令
                with thumb_up_mode_lock:
                    cur_rotation_mode = thumb_up_mode_active
                if cur_rotation_mode and cmd_type == "pose":
                    if time.time() % 2 < ROBOT_CONTROL_INTERVAL_S:
                        print("[Thread-3] 旋转模式激活，已丢弃残留位置指令")
                    time.sleep(ROBOT_CONTROL_INTERVAL_S)
                    continue

                target_xyz = cmd[:3]
                actual_xyz = robot_actual_pose.get()
                diff_abs   = np.abs(target_xyz - actual_xyz)

                if np.any(diff_abs > SAFETY_LIMIT_XYZ):
                    actual_full = robot_actual_full_pose.get()
                    rot_degs = np.degrees(actual_full[3:])
                    if (np.any(np.abs(actual_full[:3]) > 1500.0) or
                            np.any(np.abs(rot_degs) > 400.0)):
                        print(
                            f"[Safety] ⚠️  实际位姿疑似脏数据，跳过本次拦截\n"
                            f"           脏实际XYZ: ({actual_full[0]:+.2f},{actual_full[1]:+.2f},{actual_full[2]:+.2f}) mm"
                        )
                        time.sleep(ROBOT_CONTROL_INTERVAL_S)
                        continue

                    dist_center = np.sqrt(actual_full[0]**2 + actual_full[1]**2)
                    with pose_state_lock:
                        prog_xyz = robot_current_xyz.copy()
                    print(
                        f"[Safety] ⚠️  指令拦截！\n"
                        f"           指令XYZ : ({target_xyz[0]:+.2f}, {target_xyz[1]:+.2f}, {target_xyz[2]:+.2f}) mm\n"
                        f"           实际XYZ : ({actual_full[0]:+.2f}, {actual_full[1]:+.2f}, {actual_full[2]:+.2f}) mm\n"
                        f"           实际姿态: Rx={np.degrees(actual_full[3]):+.2f}° "
                        f"Ry={np.degrees(actual_full[4]):+.2f}° "
                        f"Rz={np.degrees(actual_full[5]):+.2f}°\n"
                        f"           程序侧XYZ: ({prog_xyz[0]:+.2f}, {prog_xyz[1]:+.2f}, {prog_xyz[2]:+.2f}) mm\n"
                        f"           差值abs : ({diff_abs[0]:.2f}, {diff_abs[1]:.2f}, {diff_abs[2]:.2f}) mm  "
                        f"安全限位={SAFETY_LIMIT_XYZ}\n"
                        f"           离基座中心: {dist_center:.1f} mm"
                    )
                    with pose_state_lock:
                        robot_current_xyz[:] = actual_xyz
                        prev_wrist0_3d = None
                        smooth_buf.clear()
                    print("[Safety] 已重置参考点，请重新移动手部触发控制。")
                    time.sleep(0.5)
                    continue

                try:
                    with elt_sdk_lock:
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

    _print_interval  = 1.0
    _last_print_time = 0.0
    XYZ_MAX     = 1500.0
    ROT_MAX_DEG = 400.0
    _bad_count  = 0

    while tracking_running:
        if ROBOT_AVAILABLE and elt is not None:
            try:
                acquired = elt_sdk_lock.acquire(timeout=0.02)
                if not acquired:
                    time.sleep(0.02)
                    continue
                try:
                    pose = elt.getRobotPose()
                finally:
                    elt_sdk_lock.release()

                if isinstance(pose, list) and len(pose) >= 6:
                    pose_arr = np.array(pose[:6], dtype=float)
                    x, y, z, rx, ry, rz = pose_arr

                    xyz_ok = (abs(x) < XYZ_MAX and abs(y) < XYZ_MAX and abs(z) < XYZ_MAX)
                    rot_ok = (abs(np.degrees(rx)) < ROT_MAX_DEG and
                              abs(np.degrees(ry)) < ROT_MAX_DEG and
                              abs(np.degrees(rz)) < ROT_MAX_DEG)

                    if not xyz_ok or not rot_ok:
                        _bad_count += 1
                        prev = robot_actual_full_pose.get()
                        print(
                            f"[Thread-4] ⚠️  脏数据帧（累计第{_bad_count}次），已丢弃！\n"
                            f"           原始: X={x:+.2f} Y={y:+.2f} Z={z:+.2f} mm | "
                            f"Rx={np.degrees(rx):+.1f}° Ry={np.degrees(ry):+.1f}° Rz={np.degrees(rz):+.1f}°\n"
                            f"           保持上次有效: X={prev[0]:+.2f} Y={prev[1]:+.2f} Z={prev[2]:+.2f} mm"
                        )
                        time.sleep(ROBOT_MONITOR_INTERVAL_S)
                        continue

                    _bad_count = 0
                    robot_actual_pose.update(pose_arr[:3])
                    robot_actual_full_pose.update(pose_arr)

                    now = time.time()
                    if now - _last_print_time >= _print_interval:
                        _last_print_time = now
                        dist_center = np.sqrt(x**2 + y**2)
                        with pose_state_lock:
                            px, py, pz = robot_current_xyz
                        print(
                            f"[Monitor] 实际位姿: "
                            f"X={x:+8.2f} Y={y:+8.2f} Z={z:+8.2f} mm | "
                            f"Rx={np.degrees(rx):+7.2f}° Ry={np.degrees(ry):+7.2f}° Rz={np.degrees(rz):+7.2f}° | "
                            f"离基座中心={dist_center:.1f}mm | "
                            f"程序侧XYZ=({px:.1f},{py:.1f},{pz:.1f})"
                        )
            except Exception as e:
                print(f"[Thread-4] getRobotPose 异常: {e}")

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
            self.ser.reset_input_buffer()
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
            if len(resp) != 8:
                return -1
            calc_checksum = sum(resp[2:7]) & 0xFF
            if calc_checksum != resp[7]:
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
# 主线程：显示 + 键盘 + ★ 视频录制
# ============================================================

def main():
    global tracking_running, paused, phase
    global robot_current_xyz, prev_wrist0_3d

    print("=" * 70)
    print("  手势控制 -> Elite 机械臂 + 夹爪  （五线程·双手分工版 v5 record版）")
    print(f"  右手（{ROBOT_CONTROL_HAND}）：机械臂位置控制")
    print(f"  左手（{GRIPPER_CONTROL_HAND}）：夹爪控制（握拳/张开） + 旋转控制（大拇指朝上）")
    print(f"  ★ v5 修复：进入旋转模式时清空位置指令队列，彻底隔离右手与J6控制")
    print(f"  ★ record：同步录制彩色处理结果视频 + 深度伪彩色视频（见 {RECORD_OUTPUT_DIR}/）")
    print(f"  ★ v4 优化：采样 {1/POSE_INTERVAL_S:.0f}Hz | SCALE={SCALE} | "
          f"死区={DEAD_ZONE_M}m | 平滑窗={SMOOTH_WIN}")
    print(f"  防抖帧数: {GESTURE_CONFIRM_FRAMES}  串口: {GRIPPER_PORT}")
    print(f"  第六关节灵敏度: {J6_SENSITIVITY} rad/单位y  限位: {J6_LIMIT} rad")
    print(f"  安全限位: {SAFETY_LIMIT_XYZ} mm")
    print("  按 [c] 连接机械臂  [p] 暂停  [q] 退出")
    print("=" * 70)

    t1 = threading.Thread(target=realsense_capture_thread,  name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=gesture_detect_thread,     name="T2-Gesture",   daemon=True)
    t3 = threading.Thread(target=robot_control_thread,      name="T3-Control",   daemon=True)
    t4 = threading.Thread(target=robot_monitor_thread,      name="T4-Monitor",   daemon=True)
    t5 = threading.Thread(target=gripper_control_thread,    name="T5-Gripper",   daemon=True)

    t1.start(); t2.start(); t3.start(); t4.start(); t5.start()

    # ── ★ 视频录制初始化 ──────────────────────────────────
    video_writer_color = None
    video_writer_depth = None
    if RECORD_VIDEO:
        os.makedirs(RECORD_OUTPUT_DIR, exist_ok=True)
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')   # mp4v 编码，生成 .mp4
        if RECORD_COLOR:
            path_color = os.path.join(RECORD_OUTPUT_DIR, f"color_{ts_str}.mp4")
            video_writer_color = cv2.VideoWriter(
                path_color, fourcc, RECORD_FPS, (RS_WIDTH, RS_HEIGHT))
            print(f"[Record] 彩色视频将保存至: {path_color}")
        if RECORD_DEPTH:
            path_depth = os.path.join(RECORD_OUTPUT_DIR, f"depth_{ts_str}.mp4")
            video_writer_depth = cv2.VideoWriter(
                path_depth, fourcc, RECORD_FPS, (RS_WIDTH, RS_HEIGHT))
            print(f"[Record] 深度视频将保存至: {path_depth}")

    print("[Main] 等待相机就绪...")

    # 用于跨帧保留最新深度伪彩色图，避免深度帧缺失时录制断帧
    last_depth_colormap = None

    try:
        while tracking_running:
            with disp_lock:
                display_img = disp_color_img
                target_pose = disp_target_pose
                wrist0_3d   = disp_wrist0_3d

            if display_img is None:
                time.sleep(0.02)
                continue

            # 绘制 HUD（含录制指示器）
            display_img = draw_hud(display_img, target_pose, wrist0_3d)

            # ── 深度图处理（非阻塞取帧，保留上一帧供录制） ──
            frame = latest_frame.get()
            if frame is not None:
                d_arr = np.asanyarray(frame[1].get_data())
                last_depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(d_arr, alpha=0.03), cv2.COLORMAP_JET)
                cv2.imshow("Depth Map", last_depth_colormap)
                # 取出后放回，供 Thread-2 继续使用（原逻辑保留）
                latest_frame.put(frame[0], frame[1], frame[2])

            cv2.imshow("Hand Gesture Robot Control", display_img)

            # ── ★ 写入录制帧 ──────────────────────────────
            if RECORD_VIDEO:
                if video_writer_color is not None:
                    # display_img 已含手势骨架、标注框、HUD，直接写入
                    frame_bgr = display_img
                    if frame_bgr.shape[1] != RS_WIDTH or frame_bgr.shape[0] != RS_HEIGHT:
                        frame_bgr = cv2.resize(frame_bgr, (RS_WIDTH, RS_HEIGHT))
                    video_writer_color.write(frame_bgr)

                if video_writer_depth is not None and last_depth_colormap is not None:
                    depth_bgr = last_depth_colormap
                    if depth_bgr.shape[1] != RS_WIDTH or depth_bgr.shape[0] != RS_HEIGHT:
                        depth_bgr = cv2.resize(depth_bgr, (RS_WIDTH, RS_HEIGHT))
                    video_writer_depth.write(depth_bgr)

            # ── 键盘处理 ─────────────────────────────────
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
                        prev_wrist0_3d = None
                        smooth_buf.clear()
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

        # ── ★ 释放视频录制资源 ────────────────────────────
        if RECORD_VIDEO:
            if video_writer_color is not None:
                video_writer_color.release()
                print(f"[Record] 彩色视频已保存: {path_color}")
            if video_writer_depth is not None:
                video_writer_depth.release()
                print(f"[Record] 深度视频已保存: {path_depth}")

    for t in [t1, t2, t3, t4, t5]:
        t.join(timeout=3)
    print("[Main] 程序结束")


if __name__ == "__main__":
    main()