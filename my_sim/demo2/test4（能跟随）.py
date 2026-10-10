"""
gesture_pybullet_teleop_v4.py
==============================
v4 修复版（基于 v3）：彻底解决 IK 关节角跳变问题，机械臂恢复正常跟随

★ v4 新增修复：

  IK多解跳变（核心Bug）
    现象：终端持续打印"关节角跳变过滤: max_jump=75.1° > 28.6°"，机械臂完全不动。
    根本原因（两个叠加）：
      ① rest_poses 全零：IK 每帧都用 [0,0,0,...] 引导求解，
           与机器人实际位形差很远，求出的解在"肘朝上/朝下"两种构型间跳变。
           末端 XYZ 坐标几乎不变，但关节角每帧跳 75°。
      ② PB_START_POS=[-0.5,0.5,0]，x=-0.5 在 PB_WORKSPACE x=(0.05,0.85) 之外，
           tracker 每帧把目标 clamp 到 x=0.05，形成位置突变，加剧 IK 抖动。
    修复：
      ① ik_solve 增加 current_angles 参数，以当前关节角作为 rest_poses，
           引导 IK 优先找"距当前构型最近"的解 → 构型连续，不乱跳。
      ② rest 做软更新（0.98*rest + 0.02*new）防止长时间漂移。
      ③ PB_START_POS 改为 [0.45,0.45,0]，置于工作空间中央。
      ④ MAX_JOINT_JUMP 从 0.5rad(28.6°) 提升到 1.2rad(68.8°)，
           允许正常的快速运动通过。

  跟随灵敏度
      PB_SCALE   : 0.8 → 2.0（手移动映射放大，手稍微动机器人也能明显跟随）
      PB_DEAD_ZONE: 0.004m → 0.002m（死区减半，更灵敏）
      MAX_DELTA_M : 0.05m → 0.08m（跳变门限放宽，减少误丢帧）
"""

import sys, os, threading, time
from collections import deque

import numpy as np
import cv2
import mediapipe as mp
import pyrealsense2 as rs
import pybullet as p
import pybullet_data as pb_data
from PIL import Image, ImageDraw, ImageFont

# ── 路径：按实际情况修改 ────────────────────────────────────────────────────
sys.path.append(r'D:/bishe_2026_04_07/my_sim')
import demo2.panda_sim_grasp as panda_sim

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ★ 静态配置
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL_PATH = r"D:\bishe_2026_04_07\hdj\pose_task\gesture_recognizer.task"

RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

ROBOT_HAND   = "Right"
GRIPPER_HAND = "Left"

# ── 跟随参数 ────────────────────────────────────────────────
PB_SCALE       = 2.0          # ★ v4 提高：手移动幅度放大比（原0.8太小，手稍微动机器人几乎不动）
PB_DEAD_ZONE   = 0.002        # ★ v4 降低：死区（原0.004m=4mm过大，改为2mm）
PB_SMOOTH_WIN  = 3            # 滑动平均帧数
MAX_DELTA_M    = 0.08         # ★ v4 放大：帧间最大允许位移（原0.05m偶尔误触发，改为0.08m）
# ★ v4 核心修复：MAX_JOINT_JUMP 从 0.5rad(28.6°) 提升到 1.2rad(68.8°)
#   但更重要的是：修复 rest_poses，让 IK 不再乱跳（见下方 ik_solve 修改）
MAX_JOINT_JUMP = 1.2          # IK 关节角最大单帧变化（rad）

# ── EMA 平滑系数（Fix-7）────────────────────────────────────
EMA_ALPHA = 0.4               # 越小越平滑，越大响应越快

# ── PyBullet Y轴朝上 坐标系下的工作空间（单位 m） ──────────
# Y轴朝上时：x=前后，y=高度，z=左右
# ★ v4 修复：原 PB_START_POS=[-0.5,0.5,0]，x=-0.5 在工作空间 x=(0.05,0.85) 之外！
#   每次 tracker 输出都被 clamp 到 x=0.05，造成 IK 目标位置突变 → 关节角跳变
PB_START_POS = [0.45, 0.45, 0.0]   # ★ 改为工作空间中央偏前位置

PB_WORKSPACE = {
    "x": ( 0.05, 0.85),   # 前后
    "y": ( 0.05, 0.80),   # 高度
    "z": (-0.50, 0.50),   # 左右
}

# ── Fix-2 (增强): 相机坐标系 → PyBullet Y轴朝上坐标系 ───────
#
# 相机坐标：x=图像右(=用户左!), y=图像下, z=深度(朝向场景)
# PyBullet Y轴朝上：x=前(深度方向), y=上, z=右
#
# ★ Issue-1/3 关键修复：cam_x 必须取反！
#   原因：D435 相机正对用户，图像中 x 增大 = 画面向右 = 用户的"左手方向"。
#         用户把右手往右移 → cam_x【减小】→ 若不取反则机器人往左走（镜像错误）。
#         取反后：用户右移 → -cam_x 增大 → pb_z 增大 → 机器人向右 ✓
#
T_CAM2PB = np.array([
    [ 0.0,  0.0,  1.0],   # cam_z(深度/前)   → pb_x(前)
    [ 0.0, -1.0,  0.0],   # -cam_y(下→上)    → pb_y(上)
    [-1.0,  0.0,  0.0],   # ★ -cam_x(镜像修正) → pb_z(右)
], dtype=float)

# IK 末端目标姿态（手爪朝下，适合 Y轴朝上场景）
# PB_END_ORI_EULER = [0, -np.pi / 2, 0]
PB_END_ORI_EULER = [np.pi / 2, 0,  0]

# 防抖帧数
GESTURE_CONFIRM_FRAMES = 3

# IK 电机参数
# ★ Issue-2 优化：IK_KP 从 0.3 提升到 0.5（增益太低是初始化/运动迟缓振荡的原因之一）
IK_KP        = 0.5    # 位置增益（适当提高，减少过冲同时加快收敛）
IK_KD        = 1.0    # 速度增益
IK_MAX_FORCE = 87.0   # N（Panda 关节额定力矩）

# 夹爪电机参数
FINGER_FORCE = 20.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  字体 / 中文渲染
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _load_font(size: int):
    import platform
    candidates = (
        ["C:/Windows/Fonts/msyh.ttc",
         "C:/Windows/Fonts/simhei.ttf",
         "C:/Windows/Fonts/simsun.ttc"]
        if platform.system() == "Windows" else
        ["/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
         "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()

FONT_NORMAL = _load_font(20)
FONT_SMALL  = _load_font(16)
FONT_LARGE  = _load_font(24)


def put_cn_lines_bgr(img_bgr, lines, start_x=15, start_y=10, line_h=26):
    rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for i, (txt, color_bgr) in enumerate(lines):
        draw.text((start_x, start_y + i * line_h), txt,
                  font=FONT_NORMAL,
                  fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  手部骨架与手势常量
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THUMB         = [0,1,2,3,4]
INDEX_FINGER  = [0,5,6,7,8]
MIDDLE_FINGER = [0,9,10,11,12]
RING_FINGER   = [0,13,14,15,16]
PINKY         = [0,17,18,19,20]
PALM          = [0,5,9,13,17,0]
FINGERS       = [THUMB, INDEX_FINGER, MIDDLE_FINGER, RING_FINGER, PINKY]

FINGER_COLORS_BGR = [(255,128,0),(0,255,0),(255,0,255),(255,255,0),(0,180,255)]

HAND_COLORS_BGR = {"Left":(255,100,100), "Right":(100,100,255)}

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

GESTURE_COLORS_BGR = {
    "None":        (120,120,120),
    "Closed_Fist": (  0, 80,220),
    "Open_Palm":   (  0,200, 80),
    "Pointing_Up": ( 30,200,200),
    "Thumb_Down":  (  0, 50,200),
    "Thumb_Up":    (  0,180,255),
    "Victory":     (200,  0,200),
    "ILoveYou":    (200, 80,255),
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  线程间共享状态
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SharedData:
    def __init__(self):
        self.lock          = threading.Lock()
        self.running       = True
        self.gesture_right = "None"
        self.gesture_left  = "None"
        # 末端目标位置（m，PyBullet Y轴朝上基坐标），None=无更新
        self.target_ee_pos: np.ndarray | None = None
        # 夹爪目标开度（m）
        self.finger_target: float = 0.04
        # 反馈：仿真线程写入实际末端位置供 HUD 显示
        self.actual_ee_pos: np.ndarray | None = None
        # 深度内参
        self.depth_intrin  = None
        # 暂停跟随
        self.paused        = False

shared = SharedData()


class LatestFrame:
    def __init__(self):
        self._lock  = threading.Lock()
        self._frame = None
    def put(self, color_bgr, depth_frame, ts_ms):
        with self._lock:
            self._frame = (color_bgr, depth_frame, ts_ms)
    def get(self):
        with self._lock:
            f, self._frame = self._frame, None
            return f

latest_frame = LatestFrame()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  增量追踪（Fix-3 过滤 + Fix-7 EMA）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class IncrementalTracker:
    def __init__(self):
        self._prev_wrist: np.ndarray | None = None
        self._smooth_buf = deque(maxlen=PB_SMOOTH_WIN)
        self._current_pos = np.array(PB_START_POS, dtype=float)
        self._ema_pos: np.ndarray | None = None   # EMA 输出

    def reset(self):
        self._prev_wrist = None
        self._smooth_buf.clear()
        self._ema_pos = None

    def update(self, wrist_3d: np.ndarray):
        """
        返回 (ema_target_pos, delta_cam_mm, delta_pb_mm)
        或   (None, None, None) 若死区/首帧/跳变/无效
        """
        if self._prev_wrist is None:
            self._prev_wrist = wrist_3d.copy()
            return None, None, None

        delta_cam_raw = wrist_3d - self._prev_wrist

        # ── Fix-3：跳变过滤 ──────────────────────────────
        if np.linalg.norm(delta_cam_raw) > MAX_DELTA_M:
            print(f"[Tracker] 深度跳变过滤: |Δ|={np.linalg.norm(delta_cam_raw)*1000:.1f}mm > "
                  f"{MAX_DELTA_M*1000:.0f}mm，本帧丢弃")
            # 更新参考点（防止下帧继续跳），但不产生输出
            self._prev_wrist = wrist_3d.copy()
            self._smooth_buf.clear()
            return None, None, None

        # ── 滑动平均 ──────────────────────────────────────
        self._smooth_buf.append(delta_cam_raw)
        delta_cam = np.mean(self._smooth_buf, axis=0)

        # ── 死区 ──────────────────────────────────────────
        if np.linalg.norm(delta_cam) < PB_DEAD_ZONE:
            return None, None, None

        delta_pb = T_CAM2PB @ delta_cam * PB_SCALE
        new_pos  = self._current_pos + delta_pb

        # Workspace clamp
        new_pos[0] = max(PB_WORKSPACE["x"][0], min(PB_WORKSPACE["x"][1], new_pos[0]))
        new_pos[1] = max(PB_WORKSPACE["y"][0], min(PB_WORKSPACE["y"][1], new_pos[1]))
        new_pos[2] = max(PB_WORKSPACE["z"][0], min(PB_WORKSPACE["z"][1], new_pos[2]))

        self._current_pos = new_pos.copy()
        self._prev_wrist  = wrist_3d.copy()

        # ── Fix-7：EMA 低通滤波 ───────────────────────────
        if self._ema_pos is None:
            self._ema_pos = new_pos.copy()
        else:
            self._ema_pos = EMA_ALPHA * new_pos + (1 - EMA_ALPHA) * self._ema_pos

        return self._ema_pos.copy(), delta_cam * 1000.0, delta_pb * 1000.0

    @property
    def current_pos(self):
        return self._current_pos.copy()

    @current_pos.setter
    def current_pos(self, v):
        self._current_pos = np.array(v, dtype=float)
        self._ema_pos     = np.array(v, dtype=float)


tracker      = IncrementalTracker()
tracker_lock = threading.Lock()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MediaPipe 初始化
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PyBullet 关节工具（Fix-4/Fix-5）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def get_robot_id(panda_obj) -> int:
    """从 PandaSim 对象获取 PyBullet body ID"""
    for attr in ("pandaId", "panda", "robotId", "robot_id", "uid"):
        v = getattr(panda_obj, attr, None)
        if isinstance(v, int):
            return v
    for bid in range(p.getNumBodies()):
        info = p.getBodyInfo(bid)
        name = info[1].decode() if isinstance(info[1], bytes) else str(info[1])
        if any(k in name.lower() for k in ("panda", "robot", "franka", "ec", "arm")):
            return bid
    return 1   # fallback（0 通常是 plane）


def inspect_joints(robot_id: int):
    """
    Fix-4/Fix-5: 动态查找关节类型和末端 link。
    返回 (revolute_joint_indices, prismatic_joint_indices, ee_link_index)
    """
    n = p.getNumJoints(robot_id)
    revolute   = []
    prismatic  = []
    ee_names   = {"ee_link", "tool_link", "tcp_link", "ee", "tcp",
                  "panda_hand", "panda_hand_joint", "grasp_site"}

    print(f"\n[JointInspect] robot_id={robot_id}, 共 {n} 个关节:")
    for j in range(n):
        info      = p.getJointInfo(robot_id, j)
        jtype     = info[2]
        jname     = info[1].decode() if isinstance(info[1], bytes) else info[1]
        lname     = info[12].decode() if isinstance(info[12], bytes) else info[12]
        type_str  = {0:"REVOLUTE", 1:"PRISMATIC", 4:"FIXED"}.get(jtype, str(jtype))
        print(f"  joint[{j:2d}] type={type_str:10s}  joint_name={jname}  link_name={lname}")

        if jtype == p.JOINT_REVOLUTE:
            revolute.append(j)
        elif jtype == p.JOINT_PRISMATIC:
            prismatic.append(j)

    # 末端 link：优先找已知名称，否则取最后一个 revolute 的子 link
    ee_link = revolute[-1] if revolute else n - 1
    for j in range(n):
        info  = p.getJointInfo(robot_id, j)
        lname = info[12].decode() if isinstance(info[12], bytes) else info[12]
        if lname.lower().strip() in ee_names:
            ee_link = j
            print(f"[JointInspect] 找到末端 link: joint[{j}] link_name={lname}")
            break

    print(f"[JointInspect] revolute  joints = {revolute}")
    print(f"[JointInspect] prismatic joints = {prismatic}")
    print(f"[JointInspect] EE link index    = {ee_link}\n")
    return revolute, prismatic, ee_link


def make_ik_limits(revolute_joints: list, robot_id: int):
    """
    根据实际 revolute 关节列表从 URDF 中读取关节限位。
    不再硬编码7关节 Panda。
    """
    lower, upper, ranges, rest = [], [], [], []
    for j in revolute_joints:
        info = p.getJointInfo(robot_id, j)
        lo   = info[8]   # lowerLimit
        hi   = info[9]   # upperLimit
        # 部分 URDF 的 fixed joint 限位为 (0,0)，此时用 (-π, π)
        if abs(hi - lo) < 1e-4:
            lo, hi = -np.pi, np.pi
        lower.append(lo)
        upper.append(hi)
        ranges.append(hi - lo)
        rest.append(0.0)
    return lower, upper, ranges, rest


def ik_solve(robot_id: int, ee_idx: int, target_pos: list, target_orn,
             lower, upper, ranges, rest,
             current_angles=None) -> list:
    """
    Damped LS IK，返回与 revolute_joints 等长的关节角列表。

    ★ v4 核心修复：current_angles 参数
    ─────────────────────────────────────────────────────────
    PyBullet calculateInverseKinematics 存在"多解问题"：
      同一个末端 XYZ 目标可被"肘朝上"/"肘朝下"等多种关节构型同时满足。
      IK 靠 restPoses 引导选哪个解——原代码 rest=[0,0,...] 与实际位形差很远，
      导致 IK 每帧在不同构型间乱跳（75°），末端坐标却几乎不动。

    解决方案：传入当前关节角 current_angles 作为 restPoses，
      引导 IK 优先找"距离当前构型最近"的解，实现构型连续性。
    ─────────────────────────────────────────────────────────
    """
    rest_for_ik = current_angles if current_angles is not None else rest
    joint_poses = p.calculateInverseKinematics(
        robot_id, ee_idx,
        target_pos, target_orn,
        lowerLimits        = lower,
        upperLimits        = upper,
        jointRanges        = ranges,
        restPoses          = rest_for_ik,   # ★ 用当前角度而非全零引导求解
        maxNumIterations   = 200,           # ★ 增加迭代次数提高精度
        residualThreshold  = 1e-5,
    )
    return list(joint_poses[:len(lower)])


def apply_arm_targets(robot_id: int, revolute_joints: list, joint_angles: list):
    """Fix-1: 只驱动手臂的 revolute 关节，不触碰夹爪"""
    for j, angle in zip(revolute_joints, joint_angles):
        p.setJointMotorControl2(
            robot_id, j,
            p.POSITION_CONTROL,
            targetPosition = angle,
            positionGain   = IK_KP,
            velocityGain   = IK_KD,
            force          = IK_MAX_FORCE,
        )


def apply_finger_targets(robot_id: int, prismatic_joints: list, finger_target: float):
    """Fix-1: 只驱动夹爪的 prismatic 关节"""
    for j in prismatic_joints:
        p.setJointMotorControl2(
            robot_id, j,
            p.POSITION_CONTROL,
            targetPosition = finger_target,
            positionGain   = 0.5,
            velocityGain   = 1.0,
            force          = FINGER_FORCE,
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RealSense 工具
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def get_depth_at_pixel(depth_frame, x, y, radius=2) -> float:
    w, h = depth_frame.get_width(), depth_frame.get_height()
    x1, x2 = max(0,x-radius), min(w-1,x+radius)
    y1, y2 = max(0,y-radius), min(h-1,y+radius)
    depths  = [depth_frame.get_distance(px,py)
               for py in range(y1,y2+1) for px in range(x1,x2+1)
               if depth_frame.get_distance(px,py) > 0]
    return float(np.mean(depths)) if depths else 0.0


def pixel_to_3d(depth_frame, intrin, lx_norm, ly_norm, radius=2):
    x_px  = int(np.clip(lx_norm * intrin.width,  0, intrin.width  - 1))
    y_px  = int(np.clip(ly_norm * intrin.height, 0, intrin.height - 1))
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0:
        return None
    return np.array(rs.rs2_deproject_pixel_to_point(intrin, [x_px,y_px], depth))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  绘图函数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def draw_hand_skeleton(img, lms, h, w):
    pts = {i:(int(lm.x*w),int(lm.y*h)) for i,lm in enumerate(lms)}
    for i in range(len(PALM)-1):
        p1,p2 = PALM[i],PALM[i+1]
        if p1 in pts and p2 in pts:
            cv2.line(img,pts[p1],pts[p2],(180,180,180),2)
    for fp,fc in zip(FINGERS,FINGER_COLORS_BGR):
        for i in range(len(fp)-1):
            p1,p2 = fp[i],fp[i+1]
            if p1 in pts and p2 in pts:
                cv2.line(img,pts[p1],pts[p2],fc,3)
    for i,(x,y) in pts.items():
        r = 8 if i in [4,8,12,16,20] else 5
        cv2.circle(img,(x,y),r,(255,255,255),-1)
        cv2.circle(img,(x,y),r,(60,60,60),1)
    if 0 in pts:
        cv2.circle(img,pts[0],11,(0,255,255),2)
        cv2.circle(img,pts[0],4, (0,255,255),-1)
    return pts


def get_bbox(pts, w, h, pad=18):
    xs=[v[0] for v in pts.values()]; ys=[v[1] for v in pts.values()]
    return max(0,min(xs)-pad),max(0,min(ys)-pad),min(w,max(xs)+pad),min(h,max(ys)+pad)


def draw_rounded_rect(img,x1,y1,x2,y2,color,r=12,t=2):
    cv2.line(img,(x1+r,y1),(x2-r,y1),color,t)
    cv2.line(img,(x1+r,y2),(x2-r,y2),color,t)
    cv2.line(img,(x1,y1+r),(x1,y2-r),color,t)
    cv2.line(img,(x2,y1+r),(x2,y2-r),color,t)
    cv2.ellipse(img,(x1+r,y1+r),(r,r),180,0,90,color,t)
    cv2.ellipse(img,(x2-r,y1+r),(r,r),270,0,90,color,t)
    cv2.ellipse(img,(x1+r,y2-r),(r,r), 90,0,90,color,t)
    cv2.ellipse(img,(x2-r,y2-r),(r,r),  0,0,90,color,t)


def draw_gesture_box(img,x1,y1,x2,g_name,score,hand_label,role):
    zh,_ = GESTURE_DISPLAY.get(g_name,(g_name,""))
    line1 = f"{hand_label}[{role}]  {zh}  ({g_name})"
    line2 = f"conf: {score:.2f}"
    gc    = GESTURE_COLORS_BGR.get(g_name,(200,200,200))
    bh,bw = 44, max(len(line1)*12,260)
    lx,ly = max(0,x1), max(bh+4,y1-4)
    ov = img.copy()
    cv2.rectangle(ov,(lx,ly-bh),(lx+bw,ly),gc,-1)
    cv2.addWeighted(ov,0.55,img,0.45,0,img)
    rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d   = ImageDraw.Draw(pil)
    d.text((lx+6,ly-bh+4),line1,font=FONT_NORMAL,fill=(255,255,255))
    d.text((lx+6,ly-18),  line2,font=FONT_SMALL, fill=(200,255,200))
    img[:] = cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)


def draw_info_panel(img, right_info, left_info):
    h_img,w_img,_ = img.shape
    px = w_img - 310
    ov = img.copy()
    cv2.rectangle(ov,(px-8,10),(w_img-10,h_img-10),(20,20,20),-1)
    cv2.addWeighted(ov,0.45,img,0.55,0,img)

    lines = [("[ 手势控制面板 ]",(180,220,255))]

    if right_info:
        rg,rc,rw,rd = (right_info["gesture"],right_info["conf"],
                       right_info["wrist3d"],right_info["depth"])
        zh,_ = GESTURE_DISPLAY.get(rg,(rg,""))
        lines += [
            ("── 右手（跟随机械臂）──",     (100,180,255)),
            (f"手势: {zh} ({rg})",            GESTURE_COLORS_BGR.get(rg,(200,200,200))),
            (f"置信度: {rc:.2f}",             (200,255,200)),
        ]
        if rw is not None:
            lines.append((f"腕3D: ({rw[0]*1e3:.0f},{rw[1]*1e3:.0f},{rw[2]*1e3:.0f})mm",
                          (0,255,200)))
        if rd > 0:
            lines.append((f"深度: {rd:.3f}m", (100,255,200)))
        with shared.lock:
            tgt = shared.target_ee_pos
            act = shared.actual_ee_pos
        if tgt is not None:
            lines.append((f"目标EE: ({tgt[0]*1e3:.0f},{tgt[1]*1e3:.0f},{tgt[2]*1e3:.0f})mm",
                          (0,255,255)))
        if act is not None:
            lines.append((f"实际EE: ({act[0]*1e3:.0f},{act[1]*1e3:.0f},{act[2]*1e3:.0f})mm",
                          (100,220,255)))
    else:
        lines.append(("── 右手：未检测到 ──",(100,100,180)))

    if left_info:
        lg,lc,ld = left_info["gesture"],left_info["conf"],left_info["depth"]
        zh,_ = GESTURE_DISPLAY.get(lg,(lg,""))
        hint = ("→ 夹爪闭合" if lg=="Closed_Fist"
                else "→ 夹爪张开" if lg=="Open_Palm" else "")
        lines += [
            ("── 左手（夹爪）──",           (255,160,80)),
            (f"手势: {zh} ({lg})",            GESTURE_COLORS_BGR.get(lg,(200,200,200))),
            (f"置信度: {lc:.2f}",             (200,255,200)),
        ]
        if hint:
            lines.append((hint,(0,220,255)))
        if ld > 0:
            lines.append((f"深度: {ld:.3f}m",(200,200,100)))
    else:
        lines.append(("── 左手：未检测到 ──",(180,100,100)))

    return put_cn_lines_bgr(img, lines, start_x=px, start_y=14, line_h=26)


def draw_hud(img, paused):
    with shared.lock:
        g_r = shared.gesture_right
        g_l = shared.gesture_left
        ft  = shared.finger_target
    lines = [
        (f"状态: {'【暂停】' if paused else '跟随中'}",
         (0,165,255) if paused else (0,255,80)),
        (f"右手手势: {g_r}",          (100,180,255)),
        (f"左手手势: {g_l}",          (255,160,80)),
        (f"夹爪: {'闭合' if ft<=0.01 else '张开'}({ft:.2f}m)", (0,200,160)),
        (f"SCALE={PB_SCALE:.1f}  死区={PB_DEAD_ZONE*1e3:.0f}mm  "
         f"跳变门限={MAX_DELTA_M*1e3:.0f}mm",   (160,200,160)),
        ("r:重置参考点  p:暂停  d:深度图  q:退出", (160,160,160)),
    ]
    return put_cn_lines_bgr(img, lines, start_x=12, start_y=8, line_h=26)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Thread-1：RealSense 采集
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def realsense_capture_thread():
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, RS_WIDTH, RS_HEIGHT, rs.format.z16,  RS_FPS)
    config.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    profile = pipeline.start(config)
    align   = rs.align(rs.stream.color)

    # ★ Issue-3 关键修复：必须使用【彩色流内参】做反投影！
    #
    #   rs.align(rs.stream.color) 将深度帧对齐到彩色帧后，
    #   对齐后的深度帧像素坐标系 = 彩色帧坐标系。
    #   若仍用 depth stream 内参（原代码错误），
    #   rs2_deproject_pixel_to_point 会按深度传感器的焦距/主点计算，
    #   导致 3D 坐标错误，手腕位置完全偏移，跟随失效。
    #
    intrin  = (profile.get_stream(rs.stream.color)
               .as_video_stream_profile().get_intrinsics())
    with shared.lock:
        shared.depth_intrin = intrin
    ts_ms = 0
    print("[Thread-1] RealSense 采集线程启动")
    try:
        while shared.running:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                continue
            al = align.process(frames)
            df = al.get_depth_frame()
            cf = al.get_color_frame()
            if not df or not cf:
                continue
            # ★ 优化：使用硬件时间戳替代手动累加，避免 MediaPipe VIDEO 模式时间戳漂移
            ts_ms = int(cf.get_timestamp())
            latest_frame.put(np.asanyarray(cf.get_data()), df, ts_ms)
    finally:
        pipeline.stop()
        print("[Thread-1] 退出")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Thread-2：视觉检测 + 可视化
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def vision_thread_func():
    show_depth   = True
    left_buf     = deque(maxlen=GESTURE_CONFIRM_FRAMES)

    print("[Thread-2] 视觉检测线程启动")
    print("  窗口 1: Hand Gesture Recognition")
    print("  窗口 2: Depth Stream  (d 切换)")

    try:
        while shared.running:
            with shared.lock:
                intrin = shared.depth_intrin
            if intrin is None:
                time.sleep(0.01)
                continue

            frame = latest_frame.get()
            if frame is None:
                time.sleep(0.005)
                continue

            color_bgr, depth_frame, ts_ms = frame
            display = color_bgr.copy()
            h_img, w_img, _ = display.shape

            # ── MediaPipe 推理 ──────────────────────────────
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
            mp_img    = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_rgb)
            result    = recognizer.recognize_for_video(mp_img, ts_ms)

            right_info = None
            left_info  = None

            for idx in range(len(result.hand_landmarks)):
                hand_lm    = result.hand_landmarks[idx]
                handedness = result.handedness[idx]
                gestures   = result.gestures[idx] if result.gestures else []

                hand_label = handedness[0].display_name
                role       = "机械臂" if hand_label == ROBOT_HAND else "夹爪"

                pts = draw_hand_skeleton(display, hand_lm, h_img, w_img)
                x1,y1,x2,y2 = get_bbox(pts, w_img, h_img)
                draw_rounded_rect(display,x1,y1,x2,y2,
                                  HAND_COLORS_BGR.get(hand_label,(200,200,200)))

                g_name = gestures[0].category_name if gestures else "None"
                g_conf = gestures[0].score         if gestures else 0.0
                draw_gesture_box(display,x1,y1,x2,g_name,g_conf,hand_label,role)

                lm0    = hand_lm[0]
                w3d    = pixel_to_3d(depth_frame, intrin, lm0.x, lm0.y)
                wx_px  = int(np.clip(lm0.x*depth_frame.get_width(), 0,
                                     depth_frame.get_width()-1))
                wy_px  = int(np.clip(lm0.y*depth_frame.get_height(), 0,
                                     depth_frame.get_height()-1))
                depth_m = depth_frame.get_distance(wx_px, wy_px)

                # ── 右手 → 末端位置 ──────────────────────────
                if hand_label == ROBOT_HAND:
                    right_info = dict(gesture=g_name,conf=g_conf,
                                      wrist3d=w3d,depth=depth_m)
                    with shared.lock:
                        shared.gesture_right = g_name
                        _paused = shared.paused

                    if not _paused and w3d is not None:
                        with tracker_lock:
                            new_pos, dc, dp = tracker.update(w3d)
                        if new_pos is not None:
                            with shared.lock:
                                shared.target_ee_pos = new_pos
                            print(f"[Δ] cam(mm)=({dc[0]:+.1f},{dc[1]:+.1f},{dc[2]:+.1f})"
                                  f"  pb(mm)=({dp[0]:+.1f},{dp[1]:+.1f},{dp[2]:+.1f})")
                    else:
                        if w3d is not None:
                            with tracker_lock:
                                tracker.reset()

                # ── 左手 → 夹爪（防抖）──────────────────────
                elif hand_label == GRIPPER_HAND:
                    left_info = dict(gesture=g_name,conf=g_conf,
                                     wrist3d=w3d,depth=depth_m)
                    with shared.lock:
                        shared.gesture_left = g_name

                    left_buf.append(g_name if g_name in {"Closed_Fist","Open_Palm"}
                                    else None)
                    if (len(left_buf) == GESTURE_CONFIRM_FRAMES
                            and len(set(left_buf)) == 1
                            and left_buf[0] is not None):
                        ft = 0.0 if left_buf[0] == "Closed_Fist" else 0.04
                        with shared.lock:
                            shared.finger_target = ft
                        print(f"[夹爪] {left_buf[0]} → finger_target={ft}")

            with shared.lock:
                _paused = shared.paused

            display = draw_info_panel(display, right_info, left_info)
            display = draw_hud(display, _paused)
            cv2.imshow("Hand Gesture Recognition", display)

            if show_depth:
                d_arr = np.asanyarray(depth_frame.get_data())
                cv2.imshow("Depth Stream",
                           cv2.applyColorMap(cv2.convertScaleAbs(d_arr, alpha=0.03),
                                             cv2.COLORMAP_JET))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                with shared.lock:
                    shared.running = False
                break
            elif key == ord('d'):
                show_depth = not show_depth
                if not show_depth:
                    cv2.destroyWindow("Depth Stream")
            elif key == ord('r'):
                with tracker_lock:
                    tracker.reset()
                print("[视觉] 参考点已重置")
            elif key == ord('p'):
                with shared.lock:
                    shared.paused = not shared.paused
                    st = "暂停" if shared.paused else "恢复"
                with tracker_lock:
                    tracker.reset()
                print(f"[视觉] 跟随已{st}")

    finally:
        cv2.destroyAllWindows()
        recognizer.close()
        print("[Thread-2] 退出")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Thread-3：PyBullet 仿真（Fix-1/Fix-2 核心修复）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def simulation_thread_func():
    # ── Fix-2: 完全参照 test2.py 的初始化 ────────────────────
    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP, 1)   # ★ Y轴朝上
    p.setAdditionalSearchPath(pb_data.getDataPath())
    p.setGravity(0, -9.8, 0)                                  # ★ 重力朝-Y

    # ★ Issue-1 修复：将 PyBullet 调试视角调整为与真实 D435 相机方向一致
    #   原来 yaw=45 是斜 45° 鸟瞰，坐标轴看起来"斜着"很别扭。
    #   yaw=0  → PyBullet 摄像机从 +X 轴方向朝向原点，
    #             此时画面中：Z 轴(蓝)=向右，Y 轴(绿)=向上，X 轴(红)=朝向屏幕内（深度方向）
    #             与真实相机视角（面对机械臂）完全吻合。
    p.resetDebugVisualizerCamera(
        cameraDistance       = 1.5,
        cameraYaw            = 0,        # ★ 从45改为0：正面视角，与真实相机方向一致
        cameraPitch          = -20,
        cameraTargetPosition = [0.3, 0.3, 0],
    )

    # ── 直接调用 panda_sim_grasp.PandaSim（来自 test2.py）──
    panda    = panda_sim.PandaSim(p, [0, 0, 0])
    robot_id = get_robot_id(panda)
    print(f"[Thread-3] PandaSim 初始化完成，robot_id={robot_id}")

    # ── Fix-4/Fix-5: 动态查找关节 ────────────────────────────
    revolute_joints, prismatic_joints, ee_link = inspect_joints(robot_id)

    if not revolute_joints:
        print("[Thread-3] 错误：未找到任何 REVOLUTE 关节！")
        return

    lower, upper, ranges, rest = make_ik_limits(revolute_joints, robot_id)
    end_orn = p.getQuaternionFromEuler(PB_END_ORI_EULER)

    # 上一帧的关节角（用于 Fix-6 跳变检测 & ★v4 IK rest_poses）
    prev_joint_angles = list(rest)

    # ── 把机械臂移到起始位置（warm-up） ──────────────────────
    # 首次 IK 用 rest=全零求解，得到 init_angles
    init_angles = ik_solve(robot_id, ee_link, PB_START_POS, end_orn,
                           lower, upper, ranges, rest,
                           current_angles=rest)   # 初次用零引导

    # ★ v4 核心修复：用 resetJointState 瞬间传送关节到目标角度，彻底消除初始化晃动
    print("[Thread-3] 正在初始化机械臂位置（使用 resetJointState 零振荡传送）...")
    for j, angle in zip(revolute_joints, init_angles):
        p.resetJointState(robot_id, j, angle)
    for j in prismatic_joints:
        p.resetJointState(robot_id, j, 0.04)
    # 力控保持 + 稳定帧
    for _ in range(60):
        apply_arm_targets(robot_id, revolute_joints, init_angles)
        apply_finger_targets(robot_id, prismatic_joints, 0.04)
        p.stepSimulation()
        time.sleep(1.0 / 240.0)

    # ★ v4：初始化后立即更新 prev_joint_angles = init_angles（而非保持全零）
    #   这样后续 IK 的 rest_poses = 实际位形，不会乱跳构型
    prev_joint_angles = list(init_angles)
    rest = list(init_angles)   # 同步更新 rest 作为长期参考

    with tracker_lock:
        tracker.current_pos = PB_START_POS

    # ── Debug text ────────────────────────────────────────────
    txt_arm_id = p.addUserDebugText("EE: init",          [0,0.5,0.1],[1,1,0],  1.2)
    txt_grp_id = p.addUserDebugText("Gripper: OPEN",     [0,0.4,0.1],[0.3,1,0.3],1.2)

    # ★ Issue-1 追加：绘制面向摄像头的坐标轴说明文字
    #   在场景中标注各轴方向，帮助用户直观对应真实相机坐标
    p.addUserDebugText("← Z(用户左右)", [0, 0.1, 0.4], [0.3, 0.6, 1.0], 0.9)
    p.addUserDebugText("↑ Y(上下)",     [0, 0.7, 0.0], [0.3, 1.0, 0.3], 0.9)
    p.addUserDebugText("X(深度/前后)→", [0.5, 0.1, 0], [1.0, 0.4, 0.3], 0.9)

    prev_ee_for_trail = list(PB_START_POS)

    print("[Thread-3] 仿真线程启动（Fix-1/2/3/4/5/6/7 已全部应用）")
    step_count = 0

    try:
        while shared.running:
            with shared.lock:
                target_pos  = shared.target_ee_pos
                ft          = shared.finger_target
                g_r         = shared.gesture_right
                g_l         = shared.gesture_left

            # ── Fix-1: 手臂 IK 驱动（独立，不调用 panda.step()）
            if target_pos is not None:
                # ★ v4 核心修复：传入 prev_joint_angles 作为 rest_poses
                #   IK 会优先找"距当前构型最近"的解，避免肘关节上下翻转
                new_angles = ik_solve(robot_id, ee_link,
                                      target_pos.tolist(), end_orn,
                                      lower, upper, ranges, rest,
                                      current_angles=prev_joint_angles)

                # Fix-6: 关节角跳变检测（阈值已从0.5提升到1.2rad）
                max_jump = max(abs(a - b) for a, b
                               in zip(new_angles, prev_joint_angles))
                if max_jump > MAX_JOINT_JUMP:
                    print(f"[IK] 关节角跳变过滤: max_jump={np.degrees(max_jump):.1f}° > "
                          f"{np.degrees(MAX_JOINT_JUMP):.1f}°，丢弃本帧")
                else:
                    apply_arm_targets(robot_id, revolute_joints, new_angles)
                    prev_joint_angles = list(new_angles)
                    # ★ v4：软更新 rest（让参考构型缓慢跟随实际，防止长时间漂移）
                    rest = [0.98 * r + 0.02 * a
                            for r, a in zip(rest, new_angles)]

                    # 轨迹线（每5帧画一段）
                    if step_count % 5 == 0:
                        p.addUserDebugLine(prev_ee_for_trail,
                                           target_pos.tolist(),
                                           [0.2,0.8,1.0], 1.5, 3.0)
                        prev_ee_for_trail = target_pos.tolist()

                # 读取实际末端位置
                ee_state = p.getLinkState(robot_id, ee_link)
                actual   = np.array(ee_state[0])
                with shared.lock:
                    shared.actual_ee_pos = actual

            # ── Fix-1: 夹爪独立驱动（直接写 prismatic，不走 panda.step()）
            apply_finger_targets(robot_id, prismatic_joints, ft)

            # ── Fix-1: 只做物理步进，不调用 panda.step() ──────
            p.stepSimulation()

            # 每10帧更新场景文字
            if step_count % 10 == 0:
                with shared.lock:
                    act = shared.actual_ee_pos
                arm_str = (f"R:{g_r}\nEE:({act[0]*1e3:.0f},"
                           f"{act[1]*1e3:.0f},{act[2]*1e3:.0f})mm"
                           if act is not None else f"R:{g_r}\nEE:init")
                p.addUserDebugText(arm_str,[0,0.5,0.1],[1,1,0],1.2,
                                   replaceItemUniqueId=txt_arm_id)
                grp_str = f"L:{g_l}\n{'CLOSE' if ft<=0.01 else 'OPEN'}({ft:.2f}m)"
                grp_clr = [1,0.3,0] if ft<=0.01 else [0.3,1,0]
                p.addUserDebugText(grp_str,[0,0.4,0.1],grp_clr,1.2,
                                   replaceItemUniqueId=txt_grp_id)

            step_count += 1
            time.sleep(1.0 / 240.0)

    except Exception as e:
        import traceback
        print(f"[Thread-3] 异常: {e}")
        traceback.print_exc()
    finally:
        p.disconnect()
        print("[Thread-3] PyBullet 已断开")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  主程序
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if __name__ == "__main__":
    print("\n" + "="*65)
    print("  手势示教 PyBullet 机械臂  v2（消抖修复版）")
    print("  窗口 1 : Hand Gesture Recognition")
    print("  窗口 2 : Depth Stream               (d 切换)")
    print("  窗口 3 : PyBullet GUI")
    print()
    print("  双手分工：")
    print("    右手  → 机械臂末端位置跟随")
    print("    左手  → 夹爪（握拳=闭合 / 张开=打开）")
    print()
    print("  修复：Fix-1 panda.step()冲突 | Fix-2 坐标系 |")
    print("        Fix-3 深度跳变过滤 | Fix-6 IK跳变过滤")
    print()
    print("  键盘：q退出  p暂停  r重置参考点  d切换深度图")
    print("="*65 + "\n")

    t1 = threading.Thread(target=realsense_capture_thread,
                          name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=vision_thread_func,
                          name="T2-Vision",    daemon=True)
    t3 = threading.Thread(target=simulation_thread_func,
                          name="T3-PyBullet",  daemon=True)

    t1.start()
    t2.start()
    t3.start()

    try:
        while shared.running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C，通知各线程退出...")
        with shared.lock:
            shared.running = False

    t1.join(timeout=5)
    t2.join(timeout=5)
    t3.join(timeout=5)
    print("[Main] 程序已安全退出。")