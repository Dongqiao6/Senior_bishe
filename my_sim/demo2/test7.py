"""
gesture_dmp_teleop.py
==============================
结合 MediaPipe 视觉跟随与 DMP（动态运动基元）算法的人机交互(HRI)完整演示脚本。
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

# ★ 导入你提供的 DMP 类 (确保 dmp.py 在同一目录)
try:
    from dmp import MyDmp
except ImportError:
    print("错误: 找不到 dmp.py 文件，请将其放在与本代码同级的目录中！")
    sys.exit(1)

# ── 路径：按实际情况修改 ────────────────────────────────────────────────────
sys.path.append(r'D:/bishe_2026_04_07/my_sim')
try:
    import demo2.panda_sim_grasp2 as panda_sim
except ImportError:
    print("警告: 无法导入 panda_sim_grasp，请检查 sys.path 路径是否正确。")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  静态配置
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL_PATH = r"D:\bishe_2026_04_07\hdj\pose_task\gesture_recognizer.task"

RS_WIDTH  = 1280
RS_HEIGHT = 720
RS_FPS    = 30

ROBOT_HAND   = "Right"
GRIPPER_HAND = "Left"

PB_SCALE       = 2.5
PB_DEAD_ZONE   = 0.001
PB_SMOOTH_WIN  = 2
MAX_DELTA_M    = 0.10
MAX_JOINT_JUMP = 1.5
EMA_ALPHA      = 0.6

PB_START_POS = [0.45, 0.45, 0.0]
PB_WORKSPACE = {
    "x": ( 0.05, 0.85),
    "y": ( 0.05, 0.80),
    "z": (-0.50, 0.50),
}

T_CAM2PB = np.array([
    [ 0.0,  0.0,  1.0], 
    [ 0.0, -1.0,  0.0], 
    [-1.0,  0.0,  0.0], 
], dtype=float)

PB_END_ORI_EULER = [np.pi / 2, 0,  0]
GESTURE_CONFIRM_FRAMES = 3

IK_KP        = 0.5
IK_KD        = 1.0
IK_MAX_FORCE = 87.0
FINGER_FORCE = 20.0

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  字体与手势绘制配置
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def _load_font(size: int):
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
    ]
    for path in candidates:
        if os.path.exists(path):
            try: return ImageFont.truetype(path, size)
            except: pass
    return ImageFont.load_default()

FONT_NORMAL = _load_font(20)
FONT_SMALL  = _load_font(16)
FONT_LARGE  = _load_font(24)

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
#  状态与共享内存
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class AppState:
    TELEOP = "跟随模式"
    RECORDING = "录制中"
    DMP_READY = "DMP已就绪"
    REPRODUCING = "DMP复现中"

class SharedData:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.gesture_right = "None"
        self.gesture_left = "None"
        self.target_ee_pos: np.ndarray | None = None
        self.finger_target: float = 0.04
        self.actual_ee_pos: np.ndarray | None = None
        self.depth_intrin = None
        self.paused = False
        
        # HRI 与 DMP 状态
        self.app_state = AppState.TELEOP
        self.recorded_traj = []
        self.recorded_finger_traj = []       # 与 recorded_traj 同步的夹爪开度记录
        self.dmp_generated_traj = []
        self.dmp_finger_traj = []            # 复现时对应的夹爪开度序列
        self.reproduce_idx = 0
        self.returning_to_init = False  # 复现前先回初始位姿
        self.sim_frame: np.ndarray | None = None  # PyBullet 渲染帧

shared = SharedData()

class LatestFrame:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
    def put(self, color_bgr, depth_frame, ts_ms):
        with self._lock: self._frame = (color_bgr, depth_frame, ts_ms)
    def get(self):
        with self._lock:
            f, self._frame = self._frame, None
            return f

latest_frame = LatestFrame()

class IncrementalTracker:
    def __init__(self):
        self._prev_wrist: np.ndarray | None = None
        self._smooth_buf = deque(maxlen=PB_SMOOTH_WIN)
        self._current_pos = np.array(PB_START_POS, dtype=float)
        self._ema_pos: np.ndarray | None = None

    def reset(self):
        self._prev_wrist = None
        self._smooth_buf.clear()
        self._ema_pos = None

    def update(self, wrist_3d: np.ndarray):
        if self._prev_wrist is None:
            self._prev_wrist = wrist_3d.copy()
            return None, None, None

        delta_cam_raw = wrist_3d - self._prev_wrist
        if np.linalg.norm(delta_cam_raw) > MAX_DELTA_M:
            self._prev_wrist = wrist_3d.copy()
            self._smooth_buf.clear()
            return None, None, None

        self._smooth_buf.append(delta_cam_raw)
        delta_cam = np.mean(self._smooth_buf, axis=0)

        if np.linalg.norm(delta_cam) < PB_DEAD_ZONE:
            return None, None, None

        delta_pb = T_CAM2PB @ delta_cam * PB_SCALE
        new_pos  = self._current_pos + delta_pb

        new_pos[0] = max(PB_WORKSPACE["x"][0], min(PB_WORKSPACE["x"][1], new_pos[0]))
        new_pos[1] = max(PB_WORKSPACE["y"][0], min(PB_WORKSPACE["y"][1], new_pos[1]))
        new_pos[2] = max(PB_WORKSPACE["z"][0], min(PB_WORKSPACE["z"][1], new_pos[2]))

        self._current_pos = new_pos.copy()
        self._prev_wrist  = wrist_3d.copy()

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

tracker = IncrementalTracker()
tracker_lock = threading.Lock()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MediaPipe 模型配置
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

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
#  PyBullet 与 工具函数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def get_robot_id(panda_obj) -> int:
    for attr in ("pandaId", "panda", "robotId", "robot_id", "uid"):
        v = getattr(panda_obj, attr, None)
        if isinstance(v, int): return v
    for bid in range(p.getNumBodies()):
        info = p.getBodyInfo(bid)
        name = info[1].decode() if isinstance(info[1], bytes) else str(info[1])
        if any(k in name.lower() for k in ("panda", "robot", "franka", "ec", "arm")):
            return bid
    return 1 

def inspect_joints(robot_id: int):
    n = p.getNumJoints(robot_id)
    revolute, prismatic = [], []
    ee_names = {"ee_link", "tool_link", "tcp_link", "ee", "tcp", "panda_hand", "panda_hand_joint", "grasp_site"}
    
    for j in range(n):
        info = p.getJointInfo(robot_id, j)
        jtype = info[2]
        if jtype == p.JOINT_REVOLUTE: revolute.append(j)
        elif jtype == p.JOINT_PRISMATIC: prismatic.append(j)

    ee_link = revolute[-1] if revolute else n - 1
    for j in range(n):
        info = p.getJointInfo(robot_id, j)
        lname = info[12].decode() if isinstance(info[12], bytes) else info[12]
        if lname.lower().strip() in ee_names:
            ee_link = j
            break
    return revolute, prismatic, ee_link

def make_ik_limits(revolute_joints: list, robot_id: int):
    lower, upper, ranges, rest = [], [], [], []
    for j in revolute_joints:
        info = p.getJointInfo(robot_id, j)
        lo, hi = info[8], info[9]
        if abs(hi - lo) < 1e-4: lo, hi = -np.pi, np.pi
        lower.append(lo)
        upper.append(hi)
        ranges.append(hi - lo)
        rest.append(0.0)
    return lower, upper, ranges, rest

def ik_solve(robot_id, ee_idx, target_pos, target_orn, lower, upper, ranges, rest, current_angles=None):
    rest_for_ik = current_angles if current_angles is not None else rest
    joint_poses = p.calculateInverseKinematics(
        robot_id, ee_idx, target_pos, target_orn,
        lowerLimits=lower, upperLimits=upper, jointRanges=ranges,
        restPoses=rest_for_ik, maxNumIterations=200, residualThreshold=1e-5
    )
    return list(joint_poses[:len(lower)])

def apply_arm_targets(robot_id, revolute_joints, joint_angles):
    for j, angle in zip(revolute_joints, joint_angles):
        p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL, targetPosition=angle, 
                                positionGain=IK_KP, velocityGain=IK_KD, force=IK_MAX_FORCE)

def apply_finger_targets(robot_id, prismatic_joints, finger_target):
    for j in prismatic_joints:
        p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL, targetPosition=finger_target, 
                                positionGain=0.5, velocityGain=1.0, force=FINGER_FORCE)

def get_depth_at_pixel(depth_frame, x, y, radius=2) -> float:
    w, h = depth_frame.get_width(), depth_frame.get_height()
    x1, x2 = max(0,x-radius), min(w-1,x+radius)
    y1, y2 = max(0,y-radius), min(h-1,y+radius)
    depths  = [depth_frame.get_distance(px,py) for py in range(y1,y2+1) for px in range(x1,x2+1) if depth_frame.get_distance(px,py) > 0]
    return float(np.mean(depths)) if depths else 0.0

def pixel_to_3d(depth_frame, intrin, lx_norm, ly_norm, radius=2):
    x_px  = int(np.clip(lx_norm * intrin.width,  0, intrin.width  - 1))
    y_px  = int(np.clip(ly_norm * intrin.height, 0, intrin.height - 1))
    depth = get_depth_at_pixel(depth_frame, x_px, y_px, radius)
    if depth <= 0: return None
    return np.array(rs.rs2_deproject_pixel_to_point(intrin, [x_px,y_px], depth))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  绘图与 HUD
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

def put_cn_lines_bgr(img_bgr, lines, start_x=15, start_y=10, line_h=26):
    rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for i, (txt, color_bgr) in enumerate(lines):
        draw.text((start_x, start_y + i * line_h), txt,
                  font=FONT_NORMAL,
                  fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def draw_info_panel(img, right_info, left_info):
    h_img,w_img,_ = img.shape
    px = w_img - 310
    ov = img.copy()
    cv2.rectangle(ov,(px-8,10),(w_img-10,h_img-10),(20,20,20),-1)
    cv2.addWeighted(ov,0.45,img,0.55,0,img)

    lines = [("[ 手势控制面板 ]",(180,220,255))]
    if right_info:
        rg,rc,rw,rd = (right_info["gesture"],right_info["conf"], right_info["wrist3d"],right_info["depth"])
        zh,_ = GESTURE_DISPLAY.get(rg,(rg,""))
        lines += [
            ("── 右手（跟随机械臂）──",     (100,180,255)),
            (f"手势: {zh} ({rg})",            GESTURE_COLORS_BGR.get(rg,(200,200,200))),
            (f"置信度: {rc:.2f}",             (200,255,200)),
        ]
        if rw is not None: lines.append((f"腕3D: ({rw[0]*1e3:.0f},{rw[1]*1e3:.0f},{rw[2]*1e3:.0f})mm", (0,255,200)))
        with shared.lock:
            tgt = shared.target_ee_pos
            act = shared.actual_ee_pos
        if tgt is not None: lines.append((f"目标EE: ({tgt[0]*1e3:.0f},{tgt[1]*1e3:.0f},{tgt[2]*1e3:.0f})mm", (0,255,255)))
        if act is not None: lines.append((f"实际EE: ({act[0]*1e3:.0f},{act[1]*1e3:.0f},{act[2]*1e3:.0f})mm", (100,220,255)))
    else:
        lines.append(("── 右手：未检测到 ──",(100,100,180)))

    if left_info:
        lg,lc,ld = left_info["gesture"],left_info["conf"],left_info["depth"]
        zh,_ = GESTURE_DISPLAY.get(lg,(lg,""))
        hint = ("→ 夹爪闭合" if lg=="Closed_Fist" else "→ 夹爪张开" if lg=="Open_Palm" else "")
        lines += [
            ("── 左手（夹爪）──",           (255,160,80)),
            (f"手势: {zh} ({lg})",            GESTURE_COLORS_BGR.get(lg,(200,200,200))),
        ]
        if hint: lines.append((hint,(0,220,255)))
    else:
        lines.append(("── 左手：未检测到 ──",(180,100,100)))

    return put_cn_lines_bgr(img, lines, start_x=px, start_y=14, line_h=26)

def draw_hud(img, paused, state):
    lines = [
        (f"系统状态: {'【暂停】' if paused else state}", (0,165,255) if paused else (0,255,80)),
        ("── 交互控制 ──", (160,200,160)),
        ("[c] 开始/停止录制轨迹", (255,200,100)),
        ("[l] 启动DMP学习与泛化", (255,100,200)),
        ("[m] 复现DMP泛化轨迹", (100,255,100)),
        ("r:重置参考点  p:暂停  q:退出", (160,160,160)),
    ]
    return put_cn_lines_bgr(img, lines, start_x=12, start_y=8, line_h=26)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DMP 学习与泛化处理
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def learn_and_generalize_dmp():
    """将采集到的轨迹数据喂给DMP，学习并生成泛化后的轨迹"""
    with shared.lock:
        traj         = np.array(shared.recorded_traj)         # shape: (N, 3)
        finger_traj  = np.array(shared.recorded_finger_traj)  # shape: (N,)
    
    if len(traj) < 10:
        print("[DMP] 轨迹太短或为空，无法学习！请按 [c] 录制更多点。")
        with shared.lock:
            shared.app_state = AppState.TELEOP
        return False
        
    print(f"[DMP] 开始处理轨迹，数据点数: {len(traj)}")
    
    axes = ['x', 'y', 'z']
    for i, axis in enumerate(axes):
        np.savetxt(f"./temp_dmp_{axis}.txt", traj[:, i])
        
    generated_traj = []
    num_iter = 1000
    pos_res = np.zeros((num_iter, 3))
    
    # 设定泛化偏移：比如你想让抽屉拉得更长，稍微抬高
    generalize_offset = [0.05, 0.05, 0.0]  
    
    for i, axis in enumerate(axes):
        dmp = MyDmp()
        dmp.learn_weights_from_file(f"./temp_dmp_{axis}.txt")
        
        # 泛化：改变 Goal 的位置
        dmp.start = traj[0, i]
        original_goal = traj[-1, i]
        dmp.goal = original_goal + generalize_offset[i] 
        dmp.reset_states()
        
        print(f"[DMP] {axis}轴学习完成. 原Goal: {original_goal:.3f}, 新Goal(泛化): {dmp.goal:.3f}")
        
        for k in range(num_iter):
            y, dy, ddy = dmp.run(dmp.y)
            pos_res[k, i] = y

    with shared.lock:
        shared.dmp_generated_traj = [pos_res[i, :] for i in range(num_iter)]
        # 将夹爪轨迹插值到与 DMP 轨迹等长
        src_idx = np.linspace(0, len(finger_traj) - 1, num_iter)
        shared.dmp_finger_traj = list(np.interp(src_idx, np.arange(len(finger_traj)), finger_traj))
        shared.app_state = AppState.DMP_READY
        
    print("[DMP] 泛化轨迹生成完毕！可以按 [m] 复现。")
    return True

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

    intrin  = (profile.get_stream(rs.stream.color)
               .as_video_stream_profile().get_intrinsics())
    with shared.lock:
        shared.depth_intrin = intrin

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
            if not df or not cf: continue
            
            ts_ms = int(cf.get_timestamp())
            latest_frame.put(np.asanyarray(cf.get_data()), df, ts_ms)
    finally:
        pipeline.stop()
        print("[Thread-1] 退出")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Thread-2：视觉检测 + 交互UI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def vision_thread_func():
    left_buf = deque(maxlen=GESTURE_CONFIRM_FRAMES)
    print("[Thread-2] 视觉检测与 UI 线程启动")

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
                draw_rounded_rect(display,x1,y1,x2,y2, HAND_COLORS_BGR.get(hand_label,(200,200,200)))

                g_name = gestures[0].category_name if gestures else "None"
                g_conf = gestures[0].score         if gestures else 0.0
                draw_gesture_box(display,x1,y1,x2,g_name,g_conf,hand_label,role)

                lm0    = hand_lm[0]
                w3d    = pixel_to_3d(depth_frame, intrin, lm0.x, lm0.y)
                wx_px  = int(np.clip(lm0.x*depth_frame.get_width(), 0, depth_frame.get_width()-1))
                wy_px  = int(np.clip(lm0.y*depth_frame.get_height(), 0, depth_frame.get_height()-1))
                depth_m = depth_frame.get_distance(wx_px, wy_px)

                # 右手：追踪并发送给PyBullet
                if hand_label == ROBOT_HAND:
                    right_info = dict(gesture=g_name,conf=g_conf, wrist3d=w3d,depth=depth_m)
                    with shared.lock:
                        shared.gesture_right = g_name
                        _paused = shared.paused
                        _state = shared.app_state

                    if not _paused and w3d is not None and _state in [AppState.TELEOP, AppState.RECORDING]:
                        with tracker_lock:
                            new_pos, dc, dp = tracker.update(w3d)
                        if new_pos is not None:
                            with shared.lock:
                                shared.target_ee_pos = new_pos
                    else:
                        if w3d is not None:
                            with tracker_lock: tracker.reset()

                # 左手：控制夹爪
                elif hand_label == GRIPPER_HAND:
                    left_info = dict(gesture=g_name,conf=g_conf, wrist3d=w3d,depth=depth_m)
                    with shared.lock:
                        shared.gesture_left = g_name

                    left_buf.append(g_name if g_name in {"Closed_Fist","Open_Palm"} else None)
                    if (len(left_buf) == GESTURE_CONFIRM_FRAMES and len(set(left_buf)) == 1 and left_buf[0] is not None):
                        ft = 0.0 if left_buf[0] == "Closed_Fist" else 0.04
                        with shared.lock: shared.finger_target = ft

            with shared.lock:
                _paused = shared.paused
                _state = shared.app_state

            display = draw_info_panel(display, right_info, left_info)
            display = draw_hud(display, _paused, _state)

            with shared.lock:
                sim_frame = shared.sim_frame

            # 统一缩放到 640×360 再拼合，避免窗口过大
            target_w, target_h = 640, 360
            cam_small = cv2.resize(display, (target_w, target_h))
            if sim_frame is not None:
                sim_small = cv2.resize(sim_frame, (target_w, target_h))
            else:
                sim_small = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                cv2.putText(sim_small, "Sim loading...", (20, target_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
            combined = np.hstack([cam_small, sim_small])

            cv2.imshow("HRI - Hand Gesture & Simulation", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                with shared.lock: shared.running = False
                break
            elif key == ord('r'):
                with tracker_lock: tracker.reset()
                print("[视觉] 参考点已重置")
            elif key == ord('p'):
                with shared.lock: shared.paused = not shared.paused
                with tracker_lock: tracker.reset()
            elif key == ord('c'):
                with shared.lock:
                    if shared.app_state == AppState.TELEOP:
                        shared.app_state = AppState.RECORDING
                        shared.recorded_traj.clear()
                        shared.recorded_finger_traj.clear()
                        print("\n[交互] ---> 开始录制轨迹 (请用右手拖拽机械臂模拟动作)！")
                    elif shared.app_state == AppState.RECORDING:
                        shared.app_state = AppState.TELEOP
                        print(f"\n[交互] ---> 停止录制！共记录 {len(shared.recorded_traj)} 帧。可按 [l] 启动DMP学习。")
            elif key == ord('l'):
                if _state in [AppState.TELEOP, AppState.DMP_READY]:
                    print("\n[交互] ---> 启动DMP训练线程...")
                    threading.Thread(target=learn_and_generalize_dmp, daemon=True).start()
                else:
                    print("\n[交互] 请先停止录制 [c] 后再进行学习。")
            elif key == ord('m'):
                with shared.lock:
                    if shared.app_state == AppState.DMP_READY:
                        shared.app_state = AppState.REPRODUCING
                        shared.reproduce_idx = 0
                        shared.returning_to_init = True
                        print("\n[交互] ---> 机械臂先回到初始位姿，随后自动复现 DMP 泛化轨迹！")
                    else:
                        print("\n[交互] 尚未生成泛化轨迹，请先录制 [c] 并学习 [l]！")

    finally:
        cv2.destroyAllWindows()
        recognizer.close()
        print("[Thread-2] 退出")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Thread-3：PyBullet 仿真与轨迹复现
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def simulation_thread_func():
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pb_data.getDataPath())
    p.setGravity(0, -9.8, 0)

    # 渲染用相机参数
    _cam_dist, _cam_yaw, _cam_pitch = 1.8, 30, -30
    _cam_target = [0.45, 0.2, 0.0]
    _render_w, _render_h = 640, 480

    # 导入仿真环境
    panda = panda_sim.PandaSim(p, [0, 0, 0])
    robot_id = get_robot_id(panda)

    revolute_joints, prismatic_joints, ee_link = inspect_joints(robot_id)
    if not revolute_joints:
        print("[Thread-3] 错误：未找到关节！")
        return

    lower, upper, ranges, rest = make_ik_limits(revolute_joints, robot_id)
    end_orn = p.getQuaternionFromEuler(PB_END_ORI_EULER)

    prev_joint_angles = list(rest)

    init_angles = ik_solve(robot_id, ee_link, PB_START_POS, end_orn, lower, upper, ranges, rest, current_angles=rest)

    print("[Thread-3] 正在初始化机械臂位置...")
    for j, angle in zip(revolute_joints, init_angles):
        p.resetJointState(robot_id, j, angle)
    for j in prismatic_joints:
        p.resetJointState(robot_id, j, 0.04)
        
    for _ in range(60):
        apply_arm_targets(robot_id, revolute_joints, init_angles)
        apply_finger_targets(robot_id, prismatic_joints, 0.04)
        p.stepSimulation()
        time.sleep(1.0 / 240.0)

    prev_joint_angles = list(init_angles)
    rest = list(init_angles)   

    with tracker_lock: tracker.current_pos = PB_START_POS

    step_count = 0
    print("[Thread-3] 仿真线程启动")

    try:
        while shared.running:
            with shared.lock:
                target_pos = shared.target_ee_pos
                ft         = shared.finger_target
                app_state  = shared.app_state
                act_ee     = shared.actual_ee_pos

            # 状态分流，决定驱动目标
            ik_target = target_pos

            if app_state == AppState.RECORDING:
                if act_ee is not None and step_count % 3 == 0:  # 降采样记录，频率约 80Hz
                    with shared.lock:
                        shared.recorded_traj.append(act_ee.copy())
                        shared.recorded_finger_traj.append(ft)

            elif app_state == AppState.REPRODUCING:
                with shared.lock:
                    returning = shared.returning_to_init
                    idx = shared.reproduce_idx

                if returning:
                    # 阶段一：驱动末端回到初始位姿
                    ik_target = np.array(PB_START_POS)
                    with shared.lock:
                        act_ee = shared.actual_ee_pos
                    dist = np.linalg.norm(act_ee - ik_target) if act_ee is not None else 999.0
                    # 到位判断：距离 < 3cm 或已等待超过 5 秒（约 1200 步）
                    if dist < 0.03 or idx >= 1200:
                        with shared.lock:
                            shared.returning_to_init = False
                            shared.reproduce_idx = 0  # 重置轨迹索引
                        with tracker_lock:
                            tracker.current_pos = PB_START_POS
                        print(f"[仿真] 已回到初始位姿(dist={dist:.3f}m)，开始复现 DMP 泛化轨迹。")
                    else:
                        with shared.lock:
                            shared.reproduce_idx += 1  # 复用 idx 计时
                else:
                    # 阶段二：播放 DMP 轨迹
                    with shared.lock:
                        if idx < len(shared.dmp_generated_traj):
                            ik_target = shared.dmp_generated_traj[idx]
                            ft = shared.dmp_finger_traj[idx] if idx < len(shared.dmp_finger_traj) else ft
                            shared.reproduce_idx += 1
                        else:
                            print("[仿真] DMP 轨迹复现完成，返回遥操作。")
                            shared.app_state = AppState.TELEOP
                            with tracker_lock:
                                tracker.current_pos = ik_target  # 无缝接管位置

            if ik_target is not None:
                new_angles = ik_solve(robot_id, ee_link, ik_target.tolist() if isinstance(ik_target, np.ndarray) else ik_target, 
                                      end_orn, lower, upper, ranges, rest, current_angles=prev_joint_angles)

                max_jump = max(abs(a - b) for a, b in zip(new_angles, prev_joint_angles))
                if max_jump <= MAX_JOINT_JUMP:
                    apply_arm_targets(robot_id, revolute_joints, new_angles)
                    prev_joint_angles = list(new_angles)
                    rest = [0.98 * r + 0.02 * a for r, a in zip(rest, new_angles)]

                # 实时更新末端真值
                ee_state = p.getLinkState(robot_id, ee_link)
                with shared.lock:
                    shared.actual_ee_pos = np.array(ee_state[0])

            apply_finger_targets(robot_id, prismatic_joints, ft)
            p.stepSimulation()

            # 每8帧渲染一次仿真画面并共享给视觉线程
            if step_count % 8 == 0:
                view_mat = p.computeViewMatrixFromYawPitchRoll(
                    cameraTargetPosition=_cam_target,
                    distance=_cam_dist,
                    yaw=_cam_yaw,
                    pitch=_cam_pitch,
                    roll=0,
                    upAxisIndex=1,
                )
                proj_mat = p.computeProjectionMatrixFOV(
                    fov=60, aspect=_render_w / _render_h,
                    nearVal=0.1, farVal=10.0,
                )
                _, _, rgba, _, seg = p.getCameraImage(
                    _render_w, _render_h, view_mat, proj_mat,
                    renderer=p.ER_TINY_RENDERER,
                )
                rgb = np.array(rgba, dtype=np.uint8)[:, :, :3]
                # 用分割掩码把背景（seg==-1）替换为深蓝灰色，与白色机械臂形成对比
                bg_mask = (np.array(seg, dtype=np.int32) == -1)
                rgb[bg_mask] = [200, 185, 220]  # 浅紫色 (R,G,B)
                sim_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                with shared.lock:
                    shared.sim_frame = sim_bgr

            step_count += 1
            time.sleep(1.0 / 240.0)

    finally:
        p.disconnect()
        print("[Thread-3] PyBullet 已断开")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  主程序
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if __name__ == "__main__":
    print("\n" + "="*65)
    print("  手势示教与 DMP 泛化控制台 (完整版)")
    print("  ---------------------------------")
    print("  交互流程：")
    print("    1. 使用右手引导机械臂移动至目标（如抽屉处）。")
    print("    2. 按 [c] 开始录制，执行开抽屉动作，再按 [c] 结束。")
    print("    3. 按 [l] 启动 DMP 算法学习该轨迹，并计算泛化目标。")
    print("    4. 按 [m] 机械臂自动复现并执行泛化后的开抽屉动作。")
    print("="*65 + "\n")

    t1 = threading.Thread(target=realsense_capture_thread, name="T1-RealSense", daemon=True)
    t2 = threading.Thread(target=vision_thread_func,       name="T2-Vision",    daemon=True)
    t3 = threading.Thread(target=simulation_thread_func,   name="T3-PyBullet",  daemon=True)

    t1.start()
    t2.start()
    t3.start()

    try:
        while shared.running: time.sleep(0.1)
    except KeyboardInterrupt:
        with shared.lock: shared.running = False

    t1.join(timeout=5)
    t2.join(timeout=5)
    t3.join(timeout=5)
    print("[Main] 程序已安全退出。")