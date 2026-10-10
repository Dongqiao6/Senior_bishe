"""
gesture_pybullet_control.py
============================
双线程架构：
  - 视觉线程  : RealSense D435i + MediaPipe 手势识别，完整保留原始可视化窗口
  - 仿真线程  : PyBullet + panda_sim_grasp 夹爪控制

手势映射：
  Closed_Fist  →  夹爪闭合（finger_target = 0.0）
  Open_Palm    →  夹爪张开（finger_target = 0.04）
"""

import sys
import os
import threading
import time

import numpy as np
import cv2
import mediapipe as mp
import pyrealsense2 as rs
import pybullet as p
import pybullet_data as pd

from PIL import Image, ImageDraw, ImageFont

# ── 把 panda_sim_grasp 所在目录加入路径，按实际情况修改 ──────────────────────
sys.path.append(r'D:/bishe_2026_04_07/my_sim')
import demo2.panda_sim_grasp as panda_sim

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  共享状态（线程间通信）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SharedData:
    def __init__(self):
        self.current_gesture = "None"   # 视觉线程写入，仿真线程读取
        self.running         = True     # False 时两线程都退出
        self.lock            = threading.Lock()

shared = SharedData()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  中文字体工具（来自 test_mediapipie_gesture2_win.py）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def load_chinese_font(size: int = 20) -> ImageFont.FreeTypeFont:
    import platform
    system = platform.system()
    candidates = (
        ["C:/Windows/Fonts/msyh.ttc",
         "C:/Windows/Fonts/simhei.ttf",
         "C:/Windows/Fonts/simsun.ttc"]
        if system == "Windows" else
        ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
         "/System/Library/Fonts/STHeiti Light.ttc"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                print(f"[字体] 加载成功: {path}")
                return ImageFont.truetype(path, size)
            except Exception as e:
                print(f"[字体] 加载失败 {path}: {e}")
    print("[字体] 警告：未找到中文字体，使用默认字体")
    return ImageFont.load_default()


def put_text_pil_rgb(rgb_img: np.ndarray, text: str, pos: tuple,
                     font=None, color=(255, 255, 255)) -> np.ndarray:
    """在 RGB numpy 数组上用 PIL 渲染文字（支持中文/emoji）"""
    if font is None:
        font = FONT_NORMAL
    pil_img = Image.fromarray(rgb_img)
    ImageDraw.Draw(pil_img).text(pos, text, font=font, fill=color)
    return np.array(pil_img)


# 全局字体对象（模块加载时初始化，供两函数共用）
FONT_NORMAL = load_chinese_font(20)
FONT_SMALL  = load_chinese_font(16)
FONT_LARGE  = load_chinese_font(24)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  手部骨架与颜色常量（原样保留）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THUMB         = [0, 1, 2, 3, 4]
INDEX_FINGER  = [0, 5, 6, 7, 8]
MIDDLE_FINGER = [0, 9, 10, 11, 12]
RING_FINGER   = [0, 13, 14, 15, 16]
PINKY         = [0, 17, 18, 19, 20]
PALM          = [0, 5, 9, 13, 17, 0]
FINGERS       = [THUMB, INDEX_FINGER, MIDDLE_FINGER, RING_FINGER, PINKY]

FINGER_COLORS = [
    (0, 128, 255),
    (0, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 180, 0),
]

HAND_COLORS = {
    "Left":  (100, 100, 255),
    "Right": (255, 100, 100),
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

GESTURE_COLORS = {
    "None":        (120, 120, 120),
    "Closed_Fist": (220,  80,   0),
    "Open_Palm":   ( 80, 200,   0),
    "Pointing_Up": (200, 200,  30),
    "Thumb_Down":  (200,  50,   0),
    "Thumb_Up":    (255, 180,   0),
    "Victory":     (200,   0, 200),
    "ILoveYou":    (255,  80, 200),
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  绘图辅助函数（完整保留原始实现）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def calc_angle(p1, p2, p3) -> float:
    v1 = np.array([p1[0]-p2[0], p1[1]-p2[1]], dtype=float)
    v2 = np.array([p3[0]-p2[0], p3[1]-p2[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def get_bounding_box(points_dict: dict, w: int, h: int, padding: int = 18):
    xs = [pt[0] for pt in points_dict.values()]
    ys = [pt[1] for pt in points_dict.values()]
    return (max(0, min(xs) - padding), max(0, min(ys) - padding),
            min(w, max(xs) + padding), min(h, max(ys) + padding))


def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=12, thickness=2):
    cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
    cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
    cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
    cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
    cv2.ellipse(img, (x1+radius, y1+radius), (radius, radius), 180,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius, radius), 270,  0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius, radius),  90,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius, radius),   0,  0, 90, color, thickness)


def draw_hand_skeleton(image: np.ndarray, hand_landmarks, h: int, w: int) -> dict:
    points = {idx: (int(lm.x * w), int(lm.y * h))
              for idx, lm in enumerate(hand_landmarks)}

    for i in range(len(PALM) - 1):
        p1, p2 = PALM[i], PALM[i + 1]
        if p1 in points and p2 in points:
            cv2.line(image, points[p1], points[p2], (180, 180, 180), 2)

    for finger_pts, color in zip(FINGERS, FINGER_COLORS):
        for i in range(len(finger_pts) - 1):
            p1, p2 = finger_pts[i], finger_pts[i + 1]
            if p1 in points and p2 in points:
                cv2.line(image, points[p1], points[p2], color, 3)

    for idx, (x, y) in points.items():
        r = 8 if idx in [4, 8, 12, 16, 20] else 5
        cv2.circle(image, (x, y), r, (255, 255, 255), -1)
        cv2.circle(image, (x, y), r, (60, 60, 60), 1)

    return points


def draw_gesture_label(annotated_rgb: np.ndarray, x1, y1, x2,
                       gesture_name: str, score: float,
                       hand_label: str, g_color: tuple):
    zh_name, _emoji = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1  = f"{hand_label}  {zh_name}  ({gesture_name})"
    line2  = f"confidence: {score:.2f}"
    lh     = 24
    sh     = 18
    box_h  = lh + sh + 14
    box_w  = max(len(line1) * 13, 200)
    lx     = max(0, x1)
    ly     = max(box_h + 4, y1 - 4)

    overlay = annotated_rgb.copy()
    cv2.rectangle(annotated_rgb, (lx, ly - box_h), (lx + box_w, ly),
                  (g_color[2], g_color[1], g_color[0]), -1)
    cv2.addWeighted(overlay, 0.5, annotated_rgb, 0.5, 0, annotated_rgb)

    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, line1, (lx + 6, ly - box_h + 4),
        font=FONT_NORMAL, color=(255, 255, 255))
    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, line2, (lx + 6, ly - sh - 4),
        font=FONT_SMALL, color=(200, 255, 200))


def draw_info_panel(annotated_rgb: np.ndarray, hand_results: list,
                    depth_frame=None):
    h_img, w_img, _ = annotated_rgb.shape
    panel_w = 270
    panel_x = w_img - panel_w - 10

    overlay = annotated_rgb.copy()
    cv2.rectangle(overlay, (panel_x - 8, 10), (w_img - 10, h_img - 10), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.5, annotated_rgb, 0.5, 0, annotated_rgb)

    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, "[ 手部信息面板 ]",
        (panel_x, 14), font=FONT_NORMAL, color=(180, 220, 255))

    y_cursor = 44

    for hand_lm, handedness, gestures in hand_results:
        hand_label = handedness[0].display_name
        h_color    = HAND_COLORS.get(hand_label, (255, 255, 255))

        annotated_rgb[:] = put_text_pil_rgb(
            annotated_rgb, f"── {hand_label} Hand ──",
            (panel_x, y_cursor), font=FONT_NORMAL, color=h_color)
        y_cursor += 26

        if gestures:
            g_name  = gestures[0].category_name
            g_score = gestures[0].score
            zh, _emoji = GESTURE_DISPLAY.get(g_name, (g_name, ""))
            g_color = GESTURE_COLORS.get(g_name, (200, 200, 200))

            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"手势: {zh}",
                (panel_x, y_cursor), font=FONT_NORMAL, color=g_color)
            y_cursor += 22
            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"类别: {g_name}",
                (panel_x, y_cursor), font=FONT_SMALL, color=(220, 220, 220))
            y_cursor += 20
            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"置信度: {g_score:.2f}",
                (panel_x, y_cursor), font=FONT_SMALL, color=(200, 255, 200))
            y_cursor += 22

        if depth_frame is not None:
            lm0 = hand_lm[0]
            dh, dw = depth_frame.get_height(), depth_frame.get_width()
            wx   = int(np.clip(lm0.x * dw, 0, dw - 1))
            wy   = int(np.clip(lm0.y * dh, 0, dh - 1))
            dist = depth_frame.get_distance(wx, wy)
            if dist > 0:
                annotated_rgb[:] = put_text_pil_rgb(
                    annotated_rgb, f"深度: {dist:.3f} m",
                    (panel_x, y_cursor), font=FONT_SMALL, color=(0, 255, 200))
                y_cursor += 22

        pts = {idx: (int(lm.x * w_img), int(lm.y * h_img))
               for idx, lm in enumerate(hand_lm)}

        angle_defs = [
            ("拇指",    2,  3,  4),
            ("食指",    6,  7,  8),
            ("中指",   10, 11, 12),
            ("无名指", 14, 15, 16),
            ("小指",   18, 19, 20),
        ]

        annotated_rgb[:] = put_text_pil_rgb(
            annotated_rgb, "手指弯曲角度:",
            (panel_x, y_cursor), font=FONT_SMALL, color=(180, 180, 255))
        y_cursor += 20

        for i, (fname, a, b, c) in enumerate(angle_defs):
            if a in pts and b in pts and c in pts:
                angle   = calc_angle(pts[a], pts[b], pts[c])
                bar_len = int(angle / 180.0 * 75)
                annotated_rgb[:] = put_text_pil_rgb(
                    annotated_rgb, f"  {fname}: {angle:.1f}°",
                    (panel_x, y_cursor), font=FONT_SMALL, color=(220, 220, 220))
                cv2.rectangle(annotated_rgb,
                              (panel_x + 148, y_cursor + 2),
                              (panel_x + 148 + bar_len, y_cursor + 11),
                              FINGER_COLORS[i], -1)
                y_cursor += 19

        y_cursor += 8
        cv2.line(annotated_rgb, (panel_x - 4, y_cursor),
                 (w_img - 14, y_cursor), (80, 80, 80), 1)
        y_cursor += 10

        if y_cursor > h_img - 20:
            break


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  新增：右下角夹爪状态浮层
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def draw_gripper_status_overlay(annotated_rgb: np.ndarray, gesture: str):
    """在视觉窗口右下角显示当前夹爪指令状态"""
    h_img, w_img, _ = annotated_rgb.shape

    if gesture == "Closed_Fist":
        status_text = "夹爪指令：闭合 ✊"
        bar_color   = (220, 80, 0)
    elif gesture == "Open_Palm":
        status_text = "夹爪指令：张开 🖐"
        bar_color   = (80, 200, 0)
    else:
        status_text = "夹爪指令：待机"
        bar_color   = (120, 120, 120)

    box_w, box_h = 320, 48
    bx = w_img - box_w - 10
    by = h_img - box_h - 10

    overlay = annotated_rgb.copy()
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h),
                  (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.6, annotated_rgb, 0.4, 0, annotated_rgb)
    cv2.rectangle(annotated_rgb, (bx, by), (bx + box_w, by + box_h),
                  bar_color[::-1], 2)

    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, status_text,
        (bx + 10, by + 10), font=FONT_LARGE, color=bar_color)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  线程 1：视觉线程
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def vision_thread_func():
    """
    完整保留 test_mediapipie_gesture2_win.py 的所有显示逻辑：
      窗口 1 - 'Hand Gesture Recognition' : 彩色图 + 手部骨架 + 手势标签 + 信息面板 + 夹爪状态浮层
      窗口 2 - 'Depth Stream'             : 深度伪彩图（按 'd' 切换）
    并将识别到的手势通过 shared.current_gesture 传递给仿真线程。
    """
    # ── MediaPipe 初始化 ──────────────────────────────────────
    model_path = r"D:\bishe_2026_04_07\hdj\pose_task\gesture_recognizer.task"

    BaseOptions              = mp.tasks.BaseOptions
    GestureRecognizer        = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    VisionRunningMode        = mp.tasks.vision.RunningMode

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    recognizer = GestureRecognizer.create_from_options(options)

    # ── RealSense 初始化 ──────────────────────────────────────
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    frame_timestamp_ms = 0
    fps        = 30
    show_depth = True

    print("=" * 55)
    print("  [视觉线程] MediaPipe 手势识别 已启动")
    print("  按 'q' 退出全部程序，按 'd' 切换深度图显示")
    print("=" * 55)

    try:
        while shared.running:
            # 获取帧
            try:
                frames = pipeline.wait_for_frames(timeout_ms=10000)
            except RuntimeError:
                print("[视觉线程] 等待帧超时，重试...")
                continue

            aligned_frames = align.process(frames)
            depth_frame    = aligned_frames.get_depth_frame()
            color_frame    = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())   # RGB

            # ── MediaPipe 推理 ──────────────────────────────
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_image)
            frame_timestamp_ms += int(1000 / fps)
            result = recognizer.recognize_for_video(mp_image, frame_timestamp_ms)

            # ── 组装 hand_results ───────────────────────────
            annotated    = color_image.copy()
            h_img, w_img, _ = annotated.shape
            hand_results = []

            if result.hand_landmarks:
                for idx in range(len(result.hand_landmarks)):
                    hand_lm    = result.hand_landmarks[idx]
                    handedness = result.handedness[idx]
                    gestures   = result.gestures[idx] if result.gestures else []
                    hand_results.append((hand_lm, handedness, gestures))

            # ── 更新共享手势（取第一只手，置信度最高的手势）──
            detected_gesture = "None"
            for hand_lm, handedness, gestures in hand_results:
                if gestures:
                    detected_gesture = gestures[0].category_name
                    break                # 只取第一只手
            with shared.lock:
                shared.current_gesture = detected_gesture

            # ── 绘制骨架 + 框 + 手势标签 ───────────────────
            for hand_lm, handedness, gestures in hand_results:
                hand_label  = handedness[0].display_name
                h_color_rgb = HAND_COLORS.get(hand_label, (200, 200, 200))
                h_color_bgr = (h_color_rgb[2], h_color_rgb[1], h_color_rgb[0])

                points = draw_hand_skeleton(annotated, hand_lm, h_img, w_img)

                x1, y1, x2, y2 = get_bounding_box(points, w_img, h_img)
                draw_rounded_rect(annotated, x1, y1, x2, y2, h_color_bgr,
                                  radius=12, thickness=2)

                if gestures:
                    g_name  = gestures[0].category_name
                    g_score = gestures[0].score
                    g_color = GESTURE_COLORS.get(g_name, h_color_rgb)
                    draw_gesture_label(annotated, x1, y1, x2,
                                       g_name, g_score, hand_label, g_color)

            # ── 右侧信息面板 ────────────────────────────────
            if hand_results:
                draw_info_panel(annotated, hand_results, depth_frame)

            # ── 左上角状态栏 ────────────────────────────────
            num_hands    = len(hand_results)
            status_color = (100, 255, 100) if num_hands > 0 else (120, 120, 120)
            annotated[:] = put_text_pil_rgb(
                annotated,
                f"检测到手: {num_hands}  |  目标帧率: {fps} FPS",
                (10, 8), font=FONT_NORMAL, color=status_color)

            # ── 右下角夹爪状态浮层（新增）──────────────────
            draw_gripper_status_overlay(annotated, detected_gesture)

            # ── 显示彩色窗口 ────────────────────────────────
            display_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            cv2.imshow('Hand Gesture Recognition', display_bgr)

            # ── 深度伪彩窗口 ────────────────────────────────
            if show_depth:
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_image, alpha=0.03),
                    cv2.COLORMAP_JET)
                cv2.imshow('Depth Stream', depth_colormap)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[视觉线程] 退出指令收到，通知仿真线程停止...")
                with shared.lock:
                    shared.running = False
                break
            elif key == ord('d'):
                show_depth = not show_depth
                if not show_depth:
                    cv2.destroyWindow('Depth Stream')

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        recognizer.close()
        print("[视觉线程] 资源已释放。")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  线程 2：仿真线程
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def simulation_thread_func():
    """
    PyBullet GUI 窗口为第三个可视化窗口（pybullet 自己弹出）。
    直接调用 panda_sim_grasp.PandaSim 完成初始化；
    根据 shared.current_gesture 控制夹爪 finger_target。

    手势映射：
      Closed_Fist  → finger_target = 0.0  （夹爪闭合）
      Open_Palm    → finger_target = 0.04 （夹爪张开）
    """
    # ── PyBullet 初始化 ───────────────────────────────────────
    physics_client = p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP, 1)
    p.setAdditionalSearchPath(pd.getDataPath())
    p.setGravity(0, -9.8, 0)

    # 调整视角，让机械臂居中显示
    p.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0, 0, 0]
    )

    # ── 直接调用 panda_sim_grasp 里的类 ──────────────────────
    panda = panda_sim.PandaSim(p, [0, 0, 0])

    # ── 屏幕提示文本（PyBullet Debug Text）────────────────────
    text_id = p.addUserDebugText(
        text="Gesture: None | Gripper: Standby",
        textPosition=[0, 0.4, 0.5],
        textColorRGB=[1, 1, 0],
        textSize=1.5
    )

    print("=" * 55)
    print("  [仿真线程] PyBullet 夹爪控制已启动")
    print("  手势 Closed_Fist → 夹爪闭合")
    print("  手势 Open_Palm   → 夹爪张开")
    print("=" * 55)

    try:
        while shared.running:
            with shared.lock:
                gesture = shared.current_gesture

            # ── 根据手势更新 finger_target ──────────────────
            if gesture == "Closed_Fist":
                panda.finger_target = 0.0
                label = "Gripper: CLOSE ✊"
                color = [1.0, 0.3, 0.0]
            elif gesture == "Open_Palm":
                panda.finger_target = 0.04
                label = "Gripper: OPEN 🖐"
                color = [0.3, 1.0, 0.0]
            else:
                # 其他手势保持当前状态，不改变 finger_target
                label = f"Gripper: Standby ({gesture})"
                color = [0.8, 0.8, 0.0]

            # ── 更新 PyBullet 场景内文字提示 ─────────────────
            p.addUserDebugText(
                text=f"Gesture: {gesture}\n{label}",
                textPosition=[0, 0.4, 0.5],
                textColorRGB=color,
                textSize=1.5,
                replaceItemUniqueId=text_id
            )

            # ── 执行一步仿真 ─────────────────────────────────
            panda.step()
            p.stepSimulation()
            time.sleep(1.0 / 240.0)

    except Exception as e:
        print(f"[仿真线程] 异常: {e}")

    finally:
        p.disconnect()
        print("[仿真线程] PyBullet 已断开。")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  主程序：启动双线程
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  手势识别 + PyBullet 夹爪控制  双线程版本")
    print("  窗口说明：")
    print("    1. Hand Gesture Recognition  —— 彩色图+手势信息")
    print("    2. Depth Stream              —— 深度伪彩图")
    print("    3. PyBullet GUI              —— 机械臂仿真")
    print("  按视觉窗口中的 'q' 退出所有线程")
    print("=" * 55 + "\n")

    v_thread = threading.Thread(target=vision_thread_func,     name="VisionThread",     daemon=True)
    s_thread = threading.Thread(target=simulation_thread_func, name="SimulationThread", daemon=True)

    v_thread.start()
    s_thread.start()

    try:
        while shared.running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[主线程] 收到 Ctrl+C，通知各线程退出...")
        with shared.lock:
            shared.running = False

    v_thread.join(timeout=5)
    s_thread.join(timeout=5)
    print("[主线程] 程序已安全退出。")