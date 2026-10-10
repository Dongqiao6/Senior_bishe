import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont
import os

# =======================
# 中文字体加载（PIL）
# =======================
# 优先尝试系统中文字体，找不到则退回英文
def load_chinese_font(size=20):
    import platform
    system = platform.system()
    
    font_candidates = []
    if system == "Windows":
        font_candidates = [
            "C:/Windows/Fonts/msyh.ttc",   # 微软雅黑
            "C:/Windows/Fonts/simhei.ttf",  # 黑体
            "C:/Windows/Fonts/simsun.ttc"   # 宋体
        ]
    else: # Linux/Mac
        font_candidates = [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc"
        ]

    for path in font_candidates:
        if os.path.exists(path):
            try:
                print(f"[字体] 成功加载: {path}")
                return ImageFont.truetype(path, size)
            except Exception as e:
                print(f"[字体] 加载失败 {path}: {e}")
                
    print("[字体] 警告：未找到任何中文字体")
    return ImageFont.load_default()

FONT_NORMAL = load_chinese_font(20)
FONT_SMALL  = load_chinese_font(16)
FONT_LARGE  = load_chinese_font(24)


def put_text_pil(cv_img, text, pos, font=None, color=(255, 255, 255)):
    """
    用 PIL 在 cv_img（BGR numpy）上写中文/emoji，返回修改后的图像。
    pos: (x, y) 为文字左上角坐标
    color: BGR 元组
    """
    if font is None:
        font = FONT_NORMAL
    # BGR -> RGB -> PIL
    pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(pil_img)
    # PIL 用 RGB
    rgb_color = (color[2], color[1], color[0])
    draw.text(pos, text, font=font, fill=rgb_color)
    # PIL RGB -> BGR numpy
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def put_text_pil_rgb(rgb_img, text, pos, font=None, color=(255, 255, 255)):
    """
    直接操作 RGB numpy 数组（annotated 图像在绘制阶段是 RGB）
    color: RGB 元组
    """
    if font is None:
        font = FONT_NORMAL
    pil_img = Image.fromarray(rgb_img)
    draw    = ImageDraw.Draw(pil_img)
    draw.text(pos, text, font=font, fill=color)
    return np.array(pil_img)


# =======================
# 1. 初始化 MediaPipe GestureRecognizer
# =======================
model_path = r"D:\bishe_2026_04_07\hdj\pose_task\gesture_recognizer.task"

BaseOptions             = mp.tasks.BaseOptions
GestureRecognizer       = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode       = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

recognizer = GestureRecognizer.create_from_options(options)

# =======================
# 手部骨架连接定义（21关键点）
# =======================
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

# RGB 颜色（因为 annotated 是 RGB）
HAND_COLORS = {
    "Left":  (100, 100, 255),   # RGB 蓝
    "Right": (255, 100, 100),   # RGB 红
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

# RGB 颜色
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

# =======================
# 辅助函数
# =======================

def calc_angle(p1, p2, p3):
    v1 = np.array([p1[0]-p2[0], p1[1]-p2[1]], dtype=float)
    v2 = np.array([p3[0]-p2[0], p3[1]-p2[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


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
    cv2.ellipse(img, (x1+radius, y1+radius), (radius,radius), 180,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y1+radius), (radius,radius), 270,  0, 90, color, thickness)
    cv2.ellipse(img, (x1+radius, y2-radius), (radius,radius),  90,  0, 90, color, thickness)
    cv2.ellipse(img, (x2-radius, y2-radius), (radius,radius),   0,  0, 90, color, thickness)


def draw_hand_skeleton(image, hand_landmarks, h, w):
    points = {}
    for idx, lm in enumerate(hand_landmarks):
        points[idx] = (int(lm.x * w), int(lm.y * h))

    for i in range(len(PALM)-1):
        p1, p2 = PALM[i], PALM[i+1]
        if p1 in points and p2 in points:
            cv2.line(image, points[p1], points[p2], (180,180,180), 2)

    for finger_pts, color in zip(FINGERS, FINGER_COLORS):
        for i in range(len(finger_pts)-1):
            p1, p2 = finger_pts[i], finger_pts[i+1]
            if p1 in points and p2 in points:
                cv2.line(image, points[p1], points[p2], color, 3)

    for idx, (x, y) in points.items():
        r = 8 if idx in [4,8,12,16,20] else 5
        cv2.circle(image, (x, y), r, (255,255,255), -1)
        cv2.circle(image, (x, y), r, (60,60,60), 1)

    return points


def draw_gesture_label(annotated_rgb, x1, y1, x2, gesture_name, score, hand_label, g_color):
    """用 PIL 绘制手势标签（支持中文）"""
    zh_name, emoji = GESTURE_DISPLAY.get(gesture_name, (gesture_name, ""))
    line1 = f"{hand_label}  {zh_name}  ({gesture_name})"
    line2 = f"confidence: {score:.2f}"

    # 估算文字高度
    lh = 24
    sh = 18
    box_h = lh + sh + 14
    box_w = max(len(line1)*13, 200)

    lx = max(0, x1)
    ly = max(box_h + 4, y1 - 4)

    # 半透明背景（用 numpy 混合）
    overlay = annotated_rgb.copy()
    cv2.rectangle(overlay, (lx, ly-box_h), (lx+box_w, ly), g_color[::-1], -1)  # BGR for cv2
    # annotated_rgb 是 RGB，g_color 也是 RGB
    cv2.rectangle(annotated_rgb, (lx, ly-box_h), (lx+box_w, ly),
                  (g_color[2], g_color[1], g_color[0]), -1)
    cv2.addWeighted(overlay, 0.5, annotated_rgb, 0.5, 0, annotated_rgb)

    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, line1, (lx+6, ly-box_h+4),
        font=FONT_NORMAL, color=(255,255,255))
    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, line2, (lx+6, ly-sh-4),
        font=FONT_SMALL, color=(200,255,200))


def draw_info_panel(annotated_rgb, hand_results, depth_frame=None):
    """右侧信息面板（全部用 PIL 渲染中文）"""
    h_img, w_img, _ = annotated_rgb.shape
    panel_w = 270
    panel_x = w_img - panel_w - 10

    # 半透明面板背景
    overlay = annotated_rgb.copy()
    cv2.rectangle(overlay, (panel_x-8, 10), (w_img-10, h_img-10), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.5, annotated_rgb, 0.5, 0, annotated_rgb)

    annotated_rgb[:] = put_text_pil_rgb(
        annotated_rgb, "[ 手部信息面板 ]",
        (panel_x, 14), font=FONT_NORMAL, color=(180,220,255))

    y_cursor = 44

    for hand_lm, handedness, gestures in hand_results:
        hand_label = handedness[0].display_name
        h_color    = HAND_COLORS.get(hand_label, (255,255,255))

        annotated_rgb[:] = put_text_pil_rgb(
            annotated_rgb, f"── {hand_label} Hand ──",
            (panel_x, y_cursor), font=FONT_NORMAL, color=h_color)
        y_cursor += 26

        if gestures:
            g_name  = gestures[0].category_name
            g_score = gestures[0].score
            zh, emoji = GESTURE_DISPLAY.get(g_name, (g_name, ""))
            g_color = GESTURE_COLORS.get(g_name, (200,200,200))

            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"手势: {zh}",
                (panel_x, y_cursor), font=FONT_NORMAL, color=g_color)
            y_cursor += 22
            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"类别: {g_name}",
                (panel_x, y_cursor), font=FONT_SMALL, color=(220,220,220))
            y_cursor += 20
            annotated_rgb[:] = put_text_pil_rgb(
                annotated_rgb, f"置信度: {g_score:.2f}",
                (panel_x, y_cursor), font=FONT_SMALL, color=(200,255,200))
            y_cursor += 22

        # 深度
        if depth_frame is not None:
            lm0 = hand_lm[0]
            dh, dw = depth_frame.get_height(), depth_frame.get_width()
            wx = int(np.clip(lm0.x*dw, 0, dw-1))
            wy = int(np.clip(lm0.y*dh, 0, dh-1))
            dist = depth_frame.get_distance(wx, wy)
            if dist > 0:
                annotated_rgb[:] = put_text_pil_rgb(
                    annotated_rgb, f"深度: {dist:.3f} m",
                    (panel_x, y_cursor), font=FONT_SMALL, color=(0,255,200))
                y_cursor += 22

        # 关节角度
        pts = {idx: (int(lm.x*w_img), int(lm.y*h_img))
               for idx, lm in enumerate(hand_lm)}

        angle_defs = [
            ("拇指",   2, 3, 4),
            ("食指",   6, 7, 8),
            ("中指",  10,11,12),
            ("无名指",14,15,16),
            ("小指",  18,19,20),
        ]

        annotated_rgb[:] = put_text_pil_rgb(
            annotated_rgb, "手指弯曲角度:",
            (panel_x, y_cursor), font=FONT_SMALL, color=(180,180,255))
        y_cursor += 20

        for i, (fname, a, b, c) in enumerate(angle_defs):
            if a in pts and b in pts and c in pts:
                angle = calc_angle(pts[a], pts[b], pts[c])
                bar_len = int(angle / 180.0 * 75)
                annotated_rgb[:] = put_text_pil_rgb(
                    annotated_rgb, f"  {fname}: {angle:.1f}°",
                    (panel_x, y_cursor), font=FONT_SMALL, color=(220,220,220))
                # 进度条
                cv2.rectangle(annotated_rgb,
                              (panel_x+148, y_cursor+2),
                              (panel_x+148+bar_len, y_cursor+11),
                              FINGER_COLORS[i], -1)
                y_cursor += 19

        y_cursor += 8
        cv2.line(annotated_rgb, (panel_x-4, y_cursor), (w_img-14, y_cursor), (80,80,80), 1)
        y_cursor += 10

        if y_cursor > h_img - 20:
            break


# =======================
# 2. 初始化 RealSense
# =======================
pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16,  30)
config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)

pipeline.start(config)
align = rs.align(rs.stream.color)

frame_timestamp_ms = 0
fps        = 30
show_depth = True

print("=" * 50)
print("  MediaPipe 手势识别 已启动（中文显示修复版）")
print("  按 'q' 退出，按 'd' 切换深度图")
print("=" * 50)

try:
    while True:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=10000)
        except RuntimeError:
            print("等待帧超时，重试...")
            continue

        aligned_frames = align.process(frames)
        depth_frame    = aligned_frames.get_depth_frame()
        color_frame    = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())   # RGB

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_image)
        frame_timestamp_ms += int(1000 / fps)
        result = recognizer.recognize_for_video(mp_image, frame_timestamp_ms)

        annotated = color_image.copy()
        h_img, w_img, _ = annotated.shape

        hand_results = []
        if result.hand_landmarks:
            for idx in range(len(result.hand_landmarks)):
                hand_lm    = result.hand_landmarks[idx]
                handedness = result.handedness[idx]
                gestures   = result.gestures[idx] if result.gestures else []
                hand_results.append((hand_lm, handedness, gestures))

        for hand_lm, handedness, gestures in hand_results:
            hand_label = handedness[0].display_name
            h_color_rgb = HAND_COLORS.get(hand_label, (200,200,200))
            h_color_bgr = (h_color_rgb[2], h_color_rgb[1], h_color_rgb[0])

            points = draw_hand_skeleton(annotated, hand_lm, h_img, w_img)

            x1, y1, x2, y2 = get_bounding_box(points, w_img, h_img)
            draw_rounded_rect(annotated, x1, y1, x2, y2, h_color_bgr, radius=12, thickness=2)

            if gestures:
                g_name  = gestures[0].category_name
                g_score = gestures[0].score
                g_color = GESTURE_COLORS.get(g_name, h_color_rgb)
                draw_gesture_label(annotated, x1, y1, x2, g_name, g_score,
                                   hand_label, g_color)

        if hand_results:
            draw_info_panel(annotated, hand_results, depth_frame)

        # 左上角状态（用 PIL）
        num_hands    = len(hand_results)
        status_color = (100,255,100) if num_hands > 0 else (120,120,120)
        annotated[:] = put_text_pil_rgb(
            annotated,
            f"检测到手: {num_hands}  |  目标帧率: {fps} FPS",
            (10, 8), font=FONT_NORMAL, color=status_color)

        # RGB → BGR 显示
        display_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        cv2.imshow('Hand Gesture Recognition', display_bgr)

        if show_depth:
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            cv2.imshow('Depth Stream', depth_colormap)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("退出。")
            break
        elif key == ord('d'):
            show_depth = not show_depth
            if not show_depth:
                cv2.destroyWindow('Depth Stream')

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    recognizer.close()
    print("资源已释放。")