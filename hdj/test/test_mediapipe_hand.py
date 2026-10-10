import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp

# =======================
# 1. 初始化 MediaPipe Hand Landmarker
# =======================

model_path = r"/home/yanglab/下载/hdj/pose_task/hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,                          # 最多检测2只手
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)

# =======================
# 手部关键点连接关系（21个关键点）
# =======================
# 手腕
WRIST = 0

# 大拇指: 1-2-3-4
THUMB = [0, 1, 2, 3, 4]

# 食指: 5-6-7-8
INDEX_FINGER = [0, 5, 6, 7, 8]

# 中指: 9-10-11-12
MIDDLE_FINGER = [0, 9, 10, 11, 12]

# 无名指: 13-14-15-16
RING_FINGER = [0, 13, 14, 15, 16]

# 小指: 17-18-19-20
PINKY = [0, 17, 18, 19, 20]

# 手掌横向连线（关节根部连线）
PALM = [0, 5, 9, 13, 17, 0]

FINGERS = [THUMB, INDEX_FINGER, MIDDLE_FINGER, RING_FINGER, PINKY]

# 每根手指对应的颜色 (BGR)
FINGER_COLORS = [
    (0, 128, 255),    # 大拇指 - 橙色
    (0, 255, 0),      # 食指   - 绿色
    (255, 0, 255),    # 中指   - 紫色
    (0, 255, 255),    # 无名指 - 黄色
    (255, 128, 0),    # 小指   - 蓝橙色
]

# 左右手颜色标记 (用于手腕标注)
HAND_COLORS = {
    "Left":  (255, 80, 80),   # 左手 - 蓝色
    "Right": (80, 80, 255),   # 右手 - 红色
}

# =======================
# 辅助函数：计算手指关节角度
# =======================
def calc_angle(p1, p2, p3):
    """计算三点之间的夹角（度数），p2为顶点"""
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def draw_hand(image, hand_landmarks, handedness_label, depth_frame=None):
    """在图像上绘制手部骨架、关键点及深度信息"""
    h, w, _ = image.shape
    points = {}

    # 提取所有关键点像素坐标
    for idx, lm in enumerate(hand_landmarks):
        x = int(lm.x * w)
        y = int(lm.y * h)
        points[idx] = (x, y)

    # ---- 绘制手掌横向连线 ----
    for i in range(len(PALM) - 1):
        p1, p2 = PALM[i], PALM[i + 1]
        if p1 in points and p2 in points:
            cv2.line(image, points[p1], points[p2], (200, 200, 200), 2)

    # ---- 绘制每根手指骨架 ----
    for finger_pts, color in zip(FINGERS, FINGER_COLORS):
        for i in range(len(finger_pts) - 1):
            p1, p2 = finger_pts[i], finger_pts[i + 1]
            if p1 in points and p2 in points:
                cv2.line(image, points[p1], points[p2], color, 3)

    # ---- 绘制关键点 ----
    for idx, (x, y) in points.items():
        # 指尖（4,8,12,16,20）用大圆，其余用小圆
        radius = 8 if idx in [4, 8, 12, 16, 20] else 5
        cv2.circle(image, (x, y), radius, (255, 255, 255), -1)
        cv2.circle(image, (x, y), radius, (50, 50, 50), 1)

        # 显示关键点编号（只显示指尖和根部）
        if idx in [0, 4, 8, 12, 16, 20]:
            cv2.putText(image, str(idx), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)

    # ---- 显示手的左右标签 ----
    wrist = points.get(0)
    if wrist:
        label_color = HAND_COLORS.get(handedness_label, (255, 255, 255))
        cv2.putText(image, handedness_label, (wrist[0] - 20, wrist[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, label_color, 2, cv2.LINE_AA)

        # ---- 深度信息 ----
        if depth_frame is not None:
            wx, wy = wrist
            # 限制坐标范围
            wx = max(0, min(wx, depth_frame.get_width() - 1))
            wy = max(0, min(wy, depth_frame.get_height() - 1))
            dist = depth_frame.get_distance(wx, wy)
            if dist > 0:
                cv2.putText(image,
                            f"Depth: {dist:.2f}m",
                            (wrist[0] - 20, wrist[1] + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2, cv2.LINE_AA)

    # ---- 计算并显示手指弯曲角度（以食指为例） ----
    angle_configs = [
        ("Thumb",  [2, 3, 4]),
        ("Index",  [6, 7, 8]),
        ("Middle", [10, 11, 12]),
        ("Ring",   [14, 15, 16]),
        ("Pinky",  [18, 19, 20]),
    ]
    return points, angle_configs


# =======================
# 2. 初始化 RealSense
# =======================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)

# 深度与彩色流对齐
pipeline.start(config)
align = rs.align(rs.stream.color)

frame_timestamp_ms = 0
fps = 30

print("手部姿态检测已启动，按 'q' 键退出...")
print("提示：请将手放在摄像头前方 0.3m ~ 1.5m 范围内")

try:
    while True:

        # ---- 获取帧 ----
        try:
            frames = pipeline.wait_for_frames(timeout_ms=10000)
        except RuntimeError:
            print("等待摄像头帧超时，正在重试...")
            continue

        # 深度与彩色对齐
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        # ---- 转为 numpy 数组 ----
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())  # RGB

        # ---- MediaPipe 推理 ----
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=color_image
        )

        frame_timestamp_ms += int(1000 / fps)
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # ---- 绘制结果（在 RGB 副本上） ----
        annotated_image = color_image.copy()

        # 右上角显示检测到的手数量
        num_hands = len(result.hand_landmarks) if result.hand_landmarks else 0
        cv2.putText(annotated_image,
                    f"Hands detected: {num_hands}",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 100), 2, cv2.LINE_AA)

        # 角度信息面板起始 y 坐标
        panel_y = 80

        if result.hand_landmarks:
            for hand_idx, (hand_landmarks, handedness) in enumerate(
                    zip(result.hand_landmarks, result.handedness)):

                # 获取左/右手标签
                hand_label = handedness[0].display_name  # "Left" 或 "Right"

                # 绘制骨架 & 关键点
                points, angle_configs = draw_hand(
                    annotated_image, hand_landmarks, hand_label, depth_frame
                )

                # ---- 计算并显示各手指角度 ----
                h_img, w_img, _ = annotated_image.shape
                x_offset = 10 + hand_idx * 200  # 多只手并排显示

                cv2.putText(annotated_image,
                            f"[{hand_label}] Angles:",
                            (x_offset, panel_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            HAND_COLORS.get(hand_label, (255, 255, 255)), 1, cv2.LINE_AA)

                for j, (fname, (a, b, c)) in enumerate(angle_configs):
                    if a in points and b in points and c in points:
                        angle = calc_angle(points[a], points[b], points[c])
                        text = f"  {fname}: {angle:.1f}deg"
                        cv2.putText(annotated_image, text,
                                    (x_offset, panel_y + 22 * (j + 1)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                                    (220, 220, 220), 1, cv2.LINE_AA)

        # ---- 彩色 → BGR 用于 OpenCV 显示 ----
        display_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

        # ---- 深度伪彩色图 ----
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )

        # ---- 显示窗口 ----
        cv2.imshow('Hand Pose Detection (Color)', display_image)
        cv2.imshow('Depth Stream', depth_colormap)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("用户退出。")
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    landmarker.close()
    print("资源已释放。")