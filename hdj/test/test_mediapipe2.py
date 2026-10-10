import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp

# =======================
# 1. 初始化 MediaPipe Pose
# =======================

model_path = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = PoseLandmarker.create_from_options(options)

# =======================
# 2. 初始化 RealSense
# =======================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)

pipeline.start(config)

frame_timestamp_ms = 0
fps = 30

# 手臂关键点编号
LEFT_ARM = [11, 13, 15]
RIGHT_ARM = [12, 14, 16]

try:
    while True:

        try:
            frames = pipeline.wait_for_frames(timeout_ms=10000)
        except RuntimeError:
            print("等待摄像头帧超时")
            continue

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        frame_rgb = color_image

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        frame_timestamp_ms += int(1000 / fps)

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        annotated_image = frame_rgb.copy()

        if result.pose_landmarks:

            for pose_landmarks in result.pose_landmarks:

                h, w, _ = annotated_image.shape
                points = {}

                # 1️画关键点
                for idx, landmark in enumerate(pose_landmarks):

                    if landmark.visibility < 0.5:
                        continue

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    points[idx] = (x, y)

                    # 判断左右手臂
                    if idx in LEFT_ARM:
                        color = (255, 0, 0)  # 蓝色（左臂）
                    elif idx in RIGHT_ARM:
                        color = (0, 0, 255)  # 红色（右臂）
                    else:
                        color = (0, 255, 0)  # 绿色（其它点）

                    cv2.circle(annotated_image, (x, y), 6, color, -1)

                    # 显示编号
                    cv2.putText(
                        annotated_image,
                        str(idx),
                        (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA
                    )

                # 2️⃣ 画左手臂连线
                for i in range(len(LEFT_ARM) - 1):
                    if LEFT_ARM[i] in points and LEFT_ARM[i+1] in points:
                        cv2.line(
                            annotated_image,
                            points[LEFT_ARM[i]],
                            points[LEFT_ARM[i+1]],
                            (255, 0, 0),
                            3
                        )

                # 3️⃣ 画右手臂连线
                for i in range(len(RIGHT_ARM) - 1):
                    if RIGHT_ARM[i] in points and RIGHT_ARM[i+1] in points:
                        cv2.line(
                            annotated_image,
                            points[RIGHT_ARM[i]],
                            points[RIGHT_ARM[i+1]],
                            (0, 0, 255),
                            3
                        )

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )

        cv2.imshow('Depth Stream', depth_colormap)
        cv2.imshow('Pose Detection', annotated_image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()