import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp

# =======================
# 1. 初始化 MediaPipe Pose
# =======================

model_path = r"/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"  # 修改为你的模型路径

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

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)

pipeline.start(config)

# 帧时间戳计数
frame_timestamp_ms = 0
fps = 30  # RealSense 设置的是30FPS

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

        # =======================
        # 3. 获取图像
        # =======================

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # RealSense 已经是 RGB8 格式
        frame_rgb = color_image

        # 转换为 MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        # 更新时间戳（必须递增）
        frame_timestamp_ms += int(1000 / fps)

        # =======================
        # 4. 姿势检测
        # =======================

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # =======================
        # 5. 绘制关键点
        # =======================

        annotated_image = frame_rgb.copy()

        if result.pose_landmarks:

            for pose_landmarks in result.pose_landmarks:

                for landmark in pose_landmarks:
                    x = int(landmark.x * annotated_image.shape[1])
                    y = int(landmark.y * annotated_image.shape[0])

                    cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)

        # =======================
        # 6. 显示图像
        # =======================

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