import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
import math

# =============================
# MediaPipe Pose 初始化
# =============================

model_path = "/home/yanglab/下载/hdj/pose_task/pose_landmarker_full.task"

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

# =============================
# RealSense 初始化
# =============================

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)

pipeline.start(config)

profile = pipeline.get_active_profile()
depth_stream = profile.get_stream(rs.stream.depth)

intrinsics = depth_stream.as_video_stream_profile().get_intrinsics()

frame_timestamp_ms = 0
fps = 30

# 只关注左臂
LEFT_ARM = [11, 13, 15]

# =============================
# 工具函数
# =============================

def get_depth_average(depth_image, x, y):

    h, w = depth_image.shape

    x1 = max(0, x-1)
    x2 = min(w-1, x+1)
    y1 = max(0, y-1)
    y2 = min(h-1, y+1)

    region = depth_image[y1:y2+1, x1:x2+1]

    depth = np.mean(region)

    return depth


# =============================
# 主循环
# =============================

def main():

    global frame_timestamp_ms

    try:

        while True:

            frames = pipeline.wait_for_frames()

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

            result = landmarker.detect_for_video(
                mp_image,
                frame_timestamp_ms
            )

            annotated_image = frame_rgb.copy()

            depths = {}

            if result.pose_landmarks:

                h, w, _ = annotated_image.shape

                for pose_landmarks in result.pose_landmarks:

                    for idx, landmark in enumerate(pose_landmarks):

                        if idx not in LEFT_ARM:
                            continue

                        if landmark.visibility < 0.5:
                            continue

                        x = int(np.clip(landmark.x * w, 0, w-1))
                        y = int(np.clip(landmark.y * h, 0, h-1))

                        depth_raw = get_depth_average(depth_image, x, y)

                        depth = depth_raw * 0.001  # mm -> m

                        depths[idx] = depth

                        # 画关键点
                        cv2.circle(
                            annotated_image,
                            (x,y),
                            8,
                            (0,255,0),
                            -1
                        )

                        # 在关键点旁边显示深度
                        cv2.putText(
                            annotated_image,
                            f"{idx}:{depth:.2f}m",
                            (x+10,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0,255,0),
                            2
                        )

            # =============================
            # 左上角显示三个关键点深度
            # =============================

            y_offset = 40

            for idx in LEFT_ARM:

                if idx in depths:

                    cv2.putText(
                        annotated_image,
                        f"Point {idx} depth: {depths[idx]:.3f} m",
                        (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,255),
                        2
                    )

                    y_offset += 30

            # =============================
            # 深度图可视化
            # =============================

            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )

            cv2.imshow("RealSense Pose", annotated_image)
            cv2.imshow("RealSense Depth", depth_colormap)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

    finally:

        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()