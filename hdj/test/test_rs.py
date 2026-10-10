import pyrealsense2 as rs
import numpy as np
import cv2  # 导入OpenCV

# 初始化管道
pipeline = rs.pipeline()
config = rs.config()

# 配置深度流和颜色流
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# 开始流传输
pipeline.start(config)

try:
    while True:  # 循环获取帧数据并显示
        # 等待帧
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if depth_frame and color_frame:
            # 获取深度数据
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # 显示深度图像
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            cv2.imshow('Depth Stream', depth_colormap)

            # 显示颜色图像
            cv2.imshow('Color Stream', color_image)

            # 按下 'q' 键退出
            key = cv2.waitKey(1)
            if key == ord('q'):
                break

finally:
    # 停止流传输
    pipeline.stop()
    cv2.destroyAllWindows()  # 关闭OpenCV显示窗口                             +6
#     3-9*258.014/7
#    <>JL KMINOUXBCGHVYZ 