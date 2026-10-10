import pyrealsense2 as rs
import numpy as np
import cv2

# 获取RealSense上下文，查询所有已连接的设备
ctx = rs.context()
devices = ctx.query_devices()
device_count = len(devices)
print(f"检测到 {device_count} 个RealSense设备")

if device_count == 0:
    print("未找到任何RealSense设备，程序退出。")
    exit()

# 用于存储每个设备的pipeline和相关信息
pipelines = []
device_infos = []

# 为每个设备创建pipeline并配置流
for i, dev in enumerate(devices):
    # 获取设备序列号，用于窗口标题
    serial = dev.get_info(rs.camera_info.serial_number)
    name = dev.get_info(rs.camera_info.name)
    print(f"设备 {i}: {name} (序列号: {serial})")

    # 创建pipeline并配置
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)  # 指定设备序列号
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)

    # 启动pipeline
    pipeline.start(config)

    # 保存pipeline和序列号供后续使用
    pipelines.append({
        'pipeline': pipeline,
        'serial': serial,
        'name': name
    })

try:
    while True:
        # 为每个设备获取帧
        for dev in pipelines:
            pipeline = dev['pipeline']
            serial = dev['serial']

            # 等待帧（每个设备独立等待）
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()

            if depth_frame and color_frame:
                # 转换为numpy数组
                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())

                # 深度图像处理：转换为伪彩色
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_image, alpha=0.03),
                    cv2.COLORMAP_JET
                )

                # 颜色图像格式转换：RGB -> BGR（OpenCV显示需要BGR）
                color_bgr = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

                # 显示深度和彩色图像，窗口标题包含设备序列号
                cv2.imshow(f'Depth - {serial}', depth_colormap)
                cv2.imshow(f'Color - {serial}', color_bgr)

        # 按下 'q' 键退出
        key = cv2.waitKey(1)
        if key == ord('q'):
            break

finally:
    # 停止所有pipeline并关闭窗口
    for dev in pipelines:
        dev['pipeline'].stop()
    cv2.destroyAllWindows()