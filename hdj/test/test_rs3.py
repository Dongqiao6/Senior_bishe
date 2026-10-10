import pyrealsense2 as rs
import numpy as np
import cv2
import threading
import queue
import time
import os
import subprocess

# 可选：设置Qt字体路径（根据实际情况修改或注释掉）
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts"

# 队列
realsense_queue = queue.Queue(maxsize=2)
other_cam_queue = queue.Queue(maxsize=2)
running = True

# ==================== 辅助函数：获取摄像头列表 ====================
def get_v4l2_devices():
    """调用 v4l2-ctl --list-devices 并解析输出，返回设备名称到节点列表的映射"""
    devices = {}
    try:
        output = subprocess.check_output(["v4l2-ctl", "--list-devices"], universal_newlines=True)
        current_dev = None
        for line in output.splitlines():
            if not line.strip():
                continue
            if line[0] != '\t' and ':' in line:
                current_dev = line.strip()
                devices[current_dev] = []
            elif line.startswith('\t') and current_dev:
                node = line.strip()
                devices[current_dev].append(node)
        return devices
    except Exception as e:
        print(f"无法运行 v4l2-ctl，请确保已安装 v4l-utils: {e}")
        return None

def list_cameras():
    """打印可用的摄像头设备"""
    devices = get_v4l2_devices()
    if devices:
        print("检测到的摄像头设备：")
        for name, nodes in devices.items():
            print(f"  {name}")
            for node in nodes:
                print(f"    {node}")
    else:
        print("未检测到任何摄像头设备。")

# ==================== RealSense 捕获线程 ====================
def realsense_capture():
    global running
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)

    try:
        pipeline.start(config)
        print("RealSense 初始化成功")
    except Exception as e:
        print(f"RealSense初始化失败: {e}")
        running = False
        return

    try:
        while running:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            color_image_bgr = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)

            if realsense_queue.full():
                try:
                    realsense_queue.get_nowait()
                except queue.Empty:
                    pass
            realsense_queue.put((color_image_bgr, depth_colormap))
    except Exception as e:
        print(f"RealSense线程异常: {e}")
    finally:
        pipeline.stop()
        print("RealSense线程结束")

# ==================== 另一个摄像头捕获线程 ====================
def other_camera_capture(camera_id):
    global running
    device_path = f"/dev/video{camera_id}"
    print(f"尝试打开摄像头 {camera_id} ({device_path})")

    # 检查设备文件是否存在
    if not os.path.exists(device_path):
        print(f"错误：设备文件 {device_path} 不存在")
        running = False
        return

    # 检查读写权限
    if not os.access(device_path, os.R_OK | os.W_OK):
        print(f"错误：没有权限访问 {device_path}，请将用户加入 video 组或使用 sudo")
        running = False
        return

    # 尝试多种后端
    backends_to_try = [cv2.CAP_V4L2, cv2.CAP_ANY]
    cap = None
    for backend in backends_to_try:
        print(f"尝试后端: {backend}")
        cap = cv2.VideoCapture(camera_id, backend)
        if cap.isOpened():
            print(f"使用后端 {backend} 成功打开摄像头")
            break
        else:
            cap.release()
            cap = None

    if cap is None:
        print(f"无法打开摄像头 {camera_id}（{device_path}），请检查设备是否被占用或驱动问题")
        os.system(f"lsof {device_path} 2>/dev/null || echo '无占用'")
        running = False
        return

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头实际分辨率: {actual_width} x {actual_height}")

    try:
        while running:
            ret, frame = cap.read()
            if not ret:
                print("另一个摄像头读取失败，可能已断开连接")
                running = False
                break

            if other_cam_queue.full():
                try:
                    other_cam_queue.get_nowait()
                except queue.Empty:
                    pass
            other_cam_queue.put(frame)
            time.sleep(0.01)
    except Exception as e:
        print(f"另一个摄像头线程异常: {e}")
    finally:
        # 增加短暂延迟，让内核完成未决操作，减少退出时的警告
        time.sleep(0.1)
        cap.release()
        print("另一个摄像头线程结束")

# ==================== 主线程：显示 ====================
def main():
    global running

    # 显示摄像头列表，帮助用户确认索引
    list_cameras()
    print("\n请根据上述列表确定 orbbec 摄像头对应的索引号，并修改代码中的 camera_id 变量")

    # ====================================================
    # 重要：请根据实际设备修改摄像头索引
    # 例如 orbbec 可能对应 /dev/video2，则 camera_id=2
    # ====================================================
    camera_id = 1  # 请修改为正确的索引

    realsense_thread = threading.Thread(target=realsense_capture)
    other_thread = threading.Thread(target=other_camera_capture, args=(camera_id,))

    realsense_thread.start()
    other_thread.start()

    # 创建OpenCV窗口
    win_realsense_color = "RealSense Color"
    win_realsense_depth = "RealSense Depth"
    win_other = "Other Camera"

    cv2.namedWindow(win_realsense_color, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_realsense_depth, cv2.WINDOW_NORMAL)
    cv2.namedWindow(win_other, cv2.WINDOW_NORMAL)

    try:
        while running:
            # 如果摄像头线程已停止且队列为空，退出
            if not running and realsense_queue.empty() and other_cam_queue.empty():
                print("所有摄像头已断开，退出程序")
                break

            realsense_data = None
            other_data = None
            try:
                realsense_data = realsense_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                other_data = other_cam_queue.get_nowait()
            except queue.Empty:
                pass

            if realsense_data is not None:
                color_img, depth_img = realsense_data
                cv2.imshow(win_realsense_color, color_img)
                cv2.imshow(win_realsense_depth, depth_img)

            if other_data is not None:
                cv2.imshow(win_other, other_data)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                running = False
                break

            time.sleep(0.01)
    except KeyboardInterrupt:
        print("用户中断")
    finally:
        running = False
        # 给子线程一点时间检测到标志并退出循环
        time.sleep(0.2)
        cv2.destroyAllWindows()
        realsense_thread.join()
        other_thread.join()
        print("程序正常退出")

if __name__ == "__main__":
    main()