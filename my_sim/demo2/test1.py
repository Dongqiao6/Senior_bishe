import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
import pybullet as p
import pybullet_data as pd
import threading
import time
import os
import sys
from PIL import Image, ImageDraw, ImageFont

# 确保能找到你本地的 panda_sim_grasp 模块
sys.path.append(r'D:/bishe_2026_04_07/my_sim')
import demo2.panda_sim_grasp as panda_sim

# ==========================================
# 1. 共享状态类：用于线程间通信
# ==========================================
class SharedData:
    def __init__(self):
        self.current_gesture = "None"
        self.running = True

shared = SharedData()

# ==========================================
# 2. 视觉线程：获取435图像并提取手势
# ==========================================
def vision_thread_func():
    # 这里直接引用你 test_mediapipie_gesture2_win.py 里的关键逻辑
    # 为了简洁，我整合了必要的初始化部分
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    model_path = r"D:\bishe_2026_04_07\my_sim\pose_task\gesture_recognizer.task"
    
    # 字体加载（复用你的逻辑）
    def load_font(size=20):
        path = "C:/Windows/Fonts/msyh.ttc"
        return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default()
    
    font_normal = load_font(20)

    # MediaPipe 初始化
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )
    recognizer = vision.GestureRecognizer.create_from_options(options)

    # RealSense 初始化
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    pipeline.start(config)

    ts = 0
    print("[Vision] 视觉线程已启动，窗口已开启...")

    try:
        while shared.running:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue

            color_image = np.asanyarray(color_frame.get_data())
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_image)
            
            ts += 33
            result = recognizer.recognize_for_video(mp_image, ts)

            # 更新手势信号给仿真线程
            if result.gestures and len(result.gestures) > 0:
                gesture_name = result.gestures[0][0].category_name
                shared.current_gesture = gesture_name
            
            # 可视化部分（复用你代码中的绘图逻辑）
            # 这里简单演示：在窗口显示当前手势
            display_bgr = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
            cv2.putText(display_bgr, f"Gesture: {shared.current_gesture}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Hand Gesture Recognition (435i)', display_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                shared.running = False
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

# ==========================================
# 3. 仿真线程：调用 PandaSim 类控制夹爪
# ==========================================
def simulation_thread_func():
    # 初始化 PyBullet
    p.connect(p.GUI)
    p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP, 1)
    p.setAdditionalSearchPath(pd.getDataPath())
    p.setGravity(0, -9.8, 0)
    
    # 直接调用 panda_sim_grasp.py 里的类
    # 这里使用 PandaSim 基础类，如果你需要自动抓取逻辑可以使用 PandaSimAuto
    panda = panda_sim.PandaSim(p, [0, 0, 0])
    
    print("[Sim] PyBullet 仿真线程已启动...")

    try:
        while shared.running:
            # 根据手势修改 panda 实例的夹爪目标值
            # 握拳 (Closed_Fist) -> 闭合 (0.0)
            # 张开 (Open_Palm) -> 张开 (0.04)
            if shared.current_gesture == "Closed_Fist":
                panda.finger_target = 0.0
            elif shared.current_gesture == "Open_Palm":
                panda.finger_target = 0.04
            
            # 执行 panda_sim 里的 step 函数更新电机控制
            panda.step() 
            p.stepSimulation()
            time.sleep(1./240.)
            
    finally:
        p.disconnect()

# ==========================================
# 4. 主程序：启动多线程
# ==========================================
if __name__ == "__main__":
    v_thread = threading.Thread(target=vision_thread_func)
    s_thread = threading.Thread(target=simulation_thread_func)

    v_thread.start()
    s_thread.start()

    try:
        while shared.running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        shared.running = False

    v_thread.join()
    s_thread.join()
    print("程序已安全退出。")