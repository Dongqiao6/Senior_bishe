import pybullet as p
import pybullet_data
import time
import numpy as np

# 启动仿真
p.connect(p.GUI)
p.resetSimulation()
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.setRealTimeSimulation(0)

# 加载平面和机械臂模型
p.loadURDF("plane.urdf", [0, 0, 0], [0, 0, 0, 1])
targid = p.loadURDF(r"D:\bishe_2026_04_07\my_sim\franka_panda\ec66_with_hand.urdf", [0, 0, 0], [0, 0, 0, 1], useFixedBase=True)
obj_of_focus = targid

# 无限循环进行仿真展示
while True:
    # 获取机械臂的位置和姿态
    focus_position, _ = p.getBasePositionAndOrientation(targid)
    
    # 更新相机位置，使其聚焦在机械臂上
    p.resetDebugVisualizerCamera(cameraDistance=3, cameraYaw=0, cameraPitch=-40, cameraTargetPosition=focus_position)
    
    # 进行仿真步骤
    p.stepSimulation()
    
    # 为了减少CPU负担，可以加一个延时
    time.sleep(0.01)
