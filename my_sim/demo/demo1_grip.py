import pybullet as p
import time
import pybullet_data

# 启动 PyBullet 仿真环境
physicsClient = p.connect(p.GUI)  # 使用GUI进行可视化

# 设置仿真环境
p.setGravity(0, 0, -9.81)

# 加载环境模型（例如平面）
planeId = p.loadURDF(pybullet_data.getDataPath() + "/plane.urdf")

# 加载你的夹爪URDF模型
robot_urdf_path = r"D:\bishe_2026_04_07\my_sim\jawasm1\robot\jawasm1.urdf"  # 替换为您的 URDF 文件路径
robot_id = p.loadURDF(robot_urdf_path, basePosition=[0, 0, 0.1])

# 设置相机视角
p.resetDebugVisualizerCamera(cameraDistance=1.5, cameraYaw=50, cameraPitch=-35, cameraTargetPosition=[0, 0, 0])

# 仿真运行
while True:
    p.stepSimulation()
    time.sleep(1./240.)  # 控制仿真帧率