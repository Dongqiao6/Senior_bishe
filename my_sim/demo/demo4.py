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
targid = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], [0, 0, 0, 1], useFixedBase=True)
obj_of_focus = targid

# 获取机械臂的关节数量
num_joints = p.getNumJoints(targid)

# 设置目标关节位置（末端执行器的位置）
# 确保 target_joint_angles 的长度与 num_joints 一致
target_joint_angles = [0, -0.5, 0, -1.5, 0, 1, 0]  # 示例目标角度（根据需要调整）

# 检查一下 target_joint_angles 长度是否与 num_joints 匹配
assert len(target_joint_angles) == num_joints, "The number of target positions should match the number of joints!"

# 设置控制的参数
max_force = 100  # 设置最大力矩
joint_positions = [0] * num_joints  # 当前机械臂的角度

# 无限循环进行仿真展示
while True:
    # 获取机械臂的位置和姿态
    focus_position, _ = p.getBasePositionAndOrientation(targid)
    
    # 更新相机位置，使其聚焦在机械臂上
    p.resetDebugVisualizerCamera(cameraDistance=3, cameraYaw=0, cameraPitch=-40, cameraTargetPosition=focus_position)
    
    # 控制关节运动
    p.setJointMotorControlArray(
        targid,
        jointIndices=range(num_joints),
        controlMode=p.POSITION_CONTROL,
        targetPositions=target_joint_angles,
        forces=[max_force] * num_joints
    )
    
    # 进行仿真步骤
    p.stepSimulation()
    
    # 为了减少CPU负担，可以加一个延时
    time.sleep(0.01)