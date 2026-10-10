import pybullet as p
import time
import pybullet_data
import os

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = r"D:\bishe_2026_04_07\my_sim"  # my_sim 文件夹
URDF_ARM_FILE = os.path.join(BASE_DIR, "urdf", "ec66_description.urdf")  # 机械臂 URDF
URDF_GRIPPER_FILE = os.path.join(BASE_DIR, "jawasm1", "robot", "jawasm1.urdf")  # 夹爪 URDF

# ============================================================
# 连接到物理引擎
# ============================================================
cid = p.connect(p.GUI)  # 使用GUI进行可视化
if cid < 0:
    p.connect(p.GUI)

# 设置仿真环境
p.setGravity(0, 0, -9.81)

# 加载环境模型（例如平面）
planeId = p.loadURDF(pybullet_data.getDataPath() + "/plane.urdf")

# ============================================================
# 加载机械臂（EC66）
# ============================================================
print(f"[INFO] 加载机械臂 URDF: {URDF_ARM_FILE}")
robot_arm_id = p.loadURDF(
    URDF_ARM_FILE,
    basePosition=[0, 0, 0],
    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
    useFixedBase=True,
    flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
)

# ============================================================
# 加载夹爪（Jawasm1）
# ============================================================
print(f"[INFO] 加载夹爪 URDF: {URDF_GRIPPER_FILE}")
robot_gripper_id = p.loadURDF(
    URDF_GRIPPER_FILE,
    basePosition=[0, 0, 0.15],  # 设置夹爪的位置，相对机械臂
    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
    useFixedBase=False,  # 夹爪不固定在原地
    flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
)

# ============================================================
# 打印关节信息（机械臂）
# ============================================================
num_joints = p.getNumJoints(robot_arm_id)
print(f"[INFO] 机械臂共有 {num_joints} 个关节：")
revolute_joints = []
for i in range(num_joints):
    info = p.getJointInfo(robot_arm_id, i)
    joint_name = info[1].decode("utf-8")
    joint_type = info[2]
    type_str = {0: "REVOLUTE", 1: "PRISMATIC", 2: "SPHERICAL",
                3: "PLANAR",   4: "FIXED"}.get(joint_type, "UNKNOWN")
    print(f"  关节 {i:2d}: {joint_name:<30s}  类型: {type_str}")
    if joint_type == p.JOINT_REVOLUTE:
        revolute_joints.append(i)
print(f"[INFO] 旋转关节索引: {revolute_joints}")

# 设置机械臂的初始零位
for ji in revolute_joints:
    p.resetJointState(robot_arm_id, ji, 0.0)

# ============================================================
# 打印关节信息（夹爪）
# ============================================================
num_gripper_joints = p.getNumJoints(robot_gripper_id)
print(f"[INFO] 夹爪共有 {num_gripper_joints} 个关节：")
for i in range(num_gripper_joints):
    info = p.getJointInfo(robot_gripper_id, i)
    joint_name = info[1].decode("utf-8")
    joint_type = info[2]
    type_str = {0: "REVOLUTE", 1: "PRISMATIC", 2: "SPHERICAL",
                3: "PLANAR",   4: "FIXED"}.get(joint_type, "UNKNOWN")
    print(f"  关节 {i:2d}: {joint_name:<30s}  类型: {type_str}")

# 设置夹爪的初始零位
for ji in range(num_gripper_joints):
    p.resetJointState(robot_gripper_id, ji, 0.0)

# ============================================================
# 设置相机视角
# ============================================================
p.resetDebugVisualizerCamera(
    cameraDistance=1.5,
    cameraYaw=50,
    cameraPitch=-35,
    cameraTargetPosition=[0, 0, 0.5]
)

# ============================================================
# 连接机械臂和夹爪（使用关节连接）
# ============================================================
# 假设机械臂的末端执行器连接到夹爪的基座，通常需要根据实际的 URDF 配置和关节位置来调整
# 这里我们使用虚拟的关节作为示例：
p.createConstraint(
    parentBodyUniqueId=robot_arm_id,
    parentLinkIndex=num_joints - 1,  # 假设末端执行器连接
    childBodyUniqueId=robot_gripper_id,
    childLinkIndex=0,  # 夹爪基座连接
    jointType=p.JOINT_FIXED,
    jointAxis=[0, 0, 1],
    parentFramePosition=[0, 0, 0],  # 假设连接点在末端执行器位置
    childFramePosition=[0, 0, 0]   # 假设连接点在夹爪基座
)

# ============================================================
# 仿真主循环
# ============================================================
p.setRealTimeSimulation(1)  # 开启实时仿真，无需手动 stepSimulation
print("[INFO] 仿真开始，关闭窗口或按 Ctrl+C 退出...")

try:
    while True:
        time.sleep(0.1)  # 主线程只需保持存活，物理由后台线程驱动
except KeyboardInterrupt:
    print("\n[INFO] 用户中断，退出仿真。")
finally:
    p.disconnect()
    print("[INFO] 已断开物理引擎连接。")