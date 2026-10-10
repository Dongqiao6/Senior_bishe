import pybullet as p
import pybullet_data
import time
import os
import platform
import tempfile

# ============================================================
#  路径配置
# ============================================================
BASE_DIR  = r"D:\bishe_2026_04_07\my_sim"          # my_sim 文件夹
URDF_FILE = os.path.join(BASE_DIR, "urdf", "ec66_description.urdf")

# ============================================================
#  【关键修复】URDF 内 mesh 路径是 'elite_description/meshes/ec66/xxx.STL'
#  但你的文件夹结构是 my_sim/meshes/ec66/
#  解决方案：在 my_sim 下自动创建 elite_description/meshes 的 junction（目录软链接）
#  创建后结构变为：
#    my_sim/
#      elite_description/
#        meshes/  <── junction 指向 my_sim/meshes/
#      meshes/
#        ec66/
#          base_link.STL ...
# ============================================================
meshes_src = os.path.join(BASE_DIR, "meshes")
elite_dir  = os.path.join(BASE_DIR, "elite_description")
meshes_dst = os.path.join(elite_dir, "meshes")

if not os.path.exists(meshes_dst):
    os.makedirs(elite_dir, exist_ok=True)
    if platform.system() == "Windows":
        ret = os.system(f'mklink /J "{meshes_dst}" "{meshes_src}"')
        if ret == 0:
            print(f"[INFO] 已创建目录 junction: {meshes_dst} -> {meshes_src}")
        else:
            print(f"[WARN] junction 创建失败，尝试直接复制方案...")
            import shutil
            shutil.copytree(meshes_src, meshes_dst)
            print(f"[INFO] 已复制 meshes 到 {meshes_dst}")
    else:
        os.symlink(meshes_src, meshes_dst)
        print(f"[INFO] 已创建符号链接: {meshes_dst} -> {meshes_src}")
else:
    print(f"[INFO] elite_description/meshes 已存在，跳过创建")

# ============================================================
#  连接物理引擎（参考 addPlanarReflection.py 的写法）
# ============================================================
cid = p.connect(p.GUI)
if cid < 0:
    p.connect(p.GUI)

# 搜索路径设为 BASE_DIR，这样 'elite_description/meshes/ec66/xxx.STL' 可被找到
p.setAdditionalSearchPath(BASE_DIR)

# 参考 addPlanarReflection.py：先关闭渲染再加载，速度更快
p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 0)  # 关闭 CPU 软渲染，用 GPU

p.setGravity(0, 0, -9.8)
p.setTimeStep(1. / 240.)

# ============================================================
#  内嵌地面（无需外部 plane.urdf 文件）
# ============================================================
PLANE_URDF_STR = """<?xml version="1.0"?>
<robot name="plane">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="10 10 0.01"/></geometry>
      <material name="gray"><color rgba="0.5 0.5 0.5 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="10 10 0.01"/></geometry>
    </collision>
    <inertial>
      <mass value="0"/>
      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/>
    </inertial>
  </link>
</robot>"""

with tempfile.NamedTemporaryFile(mode='w', suffix='.urdf',
                                 delete=False, encoding='utf-8') as f:
    f.write(PLANE_URDF_STR)
    tmp_plane = f.name

plane_id = p.loadURDF(tmp_plane, basePosition=[0, 0, -0.005], useFixedBase=True)
os.unlink(tmp_plane)

# ============================================================
#  加载 EC66 机械臂
# ============================================================
print(f"[INFO] 加载 URDF: {URDF_FILE}")
robot_id = p.loadURDF(
    URDF_FILE,
    basePosition=[0, 0, 0],
    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
    useFixedBase=True,
    flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
)

# 加载完毕，恢复渲染（参考 addPlanarReflection.py）
p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

# ============================================================
#  打印关节信息
# ============================================================
num_joints = p.getNumJoints(robot_id)
print(f"[INFO] 机械臂共有 {num_joints} 个关节：")
revolute_joints = []
for i in range(num_joints):
    info = p.getJointInfo(robot_id, i)
    joint_name = info[1].decode("utf-8")
    joint_type = info[2]
    type_str = {0: "REVOLUTE", 1: "PRISMATIC", 2: "SPHERICAL",
                3: "PLANAR",   4: "FIXED"}.get(joint_type, "UNKNOWN")
    print(f"  关节 {i:2d}: {joint_name:<30s}  类型: {type_str}")
    if joint_type == p.JOINT_REVOLUTE:
        revolute_joints.append(i)
print(f"[INFO] 旋转关节索引: {revolute_joints}")

# 初始零位
for ji in revolute_joints:
    p.resetJointState(robot_id, ji, 0.0)

# 摄像头视角
p.resetDebugVisualizerCamera(
    cameraDistance=1.2,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0.4]
)

# ============================================================
#  仿真主循环（参考 addPlanarReflection.py 用 setRealTimeSimulation）
# ============================================================
p.setRealTimeSimulation(1)   # 开启实时仿真，无需手动 stepSimulation
print("[INFO] 仿真开始，关闭窗口或按 Ctrl+C 退出...")

try:
    while True:
        time.sleep(0.1)   # 主线程只需保持存活，物理由后台线程驱动
except KeyboardInterrupt:
    print("\n[INFO] 用户中断，退出仿真。")
finally:
    p.disconnect()
    print("[INFO] 已断开物理引擎连接。")