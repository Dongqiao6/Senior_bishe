"""
法兰 PyBullet 可视化脚本
=========================
文件夹结构（三个文件放在同一目录）：
    flange/
    ├── flange.urdf       ← URDF 描述文件
    ├── flange.STL        ← 您的法兰 STL 文件
    └── show_flange.py    ← 本脚本

运行方式：
    cd flange
    pip install pybullet
    python show_flange.py

操作说明：
    - 鼠标左键拖拽：旋转视角
    - 鼠标右键拖拽：平移
    - 滚轮：缩放
    - 关闭窗口退出
"""

import pybullet as p
import pybullet_data
import time
import os

# ── 路径配置 ──────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
URDF_PATH  = os.path.join(SCRIPT_DIR, "flange.urdf")
STL_PATH   = os.path.join(SCRIPT_DIR, "flange.STL")

# ── 启动前检查 ────────────────────────────────────────────────
if not os.path.exists(URDF_PATH):
    raise FileNotFoundError(f"找不到 URDF 文件: {URDF_PATH}")
if not os.path.exists(STL_PATH):
    # 尝试小写后缀
    stl_lower = os.path.join(SCRIPT_DIR, "flange.stl")
    if os.path.exists(stl_lower):
        print(f"[提示] 找到小写后缀文件: {stl_lower}")
    else:
        raise FileNotFoundError(
            f"找不到 STL 文件: {STL_PATH}\n"
            "请确认 flange.STL 与本脚本在同一目录。"
        )

# ── 启动 PyBullet ─────────────────────────────────────────────
client = p.connect(p.GUI)
p.setAdditionalSearchPath(SCRIPT_DIR)        # 让 PyBullet 在脚本目录搜索 STL
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

# 设置初始视角：正面斜 45°，稍微俯视
p.resetDebugVisualizerCamera(
    cameraDistance=0.4,          # 距离（米），可按法兰实际尺寸调整
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0]
)

# 关闭默认的坐标轴显示，保持画面干净
p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)

# ── 加载地面（可选，注释掉则悬空显示）─────────────────────────
p.loadURDF("plane.urdf")

# ── 加载法兰 ──────────────────────────────────────────────────
print(f"[信息] 加载 URDF: {URDF_PATH}")
flange_id = p.loadURDF(
    URDF_PATH,
    basePosition=[0, 0, 0.01],          # 稍微抬离地面
    baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
    useFixedBase=True,
    flags=p.URDF_USE_INERTIA_FROM_FILE
)
print(f"[信息] 加载成功，body id = {flange_id}")

# ── 绘制坐标轴辅助线 ──────────────────────────────────────────
L = 0.05
p.addUserDebugLine([0,0,0], [L,0,0], [1,0,0], 2)   # X 红
p.addUserDebugLine([0,0,0], [0,L,0], [0,1,0], 2)   # Y 绿
p.addUserDebugLine([0,0,0], [0,0,L], [0,0,1], 2)   # Z 蓝

# ── 旋转滑块（可选，方便从各角度观察）────────────────────────
slider_yaw   = p.addUserDebugParameter("旋转 Yaw   (deg)", -180, 180, 0)
slider_pitch = p.addUserDebugParameter("旋转 Pitch (deg)", -180, 180, 0)
slider_roll  = p.addUserDebugParameter("旋转 Roll  (deg)", -180, 180, 0)

import math

print("[信息] 显示中，拖动滑块可旋转法兰，关闭窗口退出。")

# ── 主循环 ────────────────────────────────────────────────────
try:
    while True:
        yaw   = math.radians(p.readUserDebugParameter(slider_yaw))
        pitch = math.radians(p.readUserDebugParameter(slider_pitch))
        roll  = math.radians(p.readUserDebugParameter(slider_roll))

        orn = p.getQuaternionFromEuler([roll, pitch, yaw])
        p.resetBasePositionAndOrientation(flange_id, [0, 0, 0.01], orn)

        p.stepSimulation()
        time.sleep(1.0 / 240.0)

except p.error:
    pass

p.disconnect()
print("[信息] 已退出。")
