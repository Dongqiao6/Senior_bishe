import pybullet as p
import pybullet_data as pd
import math
import time
import numpy as np

import sys
sys.path.append(r'D:/bishe_2026_04_07/my_sim')
import demo2.panda_sim_grasp as panda_sim

#video requires ffmpeg available in path
createVideo=False
# createVideo=True
fps=240.
timeStep = 1./fps

if createVideo:
	p.connect(p.GUI, options="--minGraphicsUpdateTimeMs=0 --mp4=\"pybullet_grasp.mp4\" --mp4fps="+str(fps) )
else:
	p.connect(p.GUI)

#设置调试可视化器：启用 Y 轴向上（1 表示开启），
#关闭 GUI 面板（0 表示关闭，即不显示控制按钮等）。
p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP,1)
p.configureDebugVisualizer(p.COV_ENABLE_GUI,0)

#设置物理引擎参数：每毫秒最多可执行的命令数（用于提高仿真吞吐量，避免命令积压）。
p.setPhysicsEngineParameter(maxNumCmdPer1ms=1000)

'''重置调试可视化器的相机视角：
	cameraDistance=1.3：相机距离目标点的距离。
	cameraYaw=38：偏航角（度）。
	cameraPitch=-22：俯仰角（度）。
	cameraTargetPosition=[0.35,-0.13,0]：相机注视的目标点位置（世界坐标）。'''
p.resetDebugVisualizerCamera(cameraDistance=1.3, cameraYaw=38, cameraPitch=-22, cameraTargetPosition=[0.35,-0.13,0])

#将 PyBullet 自带的数据目录添加到模型搜索路径，便于后续加载 URDF 文件时使用相对路径。
p.setAdditionalSearchPath(pd.getDataPath())

p.setTimeStep(timeStep)
p.setGravity(0,-9.8,0)

#创建 PandaSimAuto 类的实例，传入 PyBullet 客户端 p 和偏移量 [0,0,0]（场景不偏移）。
#PandaSimAuto 是 panda_sim_grasp.py 中定义的子类，它会自动执行预设的抓取序列（状态机）。
panda = panda_sim.PandaSimAuto(p,[0,0,0])

panda.control_dt = timeStep

#启动状态日志记录：记录性能分析时间数据（STATE_LOGGING_PROFILE_TIMINGS），输出到文件 log.json。返回的 logId 用于后续停止记录。
logId = panda.bullet_client.startStateLogging(panda.bullet_client.STATE_LOGGING_PROFILE_TIMINGS, "log.json")

#提交一个名为 "start" 的性能分析计时点（用于记录开始时刻）。
panda.bullet_client.submitProfileTiming("start")


#开始一个循环，最多执行 100000 次仿真步。
for i in range (100000):
	panda.bullet_client.submitProfileTiming("full_step")#提交一个名为 "full_step" 的性能计时点，标记一个完整步的开始。
	panda.step()
	p.stepSimulation()

	#如果 createVideo 为真，则配置调试可视化器为“单步渲染”模式（确保每一帧都被渲染到视频中，即使仿真步很快也能捕获）
	if createVideo:
		p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING,1)
	#如果不录制视频，则让线程休眠 timeStep 秒，使仿真速度与真实时间大致同步（避免运行过快）。
	if not createVideo:
		time.sleep(timeStep)

	#提交一个结束计时点（不带参数，结束最近开始的计时块）。这里对应结束 "full_step" 的计时。
	panda.bullet_client.submitProfileTiming()


#循环结束后，再提交一个结束计时点（结束 "start" 的计时）。
panda.bullet_client.submitProfileTiming()

#停止状态日志记录，关闭 log.json 文件。
panda.bullet_client.stopStateLogging(logId)
	
