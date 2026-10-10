import time
import numpy as np
import math

useNullSpace = 1
ikSolver = 0
pandaEndEffectorIndex =  6#8
pandaNumDofs = 6

ll = [-6]*pandaNumDofs
#upper limits for null space (todo: set them to proper range)
ul = [6]*pandaNumDofs
#joint ranges for null space (todo: set them to proper range)
jr = [6]*pandaNumDofs
#restposes for null space
# jointPositions=[0.98, 0.458, 0.31, -2.24, -0.30, 2.66, 2.32, 0.02, 0.02]
# jointPositions = [0.0, 0.2, -0.5, -1.0, 0.0, 1.2, 0.5, 0.02, 0.02]
jointPositions = [1.5, -1.4, 1.5, -2.0, 1.6, 1.8,  0.02, 0.02]
rp = jointPositions

class PandaSim(object):
  def __init__(self, bullet_client, offset):
    self.bullet_client = bullet_client
    self.bullet_client.setPhysicsEngineParameter(solverResidualThreshold=0)#设置物理引擎求解器的残差阈值为0（可能影响求解精度或速度）。
    self.offset = np.array(offset)
    
    #print("offset=",offset)
    flags = self.bullet_client.URDF_ENABLE_CACHED_GRAPHICS_SHAPES
    self.legos=[]
    
    self.bullet_client.loadURDF("tray/traybox.urdf", [0.45+offset[0], 0+offset[1], 0.0+offset[2]], [-0.5, -0.5, -0.5, 0.5], flags=flags)
    self.legos.append(self.bullet_client.loadURDF("lego/lego.urdf",np.array([0.55, 0.3, 0.1])+self.offset, flags=flags))
    self.bullet_client.changeVisualShape(self.legos[0],-1,rgbaColor=[1,0,0,1])#改变第一个 lego 块的视觉形状：将颜色改为红色（RGBA: 1,0,0,1）。-1 表示修改所有链接的可视形状。
    self.legos.append(self.bullet_client.loadURDF("lego/lego.urdf",np.array([0.35, 0.3, 0.1])+self.offset, flags=flags))
    self.legos.append(self.bullet_client.loadURDF("lego/lego.urdf",np.array([0.55, 0.3, -0.1])+self.offset, flags=flags))
    self.sphereId = self.bullet_client.loadURDF("sphere_small.urdf",np.array( [0.45, 0.3, 0.0])+self.offset, flags=flags)
    self.bullet_client.loadURDF("sphere_small.urdf",np.array( [0.45, 0.3, 0.1])+self.offset, flags=flags)
    self.bullet_client.loadURDF("sphere_small.urdf",np.array( [0.45, 0.3, -0.1])+self.offset, flags=flags)
    
    orn=[-0.707107,0.0 , 0.0,  0.707107]
    # orn=[-0.707107, 0.0, 0.0, 0.707107]#p.getQuaternionFromEuler([-math.pi/2,math.pi/2,0]),绕 X 轴旋转 -90 度（或绕 X 轴正方向旋转 270°）。
    eul = self.bullet_client.getEulerFromQuaternion([-0.5, -0.5, -0.5, 0.5])

    #ec66_with_hand.urdf
    self.panda = self.bullet_client.loadURDF(r"D:\bishe_2026_04_07\my_sim\franka_panda\ec66_with_hand.urdf", np.array([0,0,0])+self.offset, orn, useFixedBase=True, flags=flags)
    # self.panda = self.bullet_client.loadURDF(r"D:\bishe_2026_04_07\my_sim\franka_panda\panda.urdf", np.array([0,0,0])+self.offset, orn, useFixedBase=True, flags=flags)
    
    index = 0
    self.state = 0
    self.control_dt = 1./240.
    self.finger_target = 0
    self.gripper_height = 0.2

    #create a constraint to keep the fingers centered
    #创建一个齿轮约束，连接关节9和关节10（通常是左右手指关节），
    #使得它们反向同步运动（gearRatio=-1），这样抓取时手指对称开合。
    c = self.bullet_client.createConstraint(self.panda,
                       9,
                       self.panda,
                       10,
                       jointType=self.bullet_client.JOINT_GEAR,
                       jointAxis=[1, 0, 0],
                       parentFramePosition=[0, 0, 0],
                       childFramePosition=[0, 0, 0])
    self.bullet_client.changeConstraint(c, gearRatio=-1, erp=0.1, maxForce=50)

    print("机械臂关节数量", self.bullet_client.getNumJoints(self.panda)) 
   
    #重置关节状态
    for j in range(self.bullet_client.getNumJoints(self.panda)):
      self.bullet_client.changeDynamics(self.panda, j, linearDamping=0, angularDamping=0)
      info = self.bullet_client.getJointInfo(self.panda, j)
      #print("info=",info)
      jointName = info[1]
      jointType = info[2]
      if (jointType == self.bullet_client.JOINT_PRISMATIC):
        self.bullet_client.resetJointState(self.panda, j, jointPositions[index]) 
        print("index_JOINT_PRISMATIC", index)
        index=index+1
      if (jointType == self.bullet_client.JOINT_REVOLUTE):
        self.bullet_client.resetJointState(self.panda, j, jointPositions[index]) 
        print("index_JOINT_REVOLUTE", index)
        index=index+1
    self.t = 0.


  def reset(self):
    pass
  
  #读取键盘事件。当数字键1~6被按下时，state设置为对应数字；
  #当按键释放时，state重置为0。用于手动控制抓取动作。
  def update_state(self):
    keys = self.bullet_client.getKeyboardEvents()
    if len(keys)>0:
      for k,v in keys.items():
        if v&self.bullet_client.KEY_WAS_TRIGGERED:
          if (k==ord('1')):
            self.state = 1
          if (k==ord('2')):
            self.state = 2
          if (k==ord('3')):
            self.state = 3
          if (k==ord('4')):
            self.state = 4
          if (k==ord('5')):
                self.state = 5
          if (k==ord('6')):
                self.state = 6
        if v&self.bullet_client.KEY_WAS_RELEASED:
            self.state = 0


  def step(self):
    if self.state==6:  #闭合手指
      self.finger_target = 0.01
    if self.state==5:  #张开手指
      self.finger_target = 0.04 
    self.bullet_client.submitProfileTiming("step")
    self.update_state()#读取键盘按键
    #print("self.state=",self.state)
    #print("self.finger_target=",self.finger_target)

    target_h1 = 0.22  #下去抓东西的高度
    target_h2 = 0.4
    alpha = 0.9 #0.99
    if self.state==1 or self.state==2 or self.state==3 or self.state==4 or self.state==7:
      #gripper_height = 0.034
      self.gripper_height = alpha * self.gripper_height + (1.-alpha)*target_h1
      if self.state == 2 or self.state == 3 or self.state == 7:
        self.gripper_height = alpha * self.gripper_height + (1.-alpha)*target_h2
      
      t = self.t
      self.t += self.control_dt
      pos = [self.offset[0]+0.2 * math.sin(1.5 * t), self.offset[1]+self.gripper_height, self.offset[2]+-0.6 + 0.1 * math.cos(1.5 * t)]
      
      if self.state == 3 or self.state== 4:
        pos, o = self.bullet_client.getBasePositionAndOrientation(self.legos[0])
        # pos = [pos[0], self.gripper_height, pos[2]]
        pos = [pos[0], self.gripper_height, pos[2]]
        self.prev_pos = pos

      if self.state == 7:
        pos = self.prev_pos
        diffX = pos[0] - self.offset[0]
        diffZ = pos[2] - (self.offset[2]-0.6)
        self.prev_pos = [self.prev_pos[0] - diffX*0.1, self.prev_pos[1], self.prev_pos[2]-diffZ*0.1]

      # orn = self.bullet_client.getQuaternionFromEuler([0., 0., 0.])
      orn = self.bullet_client.getQuaternionFromEuler([0., math.pi/2, 0.])
      # orn = self.bullet_client.getQuaternionFromEuler([math.pi/2.,0.,0.])
      self.bullet_client.submitProfileTiming("IK")
      jointPoses = self.bullet_client.calculateInverseKinematics(self.panda, pandaEndEffectorIndex, pos, orn, ll, ul, jr, rp)
      # jointPoses = self.bullet_client.calculateInverseKinematics(self.panda,pandaEndEffectorIndex, pos, orn, ll, ul,
      #   jr, rp, maxNumIterations=20)
      self.bullet_client.submitProfileTiming()
      
      # for i in range(pandaNumDofs):
      #   self.bullet_client.setJointMotorControl2(self.panda, i, self.bullet_client.POSITION_CONTROL, jointPoses[i],force=5 * 240.)
      for i in range(pandaNumDofs):
        self.bullet_client.setJointMotorControl2(self.panda, i + 1, self.bullet_client.POSITION_CONTROL, jointPoses[i], force=240.)  

      # # 打印关节角度（单位：弧度）
      # joint_angles = [self.bullet_client.getJointState(self.panda, i)[0] for i in range(pandaNumDofs)]
      # print("关节角度（弧度）：", joint_angles)      
      #target for fingers

    for i in [9,10]:
      self.bullet_client.setJointMotorControl2(self.panda, i, self.bullet_client.POSITION_CONTROL,self.finger_target ,force= 10)
    self.bullet_client.submitProfileTiming()

'''继承PandaSim，重写update_state实现自动状态机。
  state_t：当前状态已持续的时间。
  cur_state：状态列表中的索引。
  states：依次要经历的状态序列：0（空闲？）, 3（对准物体）, 5（张开手指）, 4（抓取？）, 6（闭合手指）, 3（再次对准）, 7（归中）。
  state_durations：每个状态持续的时间（秒）。'''
class PandaSimAuto(PandaSim):
  def __init__(self, bullet_client, offset):
    PandaSim.__init__(self, bullet_client, offset)
    self.state_t = 0
    self.cur_state = 0
    self.states=[0,3,5,4,6,3,7]
    # self.states=[0,0,0,0,0,0,0]
    self.state_durations=[1,1,1,2,1,1, 10]
  
  #每步增加计时，超过当前状态的持续时间后切换到下一个状态，
  #并重置计时器。这样自动执行抓取序列。
  def update_state(self):
    self.state_t += self.control_dt
    if self.state_t > self.state_durations[self.cur_state]:
      self.cur_state += 1
      if self.cur_state>=len(self.states):
        self.cur_state = 0
      self.state_t = 0
      self.state=self.states[self.cur_state]
      print("self.state=",self.state)
