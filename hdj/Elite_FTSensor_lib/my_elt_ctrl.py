import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from Elite_FTSensor_lib.elite_ci import Elt


class MyEltCtrl(Elt):

    def __init__(self, **kwargs):
        # 设置ip并连接上Elite
        super().__init__(**kwargs)
        self.transparent_flag = False

    def init_elt(self, end_tool_len=0, tool_num=0):
        # todo init

        """
        设置机械臂工具中心，相当于添加末端工具坐标系与机械臂末端的变换矩阵
        会相应改变示教器上显示的直角坐标数据，也会改变读取的机械臂姿态，此时读取到的是末端工具坐标系到基坐标系的变换
        调用逆运动学接口要输入末端工具的XYZRPY
        """
        self.cmdSetTCP([0, 0, end_tool_len, 0, 0, 0], tool_num)

        res = self.getRobotState()
        if res == 4:
            # 清除报警
            self.clearAlarm()
            time.sleep(0.5)

        # 获取同步状态
        res = self.getMotorStatus()
        if res == 0:
            # 同步伺服编码器数据
            self.syncMotorStatus()
            time.sleep(0.5)

        # 获取机械臂伺服状态
        res = self.getServoStatus()
        if res == 0:
            # 设置机械臂伺服状态ON
            self.setServoStatus(1)
            time.sleep(0.5)

    def transparent_enable(self, speed=10):
        # 获取当前机器人是否处于透传状态
        res = self.getTransparentTransmissionState()
        if not res:
            # 初始化透传服务
            self.transparentTransmissionInit(lookahead=500, t=10, smoothness=0.1)
            time.sleep(0.5)
        self.setSpeed(speed)
        self.transparent_flag = True

    def reach_init_pose(self, init_pose, speed=20):
        if isinstance(init_pose, np.ndarray):
            init_pose = init_pose.tolist()

        init_joint = self.inverseKinematic(init_pose)
        self.moveByJoint(init_joint, speed)
        self.wait_stop()
        print("Robot reach init point={}\n".format(init_pose))

    def wait_stop(self):
        while True:
            time.sleep(0.01)
            res = self.getRobotState()
            if res == 0:
                break
            elif res == 4:
                print("Alarm")
                break

    def joint_change_limit(self, next_joint, max_limit=10):
        """
        限制相邻两个点的每个关节角度不超过 max_limit
        """
        curr_joint = self.getRobotPos()  # 获取当前关节角

        for i in range(6):
            if abs(curr_joint[i] - next_joint[i]) > max_limit:
                print("！！！第" + str(i + 1) + "轴，角度变化超出设定阈值！！！  " + str(next_joint[i] - curr_joint[i]))
                print("plan_joint: {}   curr_joint: {}".format(next_joint[i], curr_joint[i]))
                next_joint[i] = curr_joint[i] + max_limit * np.sign(next_joint[i] - curr_joint[i])

        return next_joint

    def move_elt(self, target, speed=20, is_pose=True):
        if isinstance(target, np.ndarray):
            target = target.tolist()

        if is_pose:  # target_point是位姿，需转换为关节角，输入RPY单位类型：1弧度 0角度；输出角度
            target_joint = self.inverseKinematic(target)
        else:
            target_joint = target

        if self.transparent_flag:
            target_joint = self.joint_change_limit(target_joint)
            self.ttPutServoJointToBuf(target_joint)
        else:
            self.moveByJoint(target_joint, speed)
            self.wait_stop()


if __name__ == "__main__":

    elt = MyEltCtrl()
    if elt.conSuc:
        elt.init_elt(end_tool_len=108, tool_num=1)

        # elt.transparent_enable()

        result = elt.getRobotPose()
        print("机器人当前位姿：", result)

        # init_pose = [-500, -100, 100, 3.14, 0, 1.57]
        # elt.reach_init_pose(init_pose, speed=30)

        # elt.transparent_enable()  # 调用moveByJoint后会关闭透传，需要重新开启

        # target_pose = [-500, -100, 151, 3.14, 0, 1.57]
        # target_joint = elt.inverseKinematic(target_pose)
        # print("目标位姿：", target_pose)
        # print("目标关节角：", target_joint[:6])

        # elt.move_elt(target_pose, speed=10)
        # print("已运动到目标位姿")

        # init_pose = [-500, -100, 200, 3.14, 0, 1.57]
        # elt.reach_init_pose(init_pose, speed=30)

        # elt.transparent_enable()

        # target_pose = [-500, -100, 201, 3.14, 0, 1.57]
        # target_joint = elt.inverseKinematic(target_pose)
        # print("目标位姿：", target_pose)
        # print("目标关节角：", target_joint[:6])

        # elt.move_elt(target_pose, speed=10)
        # print("已运动到目标位姿")
        
        # init_pose = np.array([-500, -100, 200, 3.14, 0, 1.57])
        # delta_pose = np.array([-1, 2, -2, 0.2, -0.15, 0.02])
        # normal_pose = init_pose + np.array([0, 0, delta_pose[2], 0, 0, 0])
        # # elt.setSpeed(10)
        # elt.move_elt(init_pose + delta_pose, speed=20)
        
        # target_joint = elt.inverseKinematic(normal_pose.tolist())
        # elt.moveByLine(target_joint, 0, 10, 10, 10)

        # np.set_printoptions(precision=3, suppress=True)
        # while True:
        #     curr_pose = np.array(elt.getRobotPose())
        #     compensate_pose = normal_pose - curr_pose
        #     print(compensate_pose)

        #     # 检测机器人是否停止
        #     res = elt.getRobotState()
        #     if res == 0:
        #         break

        #     time.sleep(0.05)
