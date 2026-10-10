import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Elite_FTSensor_lib.my_elt_ctrl import MyEltCtrl
from Elite_FTSensor_lib.force_receiver import *
import math
import time
import numpy as np
# import cv2
import glob
import threading  # 引入线程库
import os
import csv
from datetime import datetime


# anchor_x=22.15
# anchor_y=-14.88
# anchor_z=23.86

elt = MyEltCtrl()
if elt.conSuc:
    elt.init_elt(end_tool_len=0, tool_num=1)
    result = elt.getRobotPose()
    print("机器人当前位姿：", result)
    # inhole_pose = [-426.84732280812295, -299.98078699656626, 186.67020958482686, 3.14, 0, -1.57]
    # start_pose= [-426.84732280812295+anchor_y, -301.08078699656626+anchor_x, 186.67020958482686+anchor_z, 3.14, 0, -1.57]
    # print("外部表面原点姿态：", start_pose)
    # elt.move_elt(start_pose,speed=10)

    # init_pose= [-500.0, -2.976, 433.184, -3.08, 0, -2.21]
    # init_pose= [-485.4,-53.7,496.3, -3.08, 0, -2.21]
    # init_pose= [-513.69, 92.136, 495.903, -3.08, 0, -2.21]
    # init_pose= [-513.69, 92.136, 450.903, -3.08, 0, -2.21]
    init_pose= [-437.55, 154.501, 471.975, -3.08, 0, -2.21]

    print("初始化姿态：", init_pose)
    elt.move_elt(init_pose,speed=10)