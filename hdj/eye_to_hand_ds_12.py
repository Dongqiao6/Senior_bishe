# combined_hand_tracking_simulation.py
import cv2
import numpy as np
import pyrealsense2 as rs
import mediapipe as mp
import math
import time
import os
from datetime import datetime
import threading
import queue
from collections import deque
import pybullet as p
import pybullet_data

# 全局变量用于线程间通信
f_move_shared = None
f_move_lock = threading.Lock()
tracking_running = True

# 灵巧手连接
left_hand = None
right_hand = None

try:
    from LinkerHand.linker_hand_api import LinkerHandApi
    left_hand = LinkerHandApi(hand_joint="L21", hand_type="left", can="PCAN_USBBUS1")
    print("灵巧手连接成功")
except Exception as e:
    print(f"灵巧手初始化失败: {e}")
    print("程序将继续运行，但不会控制灵巧手")
    left_hand = None
    right_hand = None

# 初始化MediaPipe手部模型
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2,  # 支持两只手
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)

# 手指关节索引（MediaPipe手部模型）
WRIST = 0
THUMB_CMC = 1  # 大拇指掌指关节
THUMB_MCP = 2   # 大拇指近端指骨关节
THUMB_IP = 3    # 大拇指指间关节
THUMB_TIP = 4   # 大拇指指尖
INDEX_FINGER_MCP = 5  # 食指掌指关节
INDEX_FINGER_PIP = 6  # 食指近端指骨关节
INDEX_FINGER_DIP = 7  # 食指远端指骨关节
INDEX_FINGER_TIP = 8  # 食指指尖
MIDDLE_FINGER_MCP = 9  # 中指掌指关节
MIDDLE_FINGER_PIP = 10 # 中指近端指骨关节
MIDDLE_FINGER_DIP = 11 # 中指远端指骨关节
MIDDLE_FINGER_TIP = 12 # 中指指尖
RING_FINGER_MCP = 13   # 无名指掌指关节
RING_FINGER_PIP = 14   # 无名指近端指骨关节
RING_FINGER_DIP = 15   # 无名指远端指骨关节
RING_FINGER_TIP = 16   # 无名指指尖
PINKY_MCP = 17         # 小指掌指关节
PINKY_PIP = 18         # 小指近端指骨关节
PINKY_DIP = 19         # 小指远端指骨关节
PINKY_TIP = 20         # 小指指尖

# 手指名称
finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# 手指根部关节索引
finger_roots = [THUMB_MCP, INDEX_FINGER_MCP, MIDDLE_FINGER_MCP, RING_FINGER_MCP, PINKY_MCP]

# 手指尖端关节索引
finger_tips = [THUMB_TIP, INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP]

# 手指指间关节索引
finger_pips = [THUMB_IP, INDEX_FINGER_PIP, MIDDLE_FINGER_PIP, RING_FINGER_PIP, PINKY_PIP]
# 手指远端指骨关节索引（DIP）
finger_dips = [THUMB_IP, INDEX_FINGER_DIP, MIDDLE_FINGER_DIP, RING_FINGER_DIP, PINKY_DIP]
# 手掌关键点索引，用于计算手掌平面（改进版本，使用更多稳定点）
palm_points = [
    WRIST,
    THUMB_CMC, THUMB_MCP,
    INDEX_FINGER_MCP,
    MIDDLE_FINGER_MCP,
    RING_FINGER_MCP,
    PINKY_MCP
]

class SimpleLandmark:
    """简单的 landmark 类，用于存储 3D 坐标"""
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

class HandXYZs:
    """模拟 MediaPipe hand_landmarks 对象的类"""
    def __init__(self):
        self.landmark = []
    
    def add_landmark(self, x, y, z):
        """添加一个 landmark"""
        self.landmark.append(SimpleLandmark(x, y, z))

# 校准状态标志
is_calibrating = False
calibration_saved = False

# 校准数据存储
calibration_data = {
    'wrist_to_middle_mcp': None,  # 手腕到中指MCP向量
    'wrist_to_index_mcp': None,   # 手腕到食指MCP向量
    'reference_palm_normal': None,  # 参考手掌法向量
    'finger_segment_lengths': {}   # 手指各段长度
}

# ========== 新增代码：添加暂停状态标志 ==========
paused = False
# ========== 新增代码结束 ==========

def clamp(value, min_val, max_val):
    """将值限制在最小值和最大值之间"""
    return max(min_val, min(value, max_val))

def calculate_angle(a, b, c):
    """计算由三点形成的角度"""
    # 计算向量
    ba = [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]]
    
    # 计算点积
    dot_product = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2]
    
    # 计算向量的模
    magnitude_ba = math.sqrt(ba[0]**2 + ba[1]**2 + ba[2]**2)
    magnitude_bc = math.sqrt(bc[0]**2 + bc[1]**2 + bc[2]**2)
    
    # 避免除以零的情况
    if magnitude_ba * magnitude_bc < 1e-6:
        return 0.0
    
    # 计算角度（弧度）
    angle_rad = math.acos(dot_product / (magnitude_ba * magnitude_bc))
    
    # 转换为角度
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg

def calculate_palm_normal(hand_landmarks, use_calibration=False):
    """计算手掌平面的法向量（改进版本）"""
    # 获取手掌关键点（使用更多稳定点）
    points = []
    for idx in palm_points:
        landmark = hand_landmarks.landmark[idx]
        points.append([landmark.x, landmark.y, landmark.z])
    
    points = np.array(points)
    
    # 计算主成分分析（PCA）来找到手掌平面
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    
    # 计算协方差矩阵
    cov_matrix = np.cov(points_centered, rowvar=False)
    
    # 计算特征值和特征向量
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # 找到最小特征值对应的特征向量（法向量）
    min_idx = np.argmin(eigenvalues)
    normal = eigenvectors[:, min_idx]
    
    # 确保法向量方向一致（指向相机）
    if normal[2] < 0:
        normal = -normal
        
    return normal

def project_vector_onto_plane(vector, plane_normal):
    """
    将向量投影到平面上
    参数:
        vector: 要投影的向量
        plane_normal: 平面法向量
    返回:
        投影后的向量
    """
    # 确保法向量是单位向量
    plane_normal = plane_normal / np.linalg.norm(plane_normal)
    
    # 计算向量在法向量上的投影
    projection_length = np.dot(vector, plane_normal)
    
    # 计算向量在平面上的投影
    projection_on_plane = vector - projection_length * plane_normal
    
    return projection_on_plane

def calculate_swing_angle(hand_xyzs, finger_idx, palm_normal):
    """
    计算手指的横摆角（swing angle）
    以手指掌指关节到手腕两点连线为基准向量，计算手指近端指骨关节与手指掌指关节的连线
    在手掌平面上的投影与基准向量的夹角
    """
    # 获取关键点
    wrist = hand_xyzs.landmark[WRIST]
    root_idx = finger_roots[finger_idx]
    pip_idx = finger_pips[finger_idx]
    
    # 获取3D坐标
    wrist_3d = np.array([wrist.x, wrist.y, wrist.z])
    root_3d = np.array([hand_xyzs.landmark[root_idx].x, 
                        hand_xyzs.landmark[root_idx].y, 
                        hand_xyzs.landmark[root_idx].z])
    pip_3d = np.array([hand_xyzs.landmark[pip_idx].x, 
                       hand_xyzs.landmark[pip_idx].y, 
                       hand_xyzs.landmark[pip_idx].z])
    
    # 计算基准向量：手腕到手指掌指关节
    reference_vector = root_3d - wrist_3d
    
    # 计算手指向量：手指掌指关节到近端指骨关节
    finger_vector = pip_3d - root_3d
    
    # 将两个向量投影到手掌平面上
    reference_on_plane = project_vector_onto_plane(reference_vector, palm_normal)
    finger_on_plane = project_vector_onto_plane(finger_vector, palm_normal)
    
    # 计算两个投影向量之间的夹角
    # 避免除零情况
    ref_norm = np.linalg.norm(reference_on_plane)
    finger_norm = np.linalg.norm(finger_on_plane)
    
    if ref_norm < 1e-6 or finger_norm < 1e-6:
        return 127  # 默认值，表示正前方
    
    # 计算夹角（弧度）
    cos_angle = np.dot(reference_on_plane, finger_on_plane) / (ref_norm * finger_norm)
    # 限制cos值在[-1, 1]范围内
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)
    
    # 确定方向：使用叉积判断方向
    cross_product = np.cross(reference_on_plane, finger_on_plane)
    # 计算叉积与手掌法向量的点积来判断方向
    direction = np.dot(cross_product, palm_normal)
    
    # 将角度映射到0-255范围
    # 127为中心值，向左为0-127，向右为127-255 
    if finger_idx==0:
        max_right_angle = 20.0
        max_left_angle = 20.0
    elif finger_idx==5:
        max_right_angle = 20.0
        max_left_angle = 20.0  
    else: 
        max_right_angle = 10.0
        max_left_angle = 10.0        
    if direction >= 0:  # 向右摆动  
        swing_value = 127 - (min(angle_deg, max_right_angle) / max_right_angle) * 127
        swing_value = max(0, int(swing_value))
    else:  # 向左摆动
        swing_value = 127 + (min(angle_deg, max_left_angle) / max_left_angle) * 128
        swing_value = min(255, int(swing_value))
    return swing_value

def get_finger_swing_angles(hand_landmarks, palm_normal):
    """
    计算每根手指的横摆角度
    
    参数:
        hand_landmarks: 手部关键点
        palm_normal: 手掌法向量
        
    返回:
        swing_angles: 包含每根手指横摆角度的列表 (0-255)
    """
    swing_angles = []
    
    # 计算每根手指的横摆角
    for i in range(len(finger_names)):
        swing_angle = calculate_swing_angle(hand_landmarks, i, palm_normal)
        swing_angles.append(swing_angle)
    
    return swing_angles

def create_finger_coordinate_system(hand_landmarks, finger_idx, palm_normal, handedness):
    """
    为单根手指创建局部坐标系（按照新要求）
    
    参数:
        hand_landmarks: 手部关键点
        finger_idx: 手指索引 (0:大拇指, 1:食指, 2:中指, 3:无名指, 4:小指)
        palm_normal: 手掌法向量
        handedness: 左右手信息（'Left'或'Right'）
    
    返回:
        coord_system: 手指的局部坐标系
    """
    # 获取手掌根部点（手腕）
    wrist = hand_landmarks.landmark[WRIST]
    wrist_3d = np.array([wrist.x, wrist.y, wrist.z])
    
    # 获取手指根部点(MCP关节)
    root_idx = finger_roots[finger_idx]
    root = hand_landmarks.landmark[root_idx]
    root_3d = np.array([root.x, root.y, root.z])
    
    # 计算Z轴：从手掌根部（手腕）指向手指根部
    z_axis = root_3d - wrist_3d
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-6:
        z_axis = np.array([0.0, 0.0, 1.0])
    else:
        z_axis = z_axis / z_norm
    
    # 计算Y轴：垂直于手掌平面和Z轴
    y_axis = np.cross(palm_normal, z_axis)
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-6:
        # 如果叉乘结果太小，尝试使用其他方法
        # 使用手掌法向量作为Y轴（近似）
        y_axis = palm_normal
        y_norm = np.linalg.norm(y_axis)
        if y_norm < 1e-6:
            y_axis = np.array([0.0, 1.0, 0.0])
        else:
            y_axis = y_axis / y_norm
    else:
        y_axis = y_axis / y_norm
    
    # 计算X轴：垂直于Y轴和Z轴
    x_axis = np.cross(y_axis, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis = x_axis / x_norm
    
    # 根据左右手调整X轴方向
    # 确保X轴正方向统一朝向大拇指方向
    if handedness == "Left":
        # 对于左手，大拇指在右侧，所以X轴应该指向右侧（正方向）
        # 当前X轴方向应该已经指向右侧，但我们需要确保一致性
        pass
    else:  # Right hand
        # 对于右手，大拇指在左侧，所以我们需要反转X轴
        x_axis = -x_axis
    
    # 确保坐标系是右手系
    if np.dot(np.cross(x_axis, y_axis), z_axis) < 0:
        y_axis = -y_axis
    
    return {
        'origin': root_3d,  # 原点在手掌根部(MCP关节)
        'x_axis': x_axis,
        'y_axis': y_axis,
        'z_axis': z_axis
    }

def transform_to_local_coordinate(point, coord_system):
    """
    将点转换到局部坐标系
    
    参数:
        point: 要转换的点 (3D)
        coord_system: 局部坐标系
        
    返回:
        local_point: 在局部坐标系中的点 (3D)
    """
    # 计算相对于原点的向量
    vector = point - coord_system['origin']
    
    # 计算在局部坐标系中的坐标
    x = np.dot(vector, coord_system['x_axis'])
    y = np.dot(vector, coord_system['y_axis'])
    z = np.dot(vector, coord_system['z_axis'])
    
    return np.array([x, y, z])

def get_finger_bend_angle(hand_xyzs, finger_idx):
    """
    使用三角函数计算手指弯曲角度
    
    参数:
        hand_landmarks: 手部关键点
        finger_idx: 手指索引 (0:大拇指, 1:食指, 2:中指, 3:无名指, 4:小指)
        
    返回:
        bend_angle: 手指弯曲角度 (0-160度)
    """
    # 如果没有标定数据，返回默认值
    if not calibration_saved or 'finger_segment_lengths' not in calibration_data or \
       finger_names[finger_idx] not in calibration_data['finger_segment_lengths']:
        return 180.0 
    
    # 获取手指关键点
    if finger_idx == 0:  # 大拇指
        mcp = hand_xyzs.landmark[THUMB_MCP]
        pip = hand_xyzs.landmark[THUMB_IP]
        dip = hand_xyzs.landmark[THUMB_TIP]
    else:  # 其他手指
        mcp = hand_xyzs.landmark[finger_roots[finger_idx]]
        pip = hand_xyzs.landmark[finger_pips[finger_idx]]
        dip = hand_xyzs.landmark[finger_dips[finger_idx]]
    
    # 计算实时的MCP到dip距离
    mcp_point = np.array([mcp.x, mcp.y, mcp.z])
    dip_point = np.array([dip.x, dip.y, dip.z])
    mcp_to_dip_length = np.linalg.norm(dip_point - mcp_point)
    
    # 获取标定的两段长度
    calibrated_lengths = calibration_data['finger_segment_lengths'][finger_names[finger_idx]]
    mcp_to_pip_length = calibrated_lengths['mcp_to_pip']
    pip_to_dip_length = calibrated_lengths['pip_to_dip']
    
    # 使用余弦定理计算角度: c² = a² + b² - 2ab*cos(C)
    # 其中 a = mcp_to_pip_length, b = pip_to_dip_length, c = mcp_to_dip_length
    # 求角C（MCP-PIP-dip角度的补角）
    
    # 检查边界情况
    max_possible_length = mcp_to_pip_length + pip_to_dip_length
    min_possible_length = abs(mcp_to_pip_length - pip_to_dip_length)
    
    # 限制实际距离在合理范围内
    mcp_to_dip_length = max(min_possible_length, min(max_possible_length, mcp_to_dip_length))
    
    denominator = 2 * mcp_to_pip_length * pip_to_dip_length
    if denominator < 1e-6:
        return 180.0
    
    # 使用余弦定理计算MCP-PIP-dip角度
    cos_angle = (mcp_to_pip_length**2 + pip_to_dip_length**2 - mcp_to_dip_length**2) / denominator
    
    # 限制cos值在[-1, 1]范围内
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    # 计算角度（弧度）
    angle_rad = math.acos(cos_angle)
    
    # 转换为角度
    angle_deg = math.degrees(angle_rad)
   
    # 因为我们计算的是MCP-PIP-dip角度，而我们需要的是手指弯曲角度（其补角）
    bend_angle = angle_deg
    if finger_idx==0:
        if bend_angle>130:
            bend_angle = 180
        elif bend_angle<50:
            bend_angle = 0
        else:
            bend_angle=((bend_angle-50)/80)*180        
    else:  # 其他手指
         if bend_angle>160:
            bend_angle = 180
         else:
            bend_angle=min(180 ,max(90, angle_deg))
         bend_angle=((bend_angle-90)/90)*180

    return bend_angle

# 新增函数：计算掌指关节（MCP）的弯曲角度
def get_mcp_bend_angle(hand_xyzs, finger_idx):
    """
    计算掌指关节（MCP）的弯曲角度
    利用腕部、MCP和PIP三个点组成三角形，计算MCP角度
    
    参数:
        hand_landmarks: 手部关键点
        finger_idx: 手指索引 (0:大拇指, 1:食指, 2:中指, 3:无名指, 4:小指)
        
    返回:
        mcp_angle: 掌指关节弯曲角度 (0-90度)
    """
    # 如果没有标定数据，返回默认值
    if not calibration_saved or 'finger_segment_lengths' not in calibration_data or \
       finger_names[finger_idx] not in calibration_data['finger_segment_lengths']:
        return 0.0  # 默认接近未弯曲状态
    
    # 获取关键点
    wrist = hand_xyzs.landmark[WRIST]
    if finger_idx == 0:  # 大拇指
        mcp = hand_xyzs.landmark[THUMB_MCP]
        pip = hand_xyzs.landmark[THUMB_IP]
    else:  # 其他手指
        mcp = hand_xyzs.landmark[finger_roots[finger_idx]]
        pip = hand_xyzs.landmark[finger_pips[finger_idx]]
    
    # 获取3D坐标
    wrist_point = np.array([wrist.x, wrist.y, wrist.z])
    mcp_point = np.array([mcp.x, mcp.y, mcp.z])
    pip_point = np.array([pip.x, pip.y, pip.z])
    
    # 计算实时距离
    wrist_to_pip_length = np.linalg.norm(pip_point - wrist_point)

    # 获取标定的两段长度
    calibrated_lengths = calibration_data['finger_segment_lengths'][finger_names[finger_idx]]
    wrist_to_mcp_calibrated = calibrated_lengths['wrist_to_mcp']
    mcp_to_pip_calibrated = calibrated_lengths['mcp_to_pip']
    
    # 使用余弦定理计算Wrist-MCP-PIP角度
    # 公式: cos(C) = (a² + b² - c²) / (2ab)
    # 其中 a=wrist_to_mcp_length, b=mcp_to_pip_length, c=wrist_to_pip_length
    denominator = 2 * wrist_to_mcp_calibrated * mcp_to_pip_calibrated
    if denominator < 1e-6:
        return 0.0
    
    cos_angle = (wrist_to_mcp_calibrated**2 + mcp_to_pip_calibrated**2 - wrist_to_pip_length**2) / denominator
    
    # 限制cos值在[-1, 1]范围内
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    # 计算角度（弧度）
    angle_rad = math.acos(cos_angle)
    
    # 转换为角度
    angle_deg = math.degrees(angle_rad)
    
    angle_deg = max(90.0, min(140.0, angle_deg))
    
    return angle_deg

def get_finger_angles(hand_xyzs, palm_normal):
    """
    计算每根手指的弯曲角度（基于三角函数）
    
    参数:
        hand_landmarks: 手部关键点
        palm_normal: 手掌法向量
        
    返回:
        angles: 包含每根手指角度的列表
    """
    angles = []
    
    # 其他手指角度计算（使用三角函数方法）
    for i in range(5):  # Index, Middle, Ring, Pinky
        # 计算手指弯曲角度（PIP关节）
        bend_angle = get_finger_bend_angle(hand_xyzs, i)
        angles.append(bend_angle)
        
        # 计算掌指关节弯曲角度（MCP关节）
        mcp_angle = get_mcp_bend_angle(hand_xyzs, i)
        angles.append(mcp_angle)
    
    return angles

def angle_to_flexibility(angles):
    """
    将手指弯曲角度映射为机器人灵活度(0~255)
    注意：0度表示手指完全弯曲(对应0)，160度表示手指伸直(对应255)
    
    参数:
        angles: 手指弯曲角度列表
        
    返回:
        flexibility: 映射后的灵活度，范围在0~255之间
    """
    flexibilities = []
    
    for i, angle in enumerate(angles):
        # 确保角度在有效范围内（防止异常值）
        angle_clamped = max(0, min(180, angle))
        
        # 根据不同角度索引进行特殊处理
        if i == 0:  #大拇指pip
            # 保持原样
            processed_angle = angle_clamped
        elif 1 <= i <= 9: 
            # 对于奇数索引（MCP关节角度），范围是0-90度
            if i % 2 == 1:  # MCP角度（奇数索引）               
                processed_angle = ((angle_clamped-90) / 50.0) * 255
            else:  # PIP角度（偶数索引，除了索引0）
                # 保持原样
                processed_angle = angle_clamped
        else:  
            processed_angle = angle_clamped
            
        if i % 2 == 1 and 1 <= i <= 9:  # MCP角度已处理过
            flexibility = int(processed_angle)
        else:  # PIP
            flexibility = int((processed_angle / 180.0) * 255)        
        # 转换为整数
        flexibilities.append(flexibility)
    
    return flexibilities

def calculate_real_world_distance(hand_landmarks, landmark1_idx, landmark2_idx, depth_frame, depth_intrin):
    """
    计算两个手部关键点之间的实际物理距离
    
    参数:
        hand_landmarks: 手部关键点数据
        landmark1_idx: 第一个关键点索引
        landmark2_idx: 第二个关键点索引
        depth_frame: 深度帧数据
        depth_intrin: 深度相机内参
        
    返回:
        distance: 实际距离（米）
    """
    # 获取两个关键点
    point1 = hand_landmarks.landmark[landmark1_idx]
    point2 = hand_landmarks.landmark[landmark2_idx]
    
    # 转换为像素坐标
    x1_pixel = clamp(int(point1.x * depth_intrin.width), 0, depth_intrin.width - 1)
    y1_pixel = clamp(int(point1.y * depth_intrin.height), 0, depth_intrin.height - 1)
    x2_pixel = clamp(int(point2.x * depth_intrin.width), 0, depth_intrin.width - 1)
    y2_pixel = clamp(int(point2.y * depth_intrin.height), 0, depth_intrin.height - 1)
    
    try:
        # 获取深度值
        depth1 = depth_frame.get_distance(x1_pixel, y1_pixel)
        depth2 = depth_frame.get_distance(x2_pixel, y2_pixel)
        
        # 检查深度值是否有效
        if depth1 <= 0 or depth2 <= 0:
            return 0.0
            
        # 转换为3D世界坐标
        point1_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x1_pixel, y1_pixel], depth1)
        point2_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x2_pixel, y2_pixel], depth2)
        
        # 计算实际物理距离（米）
        real_distance = np.linalg.norm(np.array(point1_3d) - np.array(point2_3d))
        return real_distance
    except Exception as e:
        print(f"计算实际距离错误: {e}")
        return 0.0

def start_calibration():
    """开始校准过程"""
    global is_calibrating
    is_calibrating = True
    print("开始校准，请将手放置在标准位置后按 's' 保存校准数据")

def save_calibration(hand_landmarks, depth_frame, depth_intrin):
    """保存校准数据（使用实际物理距离）"""
    global is_calibrating, calibration_saved
    
    if not is_calibrating:
        print("请先按 'b' 开始校准")
        return
    
    # 获取关键点
    wrist = hand_landmarks.landmark[WRIST]
    middle_mcp = hand_landmarks.landmark[MIDDLE_FINGER_MCP]
    index_mcp = hand_landmarks.landmark[INDEX_FINGER_MCP]
    
    # 计算向量（保持原有的归一化坐标向量）
    wrist_3d = np.array([wrist.x, wrist.y, wrist.z])
    middle_mcp_3d = np.array([middle_mcp.x, middle_mcp.y, middle_mcp.z])
    index_mcp_3d = np.array([index_mcp.x, index_mcp.y, index_mcp.z])
    
    # 保存相对向量（用于方向计算）
    calibration_data['wrist_to_middle_mcp'] = middle_mcp_3d - wrist_3d
    calibration_data['wrist_to_index_mcp'] = index_mcp_3d - wrist_3d
    
    # 计算并保存参考手掌法向量
    calibration_data['reference_palm_normal'] = calculate_palm_normal(hand_landmarks, use_calibration=False)
    
    # 计算并保存手指各段实际长度（使用物理距离）
    calibration_data['finger_segment_lengths'] = {}
    for i, finger_name in enumerate(finger_names):
        if i == 0:  # 大拇指
            mcp_idx = THUMB_MCP
            pip_idx = THUMB_IP
            tip_idx = THUMB_TIP
        else:  # 其他手指
            mcp_idx = finger_roots[i]
            pip_idx = finger_pips[i]
            tip_idx = finger_dips[i]

        # 计算实际物理长度（米） <<<< 修改点：使用实际物理距离计算
        wrist_to_mcp = calculate_real_world_distance(
            hand_landmarks, WRIST, mcp_idx, depth_frame, depth_intrin)
        mcp_to_pip = calculate_real_world_distance(
            hand_landmarks, mcp_idx, pip_idx, depth_frame, depth_intrin)
        pip_to_dip = calculate_real_world_distance(
            hand_landmarks, pip_idx, tip_idx, depth_frame, depth_intrin)
        
        # 保存长度（米） <<<< 修改点：保存实际物理长度
        segment_lengths = {
            'wrist_to_mcp': wrist_to_mcp,
            'mcp_to_pip': mcp_to_pip,
            'pip_to_dip': pip_to_dip  # 兼容性保持
        }
        
        calibration_data['finger_segment_lengths'][finger_name] = segment_lengths
    
    calibration_saved = True
    is_calibrating = False
    print("校准数据已保存（使用实际物理距离）")

def draw_palm_normal(image, hand_landmarks, palm_normal, depth_frame, depth_intrin):
    """绘制手掌法向量"""
    # 获取手腕点
    wrist = hand_landmarks.landmark[WRIST]
    x_pixel = clamp(int(wrist.x * image.shape[1]), 0, image.shape[1] - 1)
    y_pixel = clamp(int(wrist.y * image.shape[0]), 0, image.shape[0] - 1)
    
    # 获取手腕深度
    try:
        wrist_depth = depth_frame.get_distance(x_pixel, y_pixel)
        wrist_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x_pixel, y_pixel], wrist_depth)
        
        # 法向量起点（手腕位置）
        start_point = (x_pixel, y_pixel)
        
        # 法向量终点（在图像上的投影）
        # 将法向量延长以便可视化
        scale = 50
        end_3d = [
            wrist_3d[0] + palm_normal[0] * scale,
            wrist_3d[1] + palm_normal[1] * scale,
            wrist_3d[2] + palm_normal[2] * scale
        ]
        
        # 将3D终点投影到2D图像
        end_pixel = rs.rs2_project_point_to_pixel(depth_intrin, end_3d)
        end_point = (int(end_pixel[0]), int(end_pixel[1]))
        
        # 绘制法向量
        cv2.arrowedLine(image, start_point, end_point, (255, 255, 0), 3)  # 青色箭头
        cv2.putText(image, "Palm Normal", (start_point[0] + 10, start_point[1] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    except Exception as e:
        print(f"绘制手掌法向量错误: {e}")

def process_frame(image, depth_frame, depth_intrin, color_intrin):
    """处理每一帧图像"""
    # 转换为RGB格式
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 处理图像，检测手部
    results = hands.process(image_rgb)
    
    # 存储检测到的手的信息
    hands_data = []
    
    # 画面中只有一只同侧手
    right_hand_detected = False
    left_hand_detected=False

    # ========== 修改代码：添加暂停状态判断 ==========
    # 如果检测到手且未暂停
    if results.multi_hand_landmarks and results.multi_handedness and not paused:
    # ========== 修改代码结束 ==========
        for hand_idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
            # 获取左右手信息
            hand_label = handedness.classification[0].label
            hand_score = handedness.classification[0].score
            # 检查是否为两只同侧手
            if hand_label == "Right" and right_hand_detected:
                continue  
            if hand_label == "Left" and left_hand_detected:
                continue              
            # 只处理置信度高的结果
            if hand_score < 0.8:
                continue
                
            # 设置颜色方案
            if hand_label == "Left":
                skeleton_color = (147, 20, 255)  # 紫色 (BGR)
                text_color = (147, 20, 255)      # 紫色
                left_hand_detected=True
            else:  # Right hand
                skeleton_color = (0, 165, 255)   # 橙色 (BGR)
                text_color = (0, 165, 255)       # 橙色
                right_hand_detected = True
                
            # 绘制手部关键点和连接线
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=skeleton_color, thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=skeleton_color, thickness=2, circle_radius=2))
            
            # 获取手腕点（0号点）
            wrist = hand_landmarks.landmark[WRIST]
            
            # 确保坐标在图像范围内
            x_pixel = clamp(int(wrist.x * image.shape[1]), 0, image.shape[1] - 1)
            y_pixel = clamp(int(wrist.y * image.shape[0]), 0, image.shape[0] - 1)
            
            try:
                # 获取手腕点的深度值
                wrist_depth = depth_frame.get_distance(x_pixel, y_pixel)
                
                # 将像素坐标转换为3D坐标
                wrist_3d = rs.rs2_deproject_pixel_to_point(
                    depth_intrin, [x_pixel, y_pixel], wrist_depth)
            except Exception as e:
                print(f"手腕点深度获取错误: {e}")
                wrist_3d = [0, 0, 0]
            hand_xyzs = HandXYZs()
            for i in range(21):  # MediaPipe手部模型有21个关键点
                landmark = hand_landmarks.landmark[i]
                # 转换为像素坐标
                x_pixel = clamp(int(landmark.x * image.shape[1]), 0, image.shape[1] - 1)
                y_pixel = clamp(int(landmark.y * image.shape[0]), 0, image.shape[0] - 1)
                
                try:
                    # 获取深度值
                    depth = depth_frame.get_distance(x_pixel, y_pixel)
                
                    point_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x_pixel, y_pixel], depth)
                    hand_xyzs.add_landmark(point_3d[0], point_3d[1], point_3d[2])
                except Exception as e:
                    print(f"获取关键点 {i} 的3D坐标错误: {e}")
                    # 如果出现异常，添加默认值
                    hand_xyzs.add_landmark(0.0, 0.0, 0.0)
            # 计算手掌法向量（使用校准数据如果可用）
            palm_normal = calculate_palm_normal(hand_landmarks, use_calibration=False)
            
            # 绘制手掌法向量
            draw_palm_normal(image, hand_landmarks, palm_normal, depth_frame, depth_intrin)
            
            # 计算手指角度
            angles = get_finger_angles(hand_xyzs, palm_normal)
            
            # 计算手指角度对应的手指位置（0~255）
            flexibilities=angle_to_flexibility(angles)
            
            # 计算手指横摆角度
            swing_angles = get_finger_swing_angles(hand_xyzs, palm_normal)

            # 获取指尖位置（全局坐标）
            finger_dip_positions = []
            for i, dip_idx in enumerate(finger_dips):
                landmark = hand_landmarks.landmark[dip_idx]
                
                # 确保坐标在图像范围内
                x = clamp(int(landmark.x * image.shape[1]), 0, image.shape[1] - 1)
                y = clamp(int(landmark.y * image.shape[0]), 0, image.shape[0] - 1)
                
                try:
                    # 获取深度值
                    depth = depth_frame.get_distance(x, y)
                    
                    # 获取3D坐标
                    dip_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x, y], depth)
                    finger_dip_positions.append(dip_3d)
                except Exception as e:
                    print(f"指尖深度获取错误: {e}")
                    finger_dip_positions.append([0, 0, 0])
            
            # 存储手部数据
            hand_data = {
                'handedness': hand_label,
                'wrist_3d': wrist_3d,
                'angles': angles,
                'finger_dip_positions': finger_dip_positions,
                'text_color': text_color,
                'flexibilities':flexibilities,
                'swing_angles': swing_angles,  # 添加横摆角度
                'hand_landmarks': hand_landmarks,  # 保存关键点用于校准
                'palm_normal': palm_normal  ,# 保存手掌法向量
                'hand_xyzs': hand_xyzs  # 添加21个关键点的3D坐标
            }
            hands_data.append(hand_data)
            
            try:
                # 为每根手指创建独立的坐标系
                finger_coords = {}
                for i, finger in enumerate(finger_names):
                    finger_coords[finger] = create_finger_coordinate_system(
                        hand_landmarks, i, palm_normal, hand_label)
                
                # 在手指根部绘制局部坐标系
                for i, finger in enumerate(finger_names):
                    coord_system = finger_coords[finger]
                    
                    # 获取手指根部点的像素坐标
                    root_idx = finger_roots[i]
                    root_landmark = hand_landmarks.landmark[root_idx]
                    root_x = int(root_landmark.x * image.shape[1])
                    root_y = int(root_landmark.y * image.shape[0])
                    
                    # 确保坐标在图像范围内
                    root_x = clamp(root_x, 0, image.shape[1] - 1)
                    root_y = clamp(root_y, 0, image.shape[0] - 1)
                    origin = (root_x, root_y)
                    
                    # 计算坐标轴终点（在图像平面上的投影）
                    scale = 30  # 坐标轴长度
                    x_end = (int(root_x + coord_system['x_axis'][0] * scale), 
                            int(root_y + coord_system['x_axis'][1] * scale))
                    y_end = (int(root_x + coord_system['y_axis'][0] * scale), 
                            int(root_y + coord_system['y_axis'][1] * scale))
                    z_end = (int(root_x + coord_system['z_axis'][0] * scale), 
                            int(root_y + coord_system['z_axis'][1] * scale))
                    
                    # 绘制坐标轴
                    cv2.arrowedLine(image, origin, x_end, (0, 0, 255), 2)  # X轴 (红色)
                    cv2.arrowedLine(image, origin, y_end, (0, 255, 0), 2)  # Y轴 (绿色)
                    cv2.arrowedLine(image, origin, z_end, (255, 0, 0), 2)  # Z轴 (蓝色)
                    
                    # 在坐标系原点添加标签
                    cv2.putText(image, f"{finger} Coord", 
                               (root_x + 10, root_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 0), 1)
                
                # 显示指尖坐标（局部坐标系）
                for i, tip_idx in enumerate(finger_tips):
                    landmark = hand_landmarks.landmark[tip_idx]
                    
                    # 确保坐标在图像范围内
                    x = clamp(int(landmark.x * image.shape[1]), 0, image.shape[1] - 1)
                    y = clamp(int(landmark.y * image.shape[0]), 0, image.shape[0] - 1)
                    
                    try:
                        # 获取深度值
                        depth = depth_frame.get_distance(x, y)
                        
                        # 获取3D坐标
                        tip_3d = rs.rs2_deproject_pixel_to_point(depth_intrin, [x, y], depth)
                        
                        # 转换到该手指的局部坐标系
                        finger_name = finger_names[i]
                        if finger_name in finger_coords:
                            local_coord = transform_to_local_coordinate(
                                np.array(tip_3d), finger_coords[finger_name])
                            
                            # 在图像上显示局部坐标
                            cv2.putText(image, f"{finger_name}: ({local_coord[0]:.2f},{local_coord[1]:.2f},{local_coord[2]:.2f})", 
                                       (x, y - 15 * (i+1)), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                    except Exception as e:
                        print(f"指尖深度获取错误: {e}")
                        continue
            except Exception as e:
                print(f"局部坐标系创建错误: {e}")
    
    # 在图像上显示左右手信息
    y_offset = 30
    for hand_data in hands_data:
        hand_label = hand_data['handedness']
        wrist_3d = hand_data['wrist_3d']
        angles = hand_data['angles']
        text_color = hand_data['text_color']
        flexibilities = hand_data['flexibilities']
        swing_angles = hand_data['swing_angles']
        
        # 构造发送给机械手的指令
        f_move = [255] * 25  # 初始化25个参数

        # 按照指定规则赋值
        f_move[10] = 255

        if flexibilities and swing_angles is not None:
            # 首先赋值mcp角度
            f_move[15] = flexibilities[1]
            for i in range(5):
                f_move[i] = flexibilities[i*2+1]

            # f_move中第11到14赋值255
            for i in range(4):
                f_move[11 + i] = 255

            # f_move中16到19赋值255
            for i in range(4):
                f_move[16 + i] = 255

            # f_move中20到24赋值pip角度
            for i in range(5):
                f_move[20 + i] = flexibilities[i*2]

            # 横摆角度的赋值 索引5到9
            for i in range(5):
                f_move[5+i] = swing_angles[i]
            
            # 更新共享的f_move值
            global f_move_shared
            with f_move_lock:
                f_move_shared = f_move.copy()
            
            # 控制真实灵巧手
            if left_hand is not None:
                left_hand.finger_move(f_move)
            # if right_hand is not None:
            #     right_hand.finger_move(f_move)        

        print(f"mcp ={f_move[4]} pip={f_move[24]} swing={f_move[9]}")
                
        # 显示左右手标签和位置
        cv2.putText(image, f"{hand_label} Hand:", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        cv2.putText(image, f"Wrist: ({wrist_3d[0]:.3f}, {wrist_3d[1]:.3f}, {wrist_3d[2]:.3f})", 
                   (10, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        # 显示每根手指的弯曲角度和横摆角度
        cv2.putText(image, "Finger Bend Angles and Swing Angles:", (10, y_offset + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        # 显示每根手指的弯曲角度和横摆角度
            # 计算实时的MCP到dip距离
        mcp1 = hand_data['hand_xyzs'].landmark[THUMB_MCP]
        mcp2 = hand_data['hand_xyzs'].landmark[MIDDLE_FINGER_MCP]
        mcp_point = np.array([mcp1.x, mcp1.y, mcp1.z])
        dip_point = np.array([mcp2.x, mcp2.y, mcp2.z])
        mcp_to_dip_length = np.linalg.norm(dip_point - mcp_point)
        cv2.putText(image, f"长度{mcp_to_dip_length}", (10, y_offset + 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)        
        
        # 为每根手指显示弯曲角度和横摆角度
        for i in range(5):  # 5根手指
            # 每根手指有两个角度：PIP角度和MCP角度
            pip_angle = angles[i * 2]      # PIP角度
            mcp_angle = angles[i * 2 + 1]  # MCP角度
            swing_angle = swing_angles[i]  # 横摆角度
            
            finger_name = finger_names[i]
            # 在图像上显示手指信息
            cv2.putText(image, f"{finger_name}:", 
                       (20, y_offset + 100 + i * 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            cv2.putText(image, f"  Bend PIP: {pip_angle:.1f}deg", 
                       (30, y_offset + 110 + i * 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            cv2.putText(image, f"  Bend MCP: {mcp_angle:.1f}deg", 
                       (30, y_offset + 130 + i * 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            cv2.putText(image, f"  Swing: {swing_angle}", 
                       (30, y_offset + 150 + i * 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        # 增加偏移量以便显示下一只手的数据
        y_offset += 250 + len(angles)*30
    
    # 显示校准状态
    cv2.putText(image, f"Calibration: {'Saved' if calibration_saved else 'Not saved'}", 
               (10, image.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if is_calibrating:
        cv2.putText(image, "CALIBRATING - Please press 's' to save", 
                   (10, image.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # ========== 新增代码：显示暂停状态信息 ==========
    if paused:
        cv2.putText(image, "PAUSED - Press 'p' to resume", 
                   (10, image.shape[0] - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    # ========== 新增代码结束 ==========
    
    return image, hands_data

class HandSimulator:
    def __init__(self, urdf_path):
        # 连接PyBullet
        self.physicsClient = p.connect(p.GUI)
        
        # 设置基本环境
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        
        # 加载地面
        self.planeId = p.loadURDF("plane.urdf")
        
        # 加载手部URDF模型 (假设是右手)
        self.hand_id = p.loadURDF(urdf_path, [0, 0, 0.5], p.getQuaternionFromEuler([0, 0, 0]))
        
        # 获取关节数量和信息
        self.num_joints = p.getNumJoints(self.hand_id)
        self.joint_indices = []
        self.joint_names = []
        
        # 收集可活动关节信息
        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.hand_id, i)
            if joint_info[2] != p.JOINT_FIXED:
                self.joint_indices.append(i)
                self.joint_names.append(joint_info[1].decode('utf-8'))
                
        print(f"可活动关节数量: {len(self.joint_indices)}")
        print(f"关节名称: {self.joint_names}")
        
        # 创建关节映射表（根据实际URDF调整）
        self.joint_mapping = self._create_joint_mapping()
        
    def _create_joint_mapping(self):
        """
        创建f_move索引到URDF关节索引的完整映射
        """
        mapping = {}
        
        # 根据URDF文件中的关节名称创建映射
        # f_move数组索引含义：
        # 0: 拇指CMC偏航关节 (thumb_cmc_yaw)
        # 1: 食指MCP横摆关节 (index_mcp_roll)
        # 2: 中指MCP横摆关节 (middle_mcp_roll)
        # 3: 无名指MCP横摆关节 (ring_mcp_roll)
        # 4: 小指MCP横摆关节 (pinky_mcp_roll)
        # 5: 拇指MCP关节 (thumb_mcp)
        # 6: 食指MCP弯曲关节 (index_mcp_pitch)
        # 7: 中指MCP弯曲关节 (middle_mcp_pitch)
        # 8: 无名指MCP弯曲关节 (ring_mcp_pitch)
        # 9: 小指MCP弯曲关节 (pinky_mcp_pitch)
        # 20: 食指PIP关节 (index_pip)
        # 21: 中指PIP关节 (middle_pip)
        # 22: 无名指PIP关节 (ring_pip)
        # 23: 小指PIP关节 (pinky_pip)
        # 24: 拇指DIP关节 (通过mimic跟随thumb_mcp)
        
        joint_name_mapping = {
            0: "thumb_cmc_yaw",      # 拇指CMC偏航关节
            1: "index_mcp_roll",     # 食指MCP横摆关节
            2: "middle_mcp_roll",    # 中指MCP横摆关节
            3: "ring_mcp_roll",      # 无名指MCP横摆关节
            4: "pinky_mcp_roll",     # 小指MCP横摆关节
            5: "thumb_mcp",          # 拇指MCP关节
            6: "index_mcp_pitch",    # 食指MCP弯曲关节
            7: "middle_mcp_pitch",   # 中指MCP弯曲关节
            8: "ring_mcp_pitch",     # 无名指MCP弯曲关节
            9: "pinky_mcp_pitch",    # 小指MCP弯曲关节
            20: "index_pip",         # 食指PIP关节
            21: "middle_pip",        # 中指PIP关节
            22: "ring_pip",          # 无名指PIP关节
            23: "pinky_pip",         # 小指PIP关节
            24: "thumb_mcp"          # 拇指DIP关节 (使用相同的thumb_mcp控制，通过mimic关系)
        }
        
        # 根据关节名称找到对应的URDF关节索引
        for f_move_idx, joint_name in joint_name_mapping.items():
            for i, name in enumerate(self.joint_names):
                if name == joint_name:
                    mapping[f_move_idx] = self.joint_indices[i]
                    break
        
        return mapping

    def update_hand_pose(self, f_move):
        """
        更新仿真手的姿态
        参数:
            f_move: 从 eye_to_hand_ds_10 程序中获得的 25 元素控制数组 (0-255范围)
        """
        # 遍历所有映射的关节
        for f_move_idx, joint_index in self.joint_mapping.items():
            if f_move_idx < len(f_move):
                target_value = f_move[f_move_idx]
                
                # 获取关节名称
                joint_name = self.joint_names[joint_index - self.joint_indices[0]]
                
                if "index_pip" in joint_name:
                        target_position =1.57-(target_value / 255.0) * 1.57
                        
                if "pip" in joint_name:
                    # PIP关节范围: 0 到 1.57 弧度
                    # 255对应1.57弧度，0对应0弧度
                        target_position =1.57-(target_value / 255.0) * 1.57
                        
                elif "mcp" in joint_name:
                    # MCP关节范围: 根据是拇指还是其他手指设置不同范围
                    if "thumb" in joint_name:
                        # 拇指MCP关节范围: 0 到 1.05 弧度
                        # 255对应1.05弧度，0对应0弧度
                        target_position =1.05-(target_value / 255.0) * 1.05
                    else:
                        # 其他手指MCP关节范围: 0 到 1.4 弧度
                        # 255对应1.4弧度，0对应0弧度
                        target_position =(target_value / 255.0) * 1.4
                else:
                    # 默认处理: 0 到 1.57 弧度
                    target_position = 1.57-(target_value / 255.0) * 1.57
                
                # 设置关节位置
                p.setJointMotorControl2(
                    bodyUniqueId=self.hand_id,
                    jointIndex=joint_index,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=target_position
                )

    def step_simulation(self):
        """执行一步仿真"""
        p.stepSimulation()
        time.sleep(1./120.)  # 提高仿真更新频率

    def disconnect(self):
        """断开连接"""
        p.disconnect()

def simulation_thread(urdf_path):
    """仿真线程函数"""
    global tracking_running, f_move_shared
    
    try:
        # 初始化仿真器
        simulator = HandSimulator(urdf_path)
        
        # 仿真主循环
        while tracking_running:
            # 如果有新的f_move数据
            with f_move_lock:
                local_f_move = f_move_shared
            
            if local_f_move is not None:
                simulator.update_hand_pose(local_f_move)
            
            # 步进仿真
            simulator.step_simulation()
            
    except Exception as e:
        print(f"仿真线程错误: {e}")
    finally:
        try:
            simulator.disconnect()
        except:
            pass

def tracking_thread():
    """手部追踪线程函数"""
    global tracking_running, paused
    
    # 初始化RealSense相机
    pipeline = rs.pipeline()
    config = rs.config()

    # 配置深度和彩色流
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    try:
        # 启动流
        profile = pipeline.start(config)

        # 创建对齐对象（对齐深度和彩色帧）
        align_to = rs.stream.color
        align = rs.align(align_to)

        # 获取深度帧的内参
        depth_intrin = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        # 获取彩色帧的内参
        color_intrin = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        
        print(f"相机内参:\n{color_intrin}")

        while tracking_running:
            # 等待下一组帧
            frames = pipeline.wait_for_frames()
            
            # 对齐深度帧到彩色帧
            aligned_frames = align.process(frames)
            
            # 获取对齐后的帧
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            # 将图像转换为numpy数组
            color_image = np.asanyarray(color_frame.get_data())
            
            # 处理帧
            processed_image, hands_data = process_frame(
                color_image, depth_frame, depth_intrin, color_intrin)
            
            # 显示图像
            cv2.imshow('Hand Tracking', processed_image)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):  # 直接退出
                tracking_running = False
                print("直接退出程序...")
            elif key == ord('b'):  # 开始校准
                if hands_data:  # 确保检测到手
                    start_calibration()
            elif key == ord('s'):  # 保存校准
                if hands_data and is_calibrating:  # 确保检测到手且在校准状态
                    save_calibration(hands_data[0]['hand_landmarks'], depth_frame, depth_intrin)  # 使用第一只手进行校准
            elif key == ord('p'):  # 暂停/恢复
                paused = not paused
                if paused:
                    print("程序已暂停")
                else:
                    print("程序已恢复运行")
                    
    except Exception as e:
        print(f"追踪线程错误: {e}")
    finally:
        # 停止流
        pipeline.stop()
        cv2.destroyAllWindows()
        print("手部追踪线程已退出")

def main():
    """主函数"""
    global tracking_running
    
    # URDF文件路径（请根据实际情况修改）
    urdf_path = "E:/Asupport/lingqiaoshou/linkerhand-urdf-main/l20/right/linkerhand_l20_right.urdf"
    
    # 启动手部追踪线程
    tracking_thread_obj = threading.Thread(target=tracking_thread)
    tracking_thread_obj.start()
    
    # 启动仿真线程
    simulation_thread_obj = threading.Thread(target=simulation_thread, args=(urdf_path,))
    simulation_thread_obj.start()
    
    try:
        # 等待线程结束
        tracking_thread_obj.join()
        simulation_thread_obj.join()
    except KeyboardInterrupt:
        print("程序被中断")
    finally:
        tracking_running = False
        print("程序已退出")

if __name__ == "__main__":
    main()