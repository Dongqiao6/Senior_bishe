#!/usr/bin/env python
import baxter_interface
import rospy
from baxter_pykdl import baxter_kinematics
import numpy as np
from tf import transformations as tfms
from PID_Controller import PID_Controller
from std_msgs.msg import Float64MultiArray
from tf import transformations as tfms
from kalmanfilter import KalmanFilter
from force_observer import Force_Observer


def clean_shutdown():
        print("\nExiting ...")
        return True

def main():
    # Init
    rospy.init_node('end_pose_control_once')
    rospy.on_shutdown(clean_shutdown)
    rospy.sleep(0.1)
    print ('*** START ***')
    # creater publisher
    pub = rospy.Publisher("sender", Float64MultiArray, queue_size=10)
    # Limb
    left_limb = baxter_interface.Limb('left')
    left_joint_names = left_limb.joint_names()
    right_limb = baxter_interface.Limb('right')
    

    # Kin
    left_kin = baxter_kinematics('left')
    right_kin = baxter_kinematics('right')

    orientation = [0, np.pi, 0]
    orientation = tfms.quaternion_from_euler(orientation[0], orientation[1], orientation[2], axes='sxyz')
    
    dir_path = '/home/yang/cchen_ros_ws/src/baxter_examples/scripts/code/control_module/'

    pos_move = np.loadtxt(dir_path + 'move/pos.txt')
    pos_clean = np.loadtxt(dir_path + 'clean/pos.txt')

    y_pos_move = np.loadtxt(dir_path + 'move/e_pos_y.txt')
    y_pos_clean = np.loadtxt(dir_path + 'clean/e_pos_y.txt')
    # filter_force    e_force
    force_clean = np.loadtxt(dir_path + 'clean/filter_force.txt')
    
    actual_force = np.zeros((len(force_clean), 1))

    # OB
    ob = Force_Observer(right_kin)

    force_controller = PID_Controller(dim=1)
    fkp, fki, fkd = np.array([2]), np.array([0.005]), np.array([0])
    force_controller.set_params(fkp, fki, fkd)

    idx = 0
    # t = 0

    ################################# kalman filter
    dt = 0.02
    F = np.array([[1, dt, 0], [0, 1, dt], [0, 0, 1]])
    H = np.array([1, 0, 0]).reshape(1, 3)
    Q = np.array([[0.05, 0.05, 0.0], [0.05, 0.05, 0.0], [0.0, 0.0, 0.0]])
    R = np.array([0.5]).reshape(1, 1)
    kf = KalmanFilter(F = F, H = H, Q = Q, R = R)
    ################################ 

    ################################ 
    idx = 0
    while not rospy.is_shutdown():

        if idx == pos_move.shape[0]:
            break
        x, y, z = pos_move[idx]
        y = y_pos_move[idx]
        idx += 1
        target_joint_pos = right_kin.inverse_kinematics([x, y, z], list(orientation))
        right_limb.set_joint_positions(dict(zip(right_limb.joint_names(), target_joint_pos)))
        rospy.sleep(0.02)
    idx = 0
    while not rospy.is_shutdown():

        if idx == pos_clean.shape[0]:
            break
        x, y, z = pos_clean[idx]
        y = y_pos_clean[idx]
        z += 0.017
        desire_force = force_clean[idx]
        
        #########################################
        z_pos = right_limb.endpoint_pose()['position'].z
        z_vec = right_limb.endpoint_velocity()['linear'].z
        right_angle = right_limb.joint_angles()
        right_vec = right_limb.joint_velocities()
        right_eff = right_limb.joint_efforts()
        right_name = right_limb.joint_names()
        # print(right_limb.joint_names())
        joint_pos = np.array([right_angle[ln] for ln in right_name]) 
        joint_vec = np.array([right_vec[ln] for ln in right_name]) 
        right_tau = np.array([right_eff[ln] for ln in right_name]) 
        applied_torque, dist_force = ob.step(joint_pos, joint_vec, right_tau)
        force = dist_force[2] 
        force_f = np.dot(H,  kf.predict())[0]
        
        kf.update(force)

        f_out = force_controller.step(desire_force+13, force_f)
        # f_out = force_controller.step(desire_force, int(force_f/2))
        z_vec += 0.02 * f_out[0]
        z += 0.02 * z_vec

        val = Float64MultiArray()
        val.data.append(desire_force)
        val.data.append(force_f)
        val.data.append(desire_force - force_f)
        val.data.append(f_out[0])
        pub.publish(val)

        rospy.sleep(0.02)

        target_joint_pos = right_kin.inverse_kinematics([x, y, z], list(orientation))
        right_limb.set_joint_positions(dict(zip(right_limb.joint_names(), target_joint_pos)))
        actual_force[idx, 0] = force
        idx += 1
        rospy.sleep(0.02)

    print(idx)
    # np.savetxt('./actual_force.txt', actual_force)

if __name__ == '__main__':
    main()
