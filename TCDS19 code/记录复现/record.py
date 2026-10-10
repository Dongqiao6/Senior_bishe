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
    rospy.init_node('template')
    rospy.on_shutdown(clean_shutdown)
    rospy.sleep(0.5)
    print '*** START ***'
    
    # Limb
    left_limb = baxter_interface.Limb('left')
    right_limb = baxter_interface.Limb('right')

    # Kin
    left_kin = baxter_kinematics('left')
    right_kin = baxter_kinematics('right')

    print '\n--- (Left) Joint Position ---'
    print left_limb.joint_angles()
    print '\n--- (Left) End Pose ---'
    print left_limb.endpoint_pose()

    ep = left_limb.endpoint_pose()
    pos = [p for p in ep['position']]
    ori = [o for o in ep['orientation']]
    joint_pos = left_kin.inverse_kinematics(pos, ori)
    print(left_limb.joint_names())
    print(joint_pos)

    print '\n--- (right) Joint Position ---'
    print right_limb.joint_angles()
    print '\n--- (right) End Pose ---'
    print right_limb.endpoint_pose()
    ep = right_limb.endpoint_pose()
    pos = [p for p in ep['position']]
    ori = [o for o in ep['orientation']]
    joint_pos = right_kin.inverse_kinematics(pos, ori)
    print(right_limb.joint_names())
    print(np.array(joint_pos))

    dir_path = '/home/yang/cchen_ros_ws/src/baxter_examples/scripts/code/control_module/'
    angle_file = open(dir_path + 'angle.txt', 'w')
    pos_file = open(dir_path + 'pos.txt', 'w')
    force_file = open(dir_path + 'force.txt', 'w')
    ob_force_file = open(dir_path + 'ob_force.txt', 'w')
    filter_force_file = open(dir_path + 'filter_force.txt', 'w')

    # OB
    ob = Force_Observer(right_kin)

    ################################# kalman filter
    dt = 0.02
    F = np.array([[1, dt, 0], [0, 1, dt], [0, 0, 1]])
    H = np.array([1, 0, 0]).reshape(1, 3)
    Q = np.array([[0.05, 0.05, 0.0], [0.05, 0.05, 0.0], [0.0, 0.0, 0.0]])
    R = np.array([0.5]).reshape(1, 1)
    kf = KalmanFilter(F = F, H = H, Q = Q, R = R)
    ###############################

    right_name = right_limb.joint_names()
    while not rospy.is_shutdown():

        angle = right_limb.joint_angles()
        angle_str = ' '.join([str(angle[ln]) for ln in right_name])
        pose = right_limb.endpoint_pose()
        pos = pose['position']
        pos_str = str(pos.x) + ' ' + str(pos.y) + ' ' + str(pos.z)
        effort = right_limb.endpoint_effort()
        force = effort['force']
        force_str = str(force.x) + ' ' + str(force.y) + ' ' + str(force.z)

        #########################################
        right_angle = right_limb.joint_angles()
        right_vec = right_limb.joint_velocities()
        right_eff = right_limb.joint_efforts()
        right_name = right_limb.joint_names()
        # print(right_limb.joint_names())
        joint_pos = np.array([right_angle[ln] for ln in right_name]) 
        joint_vec = np.array([right_vec[ln] for ln in right_name]) 
        right_tau = np.array([right_eff[ln] for ln in right_name]) 
        # print(joint_pos)
        # print(joint_vec)
        # print(right_tau)
        applied_torque, dist_force = ob.step(joint_pos, joint_vec, right_tau)
        force = dist_force[2] 
        # effort = right_limb.endpoint_effort()
        # force = effort['force'].z
        force_f = np.dot(H,  kf.predict())[0]
        kf.update(force)
        z_vec += 0.02 * f_out[0]
        z += 0.02 * z_vec

        angle_file.write(angle_str + '\n')
        pos_file.write(pos_str + '\n')
        force_file.write(force_str + '\n')
        ob_force_file.write(str(force) + '\n')
        filter_force_file.write(str(force_f) + '\n')

        rospy.sleep(0.02)

if __name__ == '__main__':
    main()