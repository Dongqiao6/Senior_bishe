from baxter_model import gen_baxter_model, LENumeric, get_dynamics_matrix
import numpy as np
from baxter_pykdl import baxter_kinematics
import baxter_interface
import rospy
from std_msgs.msg import Float64MultiArray
import PyKDL
from urdf_parser_py.urdf import URDF
import pykdl_utils.kdl_parser as kdl_parser

class Force_Observer(object):

    def __init__(self, kin):
        self.kin = kin
        self.baxter_m = gen_baxter_model()
        self.start = True
        self.P_k_prev = np.zeros((7, 1))
        self.torque_d_prev = np.zeros((7, 1))
        self.S = np.eye(7) 
        self.t_delta = 0.02
        self.freq = 15
        robot = URDF.from_parameter_server()
        kdl_tree = kdl_parser.kdl_tree_from_urdf_model(robot)
        arm_chain = kdl_tree.getChain('base', 'right_gripper')
        self.chain_dyn_param = PyKDL.ChainDynParam(arm_chain, PyKDL.Vector(0, 0, -9.81))
        self.M = None
        self.Cq = None
        self.G = None
        self.qdot = None

    def step(self, q, qdot, tau):
        M, _, G, C = LENumeric(q, qdot, self.baxter_m)
        J = self.kin.jacobian()
        q = q.reshape(-1, 1)
        qdot = qdot.reshape(-1, 1)
        tau = tau.reshape(-1, 1)
        if self.start:
            self.P_k_prev = M.dot(qdot)
            self.start = False
            return np.zeros((7, 1)), np.zeros((6, 1))
        else:
            gamma = np.exp(-self.freq* self.t_delta)
            beta = (1 - gamma) / (gamma * self.t_delta)
            
            P_k = M.dot(qdot)
            # P_k = np.matmul(M, qdot)
            alpha_k = beta * P_k + self.S.dot(tau) + np.transpose(C).dot(qdot) - G
            # alpha_k = beta * P_k + np.matmul(self.S, tau) + np.matmul(np.transpose(C), qdot) - G
            torque_d = (gamma-1)*alpha_k + beta*(P_k - gamma*self.P_k_prev) + gamma*self.torque_d_prev

            dist_force = np.linalg.pinv(self.S.dot(np.transpose(J))).dot(self.S).dot(torque_d)
            # dist_force = np.matmul(np.matmul(np.linalg.inv(np.matmul(self.S, np.transpose(J))), self.S),torque_d)
            applied_torque = -np.transpose(J).dot(dist_force) + G
            # applied_torque = -np.matmul(np.transpose(J), dist_force) + G

            self.torque_d_prev = torque_d
            self.P_k_prev = P_k

            print(dist_force)
            print(applied_torque)
            # print(tau)

            return applied_torque, dist_force

    def step_b(self, q, qdot, tau):
        
        M, Cq, G = get_dynamics_matrix(self.chain_dyn_param, q, qdot)
        # M, _, G, C = LENumeric(q, qdot, self.baxter_m)
        J = self.kin.jacobian()
        q = q.reshape(-1, 1)
        qdot = qdot.reshape(-1, 1)
        tau = tau.reshape(-1, 1)
        if self.start:
            self.P_k_prev = M.dot(qdot)
            self.start = False
            self.M = M
            self.Cq = Cq
            self.G = G
            return np.zeros((7, 1)), np.zeros((6, 1))
        else:
            CtC = (M - self.M) / 0.02
            CtCq = CtC.dot(qdot)
            Ctq = CtCq - Cq
            gamma = np.exp(-self.freq* self.t_delta)
            beta = (1 - gamma) / (gamma * self.t_delta)
            P_k = M.dot(qdot)
            # P_k = np.matmul(M, qdot)
            alpha_k = beta * P_k + self.S.dot(tau) + Ctq - G
            # alpha_k = beta * P_k + np.matmul(self.S, tau) + np.matmul(np.transpose(C), qdot) - G
            torque_d = (gamma-1)*alpha_k + beta*(P_k - gamma*self.P_k_prev) + gamma*self.torque_d_prev

            dist_force = np.linalg.pinv(self.S.dot(np.transpose(J))).dot(self.S).dot(torque_d)
            # dist_force = np.matmul(np.matmul(np.linalg.inv(np.matmul(self.S, np.transpose(J))), self.S),torque_d)
            applied_torque = -np.transpose(J).dot(dist_force) + G
            # applied_torque = -np.matmul(np.transpose(J), dist_force) + G

            self.torque_d_prev = torque_d
            self.P_k_prev = P_k
            self.M = M
            self.Cq = Cq
            self.G = G

            print(dist_force)
            print(applied_torque)
            # print(tau)

            return applied_torque, dist_force

    def step_c(self, q, qdot, tau):
        
        M, Cq, G = get_dynamics_matrix(self.chain_dyn_param, q, qdot)
        J = self.kin.jacobian()
        q = q.reshape(-1, 1)
        qdot = qdot.reshape(-1, 1)
        tau = tau.reshape(-1, 1)
        if self.start:
            self.P_k_prev = M.dot(qdot)
            self.start = False
            self.M = M
            self.Cq = Cq
            self.G = G
            self.qdot = qdot
            return np.zeros((7, 1)), np.zeros((6, 1))
        else:
            qdd = (qdot - self.qdot) / 0.02
            cal_tau = M.dot(qdd) + Cq + G        
            torque_d = cal_tau - tau
            pinv_J = self.kin.jacobian_pseudo_inverse()
            dist_force = np.transpose(pinv_J).dot(torque_d)
            # dist_force = np.linalg.pinv(self.S.dot(np.transpose(J))).dot(self.S).dot(torque_d)
            # dist_force = np.matmul(np.matmul(np.linalg.inv(np.matmul(self.S, np.transpose(J))), self.S),torque_d)
            applied_torque = -np.transpose(J).dot(dist_force) + G
            # applied_torque = -np.matmul(np.transpose(J), dist_force) + G
            self.M = M
            self.Cq = Cq
            self.G = G
            self.qdot = qdot
            print(qdot)
            # print(dist_force)
            # print(applied_torque)
            # print(tau)

            return applied_torque, dist_force



if __name__ == '__main__':
    rospy.init_node('fob')

    # creater publisher
    pub = rospy.Publisher("sender", Float64MultiArray, queue_size=10)

    right_limb = baxter_interface.Limb('right')
    right_kin = baxter_kinematics('right')
    ob = Force_Observer(right_kin)

    while not rospy.is_shutdown():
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
        
        val = Float64MultiArray()

        val.data.extend(dist_force)
        pub.publish(val)

        rospy.sleep(0.02)