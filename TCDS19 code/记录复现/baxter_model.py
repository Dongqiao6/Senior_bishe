import numpy as np
from numpy import cos
from numpy import sin
from baxter_pykdl import baxter_kinematics
import baxter_interface
import rospy
import PyKDL
from urdf_parser_py.urdf import URDF
import pykdl_utils.kdl_parser as kdl_parser

def gen_baxter_model():
    Baxter_r = {}
    Baxter_r['n'] = 7
    Baxter_r['gravity'] = np.array([0, 0, 9.8100])
    Baxter_r['links'] = [{} for i in range(7)]
    # 1
    Baxter_r['links'][0]['a'] = 0.0690
    Baxter_r['links'][0]['d'] = 0.27035
    Baxter_r['links'][0]['alpha'] = -1.570796326794897
    Baxter_r['links'][0]['I'] = np.array([[0.04709102262, 0.00614870039, 1.2787556e-04], 
                            [-0.00614870039, 0.0359598847, -7.8086899e-04],
                            [1.2787556e-04, -7.8086899e-04, 0.03766976455]])
    Baxter_r['links'][0]['offset'] = 0
    Baxter_r['links'][0]['m'] = 5.70044
    Baxter_r['links'][0]['r'] = np.array([-0.0512, 0.0791, 0.0009])

    # 2
    Baxter_r['links'][1]['a'] = 0
    Baxter_r['links'][1]['d'] = 0
    Baxter_r['links'][1]['alpha'] = 1.570796326794897
    Baxter_r['links'][1]['I'] = np.array([[0.0279, -0.0002, -0.0003], 
                            [-0.0002, 0.0208, 0.0021],
                            [-0.0003, 0.0021, 0.0118]])
    Baxter_r['links'][1]['offset'] = 1.570796326794897
    Baxter_r['links'][1]['m'] = 3.22698
    Baxter_r['links'][1]['r'] = np.array([0.0027, -0.0053, 0.0684])

    # 3
    Baxter_r['links'][2]['a'] = 0.0690
    Baxter_r['links'][2]['d'] = 0.36435
    Baxter_r['links'][2]['alpha'] = -1.570796326794897
    Baxter_r['links'][2]['I'] = np.array([[0.0266, -0.0039, 0.0003], 
                            [-0.0039, 0.0125, -0.0011],
                            [0.0003, -0.0011, 0.0284]])
    Baxter_r['links'][2]['offset'] = 0
    Baxter_r['links'][2]['m'] = 4.31272
    Baxter_r['links'][2]['r'] = np.array([-0.0718, 0.0815, 0.0013])

    # 4
    Baxter_r['links'][3]['a'] = 0
    Baxter_r['links'][3]['d'] = 0
    Baxter_r['links'][3]['alpha'] = 1.570796326794897
    Baxter_r['links'][3]['I'] = np.array([[0.0132, -0.0002, 0.0004], 
                            [-0.0002, 0.0093, 0.0007],
                            [0.0004, 0.0007, 0.0071]])
    Baxter_r['links'][3]['offset'] = 0
    Baxter_r['links'][3]['m'] = 2.07206
    Baxter_r['links'][3]['r'] = np.array([0.0016, -0.0112, 0.0262])

    # 5
    Baxter_r['links'][4]['a'] = 0.01
    Baxter_r['links'][4]['d'] = 0.37429
    Baxter_r['links'][4]['alpha'] = -1.570796326794897
    Baxter_r['links'][4]['I'] = np.array([[0.0167, -0.0002, 0.0002], 
                            [-0.0002, 0.0037, 0.0006],
                            [0.0002, 0.0006, 0.0168]])
    Baxter_r['links'][4]['offset'] = 0
    Baxter_r['links'][4]['m'] = 2.24665
    Baxter_r['links'][4]['r'] = np.array([-0.0117, 0.1311, 0.0046])

    # 6
    Baxter_r['links'][5]['a'] = 0
    Baxter_r['links'][5]['d'] = 0
    Baxter_r['links'][5]['alpha'] = 1.570796326794897
    Baxter_r['links'][5]['I'] = np.array([[0.0070, 0.0002, -0.0004], 
                            [0.0002, 0.0055, -0.0002],
                            [-0.0004, -0.0002, 0.0039]])
    Baxter_r['links'][5]['offset'] = 0
    Baxter_r['links'][5]['m'] = 1.60979
    Baxter_r['links'][5]['r'] = np.array([0.0070, 0.0060, 0.0605])
    
    # 7
    Baxter_r['links'][6]['a'] = 0
    Baxter_r['links'][6]['d'] = 0.229525
    Baxter_r['links'][6]['alpha'] = 0
    Baxter_r['links'][6]['I'] = np.array([[0.8162, 0.1284, 0.1897], 
                            [0.1284, 0.8735, 0.1058],
                            [0.1897, 0.1058, 0.5494]]) * 1e-3
    Baxter_r['links'][6]['offset'] = 0
    Baxter_r['links'][6]['m'] = 0.54218
    Baxter_r['links'][6]['r'] = np.array([0.0051, 0.0010, -0.0668])

    return Baxter_r

def LENumeric(q,qd,Baxter_l):

    n = Baxter_l['n']
    
    for i in range(n):
        q[i] += Baxter_l['links'][i]['offset']
    
    a = np.zeros((1, n))
    d = np.zeros((1, n))
    alpha = np.zeros((1, n))
    
    for i in range(n):
        a[0, i] = Baxter_l['links'][i]['a']
        d[0, i] = Baxter_l['links'][i]['d']
        alpha[0, i] = Baxter_l['links'][i]['alpha']
    
    # Inertia
    I = np.zeros((6, n))
    for i in range(n):
        I[0:3, i] = np.diag(Baxter_l['links'][i]['I']) 
        I[3, i] = Baxter_l['links'][i]['I'][0, 1]
        I[4, i] = Baxter_l['links'][i]['I'][1, 2]
        I[5, i] = Baxter_l['links'][i]['I'][0, 2]
    
    # Mass
    M = np.zeros((1, n))
    for i in range(n):
        M[0, i] = Baxter_l['links'][i]['m']
    
    # Centre of Mass
    CoM = np.ones((4, n))
    for i in range(n):
        CoM[0:3, i] = Baxter_l['links'][i]['r']
    
    # Inertia tensor (J)
    J = np.zeros((4, 4, n))
    for i in range(n):
        J[:, :, i] = np.array([[0.5 * (-I[0, i] + I[1, i] + I[2, i]), I[3, i], I[5, i], M[0, i] * CoM[0, i]],
                               [I[3, i], 0.5 * (I[0, i] - I[1, i] + I[2, i]), I[4, i], M[0, i] * CoM[1, i]],
                               [I[5, i], I[4, i], 0.5 * (I[0, i] + I[1, i] - I[2, i]), M[0, i] * CoM[2, i]],
                               [M[0, i] * CoM[0, i], M[0, i] * CoM[1, i], M[0, i] * CoM[2, i], M[0, i] ] ] )
    
    # Constants
    Q = np.zeros((4, 4))
    Q[0, 1] = -1
    Q[1, 0] = 1
    
    # Link transforms
    Txxs = []
    for i in range(n):
        Txx = np.array([[cos(q[i]), -cos(alpha[0, i]) * sin(q[i]), sin(alpha[0, i]) * sin(q[i]), a[0, i] * cos(q[i])],
                        [sin(q[i]), cos(alpha[0, i]) * cos(q[i]), -sin(alpha[0, i]) * cos(q[i]), a[0, i] * sin(q[i])],
                        [0, sin(alpha[0, i]), cos(alpha[0, i]), d[0, i]],
                        [0, 0, 0, 1]])
        Txxs.append(Txx)
    
    T01 = Txxs[0]
    T12 = Txxs[1]
    T23 = Txxs[2]
    T34 = Txxs[3]
    T45 = Txxs[4]
    T56 = Txxs[5]
    T67 = Txxs[6]
    
    
    T00 = np.eye(4)
    T11 = np.eye(4)
    T22 = np.eye(4)
    T33 = np.eye(4)
    T44 = np.eye(4)
    T55 = np.eye(4)
    T66 = np.eye(4)
    T77 = np.eye(4)
    
    T02 = (T01.dot(T12))
    T03 = (T02.dot(T23))
    T04 = (T03.dot(T34))
    T05 = (T04.dot(T45))
    T06 = (T05.dot(T56))
    T07 = (T06.dot(T67))
    
    T13 = (T12.dot(T23))
    T14 = (T13.dot(T34))
    T15 = (T14.dot(T45))
    T16 = (T15.dot(T56))
    T17 = (T16.dot(T67))
    
    T24 = (T23.dot(T34))
    T25 = (T24.dot(T45))
    T26 = (T25.dot(T56))
    T27 = (T26.dot(T67))
    
    T35 = (T34.dot(T45))
    T36 = (T35.dot(T56))
    T37 = (T36.dot(T67))
    
    T46 = (T45.dot(T56))
    T47 = (T46.dot(T67))
    
    T57 = (T56.dot(T67))
    
    
    
    # U matrix
    U = np.zeros((4, 4, n, n))
    for i in range(n):
        for j in range(n):
            if j <= i:
                U[:, :, i, j] = eval('T0' + str(j)).dot(Q).dot(eval('T' +str(j) + str(i+1)))
            else:
                U[:, :, i, j] = np.zeros((4, 4))
    
    # 3D U matrices
    U3 = np.zeros((4, 4, n, n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if i >= k and k >= j:
                    U3[:,:,i,j,k] = eval('T0' + str(j)).dot(Q).dot(eval('T' + str(j) + str(k))).dot(Q).dot(eval('T' + str(k) + str(i+1)))
                elif i >= j and j >= k:
                    U3[:,:,i,j,k] = eval('T0' + str(k)).dot(Q).dot(eval('T' + str(k) + str(j))).dot(Q).dot(eval('T' + str(j) + str(i+1)))
                else:
                    U3[:,:,i,j,k] = np.zeros((4, 4))
    
    # D matrix (inertia)
    D = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            _sum = 0
            for j in range(max(i, k), n):
                _sum = _sum + np.trace(U[:, :, j, k].dot(J[:, :, j]).dot(U[:, :, j, i].T))
            D[i, k] = _sum
    
    
    # h vector (coriolis)
    h3 = np.zeros((n, n, n))   
    for i in range(n):
        for k in range(n):
            for m_idx in range(n):
                _sum = 0
                for j in range(max([i, k, m_idx]), n):
                    _sum = _sum + np.trace(U3[:, :, j, k, m_idx].dot(J[:, :, j]).dot(U[:, :, j, i].T))
                h3[i, k, m_idx] = _sum
    h = np.zeros((n, 1))
    for i in range(n):
        sum_k = 0
        for k in range(n):
            sum_m = 0
            for m_idx in range(n):
                sum_m = sum_m + h3[i, k, m_idx] * qd[k] * qd[m_idx]
            sum_k = sum_k + sum_m
        h[i, 0] = sum_k
    
    # C matrix
    Cm = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            sum_m = 0
            for m_idx in range(n):
                sum_m = sum_m + h3[i, k, m_idx] * qd[m_idx]
            Cm[i, k] = sum_m
    
    # c vector (gravity)
    g = max(Baxter_l['gravity'])
    g_vec = np.array([0, 0, -g, 0])
    c = np.zeros((n, 1))
    for i in range(n):
        _sum = 0
        for j in range(n):
            _sum = _sum + (-M[0, j] * g_vec.dot(U[:, :, j, i]).dot(CoM[:, 0]))
        c[i, 0] = _sum
    
    return D, h, c, Cm
    # tau = D*qdd + h + c;   

def get_dynamics_matrix(chain_dyn_param, joint_pos, joint_vec):
    jp = PyKDL.JntArray(7)
    jv = PyKDL.JntArray(7)
    gravity = PyKDL.JntArray(7)
    mass = PyKDL.JntSpaceInertiaMatrix(7)
    coriolis = PyKDL.JntArray(7)
    for i in range(7):
        jp[i] = joint_pos[i]
        jv[i] = joint_vec[i]
    chain_dyn_param.JntToGravity(jp, gravity)
    chain_dyn_param.JntToMass(jp, mass)
    chain_dyn_param.JntToCoriolis(jp, jv, coriolis)
    mass_arr = np.zeros((7, 7))
    gravity_arr = np.zeros((7, 1))
    coriolis_arr = np.zeros((7, 1))
    for i in range(7):
        gravity_arr[i, 0] = gravity[i]
        coriolis_arr[i, 0] = coriolis[i]
        for j in range(7):
            mass_arr[i, j] = mass[i, j]
    return mass_arr, coriolis_arr, gravity_arr

if __name__ == '__main__':
    rospy.init_node('bm')
    right_limb = baxter_interface.Limb('right')
    right_kin = baxter_kinematics('right')

    baxter_r = gen_baxter_model()
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
    qd = np.array([0.1000, 0.2000, 0.3000, 0.4000, 1.5000, 0.6000, 0.7000])
    import time
    tic = time.time()
    M, c, g, C = LENumeric(q, qd, baxter_r)
    toc = time.time()
    print(toc - tic)
    
    #########################################
    right_angle = right_limb.joint_angles()
    right_vec = right_limb.joint_velocities()
    right_eff = right_limb.joint_efforts()
    right_name = right_limb.joint_names()
    # print(right_limb.joint_names())
    joint_pos = np.array([right_angle[ln] for ln in right_name]) 
    joint_vec = np.array([right_vec[ln] for ln in right_name]) 
    right_tau = np.array([right_eff[ln] for ln in right_name]) 
    #########################################
    M, c, g, C = LENumeric(joint_pos, joint_vec, baxter_r)
    print('M=\n')
    print(M)
    print('-'*15)

    print('inertia=\n')
    print(right_kin.inertia())
    print('-'*15)

    # print('c=\n')
    # print(c)
    # print('-'*15)

    # print('g=\n')
    # print(g)
    # print('-'*15)

    # print('C=\n')
    # print(C)
    # print('-'*15)

    # kdl_tree = kdl_parser.kdl_tree_from_urdf_model(URDF.from_parameter_server('robot_description'))
    # arm_chain = kdl_tree.getChain('base', 'right_gripper')
    # print(arm_chain.getNrOfJoints())
    
    robot = URDF.from_parameter_server()
    kdl_tree = kdl_parser.kdl_tree_from_urdf_model(robot)
    arm_chain = kdl_tree.getChain('base', 'right_gripper')
    chain_dyn_param = PyKDL.ChainDynParam(arm_chain, PyKDL.Vector(0, 0, -9.81))
    tic = time.time()
    M, Cq, G = get_dynamics_matrix(chain_dyn_param, joint_pos, joint_vec)
    print(M)
    print(Cq)
    print(G)
    print(time.time() - tic)