#!/usr/bin/env python
import numpy as np

class PID_Controller(object):

    def __init__(self, dim, T=0.02):
        self.dim = dim
        self.kp = np.zeros(self.dim)
        self.ki = np.zeros(self.dim)
        self.kd = np.zeros(self.dim)
        self.Kp = np.diag(self.kp)
        self.Ki = np.diag(self.ki)
        self.Kd = np.diag(self.kd)
        self.err_sum = np.zeros((self.dim, 1))
        self.last_err = np.zeros((self.dim, 1))
        self.T = T
        self.params_file = None
        self.params_from_file = False

    def set_params(self, kp, ki, kd):
        assert len(kp.shape) == 1
        assert len(ki.shape) == 1
        assert len(kd.shape) == 1
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.Kp = np.diag(kp)
        self.Ki = np.diag(ki)
        self.Kd = np.diag(kd)

    def set_params_file(self, fpath, from_file=True):
        self.params_file = fpath
        self.params_from_file = True

    def load_params(self):
        params = np.loadtxt(self.params_file)
        self.set_params(params[0], params[1], params[2])

    def step(self, desire_state, actual_state):
        if self.params_from_file:
            self.load_params()
        err = desire_state - actual_state
        self.err_sum += err
        out = np.dot(self.Kp, err) + np.dot(self.Ki, self.err_sum) + np.dot(self.Kd, (err - self.last_err))
        self.last_err = err
        return out, err
        

if __name__ == '__main__':
    controller = PID_Controller(dim=2)
    kp = np.array([0.0, 0.0])
    ki = np.array([0.0, 0.0])
    kd = np.array([0.0, 0.0])
    controller.set_params(kp, ki, kd)
    desire = np.array([[1], [1]])
    actual = np.array([[0], [0]])
    for i in range(5):
        print(controller.step(desire, actual))
    print('---------------------------------')
    controller = PID_Controller(dim=2)
    controller.set_params_file('/home/yang/cchen_ros_ws/src/baxter_examples/scripts/code/control_module/test_pid_params.txt')
    desire = np.array([[1], [1]])
    actual = np.array([[0], [0]])
    for i in range(5):
        print(controller.step(desire, actual))

    
