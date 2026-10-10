"""
此程序在本电脑上运行，读取力传感器数据作后续处理
"""

from socket import *
import threading
import numpy as np
import time


class ForceReceiver(threading.Thread):

    def __init__(self, local_ip='', local_port=8001):
        threading.Thread.__init__(self)

        self.local_addr = (local_ip, local_port)  # 本地ip可不写，表示本机的任何一个ip，端口要与ForceTransmitter的远程端口一致
        self.udp_receiver = None

        self.buf_size = 1024
        self.ft_data = np.zeros(6, dtype=float)
        self.is_stopped = False
        print('Create Force Receiver')

    def __del__(self):
        self.is_stopped = True
        self.udp_receiver.close()
        print('Delete Force Receiver')

    def connect(self):
        self.udp_receiver = socket(AF_INET, SOCK_DGRAM)
        self.udp_receiver.bind(self.local_addr)

    def disconnect(self):
        self.stop()

    def run(self):
        print("Start Force Receiver")
        self.receive_msg()
        print("Stop Force Receiver")

    def stop(self):
        self.is_stopped = True

    def receive_msg(self):
        while not self.is_stopped:
            rdata, checked_addr = self.udp_receiver.recvfrom(self.buf_size)
            ft_rdata = rdata.decode()  # 原数据是字符串，用逗号分隔的六维数据
            self.ft_data = np.array(ft_rdata.split(','), dtype=float)


if __name__ == "__main__":
    force_receiver = ForceReceiver()
    force_receiver.connect()

    np.set_printoptions(precision=3, suppress=True)
    try:
        force_receiver.start()
        while True:
            print(force_receiver.ft_data)
            time.sleep(0.1)
    except Exception as identifier:
        pass
    finally:
        force_receiver.stop()
        pass
