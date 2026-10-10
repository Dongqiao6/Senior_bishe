"""
此程序在与力传感器连接的设备上运行，实现力传感器数据中转
"""

from socket import *
import threading


class ForceTransmitter(threading.Thread):

    def __init__(self, local_ip='', local_port=8001, remote_ip='192.168.1.106', remote_port=8002):
        threading.Thread.__init__(self)

        self.local_addr = (local_ip, local_port)  # 本地ip可不写，表示本机的任何一个ip，端口要与ForceReceiver的端口一致
        self.remote_addr = (remote_ip, remote_port)

        self.udp_transmitter = None

        self.buf_size = 1024
        self.is_stopped = False
        print('Create Force Transmitter')

    def __del__(self):
        self.is_stopped = True
        self.udp_transmitter.close()
        print('Delete Force Transmitter')

    def connect(self):
        self.udp_transmitter = socket(AF_INET, SOCK_DGRAM)
        self.udp_transmitter.bind(self.local_addr)

    def disconnect(self):
        self.stop()

    def run(self):
        print("Start Force Transmitter")
        self.transmit_msg()
        print("Stop Force Transmitter")

    def stop(self):
        self.is_stopped = True

    def transmit_msg(self):
        while not self.is_stopped:
            rdata, checked_addr = self.udp_transmitter.recvfrom(self.buf_size)  # 接收力传感器数据
            self.udp_transmitter.sendto(rdata, self.remote_addr)  # 转发给自己电脑
            # print(rdata.decode())  # print会大大延迟读取数据


if __name__ == '__main__':
    force_transmitter = ForceTransmitter()
    force_transmitter.connect()

    try:
        force_transmitter.start()
        while True:
            pass
    except Exception as identifier:
        pass
    finally:
        force_transmitter.stop()
        pass
