import time
import serial
import serial.tools.list_ports

"""
如果跑不通，尝试一下办法：
1. 确认串口号是否正确：ls -l /dev/ttyUSB*
2. 给串口权限：sudo chmod 666 /dev/ttyUSB0
"""
class GripperController:
    def __init__(self, port='/dev/ttyUSB0', baudrate=115200, timeout=0.01):
        """
        夹爪控制器类
        :param port: 串口号 (默认: COM3)
        :param baudrate: 波特率 (默认: 115200)
        :param timeout: 超时时间 (默认: 0.01秒)
        """
        if port == '/dev/ttyUSB0':
            port = self.get_first_available_port()
        self.ser = serial.Serial(port, baudrate, timeout=timeout)
        self.gripper_id = 1
        self._scan_id()

    def _scan_id(self):
        """扫描并设置有效的夹爪ID"""
        for i in range(1, 255):
            if self._getid(i) == 7:
                self.gripper_id = i
                break

    def _data2bytes(self, data):
        """将数据分解为低字节和高字节"""
        if data == -1:
            return [0xff, 0xff]
        return [data & 0xff, (data >> 8) & 0xff]

    def _num2str(self, num):
        """将数字转换为bytes"""
        return bytes.fromhex(f"{num:02x}")

    def _checknum(self, data, length):
        """计算校验和"""
        return sum(data[2:length]) & 0xff

    def _getid(self, i):
        """内部ID扫描方法"""
        datanum = 0x05
        b = [0xEB, 0x90, i, datanum, 0x12] + self._data2bytes(1000) + self._data2bytes(0)
        b.append(self._checknum(b, datanum+4))
        
        putdata = b''.join([self._num2str(x) for x in b])
        self.ser.write(putdata)
        return len(self.ser.read(7))

    def set_id(self, new_id):
        """设置新的夹爪ID"""
        if not 1 <= new_id <= 254:
            raise ValueError("ID必须在1-254之间")
        
        datanum = 0x02
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x04, new_id]
        b.append(self._checknum(b, datanum+4))
        
        self._send_command(b, datanum+5)
        self.gripper_id = new_id

    def _send_command(self, command, expected_length):
        """通用命令发送方法"""
        putdata = b''.join([self._num2str(x) for x in command])
        self.ser.write(putdata)
        return self.ser.read(expected_length)

    def move_to_target(self, target):
        """
        移动到目标位置
        :param target: 目标位置 (0-1000)
        """
        if not 0 <= target <= 1000:
            raise ValueError("目标位置必须在0-1000之间")
        
        datanum = 0x03
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x54] + self._data2bytes(target)
        b.append(self._checknum(b, datanum+4))
        
        self._send_command(b, 7)

    def get_current_position(self):
        """获取当前位置"""
        datanum = 0x01
        b = [0xEB, 0x90, self.gripper_id, datanum, 0xD9]
        b.append(self._checknum(b, datanum+4))
        
        response = self._send_command(b, 8)
        if len(response) < 8:
            return -1
        return response[5] + (response[6] << 8)

    def get_state(self):
        """获取当前状态信息"""
        datanum = 0x01
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x41]
        b.append(self._checknum(b, datanum+4))
        
        response = self._send_command(b, 13)
        state = {
            'position': response[5] + (response[6] << 8),
            'status': response[7],
            'temperature': response[8],
            'current': response[9] + (response[10] << 8),
            'power': response[11] + (response[12] << 8)
        }
        return state

    def emergency_stop(self):
        """紧急停止"""
        datanum = 0x01
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x16]
        b.append(self._checknum(b, datanum+4))
        self._send_command(b, 7)

    def set_open_limit(self, max_open, min_open):
        """
        设置开口限位
        :param max_open: 最大开口 (0-1000)
        :param min_open: 最小开口 (0-1000)
        """
        if not 0 <= max_open <= 1000 or not 0 <= min_open <= 1000:
            raise ValueError("开口值必须在0-1000之间")
        if max_open <= min_open:
            raise ValueError("最大开口必须大于最小开口")
        
        datanum = 0x05
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x12] + \
            self._data2bytes(max_open) + self._data2bytes(min_open)
        b.append(self._checknum(b, datanum+4))
        self._send_command(b, 7)

    def close(self):
        """关闭串口连接"""
        if self.ser.is_open:
            self.ser.close()

    def __del__(self):
        self.close()

    def list_available_ports(self):
        """列出所有可用的串口"""
        ports = serial.tools.list_ports.comports()
        available_ports = []
        for port in ports:
            available_ports.append(port.device)
        return available_ports

    def is_port_available(self, port_name):
        """检测指定串口是否可用"""
        try:
            ser = serial.Serial(port_name)
            ser.close()
            return True
        except (serial.SerialException, ValueError):
            return False

    def get_first_available_port(self):
        """获取第一个可用的串口"""
        available_ports = self.list_available_ports()
        for port in available_ports:
            if self.is_port_available(port):
                return port
        return None


if __name__ == "__main__":
    # available_port = get_first_available_port()
    # print(f"Available port: {available_port}")
    # gripper = GripperController(port=available_port)
    # gripper = GripperController(port='COM4')
    gripper = GripperController(port='/dev/ttyUSB0')
    
    try:
        # 设置开口限位
        gripper.set_open_limit(1000, 0)
        
        # 移动到中间位置
        init_site = 800
        move_site = 200
        gripper.move_to_target(init_site)
        time.sleep(0.3)
        
        """不知道这份代码为啥不能正常读取夹爪位置，移步到第2份代码"""
        # 获取当前状态
        # print("Current position:", gripper.get_current_position())
        # state = gripper.get_state()
        # print("Current temperature:", state['temperature'])
        # gripper.move_to_target(465)
        # 移动到闭合位置
        for pos in range(init_site, move_site, -10):
            gripper.move_to_target(pos)
            time.sleep(0.02)
        
        for pos in range(move_site, init_site, 10):
            gripper.move_to_target(pos)
            time.sleep(0.02)
            
    finally:
        gripper.close()