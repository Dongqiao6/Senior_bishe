import time
import serial
import serial.tools.list_ports

class GripperController:
    def __init__(self, port='/dev/ttyUSB0', baudrate=115200, timeout=0.01, retry_times=3):
        """
        夹爪控制器类
        :param port: 串口号 (默认: /dev/ttyUSB0)
        :param baudrate: 波特率 (默认: 115200)
        :param timeout: 超时时间 (默认: 0.01秒)
        :param retry_times: 通信失败时的重试次数 (默认: 3)
        """
        self.retry_times = retry_times
        # 如果传入的是默认端口，尝试自动获取可用端口
        if port == '/dev/ttyUSB0':
            auto_port = self.get_first_available_port()
            if auto_port:
                port = auto_port
            else:
                raise RuntimeError("未找到任何可用串口，请检查连接")

        self.ser = serial.Serial(port, baudrate, timeout=timeout)
        self.gripper_id = 1
        self._scan_id()

    def _scan_id(self):
        """扫描并设置有效的夹爪ID (优化：只扫描1~10常用范围，加快速度)"""
        for i in range(1, 11):      # 通常夹爪ID在1~10之间，若找不到再全扫
            if self._getid(i) == 7:
                self.gripper_id = i
                return
        # 全范围扫描
        for i in range(11, 255):
            if self._getid(i) == 7:
                self.gripper_id = i
                return
        raise RuntimeError("未找到任何夹爪，请检查连接")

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
        """
        发送命令并读取响应
        返回读取到的字节串，长度可能小于expected_length
        """
        putdata = b''.join([self._num2str(x) for x in command])
        self.ser.write(putdata)
        # 清空输入缓冲区，避免旧数据干扰
        self.ser.reset_input_buffer()
        return self.ser.read(expected_length)

    def _send_with_retry(self, command, expected_length, retry=None):
        """带重试的命令发送，确保返回的数据长度符合预期"""
        if retry is None:
            retry = self.retry_times
        for attempt in range(retry):
            response = self._send_command(command, expected_length)
            if len(response) == expected_length:
                return response
            # 可选的延时重试
            time.sleep(0.005)
        # 重试耗尽，返回实际收到的数据（可能不足）
        return response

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
        self._send_with_retry(b, 7)   # 移动指令不关心返回数据，但至少保证发送成功

    def get_current_position(self):
        """获取当前位置，失败时返回-1"""
        datanum = 0x01
        b = [0xEB, 0x90, self.gripper_id, datanum, 0xD9]
        b.append(self._checknum(b, datanum+4))
        response = self._send_with_retry(b, 8)
        if len(response) < 8:
            return -1
        return response[5] + (response[6] << 8)

    def get_state(self):
        """
        获取当前状态信息，若通信失败则返回None
        返回字典包含：position, status, temperature, current, power
        """
        datanum = 0x01
        b = [0xEB, 0x90, self.gripper_id, datanum, 0x41]
        b.append(self._checknum(b, datanum+4))
        response = self._send_with_retry(b, 13)
        if len(response) < 13:
            # 数据不足，返回None或抛出异常，这里返回None让上层处理
            return None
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
        self._send_with_retry(b, 7)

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
        self._send_with_retry(b, 7)

    def close(self):
        """关闭串口连接"""
        if self.ser and self.ser.is_open:
            self.ser.close()

    def __del__(self):
        self.close()

    def list_available_ports(self):
        """列出所有可用的串口"""
        ports = serial.tools.list_ports.comports()
        return [port.device for port in ports]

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
        for port in self.list_available_ports():
            if self.is_port_available(port):
                return port
        return None


if __name__ == "__main__":
    try:
        gripper = GripperController(port='/dev/ttyUSB0')  # 会自动查找可用端口
    except RuntimeError as e:
        print("初始化失败:", e)
        exit(1)

    try:
        # 设置开口限位
        gripper.set_open_limit(1000, 0)

        # 移动到中间位置
        init_site = 800
        move_site = 200
        gripper.move_to_target(init_site)
        time.sleep(0.3)

        # 获取当前状态（增加容错）
        pos = gripper.get_current_position()
        print("Current position:", pos if pos != -1 else "读取失败")

        state = gripper.get_state()
        if state:
            print("Current temperature:", state['temperature'])
        else:
            print("获取状态失败，可能通信异常")

        gripper.move_to_target(170)

        # # 移动到闭合位置
        # for pos in range(init_site, move_site, -10):
        #     gripper.move_to_target(pos)
        #     time.sleep(0.02)

        # for pos in range(move_site, init_site, 10):
        #     gripper.move_to_target(pos)
        #     time.sleep(0.02)

    finally:
        gripper.close()