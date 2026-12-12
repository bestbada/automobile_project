"""차와 연결하는 파일. 측정 프로그램(measure.py)은 이 파일을 통해서만 차를 움직이고 센서값을 읽는다.
- RealCar: 진짜 차. 아두이노(measure_drive.ino)와 ZED-F9R IMU를 USB로 연결한다.
- FakeCar: 차 없이 연습하는 가짜 차(python3 measure.py --fake)."""
import math
# ↑ 가짜 차가 도는 속도를 계산할 때 쓴다.
import struct
# ↑ IMU가 보내는 이진 데이터를 푼다.
import threading
# ↑ 아두이노와 IMU 값을 따로따로 계속 받는다.
import time
# ↑ 시간을 잰다.

# ---- 바꿀 수 있는 값 ---------------------------------------------------------
UBLOX_VID = 0x1546
# ↑ ZED-F9R(u-blox) USB 제조사 번호.
ARDUINO_VIDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4, 0x067B}
# ↑ 아두이노·USB 변환칩 제조사 번호들.
F9R_BAUD = 115200
ARDUINO_BAUD = 115200
# ↑ 통신 속도. 아두이노 코드의 Serial.begin 과 같아야 한다.
IMU_MAP = {'gyro_z': ('gz', 1), 'acc_x': ('ax', 1), 'acc_y': ('ay', 1)}
# ↑ IMU 장착 방향 맞추기. (IMU의 어느 축을, 부호를 어떻게) 쓸지.
#   메뉴 8에서 확인: 차를 왼쪽으로 돌리면 gyro_z +, 앞으로 밀면 acc_x +, 왼쪽으로 밀면 acc_y +.
#   반대로 나오면 1을 -1로, 축이 다르면 'ax'/'ay'/'az', 'gx'/'gy'/'gz' 중 맞는 것으로 바꾼다.
NEVER = 1e9
# ↑ 값을 한 번도 못 받았을 때의 나이(초).


# ■ 역할: IMU 설정 명령(UBX)을 만드는 도구들. 기존 drive_logger.py 와 같다.
def _checksum(data):
    a = b = 0
    for x in data:
        a = (a + x) & 0xFF
        b = (b + a) & 0xFF
    return a, b


def _ubx(cls, mid, payload):
    head = struct.pack('<BBBBH', 0xB5, 0x62, cls, mid, len(payload))
    return head + payload + struct.pack('<BB', *_checksum(head[2:] + payload))


def _valset_u1(key, val):
    return _ubx(0x06, 0x8A, struct.pack('<BBHIB', 0x00, 0x01, 0x0000, key, val))


def _s24(raw):
    v = raw & 0xFFFFFF
    return v - 0x1000000 if v & 0x800000 else v
    # ↑ 24비트 부호 있는 정수로 바꾼다.


def _is_f9r(port):
    import serial
    try:
        with serial.Serial(port, F9R_BAUD, timeout=0.1) as s:
            time.sleep(0.1)
            s.reset_input_buffer()
            s.write(_ubx(0x0A, 0x04, b''))
            # ↑ "너 누구니?"(MON-VER)를 물어본다.
            s.flush()
            end, buf = time.time() + 0.8, bytearray()
            while time.time() < end:
                buf += s.read(256)
                if b'ZED-F9R' in buf:
                    return True
    except serial.SerialException:
        return False
    return False


def _find_ports():
    from serial.tools import list_ports
    f9r = ard = None
    ports = sorted(list_ports.comports(), key=lambda p: p.device)
    for p in ports:
        if p.vid == UBLOX_VID and f9r is None and _is_f9r(p.device):
            f9r = p.device
        elif p.vid in ARDUINO_VIDS and ard is None:
            ard = p.device
    if ard is None:
        for p in ports:
            if p.vid != UBLOX_VID and ('ttyACM' in p.device or 'ttyUSB' in p.device):
                ard = p.device
                break
    return f9r, ard
    # ↑ 기존 drive_logger.py 와 같은 방법으로 두 장치를 자동으로 찾는다.


# ■ 역할: 진짜 차.
class RealCar:
    def __init__(self):
        import serial
        # ↑ pip install pyserial 이 필요하다.
        f9r, ard = _find_ports()
        print(f'[포트] ZED-F9R: {f9r} | 아두이노: {ard}')
        if not f9r or not ard:
            raise RuntimeError('ZED-F9R 과 아두이노가 모두 연결돼야 합니다. USB와 권한(dialout 그룹)을 확인하세요')
        self.lock = threading.Lock()
        # ↑ 두 스레드가 값을 동시에 바꾸지 않게 막는다.
        self.ard_val = dict(enc_fr=0.0, enc_rr=0.0, front_cnt=0.0, rear_cnt=0.0, steer_adc=0.0)
        self.imu_val = dict(ax=0.0, ay=0.0, az=0.0, gx=0.0, gy=0.0, gz=0.0)
        self.ard_t = self.imu_t = None
        # ↑ 마지막으로 값을 받은 시각.
        self.stop = threading.Event()
        self.ard = serial.Serial(ard, ARDUINO_BAUD, timeout=0.05, write_timeout=0.05)
        print('아두이노 켜지는 중 (2초)...')
        time.sleep(2.0)
        # ↑ USB를 열면 아두이노가 다시 켜진다.
        self.ard.reset_input_buffer()
        self.imu = serial.Serial(f9r, F9R_BAUD, timeout=0.05)
        time.sleep(0.15)
        self.imu.reset_input_buffer()
        for k, v in [(0x10780001, 1), (0x10780002, 0), (0x209102A2, 1), (0x2091027A, 0)]:
            self.imu.write(_valset_u1(k, v))
            time.sleep(0.02)
        # ↑ 기존 drive_logger.py 와 같은 설정: USB로 UBX만, ESF-RAW(IMU 원값) 켜기.
        self.imu.flush()
        threading.Thread(target=self._ard_loop, daemon=True).start()
        threading.Thread(target=self._imu_loop, daemon=True).start()
        # ↑ 두 장치에서 값을 계속 받는 스레드를 띄운다.

    # ■ 역할: 아두이노 줄 "S,ms,앞mm/s,뒤mm/s,앞개수,뒤개수,ADC" 를 계속 읽어 최신 값만 둔다.
    def _ard_loop(self):
        while not self.stop.is_set():
            try:
                raw = self.ard.readline()
            except Exception:
                break
            if not raw.endswith(b'\n'):
                continue
            line = raw.decode('ascii', 'ignore').strip()
            if not line.startswith('S,'):
                if line:
                    print(f'\n[아두이노] {line}')
                continue
            try:
                _, _, fv, rv, fc, rc, adc = line.split(',')
                val = dict(enc_fr=int(fv) / 1000, enc_rr=int(rv) / 1000, front_cnt=float(fc), rear_cnt=float(rc),
                           steer_adc=float(adc))
                # ↑ mm/s → m/s.
            except ValueError:
                continue
            with self.lock:
                self.ard_val, self.ard_t = val, time.monotonic()

    # ■ 역할: IMU의 ESF-RAW 메시지를 계속 읽어 최신 값만 둔다. 기존 drive_logger.py 의 해석과 같다.
    def _imu_loop(self):
        fields = {16: ('ax', 1024), 17: ('ay', 1024), 18: ('az', 1024),
                  14: ('gx', 4096), 13: ('gy', 4096), 5: ('gz', 4096)}
        # ↑ 데이터 종류 번호 → (이름, 나눌 값). 가속도 m/s², 회전 도/초.
        buf, local = bytearray(), dict(self.imu_val)
        while not self.stop.is_set():
            try:
                buf += self.imu.read(self.imu.in_waiting or 1)
            except Exception:
                break
            while True:
                i = buf.find(b'\xb5\x62')
                if i < 0:
                    del buf[:-1]
                    break
                del buf[:i]
                if len(buf) < 6:
                    break
                cls, mid, size = struct.unpack_from('<BBH', buf, 2)
                if size > 4096:
                    del buf[0]
                    continue
                end = size + 8
                if len(buf) < end:
                    break
                if _checksum(buf[2:end - 2]) != tuple(buf[end - 2:end]):
                    del buf[0]
                    continue
                payload = bytes(buf[6:end - 2])
                del buf[:end]
                if (cls, mid) == (0x10, 0x03) and size >= 12 and (size - 4) % 8 == 0:
                    for word, _ in struct.iter_unpack('<II', payload[4:]):
                        f = fields.get(word >> 24)
                        if f:
                            local[f[0]] = _s24(word) / f[1]
                    with self.lock:
                        self.imu_val, self.imu_t = dict(local), time.monotonic()

    # ■ 역할: 모터에 명령을 보낸다. 1초에 100번 불린다. 값을 부드럽게 바꾸지 않고 그대로 보낸다.
    def send(self, left, right, steer):
        clip = lambda x: max(-255, min(255, int(round(x))))
        # ↑ 범위(-255~255)만 맞춘다.
        try:
            self.ard.write(f'C,{clip(left)},{clip(right)},{clip(steer)}\n'.encode('ascii'))
        except Exception as e:
            print(f'\n[아두이노 보내기 실패] {e}')
            # ↑ 못 보내도 아두이노가 0.2초 뒤 스스로 멈춘다.

    # ■ 역할: 가장 최근 센서값을 바로 돌려준다(기다리지 않는다).
    def read(self):
        now = time.monotonic()
        with self.lock:
            a, m, ta, tm = dict(self.ard_val), dict(self.imu_val), self.ard_t, self.imu_t
        out = dict(enc_fr=a['enc_fr'], enc_rr=a['enc_rr'], steer_adc=a['steer_adc'])
        for name, (src, sign) in IMU_MAP.items():
            out[name] = sign * m[src] * (math.pi / 180 if src.startswith('g') else 1)
            # ↑ 회전은 도/초 → rad/s 로 바꾼다.
        out['age'] = max(now - ta if ta else NEVER, now - tm if tm else NEVER)
        # ↑ 두 장치 중 더 오래된 값의 나이.
        out['front_cnt'], out['rear_cnt'] = a['front_cnt'], a['rear_cnt']
        # ↑ 엔코더 누적 개수(메뉴 8에서 한 바퀴 = 몇 개인지 확인할 때 쓴다).
        return out

    # ■ 역할: 프로그램이 끝날 때 한 번 불린다. 모터를 0으로 하고 연결을 닫는다.
    def close(self):
        for _ in range(5):
            self.send(0, 0, 0)
            time.sleep(0.02)
        try:
            self.ard.write(b'x\n')
        except Exception:
            pass
        self.stop.set()
        time.sleep(0.1)
        for s in (self.ard, self.imu):
            try:
                s.close()
            except Exception:
                pass


# ■ 역할: 연습용 가짜 차. 진짜 차와 똑같은 방법으로 쓸 수 있다. 값은 대충 흉내 낸 것이라 측정에 쓰면 안 된다.
class FakeCar:
    def __init__(self):
        self.wheel, self.body, self.acc = 0.0, 0.0, 0.0
        # ↑ 뒷바퀴 속도, 차 속도(=앞바퀴 속도), 앞뒤 가속도.
        self.adc, self.t = 512.0, time.monotonic()
        # ↑ 조향 가변저항 값(512=가운데)과, 마지막으로 계산한 시각.

    def send(self, left, right, steer):
        now = time.monotonic()
        # ↑ 지금 시각.
        dt, self.t = min(now - self.t, 0.1), now
        # ↑ 지난번 이후 흐른 시간(최대 0.1초).
        self.wheel += ((left + right) / 2 / 255 * 4 - self.wheel) * min(dt / 0.3, 1)
        # ↑ 뒷바퀴 속도가 명령한 속도로 서서히 다가간다.
        self.acc = max(-2.0, min(2.0, (self.wheel - self.body) * 4))
        # ↑ 뒷바퀴가 차보다 빠르면 앞으로, 느리면 뒤로 힘을 받는다(한계 2m/s²).
        self.body += self.acc * dt
        # ↑ 그 힘으로 차 속도가 바뀐다.
        self.adc = max(200.0, min(800.0, self.adc + steer * dt * 4))
        # ↑ 조향 모터가 돈 만큼 가변저항 값이 바뀐다(200=왼쪽 끝, 800=오른쪽 끝).

    def read(self):
        angle = (512 - self.adc) / 300 * 0.45
        # ↑ 가변저항 값을 앞바퀴 각도(라디안, 왼쪽이 +)로 바꾼다.
        return dict(enc_fr=self.body, enc_rr=self.wheel, steer_adc=self.adc, gyro_z=self.body * math.tan(angle) / 0.59,
                    acc_x=self.acc, acc_y=0.0, age=0.0)
        # ↑ 진짜 차와 같은 이름으로 값을 돌려준다.

    def close(self):
        self.send(0, 0, 0)
        # ↑ 모터를 끈다.


# ■ 역할: 라이다 값만 3초 동안 받아 각도별 거리 목록을 돌려준다. 라이다 ROS 드라이버가 켜져 있어야 한다(/scan).
def lidar_scans(seconds=3.0, topic='/scan'):
    # ↑ seconds=받을 시간, topic=라이다 값이 나오는 이름.
    import rclpy
    # ↑ ROS 2. 라이다를 잴 때만 필요해서 여기서 불러온다.
    from rclpy.qos import qos_profile_sensor_data
    # ↑ 센서값을 받는 방식.
    from sensor_msgs.msg import LaserScan
    # ↑ 라이다 값의 양식.
    rclpy.init()
    # ↑ ROS를 시작한다.
    node, got = rclpy.create_node('measure_lidar'), []
    # ↑ 받는 프로그램을 만들고, 받은 값을 모을 빈 목록을 만든다.
    node.create_subscription(LaserScan, topic, got.append, qos_profile_sensor_data)
    # ↑ 라이다 값이 올 때마다 목록에 넣는다.
    end = time.monotonic() + seconds
    # ↑ 끝낼 시각.
    while time.monotonic() < end:
        # ↑ 정해진 시간 동안 반복한다.
        rclpy.spin_once(node, timeout_sec=0.1)
        # ↑ 값을 받는다.
    node.destroy_node()
    # ↑ 받는 프로그램을 닫는다.
    rclpy.shutdown()
    # ↑ ROS를 끝낸다.
    return [(m.angle_min, m.angle_increment, list(m.ranges)) for m in got]
    # ↑ 한 바퀴마다 (시작 각도, 각도 간격, 거리 목록)을 돌려준다.
