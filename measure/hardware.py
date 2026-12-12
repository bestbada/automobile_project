"""차와 연결하는 파일. 측정 프로그램(measure.py)은 이 파일을 통해서만 차를 움직이고 센서값을 읽는다.
- RealCar: 진짜 차. 빈칸 4곳(★)을 기존 코드(핀 번호, 모터, 엔코더, IMU)로 채워야 한다.
- FakeCar: 차 없이 연습하는 가짜 차(python3 measure.py --fake)."""
import math
# ↑ 가짜 차가 도는 속도를 계산할 때 쓴다.
import time
# ↑ 시간을 잰다.


# ■ 역할: 진짜 차. ★ 표시한 4곳만 기존 코드로 채우면 된다.
class RealCar:
    def __init__(self):
        # ★ 1. 연결: 아두이노(시리얼)와 IMU(USB)를 연다. 값은 별도 스레드에서 계속 받아 최신 값만 보관한다.
        #      (read()가 기다리면 안 되기 때문. 측정 프로그램은 1초에 100번 read()를 부른다)
        raise NotImplementedError('hardware.py 의 RealCar 를 먼저 채워야 합니다')

    # ■ 역할: 모터에 명령을 보낸다. 1초에 100번 불린다.
    def send(self, left, right, steer):
        # ↑ left·right=뒷바퀴 왼쪽·오른쪽 PWM(-255~255, +가 앞으로), steer=조향 모터 PWM(-255~255, -가 왼쪽).
        # ★ 2. 아두이노로 세 값을 보낸다. 값을 자르거나 부드럽게 바꾸지 말 것(슬립을 재야 하므로 그대로).
        raise NotImplementedError

    # ■ 역할: 가장 최근 센서값을 바로 돌려준다(기다리지 않는다).
    def read(self):
        # ★ 3. 아래 이름·단위·부호를 꼭 맞춘다.
        #   enc_fr, enc_rr : 오른쪽 앞·뒤 바퀴의 둘레 속도(m/s). 앞으로 가면 +, 뒤로 가면 - (A·B 두 선으로 방향 구분)
        #   steer_adc      : 조향 가변저항 값(아두이노 analogRead 0~1023 그대로)
        #   gyro_z         : 회전 속도(rad/s). 위에서 볼 때 왼쪽(반시계)으로 돌면 +
        #   acc_x, acc_y   : 가속도(m/s²). 앞으로 빨라지면 acc_x 가 +, 왼쪽으로 밀리면 acc_y 가 +
        #   age            : 가장 늦게 온 센서값이 몇 초 전 것인지. 예) 0.02. (엔코더·IMU 중 큰 값)
        raise NotImplementedError

    # ■ 역할: 프로그램이 끝날 때 한 번 불린다.
    def close(self):
        # ★ 4. 모터를 0으로 하고 연결을 닫는다.
        raise NotImplementedError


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
