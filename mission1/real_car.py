"""실차 브리지(ROS2, 2026-12-28): 인지·판단 노드와 실제 차를 잇는다. 켜는 법은 mission1/run_real.sh
  python3 -m mission1.real_car car [--go]          아두이노(car_drive.ino)·라이다. --go가 없으면 모터에는 0만 보냄(센서 확인용)
  python3 -m mission1.real_car cam <장치> <토픽>    카메라 한 대(1024x576). 모터 제어를 늦추지 않게 따로 띄운다
[안전] 인지·판단 명령·조향 가변저항·라이다·초음파·후방 카메라 중 하나라도 끊기면 모터를 모두 끄고 판단 노드를 '정지'로 돌린다.
  다시 들어와도 키를 눌러야 출발한다(2026-12-28 사용자)
설정(환경 변수): ARD 아두이노 포트, MAX_PWM 구동 상한(0~255), STEER_CAL 조향 보정 파일(steer_cal.py 결과)"""
import array
import json
import os
import sys
import threading
import time

import numpy as np

from common.config import ROOT

US = ('left', 'front_center', 'right', 'rear_right', 'rear_center', 'rear_left')   # 아두이노가 보내는 순서(측정결과 11절)
STALE = dict(perception=0.5, cmd=0.3, adc=0.2, scan=0.5, ultrasonic=0.5, rear_camera=0.5)   # 이 시간(초) 넘게 새 값이 없으면 모터 끔
# ↑ 라이다·초음파·후방은 끊겨도 인지 노드가 마지막 값으로 계속 돌아서 여기서 따로 본다. 전방 카메라는 끊기면 인지가 멈춤
WEAK, STRONG, NEAR, DEAD = 140, 255, 40, 4          # 조향 모터 세기: 100은 안 움직임. 255는 목표를 최대 17 넘어가므로 가까우면 줄임(측정결과 10절)


# ■ 역할: 조향 명령(-7 왼쪽 ~ 7 오른쪽) → 목표 가변저항 값. ±7 = 끝의 95%(최대 조향 0.31rad를 잰 자리)
def steer_goal(cmd, cal):
    side = cal['left'] if cmd < 0 else cal['right']
    return cal['mid'] + min(abs(cmd), 7) / 7 * 0.95 * (side - cal['mid'])


# ■ 역할: 지금 값에서 목표로 가는 조향 모터 세기(음수 = 왼쪽)
def steer_pwm(adc, goal, cal):
    e = goal - adc
    if abs(e) <= DEAD:
        return 0
    power = round(np.interp(abs(e), [DEAD, NEAR], [WEAK, STRONG]))
    return -power if e * (cal['left'] - cal['right']) > 0 else power


# ■ 역할: 이번에 아두이노로 보낼 (왼쪽, 오른쪽, 조향)과 멈춘 이유. age = 값마다 지난 초
def motor(cmd, adc, age, cal, max_pwm, go=True):
    late = [k for k, lim in STALE.items() if age[k] > lim]
    if late:
        return (0, 0, 0), '끊김: ' + ', '.join(late)
    lo, hi = sorted((cal['left'], cal['right']))
    if not lo - 20 <= adc <= hi + 20:
        return (0, 0, 0), f'조향 가변저항 값 {adc}이 범위 밖(배선 확인)'
    if not go:
        return (0, 0, 0), '--go 없음(센서 확인만)'
    if not any(cmd):                                 # 정지 상태(출발 전 등): 조향 모터도 안 돌림(규정 3.1.4)
        return (0, 0, 0), ''
    lr = [int(np.clip(v, -max_pwm, max_pwm)) for v in cmd[1:]]
    return (*lr, steer_pwm(adc, steer_goal(cmd[0], cal), cal)), ''


# ■ 역할: 실차 라이다(정면 = 180도, 0번이 정면) → 그물이 배운 순서(0번이 뒤, 가운데가 정면)
def turn_scan(r):
    return np.roll(np.asarray(r, np.float32), len(r) // 2)


# ■ 역할: 초음파 ECHO 시간(us) → 거리(m). 못 잰 값(-1, -2)은 inf(인지 노드가 '감지 없음' 0으로 바꿈)
def us_range(us):
    return us * 343e-6 / 2 if us > 0 else float('inf')


def car(go):
    import rclpy
    import serial
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan, Range
    from std_msgs.msg import Empty, Float32MultiArray
    from interfaces_pkg.msg import MotionCommand
    port = os.environ.get('ARD', '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0042_24238313136351507071-if00')
    max_pwm = int(os.environ.get('MAX_PWM', '102'))
    cal = json.load(open(os.environ.get('STEER_CAL', os.path.join(ROOT, 'common/calibration/measure_20261211/steer.json'))))
    now = time.monotonic
    rclpy.init()
    node = Node('mission1_real_car')
    log = node.get_logger()
    ard = serial.Serial(port, 115200, timeout=0.2, write_timeout=0.1)
    time.sleep(2.0)                                  # 포트를 열면 아두이노가 다시 켜진다
    ard.reset_input_buffer()
    seen, val = dict.fromkeys(STALE, -1e9), dict(cmd=(0, 0, 0), adc=-1)
    us_pub = [node.create_publisher(Range, f'/ultrasonic/{u}', qos_profile_sensor_data) for u in US]
    scan_pub = node.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
    cut_pub = node.create_publisher(Empty, 'mission1/motor_cut', 1)   # 판단 노드(decision_node)를 '정지'로

    def got_cmd(m):
        val['cmd'], seen['cmd'] = (m.steering, m.left_speed, m.right_speed), now()

    def got_scan(m):
        seen['scan'] = now()
        m.ranges = array.array('f', turn_scan(m.ranges).tobytes())
        m.intensities = array.array('f')
        scan_pub.publish(m)

    def read():                                      # 아두이노 값 받기. 끊기면 끝나고, adc가 오래돼 모터가 꺼진다
        dead = set()
        while rclpy.ok():
            try:
                q = ard.readline().decode('ascii', 'ignore').strip().split(',')
            except Exception as e:
                return log.error(f'아두이노 끊김: {e}')
            try:
                if q[0] == 'S' and len(q) == 7:
                    val['adc'], seen['adc'] = int(q[6]), now()
                elif q[0] == 'U' and len(q) == 8:
                    v = [int(x) for x in q[2:]]
                    seen['ultrasonic'] = now()
                    for p, x in zip(us_pub, v):
                        r = Range(min_range=0.02, max_range=4.0, field_of_view=0.26, range=us_range(x))
                        r.header.stamp = node.get_clock().now().to_msg()
                        p.publish(r)
                    if (bad := {u for u, x in zip(US, v) if x == -2}) != dead:
                        dead = bad
                        log.warn(f'응답 없는 초음파: {sorted(bad) or "없음(모두 정상)"}')
            except ValueError:
                pass                                 # 깨진 줄은 버림

    why_old, held = [None], [False]

    def tick():
        t = now()
        out, why = motor(val['cmd'], val['adc'], {k: t - s for k, s in seen.items()}, cal, max_pwm, go)
        if go and why:
            held[0] = True
            cut_pub.publish(Empty())
        elif held[0]:                                # 판단 노드가 정지(0 명령)로 바뀐 걸 볼 때까지는 계속 끔
            held[0] = any(val['cmd'])
            out = (0, 0, 0) if held[0] else out
        try:
            ard.write(b'C,%d,%d,%d\n' % out)
        except Exception as e:
            why = f'아두이노에 못 보냄(0.2초 뒤 스스로 정지): {e}'
        if why != why_old[0]:
            why_old[0] = why
            log.warn(f'모터 끔 - {why}') if why else log.info(f'판단부 명령을 모터로 보냄(구동 상한 {max_pwm}/255)')

    node.create_subscription(MotionCommand, 'topic_control_signal', got_cmd, 1)
    node.create_subscription(Float32MultiArray, 'mission1/perception', lambda m: seen.__setitem__('perception', now()), 1)
    node.create_subscription(LaserScan, '/scan_raw', got_scan, qos_profile_sensor_data)
    node.create_subscription(Empty, '/rear_camera/image_raw_alive', lambda m: seen.__setitem__('rear_camera', now()), 1)
    node.create_timer(0.01, tick)
    threading.Thread(target=read, daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:                                         # 어떻게 끝나든 모터부터 끈다. 실패해도 아두이노가 0.2초 뒤 스스로 끈다
        for _ in range(5):
            try:
                ard.write(b'C,0,0,0\n')
            except Exception:
                break
            time.sleep(0.02)


def cam(dev, topic):
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Empty
    rclpy.init()
    node = Node('mission1_cam_' + topic.strip('/').split('/')[0])
    pub = node.create_publisher(Image, topic, qos_profile_sensor_data)
    alive = node.create_publisher(Empty, topic + '_alive', 1)   # 브리지가 사진 전체를 안 받고도 끊김을 알게
    live = dev.startswith('/dev/')                   # 아니면 영상 파일(차 없이 시험)
    cap = cv2.VideoCapture(os.path.realpath(dev), cv2.CAP_V4L2) if live else cv2.VideoCapture(dev)
    if live:
        for k, v in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')), (cv2.CAP_PROP_FRAME_WIDTH, 1024), (cv2.CAP_PROP_FRAME_HEIGHT, 576),
                     (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1), (cv2.CAP_PROP_AUTOFOCUS, 0), (cv2.CAP_PROP_FOCUS, 20)):
            cap.set(k, v)                            # 초점 20 고정: 화각을 잰 조건(측정결과 9절). 노출은 자동
    n, t0 = 0, time.monotonic()
    while rclpy.ok():
        ok, img = cap.read()
        if not ok:
            sys.exit(f'카메라 {dev} 사진이 안 들어옴')   # 인지가 끊겨 브리지가 모터를 끈다
        if live and img.shape[:2] != (576, 1024):
            sys.exit(f'카메라 {dev} 크기가 {img.shape[1]}x{img.shape[0]}(1024x576이어야 그물이 배운 화면과 같음)')
        m = Image(height=img.shape[0], width=img.shape[1], encoding='bgr8', step=img.shape[1] * 3)
        m.header.stamp = node.get_clock().now().to_msg()
        m.data = array.array('B', img.tobytes())
        pub.publish(m)
        alive.publish(Empty())
        n += 1
        if n % 300 == 0:
            node.get_logger().info(f'{topic} 초당 {n / (time.monotonic() - t0):.1f}장')
        if not live:
            time.sleep(1 / 30)


if __name__ == '__main__':
    if sys.argv[1:2] == ['car']:
        car('--go' in sys.argv)
    elif sys.argv[1:2] == ['cam'] and len(sys.argv) == 4:
        cam(*sys.argv[2:])
    else:
        sys.exit(__doc__)
