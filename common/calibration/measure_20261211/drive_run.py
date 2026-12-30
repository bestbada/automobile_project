"""PWM별 주행 측정(엔코더 없이). 카메라(초록 선) + IMU + 라이다 긴급제동.
  python3 drive_run.py --pwm 20 --sec 0.7          시험 모드: 모터 명령을 보내지 않음(아두이노도 안 엶)
  python3 drive_run.py --pwm 20 --sec 0.7 --go     실제 주행 (g 키로 출발, 아무 키 = 긴급제동, 한 번 더 = 모터 0)
  python3 drive_run.py --pwm 60 --sec 1.5 --cut 0.5 --go   출력 줄이기 제동: 1.5초 뒤 출력 30%로 1초, 그다음 모터 끔
  python3 drive_run.py --selftest                  긴급제동 판단 자체 점검
먼저: source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash"""
import argparse, csv, glob, json, math, os, select, signal, subprocess, sys, termios, threading, time, tty, warnings
import numpy as np

# ---- 바꿀 수 있는 값 ----------------------------------------------------
FRONT_DEG = 180       # 라이다에서 차 앞쪽 각도(밀기 시험에서 확인)
HALF_W = 0.50         # 감시할 통로의 반폭(m)
CLOSER = 0.25         # 빈 바닥보다 이만큼(m) 가까우면 장애물
MIN_BEAMS = 4         # 연속으로 이만큼 가까워야 장애물(잡음 한두 개는 무시)
STALE = 0.5           # 센서값이 이 시간(초) 넘게 끊기면 정지
MAX_PWM, MAX_SEC = 100, 3.0   # 80%까지 실측: 모터를 끄면 짧은 거리에서 정지
BRAKE_PWM = 20        # 긴급제동 역방향 세기(%) [추정, 실측 후 조정]
BRAKE_MAX_SEC = 0.4   # 역방향을 거는 최대 시간(초). 길면 뒤로 간다 [추정]
COAST_GUARD = 1.0     # 모터를 끈 뒤 이 시간(초)까지만 굴러가는 중으로 보고 긴급제동을 허용. 멈춘 뒤 바퀴가 거꾸로 도는 것 방지
CURVE_PWM, CURVE_SEC = 100, 2.0   # 커브 한계. 60%까지 반지름이 일정함을 확인. 라이다가 옆 벽을 못 보므로 2초 이하
STEER_PWM = 140       # 조향 모터 세기(실측: 100은 거의 안 움직임)
LIFT_PITCH = 5.0      # 이보다 앞으로 기울어야(도) 뒷바퀴가 들린 것으로 본다. 바닥 3.5도, 들었을 때 6.4도(실측)
ARD = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0042_24238313136351507071-if00'
CAM = os.environ.get('CAM_FRONT', '/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920-video-index0')   # run_real.sh와 같은 변수. 비우면 12/11 노트북 경로
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', time.strftime('%Y%m%d'))


# 라이다: 빈 바닥(base)보다 가까운 빔이 통로 안에 연속으로 있으면 장애물까지 거리, 없으면 None
def obstacle(ranges, base, ang):
    a = np.radians((ang - FRONT_DEG + 180) % 360 - 180)      # 앞쪽이 0이 되는 각도
    k = np.flatnonzero(np.abs(a) < math.radians(40))
    k = k[np.argsort(a[k])]                                   # ±180도 경계에서 끊기지 않게 각도순 정렬
    r, b, a = ranges[k], base[k], a[k]
    # 너무 가까운 물체는 값이 아예 안 나오기도 한다. 정면(±20도) 절반 이상이 빈 값이면 막힌 것으로 본다
    if np.mean(~np.isfinite(r[np.abs(a) < math.radians(20)])) > 0.5:
        return 0.01
    with np.errstate(invalid='ignore'):
        # 앞쪽 시야에 차체가 없는 것을 확인했으므로 가까운 값도 모두 쓴다. 값 없음(nan/inf)은 비교가 거짓이 된다
        hit = (r > 0.02) & (r < b - CLOSER) & (np.abs(r * np.sin(a)) < HALF_W)
    n = 0
    for i, h in enumerate(hit):
        n = n + 1 if h else 0
        if n >= MIN_BEAMS:
            return float(r[i])
    return None


def baseline(scans):
    m = np.array(scans, float)
    m[~np.isfinite(m)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # 값이 하나도 없는 각도의 경고는 정상
        b = np.nanmedian(m, axis=0)
    return np.where(np.isnan(b), 1.7, np.minimum(b, 2.6))     # 빈 값은 바닥 거리로 본다


ADC = [None, 0.0]           # 조향 가변저항 값, 받은 시각


# 목표 조향값으로 가는 모터 세기. 왼쪽(-)으로 돌리면 ADC가 left 값 쪽으로 간다
def steer_cmd(adc, goal, cal):
    if abs(goal - adc) < 3:
        return 0
    to_left = (goal - adc) * (cal['left'] - cal['right']) > 0
    return -STEER_PWM if to_left else STEER_PWM


# 아두이노가 보내는 값을 계속 읽어 저장한다. 안 읽으면 수신 버퍼가 차서 모터 명령 쓰기까지 막힌다
def drain(ard, path, stop):
    with open(path, 'w') as fp:
        while not stop.is_set():
            try:
                raw = ard.readline()
            except Exception:
                break
            line = raw.decode('ascii', 'ignore').strip()
            fp.write(f'{time.monotonic():.4f},{line}\n')
            q = line.split(',')
            if q[0] == 'S' and len(q) == 7 and q[6].isdigit():
                ADC[:] = [int(q[6]), time.monotonic()]   # 조향 가변저항 최신 값


class Sensors:
    """라이다·카메라·IMU를 각각 스레드로 받아 저장하고 최신 값만 보관한다"""
    def __init__(self, path):
        import importlib.util, cv2, rclpy, serial
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        from serial.tools import list_ports
        self.cv2, self.rclpy, self.path = cv2, rclpy, path
        self.stop, self.scans, self.ang = threading.Event(), [], None
        self.t = dict(lidar=0., camera=0., imu=0.)
        os.makedirs(path)
        # 라이다 드라이버를 별도 프로세스 그룹으로 켠다(끝날 때 자식까지 한꺼번에 끄기 위해)
        self.drv = subprocess.Popen(['ros2', 'launch', 'sllidar_ros2', 'sllidar_a1_launch.py', 'serial_port:=/dev/ttyUSB0'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        rclpy.init()
        self.node = rclpy.create_node('drive_run')
        self.node.create_subscription(LaserScan, '/scan', self._scan, qos_profile_sensor_data)
        # IMU(ZED-F9R): hardware.py 의 수신부만 빌려 쓴다(생성자를 안 부르므로 아두이노는 안 열림)
        sp = importlib.util.spec_from_file_location('hw', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hardware.py'))
        hw = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(hw)
        port = next(p.device for p in sorted(list_ports.comports(), key=lambda p: p.device)
                    if p.vid == hw.UBLOX_VID and hw._is_f9r(p.device))
        c = self.imu = hw.RealCar.__new__(hw.RealCar)
        c.lock, c.stop, c.imu_t = threading.Lock(), self.stop, None
        c.imu_val = dict(ax=0., ay=0., az=0., gx=0., gy=0., gz=0.)
        c.imu = serial.Serial(port, hw.F9R_BAUD, timeout=0.05)
        for k, v in [(0x10780001, 1), (0x10780002, 0), (0x209102A2, 1), (0x2091027A, 0)]:
            c.imu.write(hw._valset_u1(k, v))
            time.sleep(0.02)
        self.th = [threading.Thread(target=f, daemon=True) for f in (c._imu_loop, self._imu_log, self._cam, self._spin)]
        for th in self.th:
            th.start()

    def _scan(self, m):
        self.ang = np.degrees(m.angle_min + np.arange(len(m.ranges)) * m.angle_increment)
        self.scans.append((time.monotonic(), np.array(m.ranges)))
        self.t['lidar'] = self.scans[-1][0]

    def _spin(self):
        while not self.stop.is_set():
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def _imu_log(self):
        last = None
        with open(f'{self.path}/imu.csv', 'w', newline='') as fp:
            w = csv.writer(fp)
            w.writerow('t ax ay az gx gy gz'.split())
            while not self.stop.is_set():
                with self.imu.lock:
                    t, v = self.imu.imu_t, dict(self.imu.imu_val)
                if t and t != last:
                    w.writerow([f'{t:.4f}'] + [v[k] for k in 'ax ay az gx gy gz'.split()])
                    last = self.t['imu'] = t
                time.sleep(0.003)

    def _cam(self):
        cv2 = self.cv2
        cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(3, 640); cap.set(4, 480); cap.set(5, 30)
        vw = cv2.VideoWriter(f'{self.path}/cam.avi', cv2.VideoWriter_fourcc(*'MJPG'), 30, (640, 480))
        n = 0
        with open(f'{self.path}/frames.csv', 'w') as fp:
            fp.write('i,t\n')
            while not self.stop.is_set():
                ok, g = cap.read()
                if not ok:
                    break
                self.t['camera'] = time.monotonic()
                fp.write(f'{n},{self.t["camera"]:.4f}\n')
                vw.write(g)
                n += 1
        vw.release()
        cap.release()

    # IMU 가속도로 구한 앞으로 숙인 각도(도). 정지 상태에서만 정확하다
    def pitch(self):
        with self.imu.lock:
            v = dict(self.imu.imu_val)
        return math.degrees(math.atan2(-v['ax'], v['az']))

    def stale(self):
        now = time.monotonic()
        return [k for k, t in self.t.items() if now - t > STALE]

    def close(self):
        self.stop.set()
        for th in self.th:
            th.join(1.0)
        try:
            os.killpg(self.drv.pid, signal.SIGINT)
            self.drv.wait(5)
        except Exception:
            os.killpg(self.drv.pid, signal.SIGKILL)
        self.node.destroy_node()
        self.rclpy.shutdown()


def key(wait=0.0):
    return os.read(sys.stdin.fileno(), 1).decode(errors='ignore') if select.select([sys.stdin], [], [], wait)[0] else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pwm', type=int, default=20)
    ap.add_argument('--sec', type=float, default=0.7)
    ap.add_argument('--go', action='store_true')
    ap.add_argument('--lift', action='store_true', help='뒷바퀴를 든 시험')
    ap.add_argument('--steer', type=float, default=None, help='조향 -1(왼쪽 끝)~1(오른쪽 끝). 없으면 조향 모터를 안 씀')
    ap.add_argument('--step', type=float, default=None, help='직진으로 달리다 이 시각(초)에 --steer 로 꺾기')
    ap.add_argument('--cut', type=float, default=None, help='[추가 12-15] --sec 뒤 출력을 이 비율로 줄여 --cut_sec 동안 유지(0.5·0.3). 출력 줄이기 제동 감속 측정')
    ap.add_argument('--cut_sec', type=float, default=1.0)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    lim = 5.0 if a.lift else MAX_SEC      # 들고 시험할 때는 차가 달리지 않으므로 5초까지 허용
    if not (0 < a.pwm <= MAX_PWM and 0 < a.sec <= lim):
        sys.exit(f'한계를 넘습니다: pwm 1~{MAX_PWM}, sec ~{lim}')
    if a.cut is not None and not (0 < a.cut < 1 and 0 < a.cut_sec <= 1.5):
        sys.exit('--cut 은 0~1 사이(0은 기본 동작=모터 끔), --cut_sec 은 1.5초까지')
    cal = goal = None
    if a.steer is not None:
        if not -1 <= a.steer <= 1 or (a.steer and (a.pwm > CURVE_PWM or a.sec - (a.step or 0) > CURVE_SEC)):
            sys.exit(f'커브 한계를 넘습니다: pwm ~{CURVE_PWM}, sec ~{CURVE_SEC}')
        cal = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steer.json')))
        side = cal['left'] if a.steer < 0 else cal['right']
        turn = cal['mid'] + abs(a.steer) * 0.95 * (side - cal['mid'])   # 끝에 부딪히지 않게 95%까지만
        goal = turn if a.step is None else cal['mid']                   # 스텝 시험은 직진으로 출발
    name = f'{"lift" if a.lift else "run"}_{a.pwm}{"" if a.steer is None else "_s%+d" % round(a.steer * 100)}{"" if a.cut is None else "_c%d" % round(a.cut * 100)}{"" if a.go else "_dry"}'
    n = 1
    while glob.glob(f'{OUT}/{name}_{n}'):
        n += 1
    path, ard, old, sn = f'{OUT}/{name}_{n}', None, None, None
    log = []

    # 모터 명령. 시험 모드(ard=None)에서는 기록만 한다. 조향은 항상 0
    def send(pct):
        p = round(pct * 2.55)
        log.append((time.monotonic(), p))
        if ard:
            sp = 0
            # 조향은 달리는 중에만 잡아 준다. 값이 끊기면 조향 모터를 끈다
            if goal is not None and pct > 0 and ADC[0] is not None and time.monotonic() - ADC[1] < 0.2:
                sp = steer_cmd(ADC[0], goal, cal)
            ard.write(f'C,{p},{p},{sp}\n'.encode())

    try:
        sn = Sensors(path)
        if a.go:
            import serial
            ard = serial.Serial(ARD, 115200, timeout=0.2, write_timeout=0.1)
            time.sleep(2.0)                                   # 포트를 열면 아두이노가 다시 켜진다
            ard.reset_input_buffer()
            # 켜지는 시간이 매번 조금 다르므로, 온전한 값 5줄이 들어올 때까지 최대 4초 기다린다
            good, end = 0, time.monotonic() + 4
            while good < 5 and time.monotonic() < end:
                good += ard.readline().count(b',') == 6
            if good < 5:
                sys.exit('아두이노가 measure_drive.ino 가 아닙니다. 중단합니다')
            threading.Thread(target=drain, args=(ard, f'{path}/arduino.csv', sn.stop), daemon=True).start()
        # 모든 센서가 들어올 때까지 최대 10초 기다린다
        end = time.monotonic() + 10
        while sn.stale() and time.monotonic() < end:
            time.sleep(0.1)
        if sn.stale():
            sys.exit(f'센서가 안 들어옵니다: {sn.stale()}')
        old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin)
        print(f'\n=== PWM {a.pwm}% {a.sec}초 {"[실제 주행]" if a.go else "[시험: 모터 안 움직임]"} ===')
        if a.lift and (p := sn.pitch()) < LIFT_PITCH:
            return print(f'출발 취소: 뒷바퀴가 들려 있지 않음(기울기 {p:.1f}도)')
        print('앞 2m를 비워 주세요. 빈 바닥을 재는 중...', flush=True)
        time.sleep(1.0)
        t = time.monotonic()
        time.sleep(2.5)
        base = baseline([r for ts, r in sn.scans if ts > t])
        print('g = 출발,  다른 키 = 취소.  달리는 중 아무 키 = 긴급제동', flush=True)
        if key(600) != 'g':
            return print('취소했습니다')
        for c in (3, 2, 1):
            print(f'  {c}', flush=True)
            if key(1.0):
                return print('취소했습니다')

        if a.lift and (p := sn.pitch()) < LIFT_PITCH:
            return print(f'출발 취소: 뒷바퀴가 들려 있지 않음(기울기 {p:.1f}도)')
        # 출발 전에 앞바퀴를 목표 각도로 맞춘다(구동 0). 6초 안에 못 맞추면 취소
        if goal is not None and ard:
            # 조향 센서 선이 빠지면 값이 크게 흔들린다. 이때 조향 모터를 돌리면 엉뚱하게 꺾이므로 취소
            v, end = [], time.monotonic() + 0.5
            while time.monotonic() < end:
                v.append(ADC[0] or 0)
                time.sleep(0.01)
            if max(v) - min(v) > 15:
                return print(f'취소: 조향 센서 값이 흔들림 ({min(v)}~{max(v)}). 가변저항 배선 확인')
            print(f'앞바퀴 맞추는 중 (ADC {ADC[0]} → {goal:.0f})', flush=True)
            end, ok = time.monotonic() + 6, 0
            while time.monotonic() < end and ok < 20:
                if key() or ADC[0] is None or time.monotonic() - ADC[1] > 0.3:
                    ard.write(b'C,0,0,0\n')
                    return print('취소: 키를 눌렀거나 조향 값이 끊김')
                sp = steer_cmd(ADC[0], goal, cal)
                ok = ok + 1 if abs(ADC[0] - goal) <= 6 else 0   # 유격을 감안해 6 이내면 도착으로 본다
                ard.write(f'C,0,0,{sp}\n'.encode())
                time.sleep(0.01)
            ard.write(b'C,0,0,0\n')
            if ok < 20:
                return print(f'취소: 앞바퀴가 목표에 못 감 (ADC {ADC[0]})')
        d = obstacle(sn.scans[-1][1], base, sn.ang)
        if d or sn.stale():
            return print(f'출발 취소: {"앞 %.2fm에 장애물이 있거나 차 자세가 바뀜" % d if d else "센서 끊김"}. 다시 실행하세요')
        why, t0 = '시간 종료', time.monotonic()
        emergency = False
        while time.monotonic() - t0 < a.sec + (a.cut_sec if a.cut is not None else 0):
            if a.step is not None and time.monotonic() - t0 >= a.step:
                goal = turn                                   # 이 시각부터 꺾는다
            # 정지 조건: 키 → 센서 끊김 → 장애물 순서로 확인
            if key():
                why, emergency = '키를 누름', True
                break
            if sn.stale():
                why, emergency = f'센서 끊김 {sn.stale()}', True
                break
            d = obstacle(sn.scans[-1][1], base, sn.ang)
            if d:
                why, emergency = f'장애물 {d:.2f}m', True
                break
            send(a.pwm if a.cut is None or time.monotonic() - t0 < a.sec else a.pwm * a.cut)   # 줄인 구간도 같은 정지 조건
            time.sleep(0.01)
        ran = time.monotonic() - t0
        print(f'정지: {why}  (달린 시간 {ran:.2f}초)', flush=True)
        if emergency and ran > 0.15:
            # 달린 시간이 짧으면 속도도 낮으므로 역방향도 짧게(뒤로 가지 않게)
            b = time.monotonic() + min(BRAKE_MAX_SEC, 0.4 * ran)
            while time.monotonic() < b:
                if key():
                    break
                send(-BRAKE_PWM)
                time.sleep(0.01)
        # 굴러가다 서는 구간도 저장. 긴급제동은 아직 굴러가는 처음 COAST_GUARD초 동안만 한다
        off, braked = time.monotonic(), emergency or a.lift   # 들기 시험은 굴러가지 않으므로 제동 없음
        end = off + (5 if a.lift else 8)
        while time.monotonic() < end:
            send(0)
            d = obstacle(sn.scans[-1][1], base, sn.ang)
            if not braked and time.monotonic() - off < COAST_GUARD and (key() or d):
                print(f'굴러가는 중 긴급제동 ({"장애물 %.2fm" % d if d else "키"})', flush=True)
                b, braked = time.monotonic() + min(BRAKE_MAX_SEC, 0.4 * ran), True
                while time.monotonic() < b:
                    send(-BRAKE_PWM)
                    time.sleep(0.01)
            time.sleep(0.01)
    except Exception as e:
        print(f'⚠ 오류로 정지: {type(e).__name__}: {e}', flush=True)
        # 정지 명령을 시도하고(실패해도 아두이노가 스스로 멈춤), 멈추는 과정을 3초 더 저장한다
        try:
            ard.write(b'C,0,0,0\n')
        except Exception:
            pass
        if sn:
            time.sleep(3)
    finally:
        # 어떤 이유로 끝나든 모터부터 끈다. 실패해도 아두이노가 0.2초 뒤 스스로 끈다
        if ard:
            for _ in range(5):
                try:
                    ard.write(b'C,0,0,0\n')
                except Exception:
                    pass
                time.sleep(0.02)
            try:
                ard.reset_output_buffer()   # 막힌 출력이 남아 있으면 close()가 최대 30초 멈춘다
            except Exception:
                pass
            sn.stop.set()
            ard.close()
        if old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        if sn:
            sn.close()
            with open(f'{path}/cmd.csv', 'w') as fp:
                fp.write('t,pwm\n' + ''.join(f'{t:.4f},{p}\n' for t, p in log))
            if sn.scans:
                np.savez_compressed(f'{path}/lidar.npz', t=[t for t, _ in sn.scans], ang=sn.ang,
                                    r=np.array([r for _, r in sn.scans], np.float32))
            print('저장:', path)


def selftest():
    ang = np.linspace(-180, 180, 1080)
    base = np.full(1080, 1.7)
    assert obstacle(base.copy(), base, ang) is None                 # 빈 바닥
    r = base.copy(); r[:10] = 1.0
    assert obstacle(r, base, ang) is not None                       # 정면(±180도 경계) 장애물
    r = base.copy(); r[0] = r[-1] = 1.0
    assert obstacle(r, base, ang) is None                           # 잡음 두 개는 무시
    r = base.copy(); r[530:550] = 1.0
    assert obstacle(r, base, ang) is None                           # 뒤쪽은 무시
    r = np.full(1080, np.inf)
    assert obstacle(r, base, ang)                                   # 정면이 모두 빈 값 = 막힘
    r = base.copy(); r[:20] = 0.1
    assert obstacle(r, base, ang)                                   # 10cm 앞 물체
    c = dict(left=642, mid=508.5, right=375)
    assert steer_cmd(509, 600, c) < 0 < steer_cmd(509, 400, c) and steer_cmd(509, 511, c) == 0   # 왼쪽 -, 오른쪽 +
    c = dict(left=375, mid=508.5, right=642)                        # 센서를 거꾸로 붙인 경우
    assert steer_cmd(509, 600, c) > 0 > steer_cmd(509, 400, c)
    print('selftest ok')


if __name__ == '__main__':
    main()
