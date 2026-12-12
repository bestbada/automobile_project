"""조향 측정: 조향 모터를 조금씩 돌려 가변저항(steer_adc)의 좌우 끝과 꺾이는 속도를 잰다. 구동 모터는 항상 0.
  python3 steer_cal.py --selftest   가상 차로 점검
  python3 steer_cal.py              실제 측정(g 로 시작, 아무 키 = 정지)"""
import json, os, select, sys, termios, threading, time, tty

ARD = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0042_24238313136351507071-if00'
PWM = 100          # 조향 모터 세기(0~255)
LEVELS = (140, 180)   # 실측: 100은 거의 안 움직임, 140은 정상
JOG = 0.15         # 한 번에 돌리는 시간(초). 끝에 닿았을 때 무리가 가지 않게 짧게
STILL = 3          # 한 번 돌려도 ADC 변화가 이보다 작으면 안 움직인 것
MAX_JOG = 40       # 한쪽으로 돌리는 최대 횟수
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', time.strftime('%Y%m%d'))


class Stop(Exception):
    pass


class Car:
    """아두이노 연결. 값은 별도 스레드로 계속 읽는다(안 읽으면 쓰기까지 막힌다)"""
    def __init__(self):
        import serial
        self.s = serial.Serial(ARD, 115200, timeout=0.2, write_timeout=0.1)
        self.v, self.t, self.run, self.log = None, 0.0, True, []
        threading.Thread(target=self._rd, daemon=True).start()
        end = time.monotonic() + 7                 # 포트를 열면 아두이노가 다시 켜진다
        time.sleep(2.0)
        while (self.v is None or time.monotonic() - self.t > 0.1) and time.monotonic() < end:
            time.sleep(0.05)
        if self.v is None:
            raise Stop('아두이노 값이 안 들어옴')

    def _rd(self):
        while self.run:
            try:
                p = self.s.readline().decode('ascii', 'ignore').strip().split(',')
                if p[0] == 'S' and len(p) == 7:
                    self.v, self.t = int(p[6]), time.monotonic()
                    self.log.append((self.t, self.v))
            except ValueError:
                continue
            except Exception:
                break

    def adc(self):
        if time.monotonic() - self.t > 0.3:
            raise Stop('아두이노 값이 끊김')
        return self.v

    def send(self, pwm):
        self.s.write(f'C,0,0,{pwm}\n'.encode())    # 구동 모터 두 개는 항상 0

    def close(self):
        for _ in range(5):
            try:
                self.send(0)
            except Exception:
                pass
            time.sleep(0.02)
        self.run = False
        time.sleep(0.25)
        try:
            self.s.reset_output_buffer()
        except Exception:
            pass
        self.s.close()


class Fake:
    """가상 차: 200~800 사이를 움직이고 끝에서 멈춘다"""
    def __init__(self, gain=600, lo=200, hi=800):
        self.x, self.p, self.k, self.lo, self.hi, self.t, self.log = 517.0, 0, gain, lo, hi, time.monotonic(), []

    def _step(self):
        n = time.monotonic()
        self.x = min(self.hi, max(self.lo, self.x + self.p / 100 * self.k * (n - self.t)))
        self.t = n
        self.log.append((n, int(self.x)))

    def adc(self):
        self._step()
        return int(self.x)

    def send(self, pwm):
        self._step()
        self.p = pwm


def key():
    return os.read(sys.stdin.fileno(), 1).decode(errors='ignore') if select.select([sys.stdin], [], [], 0)[0] else None


# pwm으로 secs초 돌린다. until(adc)가 참이면 일찍 멈춘다. 키를 누르면 바로 정지
def drive(car, pwm, secs, until=None, keyf=key):
    end = time.monotonic() + secs
    try:
        while time.monotonic() < end:
            if keyf():
                raise Stop('키를 누름')
            a = car.adc()
            if not 10 < a < 1013 or (until and until(a)):
                break
            car.send(pwm)
            time.sleep(0.01)
    finally:
        car.send(0)
    end = time.monotonic() + 0.25                  # 멈춘 뒤 값이 안정될 때까지 기다린다
    while time.monotonic() < end:
        car.send(0)
        time.sleep(0.02)
    return car.adc()


# 한쪽 끝까지 조금씩 돌린다. 두 번 연속 안 움직이면 끝으로 본다
def find_end(car, sign, keyf=key, say=print):
    a, still = car.adc(), 0
    for i in range(MAX_JOG):
        b = drive(car, sign * PWM, JOG, keyf=keyf)
        say(f'  {"+" if sign > 0 else "-"}{i + 1}회  ADC {a} → {b}')
        still = still + 1 if abs(b - a) < STILL else 0
        a = b
        if still >= 2:
            return a
    raise Stop(f'{MAX_JOG}번 돌려도 끝에 닿지 않음')


def measure(car, keyf=key, say=print):
    mid = car.adc()
    say(f'시작 ADC {mid}\n[1] - 방향 끝 찾기 (왼쪽일 것으로 예상)')
    lo = find_end(car, -1, keyf, say)
    if abs(lo - mid) < 2 * STILL:
        raise Stop(f'조향 모터가 안 움직이거나 ADC가 안 변함({mid}→{lo}). PWM {PWM} 부족 또는 가변저항 핀 확인')
    say('[2] + 방향 끝 찾기')
    hi = find_end(car, +1, keyf, say)
    if abs(hi - lo) < 4 * STILL:
        raise Stop('좌우 끝의 ADC 차이가 너무 작음')
    d = 1 if hi > lo else -1                       # + 명령에 ADC가 커지면 1
    span = abs(hi - lo)
    say('[3] 꺾이는 속도 재기 (끝에서 5% 남기고 왕복)')
    sweeps = []
    for sign in (-1, 1, -1):
        goal = (lo + d * .05 * span) if sign < 0 else (hi - d * .05 * span)
        t0, a0 = time.monotonic(), car.adc()
        drive(car, sign * PWM, 2.0, lambda a: (a - goal) * sign * d >= 0, keyf)
        pts = [(t - t0, v) for t, v in car.log if t >= t0]
        sweeps.append(dict(sign=sign, start=a0, goal=goal, pts=pts))
        # 10%→90% 구간을 지나는 시간
        f = [(t, abs(v - a0) / max(1, abs(goal - a0))) for t, v in pts]
        t1, t9 = next((t for t, q in f if q > .1), None), next((t for t, q in f if q > .9), None)
        if t1 is not None and t9 is not None and t9 > t1:
            say(f'  {"+" if sign > 0 else "-"}방향: 10→90%에 {t9 - t1:.2f}초')
    say('[4] 가운데로 복귀')
    sign = d if mid > car.adc() else -d
    drive(car, sign * PWM, 2.0, lambda a: (a - mid) * sign * d >= 0, keyf)
    return dict(start=mid, minus_end=lo, plus_end=hi, final=car.adc(), pwm=PWM, sweeps=sweeps)


def selftest():
    no = lambda: None
    r = measure(Fake(), no, lambda *_: None)
    assert r['minus_end'] < 210 and r['plus_end'] > 790 and abs(r['final'] - 517) < 40, r['final']
    r = measure(Fake(gain=-600), no, lambda *_: None)          # ADC 방향이 반대인 경우
    assert r['minus_end'] > 790 and r['plus_end'] < 210 and abs(r['final'] - 517) < 40, r['final']
    f = Fake(gain=0)                                           # 안 움직이는 경우 → 스스로 중단
    try:
        measure(f, no, lambda *_: None)
        assert False
    except Stop:
        assert f.p == 0
    f = Fake()
    try:
        measure(f, lambda: 'x', lambda *_: None)               # 키를 누르면 중단, 모터 0
        assert False
    except Stop:
        assert f.p == 0
    print('selftest ok')


def main():
    global PWM
    if '--selftest' in sys.argv:
        return selftest()
    car, old = None, None
    try:
        car = Car()
        old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin)
        print('=== 조향 측정 (구동 모터는 안 움직임) ===\n앞바퀴에서 손을 떼세요.  g = 시작, 다른 키 = 취소.  도중에 아무 키 = 정지', flush=True)
        if not select.select([sys.stdin], [], [], 300)[0] or key() != 'g':
            return print('취소했습니다')
        for PWM in LEVELS:
            print(f'--- 조향 세기 {PWM}', flush=True)
            try:
                r = measure(car)
                break
            except Stop as e:
                # 안 움직인 경우에만 세기를 올린다. 키 정지 등은 그대로 중단
                if '안 움직이거나' not in str(e) or PWM == LEVELS[-1]:
                    raise
                print(' ', e)
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, f'steer_{time.strftime("%H%M%S")}.json')
        json.dump(r, open(p, 'w'))
        # 아두이노 REVERSE_STEER=true 기준: - 가 왼쪽. drive_run.py 가 이 값을 쓴다
        json.dump(dict(left=r['minus_end'], mid=(r['minus_end'] + r['plus_end']) / 2, right=r['plus_end']),
                  open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steer.json'), 'w'))
        print(f'-끝 {r["minus_end"]}  시작 {r["start"]}  +끝 {r["plus_end"]}  복귀 {r["final"]}\n저장: {p}')
    except Stop as e:
        print('정지:', e)
    except Exception as e:
        print(f'오류로 정지: {type(e).__name__}: {e}')
    finally:
        if car:
            car.close()
        if old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


if __name__ == '__main__':
    main()
