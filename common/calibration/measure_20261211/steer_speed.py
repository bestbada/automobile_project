"""조향 모터 세기별 꺾이는 속도 측정. 구동 모터는 항상 0.
  python3 steer_speed.py --selftest | python3 steer_speed.py   (g 로 시작, 아무 키 = 정지)"""
import json, os, select, sys, termios, time, tty
import steer_cal as S

LEVELS = (140, 180, 220, 255)
MARGIN = 0.12          # 끝에서 남기는 비율. 세게 돌리면 관성으로 더 가므로 넉넉히


# 목표까지 한 번 돌리고 10→90% 시간과 넘어간 양을 잰다
def sweep(car, pwm, sign, goal, up, keyf):
    t0, a0 = time.monotonic(), car.adc()
    S.drive(car, sign * pwm, 3.5, lambda a: a >= goal if up else a <= goal, keyf)
    p = [(t - t0, v) for t, v in car.log if t >= t0]
    f = [(t, abs(v - a0) / max(1, abs(goal - a0))) for t, v in p]
    t1, t9 = (next((t for t, q in f if q >= x), None) for x in (.1, .9))
    start = next((t for t, v in p if abs(v - a0) >= 4), None)
    if t1 is None or t9 is None or t9 <= t1:
        return None
    return dict(pwm=pwm, sign=sign, start=start, rate=abs(goal - a0) * .8 / (t9 - t1), over=(car.adc() - goal) * (1 if up else -1), a0=a0, goal=goal)


def measure(car, keyf=S.key, say=print):
    mid = car.adc()
    S.PWM = 140
    say('끝 찾는 중 (세기 140)')
    a = S.find_end(car, -1, keyf, lambda *_: None)
    if abs(a - mid) < 6:
        raise S.Stop(f'조향이 안 움직이거나 센서값이 안 변함 ({mid}→{a})')
    b = S.find_end(car, +1, keyf, lambda *_: None)
    say(f'-끝 {a}  +끝 {b}')
    span = b - a                                   # 양수면 + 명령에 값이 커진다
    g_minus, g_plus, res = a + MARGIN * span, b - MARGIN * span, []
    for pwm in LEVELS:
        for k in range(2):
            for sign in (-1, 1):
                goal = g_minus if sign < 0 else g_plus
                r = sweep(car, pwm, sign, goal, (sign > 0) == (span > 0), keyf)
                if r is None:
                    say(f'세기 {pwm} {"+" if sign > 0 else "-"}: 못 움직임')
                    continue
                res.append(r)
                say(f'세기 {pwm} {"+" if sign > 0 else "-"}: 초당 {r["rate"]:.0f}  시작 {r["start"]:.2f}s  넘어간 양 {r["over"]:+.0f}')
    sign = 1 if (mid - car.adc()) * span > 0 else -1
    up = mid > car.adc()
    S.drive(car, sign * 140, 3.5, lambda x: x >= mid if up else x <= mid, keyf)
    return dict(minus_end=a, plus_end=b, start=mid, final=car.adc(), runs=res)


def selftest():
    for gain in (200, -200):
        r = measure(S.Fake(gain=gain, lo=375, hi=642), lambda: None, lambda *_: None)
        assert len(r['runs']) == 16 and abs(r['final'] - 517) < 25, r['final']
        m = {p: sum(x['rate'] for x in r['runs'] if x['pwm'] == p) / 4 for p in LEVELS}
        assert abs(m[255] / m[140] - 255 / 140) < .2, m
    print('점검 통과', {k: round(v) for k, v in m.items()})


def main():
    car = old = None
    try:
        car = S.Car()
        v = []
        for _ in range(60):
            v.append(car.adc()); time.sleep(.01)
        if max(v) - min(v) > 15:
            raise S.Stop(f'조향 센서 값이 흔들림({min(v)}~{max(v)}). 배선 확인')
        old = termios.tcgetattr(sys.stdin); tty.setcbreak(sys.stdin)
        print('=== 조향 세기별 속도 (구동 모터는 안 움직임) ===\n앞바퀴에서 손을 떼세요.  g = 시작, 다른 키 = 취소, 도중 아무 키 = 정지', flush=True)
        if not select.select([sys.stdin], [], [], 600)[0] or S.key() != 'g':
            return print('취소했습니다')
        r = measure(car)
        os.makedirs(S.OUT, exist_ok=True)
        p = os.path.join(S.OUT, f'steer_speed_{time.strftime("%H%M%S")}.json')
        json.dump(r, open(p, 'w')); print('저장:', p)
    except S.Stop as e:
        print('정지:', e)
    except Exception as e:
        print(f'오류로 정지: {type(e).__name__}: {e}')
    finally:
        if car:
            car.close()
        if old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else main()
