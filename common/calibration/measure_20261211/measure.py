"""측정 프로그램. 숫자 키만 누르면 달리고, 멈추고, 파일로 저장한다.
실행:  python3 measure.py          (진짜 차. hardware.py 를 먼저 채워야 함)
       python3 measure.py --fake   (차 없이 연습)
달리는 중 아무 키 = 제동해서 멈춤,  한 번 더 = 모터 바로 끔,  Ctrl+C = 모터 바로 끄고 종료
저장 위치: measure/data/날짜/  (연습은 measure/data/fake/)"""
import csv
# ↑ 표 파일(CSV)을 읽고 쓴다.
import glob
# ↑ 이미 저장한 파일을 찾는다.
import json
# ↑ 손으로 잰 값을 저장한다.
import math
# ↑ 각도 계산에 쓴다.
import os
# ↑ 폴더를 다룬다.
import select
# ↑ 키가 눌렸는지 기다리지 않고 확인한다.
import statistics
# ↑ 가운데 값·평균을 구한다.
import sys
# ↑ 실행할 때 붙인 --fake 를 확인한다.
import termios
# ↑ 엔터 없이 키 하나만 눌러도 알아채게 한다(리눅스).
import time
# ↑ 시간을 잰다.
import tty
# ↑ 위와 같은 용도.

from hardware import FakeCar, RealCar, lidar_scans
# ↑ 차와 연결하는 파일에서 가져온다.

FAKE = '--fake' in sys.argv
# ↑ 연습 모드인지.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fake' if FAKE else time.strftime('%Y%m%d'))
# ↑ 저장 폴더. 연습한 파일이 진짜 파일과 섞이지 않게 나눈다.
COLS = 't steer_cmd pwm_l pwm_r enc_fl enc_fr enc_rl enc_rr gyro_z acc_x acc_y steer_meas steer_adc'.split()
# ↑ 저장할 칸 이름. 보정 프로그램이 읽는 이름과 같다.
STEER_PWM = 100
# ↑ 조향 모터를 돌리는 세기(0~255). 안 돌아가면 올리고, 너무 빠르면 내린다.
STOP_ROOM = {20: 1.5, 40: 2.5, 60: 4.0, 80: 7.0, 100: 9.0}
# ↑ PWM별로 멈추는 데 남겨 둘 거리(m). 시뮬 추정값에 여유를 더한 것.
REVERSE = {20: 10, 40: 20, 60: 20, 80: 10, 100: 10}
# ↑ PWM별로 제동할 때 거는 역방향 세기(%). 빠를 때 세게 걸면 오히려 더 미끄러진다.
SPACE = [0.0]
# ↑ 달릴 수 있는 직선 길이(m). 처음 직진을 잴 때 물어본다.


# ■ 역할: 키 하나를 바로 알아채는 상태로 바꿔 주는 도구(with Keys(): 안에서만 적용).
class Keys:
    def __enter__(self):
        self.old = termios.tcgetattr(sys.stdin)
        # ↑ 원래 상태를 적어 둔다.
        tty.setcbreak(sys.stdin)
        # ↑ 엔터 없이 키를 받는 상태로 바꾼다.

    def __exit__(self, *_):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)
        # ↑ 원래 상태로 되돌린다.


# ■ 역할: 키가 눌렸으면 그 글자를, 아니면 None을 돌려준다. wait초까지 기다린다.
def key(wait=0.0):
    return os.read(sys.stdin.fileno(), 1).decode(errors='ignore') if select.select([sys.stdin], [], [], wait)[0] else None
    # ↑ 눌린 키가 있으면 한 글자 읽는다.


# ■ 역할: 메뉴를 보여 주고 누른 글자를 돌려준다.
def menu(title, items):
    # ↑ title=제목, items=[(누를 키, 설명), ...].
    print(f'\n===== {title} =====')
    # ↑ 제목을 보여 준다.
    for k, text in items:
        # ↑ 항목을 하나씩.
        print(f'  {k}. {text}')
        # ↑ '1. 직진' 처럼 보여 준다.
    print('  0. 뒤로')
    # ↑ 0은 언제나 뒤로 가기.
    with Keys():
        # ↑ 엔터 없이 키를 받는다.
        while True:
            # ↑ 맞는 키가 눌릴 때까지 기다린다.
            c = key(1.0)
            # ↑ 눌린 키.
            if c in [k for k, _ in items] + ['0']:
                # ↑ 메뉴에 있는 키면 아래를 실행한다.
                return c
                # ↑ 그 키를 돌려준다.


# ■ 역할: 숫자를 입력받는다. 그냥 엔터를 치면 None.
def ask(text):
    while True:
        # ↑ 제대로 입력할 때까지 반복한다.
        s = input(f'{text}: ').strip()
        # ↑ 입력을 받는다.
        try:
            return float(s) if s else None
            # ↑ 숫자로 바꿔 돌려준다.
        except ValueError:
            # ↑ 숫자가 아니면 아래를 실행한다.
            print('숫자로 적어 주세요')


# ■ 역할: 손으로 잰 값들을 읽는다.
def values():
    p = os.path.join(OUT, 'values.json')
    # ↑ 값을 모아 둔 파일.
    return json.load(open(p)) if os.path.exists(p) else {}
    # ↑ 있으면 읽고, 없으면 빈 표.


# ■ 역할: 손으로 잰 값을 하나 저장한다.
def keep(**kw):
    v = dict(values(), **kw)
    # ↑ 원래 값에 새 값을 더한다.
    json.dump(v, open(os.path.join(OUT, 'values.json'), 'w'), ensure_ascii=False, indent=1)
    # ↑ 파일로 저장한다.


# ■ 역할: 어떤 측정을 끝까지 마친 파일들을 찾는다(중단한 파일은 빼고).
def done(name):
    return [f for f in sorted(glob.glob(os.path.join(OUT, name + '_*.csv'))) if not f.endswith('_stopped.csv')]
    # ↑ 예) done('straight_40') → straight_40_1.csv, straight_40_2.csv ...


# ■ 역할: 조향 모터에 줄 세기를 정한다. 목표 위치보다 왼쪽이면 오른쪽으로, 오른쪽이면 왼쪽으로 돌린다.
def steer_pwm(adc, f, v):
    # ↑ adc=지금 가변저항 값, f=목표(-1 왼쪽 끝, 0 가운데, 1 오른쪽 끝), v=저장해 둔 값들.
    left, mid, right = (v[k] for k in ('adc_left', 'adc_mid', 'adc_right'))
    # ↑ 왼쪽 끝·가운데·오른쪽 끝의 가변저항 값.
    goal = mid + 0.95 * (f * (right - mid) if f > 0 else -f * (left - mid))
    # ↑ 목표 가변저항 값. 끝에 부딪히지 않게 95%까지만 간다.
    err = (goal - adc) / (right - left)
    # ↑ 목표까지 남은 정도(+면 오른쪽으로 더 가야 함).
    return 0 if abs(err) < 0.02 else int(math.copysign(STEER_PWM, err))
    # ↑ 거의 다 왔으면 멈추고, 아니면 그쪽으로 돌린다.


# ■ 역할: 달리면서 1초에 100번 저장하는 핵심 부분. 어떤 이유로 끝나든 반드시 모터를 끈다.
def run(car, name, steps, f=0.0, lifted=False, space=None, limit=None, rev=10):
    # ↑ name=파일 이름, steps=[(PWM%, 최대 시간, 끝내는 조건[, 조향 목표]), ...], f=조향 목표, lifted=뒷바퀴를 들었는지,
    # ↑ space=직선 길이(m), limit=이 거리를 넘으면 제동 시작(m), rev=제동할 때 역방향 세기(%).
    v, n = values(), 1
    # ↑ 손으로 잰 값과, 몇 번째 측정인지.
    while glob.glob(os.path.join(OUT, f'{name}_{n}*.csv')):
        # ↑ 같은 번호의 파일이 이미 있으면 아래를 실행한다.
        n += 1
        # ↑ 번호를 하나 올린다(먼저 잰 파일을 덮어쓰지 않게).
    can_steer = all(k in v for k in ('adc_left', 'adc_mid', 'adc_right'))
    # ↑ 조향 세 값을 저장해 두었는지.
    if not can_steer:
        # ↑ 아직이면 아래를 실행한다.
        print('※ 조향 값이 없어 조향 모터를 쓰지 않습니다. 바퀴를 손으로 ' + ('끝까지 꺾어' if f else '똑바로 맞춰') + ' 두세요.')
        # ↑ 손으로 맞추라고 알린다.
    plan = [(0, 2, None)] + steps + [(0, 2, None)]
    # ↑ 앞뒤로 2초씩 멈춘 상태도 저장한다.
    brake = [(0, .3, None), (-rev, 6, 'slow'), (0, 30, 'still'), (0, 2, None)]
    # ↑ 제동 순서: 모터 끄고 0.3초 → 역방향(거의 멈출 때까지) → 완전히 멈출 때까지 → 2초.
    rows, dist, why, braking = [], 0.0, '', False
    # ↑ 저장할 줄들, 간 거리, 중단한 이유, 제동 중인지.
    with Keys():
        # ↑ 키를 바로 알아채는 상태로 바꾼다.
        for c in (3, 2, 1):
            # ↑ 3초를 센다.
            print(f'  {c}초 뒤 출발 (아무 키 = 취소)', flush=True)
            # ↑ 남은 시간을 알린다.
            if key(1.0):
                # ↑ 그 사이 키를 누르면 아래를 실행한다.
                return print('취소했습니다')
                # ↑ 출발하지 않는다.
        try:
            t0 = step_t = last = moved = time.monotonic()
            # ↑ 시작 시각, 이 단계를 시작한 시각, 지난번 저장 시각, 마지막으로 움직인 시각.
            steer_on, fast = 0.0, 0.0
            # ↑ 조향 모터가 계속 돈 시간과, 지금까지 가장 빨랐던 앞바퀴 속도.
            while plan:
                # ↑ 할 단계가 남아 있는 동안 반복한다.
                pwm, secs, until = plan[0][:3]
                # ↑ 지금 단계: PWM%, 최대 시간, 끝내는 조건.
                goal = plan[0][3] if len(plan[0]) > 3 else f
                # ↑ 조향 목표. 단계에 따로 적혀 있으면 그것을 쓴다.
                s = car.read()
                # ↑ 센서값을 읽는다.
                now = time.monotonic()
                # ↑ 지금 시각.
                dt, last = now - last, now
                # ↑ 지난번 이후 흐른 시간.
                dist += abs(s['enc_fr']) * dt
                # ↑ 앞바퀴 속도로 간 거리를 잰다.
                fast = max(fast, s['enc_fr'])
                # ↑ 가장 빨랐던 속도를 적어 둔다.
                if max(abs(s['enc_fr']), abs(s['enc_rr'])) > 0.03:
                    # ↑ 바퀴가 하나라도 돌고 있으면 아래를 실행한다.
                    moved = now
                    # ↑ 움직인 시각을 적어 둔다.
                if s['age'] > 0.3:
                    # ↑ 센서값이 0.3초 넘게 안 오면 아래를 실행한다.
                    why = '센서값이 끊김'
                    # ↑ 이유를 적는다.
                    break
                    # ↑ 바로 끝낸다.
                if pwm >= 40 and not lifted and now - step_t > 3 and fast < 0.1:
                    # ↑ 40% 이상으로 3초 넘게 달렸는데 앞바퀴가 안 돈다면 아래를 실행한다.
                    why = '앞바퀴 엔코더가 안 움직임'
                    # ↑ 이유를 적는다. 거리를 못 재면 벽 앞에서 멈출 수 없으므로 위험하다.
                    break
                    # ↑ 바로 끝낸다.
                pressed = key()
                # ↑ 키를 눌렀는지.
                if pressed and (braking or lifted or f or pwm < 0):
                    # ↑ 이미 제동 중이거나, 들고 재거나, 커브를 도는 중에 눌렀으면 아래를 실행한다.
                    why = '키를 눌러 멈춤'
                    break
                    # ↑ 모터를 바로 끈다.
                far = limit is not None and (dist > limit if pwm > 0 else pwm == 0 and dist > space - 2 and s['enc_fr'] > .15)
                # ↑ 달리다가 제동할 거리를 넘었거나, 굴러가다가 벽 2m 앞까지 왔는지.
                if (pressed or far) and not braking:
                    # ↑ 키를 눌렀거나 너무 멀리 갔으면 아래를 실행한다.
                    print('  → 제동합니다' + ('' if pressed else ' (거리 제한)'))
                    # ↑ 알린다.
                    plan, step_t, braking = list(brake), now, True
                    # ↑ 남은 단계를 버리고 제동 순서로 바꾼다.
                    continue
                    # ↑ 바로 제동 단계로 넘어간다.
                sp = steer_pwm(s['steer_adc'], goal, v) if can_steer else 0
                # ↑ 조향 모터 세기를 정한다.
                steer_on = steer_on + dt if sp else 0.0
                # ↑ 조향 모터가 쉬지 않고 돈 시간.
                if steer_on > 2:
                    # ↑ 2초 넘게 계속 돌면(어딘가 걸린 것) 아래를 실행한다.
                    why = '조향 모터가 걸림'
                    break
                    # ↑ 모터가 타지 않게 바로 끝낸다.
                p = round(pwm * 2.55)
                # ↑ %를 0~255로 바꾼다.
                car.send(p, p, sp)
                # ↑ 모터에 보낸다.
                rows.append([f'{now - t0:.4f}', round(goal * 7), p, p, 'nan', s['enc_fr'], 'nan', s['enc_rr'],
                             s['gyro_z'], s['acc_x'], s['acc_y'], 'nan', s['steer_adc']])
                # ↑ 한 줄 저장한다. 왼쪽 엔코더는 없으므로 nan(값 없음).
                end = now - step_t > secs
                # ↑ 시간이 다 됐는지.
                end |= until == 'slow' and s['enc_fr'] < 0.15
                # ↑ 'slow' 조건: 앞바퀴가 거의 멈췄으면 끝(뒤로 가지 않게).
                end |= until == 'still' and now - max(moved, step_t) > 0.5
                # ↑ 'still' 조건: 0.5초 동안 바퀴가 안 돌았으면 끝.
                if end:
                    # ↑ 이 단계가 끝났으면 아래를 실행한다.
                    plan, step_t = plan[1:], now
                    # ↑ 다음 단계로 넘어간다.
                time.sleep(max(0.0, 0.01 - (time.monotonic() - now)))
                # ↑ 1초에 100번이 되도록 잠깐 쉰다.
        finally:
            # ↑ 정상으로 끝나든, 오류가 나든, Ctrl+C를 누르든 반드시 아래를 실행한다.
            for _ in range(5):
                # ↑ 혹시 한 번 빠질 수 있으니 5번 보낸다.
                car.send(0, 0, 0)
                # ↑ 모든 모터를 끈다.
                time.sleep(0.02)
                # ↑ 잠깐 쉰다.
            path = os.path.join(OUT, f'{name}_{n}{"" if not plan else "_stopped"}.csv')
            # ↑ 저장할 파일 이름. 중간에 멈췄으면 뒤에 _stopped 를 붙인다.
            with open(path, 'w', newline='') as fp:
                # ↑ 파일을 연다.
                csv.writer(fp).writerows([COLS] + rows)
                # ↑ 칸 이름과 모든 줄을 쓴다.
    if why:
        # ↑ 중간에 멈춘 이유가 있으면 아래를 실행한다.
        print(f'⚠ 중단: {why}')
    print(f'저장: {path}  ({len(rows)}줄, 간 거리 {dist:.1f}m, 최고 {fast:.2f}m/s)')
    # ↑ 결과를 알린다.


# ■ 역할: 직선 길이를 물어보고, 그 PWM으로 달려도 되는지와 어디서 제동할지 정한다. 안 되면 None.
def room(pct):
    while SPACE[0] <= 0:
        # ↑ 아직 길이를 모르면 아래를 실행한다.
        SPACE[0] = ask('차 앞에서 벽까지 거리(m)') or 0.0
        # ↑ 물어본다.
    limit = SPACE[0] - STOP_ROOM[pct]
    # ↑ 이 거리를 넘으면 제동을 시작한다.
    if limit < 0.5:
        # ↑ 달릴 거리가 50cm도 안 되면 아래를 실행한다.
        print(f'{SPACE[0]}m 는 {pct}% 로 달리기에 짧습니다(멈추는 데만 {STOP_ROOM[pct]}m 예상)')
        return None
    return limit
    # ↑ 제동을 시작할 거리를 돌려준다.


# ■ 역할: 메뉴 1. 직진.
def straight(car):
    pcts = (20, 40, 60, 80, 100)
    # ↑ 잴 PWM들.
    while True:
        # ↑ 뒤로 가기를 누를 때까지 반복한다.
        c = menu(f'직진 (벽까지 {SPACE[0] or "?"}m)', [(str(i + 1), f'{p}%  ({len(done(f"straight_{p}"))}/3 완료)') for i, p in enumerate(pcts)]
                 + [('9', '벽까지 거리 다시 입력')])
        # ↑ 메뉴를 보여 준다. 몇 번 쟀는지도 알려 준다.
        if c == '0':
            return
            # ↑ 뒤로.
        if c == '9':
            SPACE[0] = 0.0
            # ↑ 저장한 거리를 지운다. 다음에 다시 물어본다.
            continue
        p = pcts[int(c) - 1]
        # ↑ 고른 PWM.
        if p >= 60 and not (done('brake_10') and done('brake_20')):
            # ↑ 60% 이상인데 아직 제동을 재지 않았으면 아래를 실행한다.
            print('먼저 메뉴 2(제동)에서 10%와 20%를 재세요. 멈추는 법을 확인해야 빠르게 달릴 수 있습니다.')
            continue
        limit = room(p)
        # ↑ 달려도 되는지 확인한다.
        if limit is None:
            continue
            # ↑ 안 되면 메뉴로.
        stop = [(0, 40, 'still')] if p <= 40 else [(0, .3, None), (-REVERSE[p], 6, 'slow'), (0, 30, 'still')]
        # ↑ 20·40%는 저절로 멈출 때까지, 60% 이상은 역방향으로 제동.
        run(car, f'straight_{p}', [(p, 5, None)] + stop, space=SPACE[0], limit=limit, rev=REVERSE[p])
        # ↑ 5초 달리고 멈춘다.


# ■ 역할: 메뉴 2. 제동. 40%로 2초 달린 뒤 역방향으로 멈춘다.
def brake(car):
    pcts = (10, 20, 40)
    # ↑ 역방향 세기들.
    while True:
        c = menu('제동 (40%로 2초 달린 뒤 역방향)', [(str(i + 1), f'역방향 {p}%  ({len(done(f"brake_{p}"))}/3 완료)') for i, p in enumerate(pcts)])
        # ↑ 메뉴.
        if c == '0':
            return
        p, limit = pcts[int(c) - 1], room(40)
        # ↑ 고른 세기와, 제동을 시작할 거리.
        if limit is not None:
            # ↑ 달릴 자리가 되면 아래를 실행한다.
            run(car, f'brake_{p}', [(40, 2, None), (0, .3, None), (-p, 6, 'slow'), (0, 30, 'still')], space=SPACE[0], limit=limit, rev=p)
            # ↑ 2초 달리고 → 0.3초 쉬고 → 역방향 → 멈춘다.


# ■ 역할: 메뉴 3. 커브.
def curve(car):
    items = [(side, p) for side in ('left', 'right') for p in (20, 40, 60)]
    # ↑ 왼쪽·오른쪽 × 20·40·60%.
    while True:
        c = menu('커브 (넓은 곳에서! 아무 키 = 모터 끔)', [(str(i + 1), f'{"왼쪽" if s == "left" else "오른쪽"} {p}%  ({len(done(f"{s}_{p}"))}/3 완료)')
                                                  for i, (s, p) in enumerate(items)] + [('7', f'지그재그  ({len(done("zigzag"))}/3 완료)')])
        # ↑ 메뉴.
        if c == '0':
            return
        if c == '7':
            # ↑ 지그재그면 아래를 실행한다.
            if 'adc_mid' not in values():
                print('지그재그는 메뉴 5에서 조향 값을 먼저 저장해야 합니다')
                continue
            run(car, 'zigzag', [(40, 1.5, None), (40, 1, None, -1), (40, 1, None, 1), (40, 1, None, 0), (0, 30, 'still')],
                space=room(40) is not None and SPACE[0] or 0, limit=SPACE[0] - STOP_ROOM[40], rev=20)
            # ↑ 직진 1.5초 → 왼쪽 1초 → 오른쪽 1초 → 가운데 1초 → 멈춤.
            continue
        s, p = items[int(c) - 1]
        # ↑ 고른 방향과 PWM.
        run(car, f'{s}_{p}', [(0, 2, None), (p, 5, None), (0, 30, 'still')], f=-1 if s == 'left' else 1)
        # ↑ 2초 동안 바퀴를 꺾고 → 5초 돌고 → 멈춘다.


# ■ 역할: 메뉴 4. 뒷바퀴를 들고 재기.
def lift(car):
    pcts = (20, 40, 60, 80, 100)
    while True:
        c = menu('뒷바퀴 들고 (뒷바퀴가 공중에 떠 있는지 꼭 확인!)', [(str(i + 1), f'{p}%  ({len(done(f"lift_{p}"))}/1 완료)') for i, p in enumerate(pcts)])
        # ↑ 메뉴.
        if c == '0':
            return
        p = pcts[int(c) - 1]
        run(car, f'lift_{p}', [(p, 3, None), (0, 10, 'still')], lifted=True)
        # ↑ 3초 돌리고 멈춘다.


# ■ 역할: 메뉴 5. 조향. 먼저 왼쪽 끝·가운데·오른쪽 끝의 가변저항 값을 저장한다.
def steering(car):
    while True:
        v = values()
        # ↑ 저장한 값들.
        show = lambda k: f'(저장됨 {v[k]:.0f})' if k in v else ''
        # ↑ 이미 저장했으면 그 값을 보여 준다.
        c = menu(f'조향   지금 가변저항 값 = {car.read()["steer_adc"]:.0f}', [
            ('1', '왼쪽으로 조금'), ('2', '오른쪽으로 조금'), ('3', '지금 위치를 [왼쪽 끝]으로 저장 ' + show('adc_left')),
            ('4', '지금 위치를 [가운데]로 저장 ' + show('adc_mid')), ('5', '지금 위치를 [오른쪽 끝]으로 저장 ' + show('adc_right')),
            ('6', f'꺾이는 속도 재기  ({len(done("steer"))}/3 완료)')])
        # ↑ 메뉴.
        if c == '0':
            return
        if c in '12':
            # ↑ 조금 움직이기면 아래를 실행한다.
            end = time.monotonic() + 0.1
            # ↑ 0.1초 동안만.
            while time.monotonic() < end:
                car.send(0, 0, -STEER_PWM if c == '1' else STEER_PWM)
                # ↑ 조향 모터를 돌린다.
                time.sleep(0.01)
            car.send(0, 0, 0)
            # ↑ 멈춘다. 끝에 닿으면 더 누르지 말 것.
        elif c in '345':
            # ↑ 저장하기면 아래를 실행한다.
            time.sleep(0.2)
            # ↑ 값이 안정되게 잠깐 기다린다.
            car.send(0, 0, 0)
            keep(**{{'3': 'adc_left', '4': 'adc_mid', '5': 'adc_right'}[c]: float(car.read()['steer_adc'])})
            # ↑ 지금 가변저항 값을 저장한다.
        elif not all(k in v for k in ('adc_left', 'adc_mid', 'adc_right')):
            print('먼저 3, 4, 5번으로 세 위치를 저장하세요')
        else:
            run(car, 'steer', [(0, 2, None, -1), (0, 2, None, 1), (0, 2, None, -1)], lifted=True)
            # ↑ 왼쪽 → 오른쪽 → 왼쪽으로 꺾으며 저장한다(바퀴는 안 돈다).


# ■ 역할: 라이다 한 묶음을 각도(도)별 평균 거리로 바꾼다.
def average(scans):
    per = {}
    # ↑ 각도 → 거리들.
    for a0, da, rs in scans:
        # ↑ 한 바퀴씩.
        for i, r in enumerate(rs):
            # ↑ 광선 하나씩.
            if math.isfinite(r) and r > 0.1:
                # ↑ 제대로 잰 값이면 아래를 실행한다.
                per.setdefault((round(math.degrees(a0 + i * da)) + 180) % 360 - 180, []).append(r)
                # ↑ 각도를 1도 단위로 반올림해 모은다.
    return {a: statistics.median(r) for a, r in sorted(per.items())}
    # ↑ 각도별 가운데 값을 돌려준다.


# ■ 역할: 메뉴 6. 라이다. 빈 바닥을 먼저 재고, 상자를 놓고 재서 '달라진 곳'을 상자로 찾는다.
def lidar():
    while True:
        c = menu('라이다 (라이다 드라이버를 먼저 켜세요)', [('1', '빈 바닥 (앞을 비우고)'), ('2', '라이다 중심에서 앞 50cm 에 상자'), ('3', '라이다 중심에서 앞 100cm 에 상자')])
        # ↑ 메뉴.
        if c == '0':
            return
        print('3초 동안 재는 중...')
        try:
            now = average(lidar_scans())
            # ↑ 3초 동안 받아 평균 낸다.
        except ImportError:
            print('ROS 가 준비되지 않았습니다. 터미널에서 source /opt/ros/humble/setup.bash 를 먼저 하세요')
            continue
        if not now:
            # ↑ 하나도 못 받았으면 아래를 실행한다.
            print('라이다 값이 안 옵니다. 드라이버가 켜져 있는지(/scan) 확인하세요')
            continue
        name = {'1': 'empty', '2': 'box50', '3': 'box100'}[c]
        path = os.path.join(OUT, f'lidar_{name}.csv')
        # ↑ 저장할 파일.
        with open(path, 'w', newline='') as fp:
            csv.writer(fp).writerows([('angle_deg', 'range_m')] + list(now.items()))
            # ↑ 각도와 거리를 저장한다.
        print(f'저장: {path}  ({len(now)}개 각도)')
        base = os.path.join(OUT, 'lidar_empty.csv')
        # ↑ 빈 바닥을 잰 파일.
        if c == '1':
            print(f'정면(0도 부근) 거리: {statistics.median([r for a, r in now.items() if abs(a) <= 3] or [0]):.3f} m')
            # ↑ 정면 거리를 보여 준다. 라이다가 11° 숙여져 있으면 약 1.37m 가 나와야 한다.
        elif os.path.exists(base):
            # ↑ 빈 바닥을 이미 쟀으면 아래를 실행한다.
            old = {int(r['angle_deg']): float(r['range_m']) for r in csv.DictReader(open(base))}
            # ↑ 빈 바닥 값을 읽는다.
            hit = {a: r for a, r in now.items() if r < 1.3 and r < old.get(a, 9) - 0.1}
            # ↑ 빈 바닥일 때보다 10cm 넘게 가까워진 각도 = 상자.
            if hit:
                print(f'상자: 각도 {statistics.median(hit):.0f}도, 거리 {min(hit.values()):.3f} m (숙인 각도 때문에 실제보다 약 2% 길게 나옴)')
                # ↑ 상자의 방향과 거리. 각도가 0이 아니면 라이다가 돌아가 달린 것.
            else:
                print('상자를 찾지 못했습니다. 상자가 30cm 이상 높은지, 앞에 있는지 확인하세요')
        else:
            print('1번(빈 바닥)을 먼저 재면 상자 위치를 계산해 드립니다')


# ■ 역할: 메뉴 7. 줄자·저울로 잰 값을 입력받고, 앞바퀴 각도를 두 방법으로 계산해 보여 준다.
def by_hand():
    items = [('roll', '바퀴가 한 바퀴 굴러간 거리(cm)'), ('wheelbase', '앞바퀴 축~뒷바퀴 축(cm)'), ('track', '뒷바퀴 좌우 간격(cm)'),
             ('mass', '전체 무게(kg)'), ('front_mass', '앞바퀴 쪽 무게(kg)'), ('turn_left', '조향 방법1: 왼쪽 반 바퀴 거리(cm)'),
             ('turn_right', '조향 방법1: 오른쪽 반 바퀴 거리(cm)'), ('angle_total', '조향 방법2: 왼쪽 끝~오른쪽 끝 사이각(도)')]
    # ↑ 입력받을 값들.
    for k, text in items:
        # ↑ 하나씩 물어본다.
        x = ask(f'{text} [지금 {values().get(k, "-")}] (그냥 엔터 = 건너뜀)')
        # ↑ 이미 넣은 값도 보여 준다.
        if x is not None:
            keep(**{k: x})
            # ↑ 저장한다.
    v = values()
    if 'roll' in v:
        print(f'→ 바퀴 지름 {v["roll"] / math.pi:.2f} cm')
        # ↑ 굴러간 거리 ÷ 3.14.
    for k, side in (('turn_left', '왼쪽'), ('turn_right', '오른쪽')):
        # ↑ 방법 1: 반 바퀴 돈 거리로 계산.
        if all(n in v for n in (k, 'wheelbase', 'track')) and v[k] > v['track']:
            print(f'→ 방법1 {side} 각도 {math.degrees(math.atan(v["wheelbase"] / ((v[k] - v["track"]) / 2))):.1f}도')
            # ↑ 도는 반지름 = (바깥 뒷바퀴 거리 - 좌우 간격) ÷ 2, 각도 = atan(앞뒤 축 거리 ÷ 반지름).
    if 'angle_total' in v:
        print(f'→ 방법2 한쪽 각도 {v["angle_total"] / 2:.1f}도 (좌우가 같다고 볼 때)')


# ■ 역할: 저장한 파일에서 칸 이름별 숫자 목록을 읽는다.
def read(path):
    rows = list(csv.DictReader(open(path)))
    return {c: [float(r[c]) for r in rows] for c in COLS}


# ■ 역할: 메뉴 9. 저장한 파일들의 결과를 간단히 보여 준다. 정확한 계산은 나중에 보정 프로그램으로 한다.
def summary():
    for path in sorted(glob.glob(os.path.join(OUT, 'straight_*.csv')) + glob.glob(os.path.join(OUT, 'brake_*.csv'))):
        # ↑ 직진·제동 파일을 하나씩.
        d = read(path)
        slip = [(r - f) / max(abs(r), abs(f)) for r, f in zip(d['enc_rr'], d['enc_fr']) if max(abs(r), abs(f)) > 0.3]
        # ↑ 슬립률 = (뒷바퀴 - 앞바퀴) ÷ 큰 쪽. +면 헛도는 것, -면 제동하며 미끄러지는 것.
        print(f'{os.path.basename(path):28s} 최고속도 {max(d["enc_fr"], default=0):.2f}m/s  슬립 최대 {max(slip, default=0):+.0%} 최소 {min(slip, default=0):+.0%}')
    for side in ('left', 'right'):
        # ↑ 커브: 왼쪽, 오른쪽.
        base = None
        # ↑ 20%로 돌 때의 '속도당 회전'. 느려서 거의 안 미끄러지므로 기준으로 삼는다.
        for p in (20, 40, 60):
            turn = []
            # ↑ 속도당 회전 값들.
            for path in done(f'{side}_{p}'):
                d = read(path)
                turn += [abs(g) / f for g, f, w in zip(d['gyro_z'], d['enc_fr'], d['pwm_l']) if f > 0.2 and w > 0]
                # ↑ IMU가 잰 회전 속도 ÷ 앞바퀴 속도. 안 미끄러지면 속도가 달라도 이 값이 같다.
            if turn:
                now = statistics.median(turn)
                base = base or (now if p == 20 else None)
                if base:
                    print(f'{side} {p}%: 20%일 때보다 {now / base - 1:+.0%} 돔  ' + ('(덜 돎 = 앞이 밀림)' if now < base * .95 else '(더 돎 = 뒤가 밀림)' if now > base * 1.05 else ''))
                    # ↑ 바퀴를 똑같이 꺾었는데 회전이 달라졌으면 그만큼 옆으로 미끄러진 것이다.
                else:
                    print(f'{side}: 20%를 먼저 재야 비교할 수 있습니다')


# ■ 역할: 메뉴 8. 센서값을 화면에 계속 보여 준다. 측정 전에 부호(+/-)를 확인하는 데 쓴다.
def watch(car):
    print('바퀴를 손으로 앞으로 → 엔코더 +  /  차를 왼쪽으로 돌림 → gyro +  /  앞으로 밀기 → acc_x +   (아무 키 = 끝)')
    with Keys():
        while not key(0.1):
            # ↑ 키를 누를 때까지 0.1초마다 반복한다.
            print('\r' + '  '.join(f'{k} {x:+.2f}' for k, x in car.read().items()) + '   ', end='', flush=True)
            # ↑ 같은 줄에 값을 새로 쓴다.
            if FAKE:
                car.send(0, 0, 0)
                # ↑ 가짜 차는 명령을 받아야 시간이 흐른다.


# ■ 역할: 프로그램 시작점. 첫 메뉴를 보여 준다.
def main():
    os.makedirs(OUT, exist_ok=True)
    # ↑ 저장 폴더를 만든다.
    car = FakeCar() if FAKE else RealCar()
    # ↑ 차와 연결한다.
    try:
        while True:
            c = menu('CLE53 측정' + (' [연습]' if FAKE else ''), [
                ('1', '직진'), ('2', '제동'), ('3', '커브'), ('4', '뒷바퀴 들고'), ('5', '조향'), ('6', '라이다'),
                ('7', '줄자·저울 값 입력'), ('8', '센서값 보기 (처음에 꼭 확인)'), ('9', '결과 보기')])
            # ↑ 첫 메뉴.
            if c == '0':
                return
                # ↑ 0이면 끝낸다.
            {'1': lambda: straight(car), '2': lambda: brake(car), '3': lambda: curve(car), '4': lambda: lift(car), '5': lambda: steering(car),
             '6': lidar, '7': by_hand, '8': lambda: watch(car), '9': summary}[c]()
            # ↑ 고른 메뉴를 실행한다.
    except KeyboardInterrupt:
        # ↑ Ctrl+C를 누르면 아래를 실행한다.
        print('\n끝냅니다')
    finally:
        car.close()
        # ↑ 어떻게 끝나든 모터를 끄고 연결을 닫는다.


if __name__ == '__main__':
    main()
