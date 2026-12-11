"""실차 측정표(common/calibration/측정결과_20261211.md)의 숫자가 차량 모델(vehicle_dynamics.yaml)에서 그대로 나오는지 확인.
원자료는 저장소 밖이라 표의 숫자를 여기에 직접 적었다. 모델 값을 바꿔 실측과 어긋나면 이 시험이 실패한다.
센서: 위치·속도 = 차체 카메라(50cm 초록 선), 가속도·회전속도 = IMU(ZED-F9R), 반지름 = 줄자(바깥 뒷바퀴 직선거리) + IMU.
허용 오차는 측정 오차(거리 ±3cm, 반지름 ±0.06m, 각도 ±2도)에 모델이 못 따라가는 부분(각 시험 주석)을 더한 값."""
import math

import numpy as np

from common.config import CFG, load
from common.vehicle import base_params
from simulation_pkg.vehicle_model import new_state, run

DT = 0.01
P = base_params()
MAX_STEER = CFG['vehicle']['max_steer']
PWM = (20, 40, 60, 80, 100)                      # %
SEC = (3.0, 2.5, 2.5, 2.5, 2.5)                  # 직진 주행 시간(초)


def drive(pwm, sec, steer=0.0):
    """t=0에 PWM(%)을 sec초 주고 끈다. 조향은 출발 전에 이미 꺾어 둠(커브 측정과 같게). 반환 [i] = i*DT 시각의 (v_x, v_y, r, ...)"""
    st = new_state()
    st['steer'] = steer
    n = int(round(P['cmd_delay'] / DT))          # 명령 지연은 Vehicle 쪽에 있어 여기서는 앞에 붙인다
    cmds = [(steer, 0, 0)] * n + [(steer, pwm * 2.55, pwm * 2.55)] * int(round(sec / DT)) + [(steer, 0, 0)] * 200
    return np.vstack([np.zeros(5), run(P, cmds, DT, st)[1]])


def test_straight_position_speed_accel():
    # 시각(초) → PWM별 위치(m) [실측, 카메라]
    pos = {0.5: (.07, .12, .12, .13, .13), 1.0: (.26, .47, .51, .52, .53), 1.5: (.51, .91, .99, 1.07, 1.11), 2.0: (.79, 1.38, 1.53, 1.62, 1.69)}
    total = (1.47, 2.18, 2.50, 2.68, 2.79)       # 멈출 때까지 총 이동(m) [실측]
    # 구간 평균 속도(m/s) [실측, 카메라]
    vel = {(0, .5): (.15, .26, .24, .25, .25), (.5, 1): (.40, .71, .77, .80, .81), (1, 1.5): (.53, .86, .96, 1.06, 1.18),
           (1.5, 2): (.57, .90, 1.06, 1.15, 1.16), (2, 2.5): (.60, .91, 1.08, 1.18, 1.26)}
    # 0.25초 구간 가속도(m/s²) [실측, IMU]: 0~0.25, ..., 1~1.25초
    acc = ((.72, 1.16, 1.07, 1.08, 1.08), (.63, 1.17, 1.15, 1.18, 1.17), (.30, .64, 1.17, 1.26, 1.17), (.16, .33, .57, .73, 1.15), (.14, .20, .14, .18, .15))
    err_a = []
    for j, (pw, sec) in enumerate(zip(PWM, SEC)):
        v = drive(pw, sec)[:, 0]
        x = np.cumsum(v) * DT
        for t, m in pos.items():
            assert abs(x[int(t / DT)] - m[j]) <= 0.03, (pw, t)
        assert abs(x[-1] - total[j]) <= 0.03, pw
        for (t0, t1), m in vel.items():
            assert abs(v[int(t0 / DT) + 1:int(t1 / DT) + 1].mean() - m[j]) <= 0.09, (pw, t0)
        err_a += [(v[(i + 1) * 25] - v[i * 25]) / 0.25 - acc[i][j] for i in range(5)]
    # 가속도: 실차는 약 1.17m/s²로 최고 속도 근처까지 일정하게 가속하는데, 모델(1차 지연 + 한계 1.43)은 처음에 더 세고 뒤에 약하다.
    # 위치·속도는 맞지만 구간 가속도는 최대 0.53 어긋난다(모델 형태의 한계). 지금보다 나빠지지만 않게 평균 오차만 본다
    assert np.sqrt(np.mean(np.square(err_a))) < 0.22


def test_straight_brake():
    # 모터를 끈 뒤 0.1초마다 속도(m/s) [실측, 멈춘 시점에서 IMU를 거꾸로 적분]
    vel = ((.60, .53, .36, .19, .04, 0, 0, 0), (.97, .89, .72, .55, .39, .24, .09, 0), (1.09, 1.01, .84, .69, .52, .34, .16, .01),
           (1.15, 1.06, .91, .74, .57, .40, .24, .08), (1.23, 1.12, .92, .74, .57, .40, .24, .07))
    dist = (.14, .34, .41, .46, .47)             # 모터 끈 뒤 이동(m) [실측]
    stop = (.45, .70, .72, .77, .77)             # 멈출 때까지 시간(초) [실측]
    for j, (pw, sec) in enumerate(zip(PWM, SEC)):
        v = drive(pw, sec)[:, 0]
        k = int(sec / DT)
        for i, m in enumerate(vel[j]):
            assert abs(v[k + i * 10] - m) <= 0.10, (pw, i)
        assert abs(v[k + 1:].sum() * DT - dist[j]) <= 0.045, pw           # 100%가 4cm 길다(총 이동은 3cm 안)
        # 실차는 감속이 서서히 시작하고 끝에서 천천히 서는데 모델은 지연 뒤 일정 감속이라 0.03~0.10초 일찍 선다
        assert abs(np.flatnonzero(v[k:] > 0)[-1] * DT - stop[j]) <= 0.11, pw
        # 속도가 줄어드는 구간(끈 뒤 0.1~0.3초)의 감속도 [실측 1.6~1.8m/s²]
        assert 1.5 <= (v[k + 10] - v[k + 30]) / 0.2 <= 1.9, pw


# 최대 조향 커브 [실측. 80%는 추정값이라 뺌]: (방향, PWM): 주행 시간, 반지름(m), 끝 속도(m/s), 끝 0.25초 회전속도(도/초), 달리는 중 돈 각도, 제동 중 돈 각도
CURVE = {('L', 20): (2.0, 1.88, .54, 16, 24, 5), ('L', 40): (2.5, 1.96, .92, 27, 52, 13), ('L', 60): (2.0, 2.03, 1.10, 31, 42, 20), ('L', 100): (2.0, 2.07, 1.24, 34, 42, 26),
         ('R', 20): (2.0, 1.73, .56, 18, 27, 7), ('R', 40): (2.0, 1.84, .94, 29, 41, 16), ('R', 60): (2.0, 1.82, 1.09, 34, 45, 22), ('R', 100): (2.0, 1.90, 1.20, 36, 47, 25)}


def test_curve():
    err_b = []
    for (side, pw), (sec, radius, v_end, rate, turn, turn_brake) in CURVE.items():
        o = drive(pw, sec, MAX_STEER if side == 'L' else -MAX_STEER)   # 명령 ±7. 오른쪽은 steer_right_gain 만큼 더 꺾인다
        k = int(sec / DT)
        r = np.degrees(np.abs(o[:, 2]))
        assert abs(o[k, 0] / abs(o[k, 2]) - radius) <= 0.06, (side, pw)            # 좌우·속도별 반지름
        assert abs(o[k - 20:k, 0].mean() - v_end) <= 0.06, (side, pw)
        assert abs(r[k - 24:k + 1].mean() - rate) <= 2.0, (side, pw)
        assert abs(r[:k + 1].sum() * DT - turn) <= 2.0, (side, pw)                 # 출발 가속이 직진보다 느린 것(accel_turn_k) 포함
        err_b.append(r[k + 1:].sum() * DT - turn_brake)
        assert o[k + 20, 1] * (1 if side == 'L' else -1) < o[k + 20, 2] * P['com_x'] * (1 if side == 'L' else -1)   # 제동 중 뒤축이 바깥으로 밀림
    # 제동 중 드리프트: 8회 중 6회가 ±2도 안. 왼쪽 40%(+2.7, 이 주행만 속도가 5% 낮았음)와 왼쪽 100%(-3.1, 실차는 선 뒤에도 0.1초 더 돎)는 못 맞춤
    assert np.abs(err_b).max() <= 3.3 and np.sum(np.abs(err_b) <= 2.0) >= 6


def test_limits_not_exceeded():
    """판단부·제어기 설정이 실측 한계를 넘지 않는지"""
    spec, ctrl, e = CFG['vehicle'], CFG['controller'], load('mission1/expert.yaml')
    assert spec['v_max'] <= 1.21                      # PWM 100% 마지막 0.8초 평균 1.21m/s [실측]
    assert math.isclose(P['speed_table_mps'][-1], 1.25, abs_tol=0.03)   # 최고 속도 1.27(맞춤값)
    assert ctrl['accel_max'] <= 1.17                  # 직진 접지 한계: IMU 가속도가 약 1.17m/s²에서 막힘 [실측]
    assert ctrl['brake_max'] <= 1.6 and e['a_dec'] <= 1.6 and e['a_stop'] <= 1.6   # 잠긴 바퀴 감속 1.6~1.8 [실측]
    assert e['a_lat'] <= 0.76                         # 0.76m/s²까지 안 미끄러진 것만 확인됨(한계는 못 잼)
    r_left = lambda v: P['wheelbase'] * (1 + P['understeer_k'] * v * v) / math.tan(spec['max_steer'])
    assert abs(r_left(0.54) - 1.88) <= 0.06 and abs(r_left(1.24) - 2.07) <= 0.06    # 왼쪽(더 못 도는 쪽) 최소 반지름
    v_curve = math.sqrt(e['a_lat'] / e['kappa_max'])  # 정답 운전사가 가장 급한 커브를 도는 속도
    assert e['kappa_max'] <= 1 / r_left(v_curve) + 0.005     # 그 속도에서 왼쪽으로 돌 수 있는 곡률(여유 거의 없음)
    assert math.isclose(P['steer_rate'], 1.2, abs_tol=0.1)   # 조향 모터 세기 255: 초당 ADC 470~486 = 약 1.2rad/s [실측]
