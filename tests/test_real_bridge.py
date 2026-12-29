"""실차 브리지(mission1/real_car.py) 시험: 조향 방향·끊김 정지·라이다 방향·초음파 순서"""
import numpy as np

from mission1 import real_car as R
from mission1.capture import US as NET_US

CAL = dict(left=642, mid=518, right=375)
OK = dict.fromkeys(R.STALE, 0.01)


def test_steer_direction_and_range():
    assert R.steer_goal(0, CAL) == 518 and abs(R.steer_goal(-7, CAL) - 636) < 1 and abs(R.steer_goal(7, CAL) - 382) < 1   # 측정표의 95% 목표
    assert R.steer_pwm(518, R.steer_goal(-7, CAL), CAL) == -255 and R.steer_pwm(518, R.steer_goal(7, CAL), CAL) == 255    # 왼쪽 음수
    assert R.steer_pwm(518, 520, CAL) == 0 and 140 <= R.steer_pwm(518, 508, CAL) < 200                                    # 가까우면 약하게
    flip = dict(left=375, mid=518, right=642)                                                                             # 센서를 거꾸로 붙인 경우
    assert R.steer_pwm(518, R.steer_goal(-7, flip), flip) < 0


def test_motor_stops():
    assert R.motor((0, 80, 80), 518, OK, CAL, 255) == ((80, 80, 0), '')
    assert R.motor((-7, 200, 200), 518, OK, CAL, 102)[0] == (102, 102, -255)     # 구동 상한, 왼쪽 조향
    assert R.motor((-7, 0, 0), 518, OK, CAL, 102)[0] == (0, 0, -255)             # 달리는 판의 신호 대기: 조향은 맞춤
    for k in OK:                                                                 # 하나라도 끊기면 모두 끔
        out, why = R.motor((-7, 80, 80), 518, {**OK, k: 1.0}, CAL, 255)
        assert out == (0, 0, 0) and k in why
    assert R.motor((-7, 80, 80), 0, OK, CAL, 255)[0] == (0, 0, 0)                # 가변저항 선 빠짐
    assert R.motor((-7, 80, 80), 518, OK, CAL, 255, go=False)[0] == (0, 0, 0)
    assert R.motor((0, 0, 0), 600, OK, CAL, 255)[0] == (0, 0, 0)                 # 출발 전: 조향 모터도 안 돌림


def test_scan_and_ultrasonic():
    r = np.full(1080, 5.0); r[0] = 1.0; r[270] = 2.0                             # 실차: 0번(-180도) = 정면. 90도 뒤 270번 = 왼쪽
    s = R.turn_scan(r)[::3]
    assert s[180] == 1.0 and s[270] == 2.0                                       # 그물: 180번 = 정면, 270번(+90도) = 왼쪽
    assert abs(R.us_range(5831) - 1.0) < 0.01 and R.us_range(-1) == R.us_range(-2) == float('inf')
    assert set(R.US) == set(NET_US)


def test_perc_read_line():
    """[추가 2026-12-30] 측정용 읽기: 정지선 50cm, 앞 범퍼에서 약 1m 앞 장애물, 빨강, 후방 +10cm"""
    from common.interfaces import CELL, GRID_X, GRID_Y, RED, PerceptionOutput
    from mission1.perc_read import line
    p = PerceptionOutput(stopline_exists=1, stopline_dist=.5, light_state=RED)
    p.occ_grid[int((1.81 - GRID_X[0]) / CELL):, int((0 - GRID_Y[0]) / CELL)] = 1
    p.occ_grid[:, 0] = 1                              # 차 폭 밖(왼·오른쪽 끝)은 세지 않음
    p.rear_lane[:] = 1, .10, 0
    s = line([PerceptionOutput.from_array(p.to_array())] * 3)
    assert '정지선 50cm' in s and '신호 빨강' in s and '후방 +10cm' in s
    assert 97 <= int(s.split('장애물 ')[1].split('cm')[0]) <= 103
