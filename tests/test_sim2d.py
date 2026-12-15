"""2D 시뮬 시험. 실행(저장소 루트): PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests"""
import copy

import numpy as np
import pytest

from common.interfaces import CELL, GRID_X, GRID_Y, GREEN, NONE, PATH_X, RED, DecisionOutput, PerceptionOutput, VehicleState
from common.config import CFG
from common.controller import Controller
from mission1.env import Mission1Env
from mission1.fake_perception import FakePerception, rear_seen
from mission1.judge import clearance
from maps.track import StopLine
from maps.trackgen import make_track, official_track, place
from common.vehicle import Vehicle, base_params

BOX = np.array([[.5, .25], [-.5, .25], [-.5, -.25], [.5, -.25]])


def clean(seed=0, obstacles=False, stops=True):
    t = copy.deepcopy(make_track(seed))
    if not obstacles:
        t.obstacles = []
    if not stops:
        t.stops = []
    return t


def follow(env, lane, v=1.2, stop_at=0.2, **kw):
    """시험용 운전: 지도를 보고 차로 중앙을 따라가고 빨간불에 선다(정답 운전사 아님)"""
    tr = env.track
    while not env.judge.result:
        st = env.vehicle.state
        (s,), (d,) = tr.project([[st.x, st.y]])
        a = np.linspace(0, 4, 60)
        dd = (d - tr.lane_d(lane)) * (1 + np.cos(np.pi * np.minimum(a / 2.8, 1))) / 2      # 2.8m에 걸쳐 합류
        p = st.to_body(tr.xy(s + a, tr.lane_d(lane) + dd)[0])
        vt = v
        nxt = env.judge.next_stop()
        if nxt and nxt[1] == RED:
            vt = min(v, np.sqrt(max(0.0, 1.0 * (nxt[0] - stop_at))))
        env.step(DecisionOutput(np.interp(PATH_X, p[:, 0], p[:, 1]).astype(np.float32), vt))
    return env


def on_track(tr, s, lane=1, yaw=0.0):
    p, h = tr.xy(s, tr.lane_d(lane))
    return VehicleState(p[0], p[1], h + yaw)


def test_interfaces_roundtrip():
    o = PerceptionOutput(stopline_exists=1, stopline_dist=0.5, light_state=RED)
    o.lane_y[1, 3], o.occ_grid[2, 5] = 0.25, 1
    b = PerceptionOutput.from_array(o.to_array())
    assert b.light_state == RED and b.lane_y[1, 3] == 0.25 and b.occ_grid[2, 5] == 1 and b.stopline_dist == 0.5
    st = VehicleState(1, 2, 0.7)
    assert np.allclose(st.to_body(st.to_world([[3, -1]])), [[3, -1]])
    assert np.allclose(VehicleState(0, 0, np.pi / 2).to_body([[0, 1]]), [[1, 0]])


def test_vehicle_circle():
    v = Vehicle(0, 0, 0)
    v.p.update(slip_enable=False, cmd_delay=0.0, motor_tau=0.0, steer_rate=0.0, understeer_k=0.0)
    v.command(-7, 51)
    pts = []
    for _ in range(2000):
        v.step()
        pts.append(v.pose[:2])
    r = 0.59 / np.tan(CFG['vehicle']['max_steer'])              # 뒷축 중심 회전 반지름, 왼쪽(+y)이 중심
    assert np.allclose(np.hypot(*(np.array(pts) - [0, r]).T), r, atol=0.01)


def test_vehicle_slip_mode_and_delay():
    v = Vehicle(0, 0, 0)
    v.p.update(slip_enable=True, motor_tau=0.15, cmd_delay=0.1)
    v.command(0, 80)
    for _ in range(9):
        v.step()
    assert v.state.v == 0                # 지연 동안 정지
    for _ in range(200):
        v.step()
    assert v.state.v > 0.3 and abs(v.pose[1]) < 1e-6


def test_controller_sign_and_speed():
    c = Controller(CFG['vehicle'], CFG['controller'], base_params(), 0.1)
    f = lambda y, v=1.0: c(DecisionOutput(np.full(10, y, np.float32), v))
    assert f(0.0)[0] == 0 and f(0.3)[0] < 0 < f(-0.3)[0]
    hold = lambda v: [f(0.0, v)[1] for _ in range(40)][-1]                       # 4초 동안 같은 속도 → 정속 PWM
    assert abs(hold(1.0) - 110) <= 3 and hold(0.0) == 0 and abs(hold(9.0) - 204) <= 6   # 실측 속도표, v_max 1.2에서 잘림


def test_controller_odometry():
    c = Controller(CFG['vehicle'], CFG['controller'], base_params(), 0.1)      # 엔코더·IMU 없이 추정한 이동
    car, got = Vehicle(0, 0, 0), np.zeros(2)
    for _ in range(40):
        car.command(*c(DecisionOutput(np.linspace(0, .6, 10, dtype=np.float32), 0.8)))
        got += c.odometry()
        for _ in range(10):
            car.step()
    assert abs(got[0] - 0.8 * 4) < 0.6 and got[1] > 0.5 and abs(got[1] - car.pose[2]) < 0.1


def test_controller_brakes_in_slip_mode():
    for k in (0.9, 1.0, 1.1):                            # 실제 차가 제어기 생각보다 느리거나 빨라도
        p = base_params(True)
        c = Controller(CFG['vehicle'], CFG['controller'], base_params(True), 0.1)
        p['speed_table_mps'] = [v * k for v in p['speed_table_mps']]
        car = Vehicle(0, 0, 0, p)

        def drive(v, secs):
            out = []
            for _ in range(int(secs * 10)):
                out.append(c(DecisionOutput(np.zeros(10, np.float32), v))[1])
                car.command(0, out[-1])
                for _ in range(10):
                    car.step()
            return out
        drive(1.2, 5)
        assert abs(car.state.v - 1.2 * k) < 0.2
        x = car.pose[0]
        pwm = drive(0.0, 3)
        assert min(pwm) < 0 and pwm[-1] == 0 and abs(car.state.v) < 0.02
        assert 0.5 < car.pose[0] - x < 1.8               # PWM 0으로 굴리기만 하면 약 4m


@pytest.mark.parametrize('lane', [0, 1])
def test_lane_follow_finishes(lane):
    for seed in range(6):
        tr = clean(seed)
        env = Mission1Env()
        env.reset(seed, tr)
        follow(env, lane)
        names = [e[1] for e in env.judge.events]
        assert env.judge.result == 'finish', (tr.name, env.judge.events)
        assert 'stop_ok' in names and 'depart' in names
        log = np.array(env.log)
        s, d = tr.project(log[:, 1:3])
        far = ((s - tr.start_s) % tr.length > 10) & ((s - tr.start_s) % tr.length < tr.length - 1)   # 출발·합류 구간 제외
        # 안쪽 차로의 급커브는 실차 최소 회전 반지름보다 급해 조금 벗어난다
        assert np.abs(d - tr.lane_d(lane))[far].max() < (0.12 if lane == 1 else 0.25), tr.name


def test_judge_failures():
    tr = clean(0, stops=False)
    env = Mission1Env()
    env.reset(0, tr)
    while not env.judge.result:
        env.step(DecisionOutput(np.full(10, -1.0, np.float32), 1.0))
    assert env.judge.result == 'off_road'
    env.reset(0, tr)
    while not env.judge.result:
        env.step(DecisionOutput())
    assert env.judge.result == 'stuck' and abs(env.judge.t - 5) < 0.2
    env.reset(0, clean(0))
    follow(env, 1, stop_at=-9.0)
    assert env.judge.result == 'red_run'
    tr = clean(0, stops=False)
    tr.obstacles = [place(tr, 6.0, 1, BOX)]
    env.reset(0, tr)
    follow(env, 1)
    assert env.judge.result in ('collision', 'too_close')


def test_official_light_green_then_red():
    tr = official_track('A')
    tr.obstacles = []
    env = Mission1Env()
    env.reset(0, tr, noise=False)
    assert env.judge.next_stop()[1] == GREEN
    follow(env, 0)
    names = [e[1] for e in env.judge.events]
    assert env.judge.result == 'finish' and names.count('green') == 1 and 'stop_ok' in names
    assert env.judge.progress > tr.length


def test_clearance():
    st = VehicleState(0, 0, 0)
    assert clearance(st, BOX) == 0.0
    assert abs(clearance(st, BOX + [1.81, 0]) - 0.5) < 1e-6
    assert abs(clearance(st, BOX + [0.3, 0.8]) - 0.300) < 1e-6      # 옆: 차체(0.25)부터(2026-12-13 실차에 사이드미러 없음, 전에는 미러 끝 0.264부터 0.286)
    assert abs(clearance(st, BOX * 0.1 + [-0.1, 0.5]) - 0.225) < 1e-6  # 뒤쪽도 차체부터
    assert abs(clearance(st, BOX * 0.1 + [0.345, -0.5]) - 0.17) < 1e-6  # 오른쪽: 아크릴판 끝(0.305)부터
    assert abs(clearance(st, BOX * 0.1 + [0.8, -0.5]) - 0.225) < 1e-3   # 아크릴판보다 앞쪽은 차체부터
    assert clearance(st, BOX * 0.1 + [0.45, -0.29]) == 0.0         # 아크릴판에 닿음
    assert clearance(st, BOX * 0.1 + [0.3, 0.0]) == 0.0            # 차체 안에 쏙 들어감
    assert clearance(st, BOX * 5 + [0.3, 0.0]) == 0.0              # 차를 통째로 덮음


def test_perception_lanes():
    tr = clean(2)
    fp = FakePerception(tr, np.random.default_rng(0), noise=False)
    k = np.abs(tr.curv)
    s = np.argmin(np.convolve(np.r_[k, k], np.ones(120), 'valid')[:len(k)]) * tr.ds      # 가장 곧은 6m
    for lane, want in ((1, (1.29, .43, -.43)), (0, (.43, -.43, -1.29))):
        o = fp.observe(on_track(tr, s, lane), None, 0.0)
        for i, y in enumerate(want):
            v = o.lane_vis[i] > 0
            assert v.any() and np.abs(o.lane_y[i][v] - y).max() < 0.12
    assert list(o.lane_type) == [0, 1, 0] and o.stopline_exists == 0 and o.occ_grid.sum() == 0


def grid_xy(g):
    i = np.argwhere(g > 0)
    return (i + 0.5) * CELL + [GRID_X[0], GRID_Y[0]]


def test_perception_obstacles():
    tr = clean(0, stops=False)
    tr.obstacles = [place(tr, 10.0, 1, BOX)]
    see = lambda s, lane=1: FakePerception(tr, np.random.default_rng(0), False).observe(on_track(tr, s, lane), None, 0.0).occ_grid
    p = grid_xy(see(7.5))                                # 앞 2.5m: 뒷면(2.0m)만 보임
    assert len(p) > 3 and abs(p[:, 0].min() - 2.0) < 0.15 and p[:, 0].max() < 2.4
    assert see(4.0).sum() == 0                           # 격자 밖
    assert grid_xy(see(9.7, 0))[:, 1].max() < 0          # 안쪽 차로에서 나란히: 오른쪽에 있음
    # 지나친 뒤: 기억하는 동안은 남고, 시간이 지나면 사라짐(뒤 초음파에 안 잡히는 위치)
    fp = FakePerception(tr, np.random.default_rng(0), False)
    fp.observe(on_track(tr, 9.3, 0), None, 0.0)
    st = on_track(tr, 10.6, 0)
    a = fp.observe(st, None, 1.0).occ_grid.sum()
    fp2 = FakePerception(tr, np.random.default_rng(0), False)
    b = fp2.observe(st, None, 1.0).occ_grid.sum()
    assert a > b and abs(fp.observe(st, None, 9.0).occ_grid.sum() - b) < 1


def test_rear_camera():
    # 화면에 들어오는 바닥: 뒷바퀴 축 뒤 약 0.35~1.2m(카메라에서 0.18~1.0m)
    assert rear_seen(0.5, 0.0) and rear_seen(0.9, 0.0) and not rear_seen(0.1, 0.0) and not rear_seen(1.1, 0.0) and not rear_seen(0.9, 0.8)
    tr = clean(2)
    s = np.argmin(np.convolve(np.r_[np.abs(tr.curv)] * 2, np.ones(120), 'valid')[:len(tr.curv)]) * tr.ds + 2.0
    st = on_track(tr, s, 1)
    st.yaw += 0.1                                        # 왼쪽으로 0.1rad 틀어짐 → 차 뒤쪽은 차로 오른쪽에 있음
    o = FakePerception(tr, np.random.default_rng(0), False).observe(st, None, 0.0).rear_lane
    assert o[0] == 1 and abs(o[2] - 0.1) < 0.03 and abs(o[1] + 0.075) < 0.03


def test_rear_lane_matches_2d():
    # 실차·Gazebo용 후방 영상처리(rear_lane.py)가 2D와 같은 값을 내는지: 실측 카메라 자세로 곧은 길 후방 사진을 합성한다
    import math, sys
    sys.path.insert(0, 'src/camera_perception_pkg')
    from camera_perception_pkg.rear_lane import CAM_BACK, CAM_H, PITCH, rear_lane
    from camera_perception_pkg.lane_cv import FX, IH, IW, LANE_OFF
    v, u = np.mgrid[0:IH, 0:IW].astype(float)
    a, b = (u - IW / 2) / FX, (v - IH / 2) / FX
    c, s = math.cos(PITCH), math.sin(PITCH)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = CAM_H * (c - b * s) / (b * c + s)            # 화면 점 → 카메라 뒤 바닥 거리
    for yaw, y0 in [(0.1, 0.0), (0.0, 0.1), (-0.1, 0.05)]:     # 뒷축 위치 y0, 틀어진 각 yaw(둘 다 +왼쪽)
        side = y0 - (d + CAM_BACK) * math.sin(yaw) + a * (d * c + CAM_H * s) * math.cos(yaw)
        line = (np.abs(np.abs(side) - LANE_OFF) < 0.025) & (b * c + s > 0)
        off, head, _ = rear_lane(np.dstack([np.where(line, 220, 90).astype(np.uint8)] * 3))
        # 2D(fake_perception.rear_lane)와 같은 정의: 차 뒤 0.75m 지점의 차로 중심 기준 위치, 방향
        assert abs(off - (y0 - 0.75 * math.sin(yaw))) < 0.01 and abs(head - yaw) < 0.015


def test_perception_stop_and_light():
    tr = clean(0)
    fp = FakePerception(tr, np.random.default_rng(0), noise=False)
    st = on_track(tr, 5.0)
    o = fp.observe(st, (3.32, RED), 0.0)
    assert o.stopline_exists and abs(o.stopline_dist - 3.32) < 1e-6 and o.light_state == NONE
    assert fp.observe(st, (1.5, RED), 0.1).light_state == RED
    o = fp.observe(st, (0.1, RED), 8.0)                  # 화면 밖으로 사라진 뒤 오래 서 있어도 거리 유지
    assert o.stopline_exists and abs(o.stopline_dist - 0.1) < 1e-6
    assert fp.observe(st, (0.1, GREEN), 8.5).light_state == GREEN
    assert fp.observe(st, (6.0, RED), 9.0).stopline_exists == 0


def test_same_seed_same_run():
    runs = []
    for _ in range(2):
        env = Mission1Env()
        env.reset(3, clean(3))
        runs.append(np.array(follow(env, 0).log))
    assert np.array_equal(*runs)


def test_walker_two_legs(monkeypatch):
    """[2026-12-13] WALKER2=1이면 감독관이 다리 두 개(작은 원 2개)이고, 실선 밖에 있으며 안쪽 다리 가장자리가 edge만큼 떨어진다"""
    import mission1.fake_perception as fpm
    monkeypatch.setenv('WALKER2', '1')
    monkeypatch.setitem(fpm.P['clutter'], 'walker', 1.0)
    tr = make_track(3)
    edges = []
    for seed in range(20):
        fp = FakePerception(tr, np.random.default_rng(seed))
        st = on_track(tr, 5.0, lane=1)
        legs = fp.walker_poly(st)
        if legs is None:
            continue
        assert isinstance(legs, list) and len(legs) == 2
        d = -tr.project(np.vstack(legs))[1]                        # 중앙선에서 오른쪽으로 거리
        assert d.min() > tr.lane_pitch + fpm.LINE_HALF - 1e-6      # 실선 밖
        assert abs(d.min() - (tr.lane_pitch + fpm.LINE_HALF + fp.walker['edge'])) < .01
        edges.append(fp.walker['edge'])
    assert len(edges) >= 10 and min(edges) < .10 and max(edges) > .10   # 붙은 경우와 떨어진 경우 둘 다


def test_hugging_clutter_both_sides():
    """[2026-12-13] 실선에 붙은 사람·기둥: 좌우 모두, 모두 실선 밖, 붙은 것(10cm 안)도 있다"""
    import mission1.fake_perception as fpm
    polys = [(t, q) for seed in range(10) for t in [make_track(seed)] for q in fpm.hugging_clutter(t, np.random.default_rng(seed))]
    d = [t.project(q)[1] for t, q in polys]
    gap = np.array([np.abs(x).min() - t.lane_pitch - fpm.LINE_HALF for (t, _), x in zip(polys, d)])
    side = np.array([x.mean() > 0 for x in d])
    assert len(polys) >= 10 and (gap > 0).all() and (gap < .10).any() and side.any() and (~side).any()
