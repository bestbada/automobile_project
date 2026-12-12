"""정답 운전사 시험. 많은 맵 시험은 python3 -m mission1.evaluate"""
import numpy as np
import pytest

from mission1.expert import E, expert
from mission1.evaluate import run
from common.interfaces import DRIVE, GREEN, NONE, RED, STOP
from maps.trackgen import make_track, official_track, place
from test_sim2d import BOX, clean, on_track


def straight(tr):
    k = np.abs(tr.curv)
    return np.argmin(np.convolve(np.r_[k, k], np.ones(140), 'valid')[:len(k)]) * tr.ds


@pytest.mark.parametrize('layout', ['A', 'B'])
def test_official(layout):
    for seed in range(3):
        e = run(seed, official_track(layout))
        names = [x[1] for x in e.judge.events]
        assert e.judge.result == 'finish' and 'stop_ok' in names and 'stop_short' not in names


def test_random_maps():
    done = 0
    for seed in range(5000, 5012):
        e = run(seed)
        # 실차 최소 회전 반지름(1.85m)보다 급한 안쪽 커브에 장애물이 겹치면 통과할 수 없는 맵이 있다
        assert e.judge.result in ('finish', 'too_close'), (seed, e.judge.events)
        if e.judge.result != 'finish':
            continue
        done += 1
        for t, n, v in e.judge.events:
            assert n != 'depart' or v < 1.0
        # 빨간불 대기 말고는 멈추지 않음. 실차 제동이 세서 정지선 바로 앞에서 한 번 더 움직였다 설 수 있다(+red)
        log = np.array(e.log)
        red = sum(q.kind == 'light' and 'red' in q.states for q in e.track.stops)
        still = (log[:, 4] < 0.02) & (log[:, 0] > 1.0)
        assert np.sum(np.diff(still.astype(int)) == 1) <= 2 * red
    assert done >= 8


def test_same_input_same_output():
    tr = make_track(3)
    st = on_track(tr, 5.0, 0)
    a, b = expert(st, tr, (1.0, RED)), expert(st, tr, (1.0, RED))
    assert np.array_equal(a.to_array(), b.to_array())


def test_unseen_obstacle_and_light_do_not_matter():
    tr = clean(0, stops=False)
    st = on_track(tr, 5.0, 0)
    base = expert(st, tr, None).to_array()
    tr.obstacles = [place(tr, 11.0, 0, BOX)]             # 6m 앞: 아직 안 보임
    assert np.array_equal(expert(st, tr, (3.5, RED)).to_array(), base)


def test_lane_choice():
    tr = clean(2, stops=False)
    s = straight(tr)
    to_right = lambda lane=0: expert(on_track(tr, s, lane), tr, None).path_y[-1]
    assert abs(to_right()) < 0.1 and to_right(1) > 0.6   # 안쪽 유지 / 바깥에서 안쪽으로
    tr.obstacles = [place(tr, s + 3.2, 0, BOX)]
    assert to_right() < -0.6 and abs(to_right(1)) < 0.1  # 안쪽이 막히면 바깥으로, 이미 바깥이면 유지
    tr.obstacles = [place(tr, s - 1.2, 0, BOX)]
    assert to_right(1) > 0.6                             # 다 지나쳤으면 복귀
    tr.obstacles = [place(tr, s, 0, BOX)]
    assert abs(to_right(1)) < 0.2                        # 나란히 있으면 복귀 안 함


def test_returns_to_center():
    tr = clean(2, stops=False)
    st = on_track(tr, straight(tr), 0)                    # 우선 차로(안쪽)
    n = tr.nor[int(straight(tr) / tr.ds)]
    st.x, st.y = st.x - 0.10 * n[0], st.y - 0.10 * n[1]   # 오른쪽으로 10cm 벗어남
    y = expert(st, tr, None).path_y
    assert np.all(y[4:] > 0.07) and y.max() < 0.13


def test_stop_rules():
    tr = clean(2)
    st = on_track(tr, straight(tr), 1)
    o = expert(st, tr, (1.0, RED))
    assert o.mode == STOP and 0 < o.v_target <= np.sqrt(2 * E['a_stop'] * (1.0 - E['stop_dist'])) + 1e-6
    assert expert(st, tr, (E['stop_dist'], RED)).v_target == 0
    for nxt in ((0.5, GREEN), (0.5, NONE), None):
        o = expert(st, tr, nxt)
        assert o.mode == DRIVE and o.v_target > 1.0
