"""맵 생성기 시험. 실행(저장소 루트): python3 -m pytest tests/test_track.py"""
import numpy as np
import pytest

from maps.trackgen import CFG, Reject, check_obstacles, make_track, official_track, place, s_range

TRACKS = [make_track(i) for i in range(200)]
R_CAR = 0.59 / np.tan(0.31)      # 차 최소 회전 반지름(실측 왼쪽)


def test_same_seed_same_map():
    a, b = make_track(7), make_track(7)
    assert np.array_equal(a.center, b.center)
    assert all(np.array_equal(x.poly, y.poly) for x, y in zip(a.obstacles, b.obstacles))
    assert not np.array_equal(a.center[:50], make_track(8).center[:50])


def test_mix_ratio():
    r = np.mean([t.name.startswith('random') for t in TRACKS])
    assert 0.6 < r < 0.8


def test_xy_project_roundtrip():
    for t in TRACKS[:20]:
        s = np.linspace(0.1, t.length - 0.1, 100)
        for d in (-0.43, 0.0, 0.43):
            s2, d2 = t.project(t.xy(s, np.full(100, d))[0])
            assert np.abs(s2 - s).max() < 0.03 and np.abs(d2 - d).max() < 0.01


def test_ccw_and_drivable():
    for t in TRACKS + [official_track('A')]:
        x, y = t.center.T
        assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0      # 반시계
        for lane in (0, 1):
            p = t.line(t.lane_d(lane))
            assert t.lane_pitch / 2 < 1 / np.abs(t.curv).max()
            k = t.curv / (1 - t.curv * t.lane_d(lane))
            # 바깥 차로는 그대로 따라갈 수 있어야 한다. 안쪽 차로는 공식 트랙도 1.60m라 실차가 그대로는 못 따라간다
            assert 1 / np.abs(k).max() > (R_CAR if lane == 1 else 1.5), t.name


def test_stop_lines():
    for t in TRACKS:
        last = [x.states[-1] for x in t.stops if x.kind == 'light']
        assert 'red' in last and any(x.kind == 'plain' for x in t.stops)
        assert any('green' in x.states for x in t.stops)
        assert t.end_s > t.start_s


def test_obstacles_passable():
    for t in TRACKS:
        assert CFG['obstacle']['count'][0] <= len(t.obstacles) <= CFG['obstacle']['count'][1]
        check_obstacles(t)       # 조건 위반이면 Reject
        # check_obstacles와 별개로: 어느 두 차도 꼭짓점끼리 2.5m 이상 떨어져 있어야 함
        for i, a in enumerate(t.obstacles):
            for b in t.obstacles[:i]:
                assert np.hypot(*(a.poly[:, None] - b.poly).transpose(2, 0, 1)).min() > 2.5, t.name


def test_variety():
    obs = [o for t in TRACKS for o in t.obstacles]
    assert {o.kind for o in obs} == set(CFG['obstacle']['types'])
    assert {len(t.obstacles) for t in TRACKS} == {2, 3, 4}
    assert {o.lane for o in obs} == {0, 1}
    rnd = [t for t in TRACKS if t.name.startswith('random')]
    assert np.mean([t.curv.min() < -0.15 for t in rnd]) > 0.45       # S자


def test_check_rejects_bad_places():
    box = np.array([[.5, .25], [-.5, .25], [-.5, -.25], [.5, -.25]])
    t = TRACKS[0]
    t0 = t.obstacles
    try:
        st = next(x for x in t.stops if x.kind == 'light')
        for s in (st.s, st.s - st.zone_len, st.s + st.crosswalk_len, t.start_s, t.start_s + 2, t.start_s - .5):
            t.obstacles = [place(t, s, 0, box)]
            with pytest.raises(Reject):
                check_obstacles(t)
        o = t0[0]
        t.obstacles = [o, place(t, o.s + 1, 1 - o.lane, box)]       # 두 차로 동시에 막힘
        with pytest.raises(Reject):
            check_obstacles(t)
    finally:
        t.obstacles = t0


def test_official_layouts():
    for name, lanes in (('A', [1, 0, 1]), ('B', [0, 1, 0])):
        t = official_track(name)
        assert [o.lane for o in t.obstacles] == lanes
        assert abs(t.length - 36.4) < 0.5
        check_obstacles(t)
