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


def test_extreme_maps():
    """[추가 2026-12-15] 매우 어려운 맵: 닫힌 길·곡률 한계·연속 커브·신호 앞 장애물·차로가 바뀌는 장애물 간격"""
    import numpy as np
    from maps.trackgen import CFG, make_track, s_range
    c = CFG['extreme']
    for seed in range(5):
        tr = make_track(seed, variant='extreme')
        assert c['random']['length'][0] <= tr.length <= c['random']['length'][1]
        assert np.hypot(*(tr.center[0] - tr.center[-1])) < 3 * tr.ds                       # 닫힌 길
        assert np.abs(tr.curv).max() <= 1 / CFG['road']['r_min'] * 1.05
        assert np.sum(np.abs(np.diff(np.sign(tr.curv[np.abs(tr.curv) > 0.2])))) >= 6         # 좌우 번갈아 꺾임이 여러 번
        assert any(o.near_light for o in tr.obstacles)
        obs = sorted(tr.obstacles, key=lambda o: o.s)
        for a, b in zip(obs, obs[1:]):
            free = (b.s - a.s) % tr.length + s_range(tr, b)[0] - s_range(tr, a)[1]
            assert free >= (c['obstacle']['gap_switch'] if a.lane != b.lane else c['obstacle']['gap']) - 1e-6


def test_offwarp_light_random_and_visible():
    """[추가 2026-12-28] 공식 변형 맵: 신호등 위치가 흩어지고, 모두 보이는 곳이며, 공식 평가 맵의 신호등은 그대로"""
    from maps.trackgen import light_seen
    spots = []
    for seed in range(500_000_000, 500_000_030):
        tr = make_track(seed, variant='offwarp')
        lights = [t for t in tr.stops if t.kind == 'light']
        assert all(light_seen(tr, t.s, 2.0) for t in lights)
        assert lights[0].states == ('green', 'red')
        assert (lights[0].s - tr.start_s) % tr.length >= CFG['stop']['gap'] and tr.end_s > tr.start_s + tr.length
        spots.append(lights[0].s / tr.length)
        check_obstacles(tr)
    assert np.ptp(spots) > 0.4
    a = official_track('A')
    assert light_seen(a, a.stops[0].s, 1.9) and not light_seen(a, 21.5, 2.0)      # 공식 위치는 보이고, 급커브 바로 뒤는 안 보임
    assert abs(a.stops[0].s - 24.305) < 0.01
