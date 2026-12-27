"""맵 생성: 시드 하나 = 맵 하나(같은 시드는 항상 같은 맵).
  make_track(seed)          학습·검증용 맵 (무작위 트랙 70% + 공식 트랙 변형 30%)
  official_track('A'|'B')   평가용 공식 트랙 + 규정집 장애물 배치"""
import copy
import os
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from common.config import CFG as VEHICLE, ROOT, load, swing
from maps.track import Obstacle, StopLine, Track, normals, resample

CFG = load('maps/track.yaml')
CAM = load('mission1/sim2d.yaml')['perception']['camera']
FRONT = VEHICLE['vehicle']['front']
TRIES = 5000


class Reject(Exception):
    """조건에 안 맞는 맵 → 다시 뽑음"""


def wrap_gap(a, b, length):
    """닫힌 트랙 위 두 위치의 최단 거리"""
    g = abs(a - b) % length
    return min(g, length - g)


# ---------- 트랙 모양 ----------

def random_center(rng):
    """무작위 다각형의 모서리를 원호로 깎은 닫힌 길(직선 + 원호)"""
    c = CFG['random']
    n = rng.integers(c['vertices'][0], c['vertices'][1] + 1)
    th = (np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * np.pi / n
    v = rng.uniform(*c['radius'], n)[:, None] * np.c_[np.cos(th), np.sin(th)]
    return round_corners(v, rng.uniform(*c['corner_r'], n))


def round_corners(v, radii):
    """꼭짓점 v(반시계 순서)의 모서리를 반지름 radii의 원호로 깎은 닫힌 길. 원호끼리 겹치면 Reject"""
    n = len(v)
    e = np.roll(v, -1, 0) - v
    edge = np.hypot(*e.T)
    u = e / edge[:, None]
    ui = np.roll(u, 1, 0)                                   # 들어오는 방향
    turn = np.arctan2(ui[:, 0] * u[:, 1] - ui[:, 1] * u[:, 0], (ui * u).sum(1))
    cut = radii * np.tan(np.abs(turn) / 2)                  # 꼭짓점에서 원호 시작까지
    if np.any(cut + np.roll(cut, -1) > edge):
        raise Reject
    pts = []
    for i in range(n):
        r = cut[i] / max(np.tan(abs(turn[i]) / 2), 1e-9)
        sg = np.sign(turn[i])
        p0 = v[i] - cut[i] * ui[i]
        left = sg * np.array([-ui[i][1], ui[i][0]])
        a = np.linspace(0, abs(turn[i]), max(3, int(r * abs(turn[i]) / CFG['road']['ds'])))[:, None]
        pts.append(p0 + r * (np.sin(a) * ui[i] + (1 - np.cos(a)) * left))
    return np.vstack(pts)


def grid_center(rng):
    """어려운 맵: 바둑판 칸을 이어 붙인 덩어리의 테두리. 모서리가 모두 90도이고,
    계단 모양 가장자리에서 왼쪽·오른쪽 꺾임이 번갈아 나와 S자가 연속으로 생긴다"""
    g = CFG['random']['grid']
    n = int(rng.integers(g['n'][0], g['n'][1] + 1))
    occ = np.zeros((n + 2, n + 2), bool)                    # 테두리 한 칸은 늘 비워 둠
    occ[n // 2 + 1, n // 2 + 1] = True
    target = int(rng.integers(g['cells'][0], g['cells'][1] + 1))
    while occ.sum() < target:
        near = np.zeros_like(occ)
        near[1:, :] |= occ[:-1, :]
        near[:-1, :] |= occ[1:, :]
        near[:, 1:] |= occ[:, :-1]
        near[:, :-1] |= occ[:, 1:]
        near &= ~occ
        near[[0, -1], :] = near[:, [0, -1]] = False
        cand = np.argwhere(near)
        occ[tuple(cand[rng.integers(len(cand))])] = True
    # 구멍 메우기: 바깥에서 닿지 않는 빈 칸은 채운다
    out, stack = np.zeros_like(occ), [(0, 0)]
    while stack:
        i, j = stack.pop()
        if 0 <= i < n + 2 and 0 <= j < n + 2 and not occ[i, j] and not out[i, j]:
            out[i, j] = True
            stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    occ = ~out
    # 대각선으로만 붙은 곳(테두리가 한 점에서 스침)은 버린다
    a, b, c_, d = occ[:-1, :-1], occ[1:, 1:], occ[1:, :-1], occ[:-1, 1:]
    if np.any((a & b & ~c_ & ~d) | (c_ & d & ~a & ~b)):
        raise Reject
    # 테두리를 반시계 방향 변으로 모아 한 줄로 잇는다(칸 (i, j) = x i~i+1, y j~j+1)
    nxt = {}
    for i, j in np.argwhere(occ):
        if not occ[i, j - 1]:
            nxt[(i, j)] = (i + 1, j)
        if not occ[i + 1, j]:
            nxt[(i + 1, j)] = (i + 1, j + 1)
        if not occ[i, j + 1]:
            nxt[(i + 1, j + 1)] = (i, j + 1)
        if not occ[i - 1, j]:
            nxt[(i, j + 1)] = (i, j)
    start = min(nxt)
    loop, p = [start], nxt[start]
    while p != start:
        loop.append(p)
        p = nxt[p]
    if len(loop) != len(nxt):                               # 테두리가 둘 이상(덩어리가 갈라짐)
        raise Reject
    q = np.array(loop, float)
    turn = np.cross(q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q) != 0
    v = (q[turn] - n / 2 - 1) * rng.uniform(*g['cell'])
    return round_corners(v, rng.uniform(*g['corner_r'], len(v)))


@lru_cache
def official_center():
    """공식 트랙 중앙 점선 = 2차선 중심선을 반 차로 안쪽으로 옮긴 것(픽셀 계단은 평활화)"""
    p = gaussian_filter1d(np.load(os.path.join(ROOT, CFG['official']['center'])), 4, axis=0, mode='wrap')
    p = p + CFG['road']['lane_pitch'] / 2 * normals(p)[1]
    return gaussian_filter1d(p, 4, axis=0, mode='wrap')


def warp_official(rng):
    """공식 트랙을 늘리고 좌우로 살짝 흔듦. 점 순서는 그대로라 정지선 위치를 따라갈 수 있다"""
    p = official_center()
    q = p * rng.uniform(*CFG['official']['scale'], 2)
    ph = np.linspace(0, 2 * np.pi, len(p), endpoint=False)
    amp = rng.uniform(0, CFG['official']['wobble'] / 2, 2)
    w = sum(a * np.sin(k * ph + rng.uniform(0, 2 * np.pi)) for k, a in zip((2, 3), amp))
    return q + w[:, None] * normals(q)[1]


def check_shape(tr):
    r = CFG['road']
    if np.abs(tr.curv).max() > 1 / r['r_min'] * 1.05:        # 5% = 점 간격으로 잰 곡률의 오차
        raise Reject
    # 멀리 떨어진 구간끼리 겹치거나 붙지 않는지
    p = tr.center[::4]
    n = len(p)
    ij = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    far = np.minimum(ij, n - ij) * 4 * tr.ds > 4.0
    if np.hypot(*(p[:, None] - p).transpose(2, 0, 1))[far].min() < r['road_gap_min']:
        raise Reject


# ---------- 정지선 ----------

def light(rng, s, states):
    c = CFG['stop']
    return StopLine(s, 'light', c['zone_len'], c['crosswalk_len'], states, rng.uniform(*c['green_delay']))


def light_seen(tr, s, far):
    """[추가 2026-12-28 사용자] 정지선 s의 신호등이 정지선 far m 앞 ~ 1m 앞 내내, 두 차로 모두에서 전방 카메라 화면 안인가.
    등 위치는 fake_perception.lamps의 무작위 범위 끝값(뒤 1.2~2.0m, 높이 0.70~1.05m, 좌우 0.11m x 2.15배)을 모두 만족해야 한다"""
    d = np.arange(1.0, far + 1e-6, 0.1)
    cy, sy, cp, sp = np.cos(CAM['yaw']), np.sin(CAM['yaw']), np.cos(CAM['pitch']), np.sin(CAM['pitch'])
    th = np.tan(CAM['hfov'] / 2)
    for lane in (0, 1):
        p, h = tr.xy(s - d - FRONT, tr.lane_d(lane))             # 차로 중앙을 따라 다가오는 차
        for back in (1.2, 2.0):
            for side in (-0.24, 0.24):
                v = tr.xy(s + back, side)[0] - p
                x, y = v[:, 0] * np.cos(h) + v[:, 1] * np.sin(h) - CAM['x'], v[:, 1] * np.cos(h) - v[:, 0] * np.sin(h)
                fwd, left = cy * x + sy * y, cy * y - sy * x
                for up in (0.70 - CAM['z'], 1.05 - CAM['z']):
                    depth, high = fwd * cp - up * sp, up * cp + fwd * sp
                    if np.any((np.abs(left) + 0.04 >= depth * th) | (np.abs(high) + 0.04 >= depth * th * 9 / 16)):   # 0.04 = 등 반지름
                        return False
    return True


def light_spot(rng, tr, others, far):
    """[추가 2026-12-28 사용자] 공식 트랙에서 신호등 정지선을 놓을 무작위 위치. others = 출발선·신호등 없는 정지선"""
    c = CFG['stop']
    for s in rng.permutation(len(tr.center)) * tr.ds:
        # 다가가는 길(gap)과 횡단보도 뒤에 다른 선이 없어야 한다(인지는 가장 가까운 정지선 하나만 본다)
        if all((s - o) % tr.length >= c['gap'] and (o - s) % tr.length >= c['crosswalk_len'] + CFG['obstacle']['keep_out'] for o in others) \
                and light_seen(tr, s, far):
            return float(s)
    raise Reject


def add_stops(rng, tr, kinds):
    """정지선을 직선 구간에 추가. kinds: 'red' | 'green' | 'plain'(신호등 없음)"""
    c = CFG['stop']
    k = np.abs(tr.curv)
    n_b, n_f = int(c['zone_len'] / tr.ds), int(c['crosswalk_len'] / tr.ds)
    ok = np.max([np.roll(k, j) for j in range(-n_f, n_b + 1)], axis=0) < c['curv_max']
    todo = list(kinds)
    for s in rng.permutation(np.flatnonzero(ok) * tr.ds):
        if all(wrap_gap(s, g, tr.length) >= c['gap'] for g in [x.s for x in tr.stops] + [tr.start_s]):
            far = CFG['official'].get('light_see')
            if far and todo[0] != 'plain' and not light_seen(tr, s, far):
                continue
            kind = todo.pop(0)
            tr.stops.append(StopLine(float(s), 'plain') if kind == 'plain' else light(rng, float(s), (kind,)))
            if not todo:
                return
    raise Reject


# ---------- 장애물 ----------

def car_shape(rng):
    """무작위 차종의 외곽(+x 앞)"""
    types = CFG['obstacle']['types']
    kind = str(rng.choice(list(types)))
    c = types[kind]
    right = np.array(c['outline']) * [1, -0.5]
    shape = np.vstack([right, right[::-1] * [1, -1]])
    return kind, shape * [rng.uniform(*c['length']), rng.uniform(*c['width'])]


def place(tr, s, lane, shape, dd=0.0, dyaw=0.0, kind='official'):
    p, h = tr.xy(s, tr.lane_d(lane) + dd)
    c, sn = np.cos(h + dyaw), np.sin(h + dyaw)
    return Obstacle(float(s % tr.length), int(lane), shape @ np.array([[c, sn], [-sn, c]]) + p, kind)


def s_range(tr, ob):
    """장애물이 차지하는 [앞쪽 s, 뒤쪽 s] (ob.s 기준 상대값)"""
    s = (tr.project(ob.poly)[0] - ob.s + tr.length / 2) % tr.length - tr.length / 2
    return s.min(), s.max()


def check_obstacles(tr):
    """정지선·출발점 근처 금지, 앞뒤 간격, 옆으로 지나갈 폭"""
    c, length = CFG['obstacle'], tr.length
    obs = sorted(tr.obstacles, key=lambda o: o.s)
    rng_s = [s_range(tr, o) for o in obs]
    for i, (o, (lo, hi)) in enumerate(zip(obs, rng_s)):
        nx = (i + 1) % len(obs)
        # 나머지 연산은 중심 거리에만: 겹치면 빈 거리가 음수여야 한다
        need = c.get('gap_switch', c['gap']) if obs[nx].lane != o.lane else c['gap']   # 매우 어려운 맵: 차로가 바뀌는 연속 장애물은 더 띄움
        if len(obs) > 1 and (obs[nx].s - o.s) % length + rng_s[nx][0] - hi < need:
            raise Reject
        # 금지 구간 [a, b]와 장애물 [lo, hi]가 겹치는지
        zones = [(t.s - t.zone_len - c['keep_out'], t.s + t.crosswalk_len + c['keep_out']) for t in tr.stops]
        zones.append((tr.start_s - 1.5, tr.start_s + c['start_clear']))
        if o.near_light:                                    # 매우 어려운 맵: 신호 앞 장애물은 출발점만 본다
            zones = zones[-1:]
        if any((o.s + hi - a) % length < b - a + hi - lo for a, b in zones):
            raise Reject
        d = tr.project(o.poly)[1]
        # 지나갈 차로의 커브에서 차 앞부분이 튀어나오는 만큼 폭이 더 필요
        i = (np.arange(int((lo - 1) / tr.ds), int((hi + 0.5) / tr.ds)) + int(o.s / tr.ds)) % len(tr.curv)
        k = np.abs(tr.curv[i] / (1 - tr.curv[i] * tr.lane_d(1 - o.lane))).max()
        free = tr.lane_pitch - CFG['road']['line_width'] / 2 + (d.min() if o.lane == 0 else -d.max())
        if free < c['pass_width'] + swing(k):
            raise Reject


def random_obstacles(rng, tr):
    c = CFG['obstacle']
    n = rng.integers(c['count'][0], c['count'][1] + 1)
    if c.get('before_light'):                               # 매우 어려운 맵만(설정에 있을 때만 난수를 씀)
        light_block_obstacles(rng, tr)
        n += len(tr.obstacles)
    while len(tr.obstacles) < n:
        for _ in range(60):
            yaw = np.radians(c['yaw_deg'])
            kind, shape = car_shape(rng)
            o = place(tr, rng.uniform(0, tr.length), rng.integers(2), shape,
                      rng.uniform(-1, 1) * c['lateral'], rng.uniform(-yaw, yaw), kind)
            # 어려운 맵: 급커브 안(앞뒤 2m)의 장애물은 조향이 모자라 못 피한다 → 다시 뽑는다
            if 'curv_max' in c:
                i = (np.arange(-2.0, 2.0, tr.ds) + o.s) % tr.length / tr.ds
                if np.abs(tr.curv[i.astype(int)]).max() > c['curv_max']:
                    continue
            tr.obstacles.append(o)
            try:
                check_obstacles(tr)
                break
            except Reject:
                tr.obstacles.pop()
        else:
            raise Reject
    tr.obstacles.sort(key=lambda o: (o.s - tr.start_s) % tr.length)


def light_block_obstacles(rng, tr):
    """[추가 2026-12-15 사용자] 매우 어려운 맵: 신호등 정지선(정차구역 시작) 바로 앞 차로에 장애물 → 차로를 바꾸자마자 정지.
    before_light: {ratio: 신호등마다 놓을 확률, dist: [정차구역 시작 ~ 장애물 뒤끝 빈 거리]}"""
    c = CFG['obstacle']['before_light']
    for t in [x for x in tr.stops if x.kind == 'light']:
        if rng.random() >= c['ratio']:
            continue
        for _ in range(30):
            kind, shape = car_shape(rng)
            ln = shape[:, 0].max() - shape[:, 0].min()
            s = t.s - t.zone_len - rng.uniform(*c['dist']) - ln / 2
            o = place(tr, s, rng.integers(2), shape, rng.uniform(-1, 1) * CFG['obstacle']['lateral'],
                      np.radians(rng.uniform(-1, 1) * CFG['obstacle']['yaw_deg']), kind)
            o.near_light = True
            tr.obstacles.append(o)
            try:
                check_obstacles(tr)
                break
            except Reject:
                tr.obstacles.pop()


def chicane_center(rng):
    """[추가 2026-12-15 사용자] 매우 어려운 맵: 크기는 작게, 운전이 어렵게.
    좌우 번갈아 꺾이는 커브 4~5개 묶음(짧은 직선으로 이음) + 차선이 출렁이는 직선 + 신호용 곧은 직선을 이어 붙인 닫힌 길.
    한 바퀴 꺾임 합이 360도가 되게 왼쪽 큰 커브를 더하고, 직선 길이를 조금씩 바꿔 끝점을 출발점에 맞춘다(lsq_linear)."""
    from scipy.optimize import lsq_linear
    c = CFG['random']['chicane']
    segs = []                                               # ('S', 길이, 출렁임 여부) | ('A', 꺾임(rad, +왼쪽), 반지름)
    for _ in range(int(rng.integers(c['blocks'][0], c['blocks'][1] + 1))):
        k, sg = int(rng.integers(c['curves'][0], c['curves'][1] + 1)), rng.choice([-1, 1])
        for i in range(k):
            segs.append(('A', sg * np.radians(rng.uniform(*c['angle'])), rng.uniform(*c['radius'])))
            segs.append(('S', rng.uniform(*c['short']), False))
            sg = -sg
        segs[-1] = ('S', rng.uniform(*c['straight']), bool(rng.random() < c['wobble_ratio']))
    turn = sum(x[1] for x in segs if x[0] == 'A')
    rest = 2 * np.pi - turn                                 # 남은 꺾임은 왼쪽 큰 커브로 나눠 넣음
    m = int(np.ceil(rest / np.radians(c['close_max']))) if rest > 0 else 0
    if rest < np.radians(c['close_min']) * max(m, 1):
        raise Reject
    slots = rng.choice(np.flatnonzero([x[0] == 'S' and x[1] >= c['straight'][0] for x in segs]), m, replace=True)
    for j in sorted(slots, reverse=True):
        segs[j + 1:j + 1] = [('A', rest / m, rng.uniform(*c['close_r'])), ('S', rng.uniform(*c['straight']), False)]
    # 직선 방향과 원호의 이동을 모아 끝점 오차를 직선 길이로 메운다
    h, arc, U, idx = 0.0, np.zeros(2), [], []
    for i, x in enumerate(segs):
        if x[0] == 'S':
            U.append([np.cos(h), np.sin(h)]); idx.append(i)
        else:
            a, r = x[1], x[2]
            arc += r * np.array([np.sin(h + a) - np.sin(h), -np.cos(h + a) + np.cos(h)]) * np.sign(a)
            h += a
    U = np.array(U).T
    L0 = np.array([segs[i][1] for i in idx])
    lo = np.array([c['short'][0] if segs[i][1] < c['straight'][0] else c['straight'][0] for i in idx])
    w = 100.0
    res = lsq_linear(np.vstack([w * U, np.eye(len(L0))]), np.r_[-w * arc, L0], bounds=(lo, lo + 15.0))
    L = res.x
    if np.abs(U @ L + arc).max() > 1e-3:
        raise Reject
    for i, l in zip(idx, L):
        segs[i] = ('S', float(l), segs[i][2])
    # 점 찍기
    ds, p, h, pts = CFG['road']['ds'], np.zeros(2), 0.0, []
    for x in segs:
        if x[0] == 'S':
            l, wob = x[1], x[2]
            t = np.arange(0, l, ds)
            u, nrm = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
            off = 0.0
            if wob:
                lam = rng.uniform(*c['wobble_len'])
                amp = min(rng.uniform(*c['wobble_amp']), c['wobble_curv'] / (2 * np.pi / lam) ** 2)
                off = amp * np.sin(2 * np.pi * t / lam) * np.sin(np.pi * t / l) ** 2      # 양 끝은 곧게 이어지게
            pts.append(p + t[:, None] * u + np.asarray(off)[..., None] * nrm if wob else p + t[:, None] * u)
            p = p + l * u
        else:
            a, r = x[1], x[2]
            th = np.arange(0, abs(a), ds / r)
            sg = np.sign(a)
            ctr = p + r * sg * np.array([-np.sin(h), np.cos(h)])
            ang = h - sg * np.pi / 2 + sg * th
            pts.append(ctr + r * np.c_[np.cos(ang), np.sin(ang)])
            p = ctr + r * np.array([np.cos(h - sg * np.pi / 2 + a), np.sin(h - sg * np.pi / 2 + a)])
            h += a
    return np.vstack(pts)


# ---------- 맵 ----------

def build(name, pts):
    center, length, s = resample(pts, CFG['road']['ds'])
    return Track(name, center, length, CFG['road']['lane_pitch']), s


def build_official(name, pts, rng):
    """M1 출발 → 신호등(초록) 통과 → 한 바퀴 → 같은 신호등(빨강)에서 정차 → 초록에 출발"""
    c = CFG['official']
    tr, s = build(name, pts)
    ref = official_center()
    # [수정 2026-12-10] 이유: 5cm 간격 점 중 가장 가까운 점만 골라서 위치가 최대 2.5cm 어긋났다.
    #   가까운 점에서 남은 거리까지 더해 정확한 위치를 구하도록 바꿈
    tan = normals(ref)[0]

    def at(xy):
        """월드 좌표 → s. 가장 가까운 점(5cm 간격)에서 선 방향으로 남은 거리까지 더한다"""
        i = ((ref - xy) ** 2).sum(1).argmin()
        return float((s[i] + (xy - ref[i]) @ tan[i]) % tr.length)

    tr.start_s = at(c['start_xy'])
    plain = at(c['plain_xy'])
    stop = light_spot(rng, tr, (tr.start_s, plain), c['light_see']) if c.get('light_see') else at(c['stop_xy'])
    tr.stops = [light(rng, stop, ('green', 'red')), StopLine(plain, 'plain')]
    tr.end_s = tr.start_s + tr.length + (tr.stops[0].s - tr.start_s) % tr.length + CFG['stop']['crosswalk_len'] + 1.0
    return tr, at


def official_obstacles(tr, at, layout, rng=None):
    """규정집 배치. rng가 있으면 무작위 차종, 없으면 공식 크기 사각형"""
    l, w = CFG['obstacle']['official_size']
    box = np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) / 2
    ref, (_, nor) = official_center(), normals(official_center())
    for xy in CFG['official']['layouts'][layout]:
        i = ((ref - xy) ** 2).sum(1).argmin()
        kind, shape = car_shape(rng) if rng else ('official', box)
        tr.obstacles.append(place(tr, at(xy), 0 if (xy - ref[i]) @ nor[i] > 0 else 1, shape, kind=kind))


def official_track(layout):
    tr, at = build_official(f'official_{layout}', official_center(), np.random.default_rng(0))
    official_obstacles(tr, at, layout)
    return tr


def make_track(seed, hard=False, variant=None):
    variant = 'hard' if hard else variant
    if variant:
        # 변형 맵(hard: 어려운 맵, redwait: 빨간불 대기 많은 맵): track.yaml의 그 묶음 값으로 잠깐 덮어써서 만든다
        #   (같은 CFG 객체를 쓰는 다른 모듈도 그대로 보게)
        saved = copy.deepcopy(CFG)
        for k, v in CFG[variant].items():
            CFG[k].update(v)
        try:
            tr = make_track(seed)
            tr.name = f'{variant}_{seed}'
            return tr
        finally:
            CFG.clear()
            CFG.update(saved)
    rng = np.random.default_rng(seed)
    is_random = rng.random() < CFG['random']['ratio']
    need_s = rng.random() < CFG['random']['s_curve_ratio']
    use_layout = rng.random() < CFG['official']['layout_ratio']
    extra = [str(rng.choice(['red', 'green', 'plain']))] if rng.random() < CFG['stop']['extra_ratio'] else []
    # 바둑판 모양(90도 꺾임 + 연속 S자). 설정에 grid_ratio가 있을 때만 난수를 뽑아 기본 맵의 난수 순서는 그대로
    use_grid = CFG['random'].get('grid_ratio', 0) > 0 and rng.random() < CFG['random']['grid_ratio']
    for _ in range(TRIES):
        try:
            if is_random:
                tr, _ = build(f'random_{seed}', chicane_center(rng) if CFG['random'].get('chicane') else grid_center(rng) if use_grid else random_center(rng))
                if not CFG['random']['length'][0] <= tr.length <= CFG['random']['length'][1]:
                    continue
                if need_s and tr.curv.min() > -0.15:
                    continue
                check_shape(tr)
                tr.end_s = tr.length
                add_stops(rng, tr, (['red', 'green', 'plain'] + extra) * CFG['random'].get('stop_sets', 1)
                          + ['red'] * CFG['random'].get('extra_red', 0))
                random_obstacles(rng, tr)
            else:
                tr, at = build_official(f'variant_{seed}', warp_official(rng), rng)
                check_shape(tr)
                if use_layout:
                    official_obstacles(tr, at, rng.choice(['A', 'B']), rng)
                else:
                    if extra:
                        add_stops(rng, tr, extra)
                    random_obstacles(rng, tr)
                check_obstacles(tr)
            return tr
        except Reject:
            pass
    raise RuntimeError(f'시드 {seed}: {TRIES}번 시도해도 조건에 맞는 맵이 없음')
