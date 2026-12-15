"""가짜 인지부: 지도와 차 위치로 PerceptionOutput을 만든다. 센서로 보이는 것만, 노이즈를 섞어서."""
import os

import numpy as np

from common.interfaces import CELL, GREEN, GRID_SHAPE, GRID_X, GRID_Y, LANE_X, NONE, RED, PerceptionOutput
from common.config import CFG, load
from mission1.bev import BEV_X, BEV_Y, cells, filter_hits

P = load('mission1/sim2d.yaml')['perception']
FRONT = CFG['vehicle']['front']


def build_rays():
    """(시작점, 방향, 센서 번호) 차량 좌표. 센서 0 = 라이다, 1 = 전방 카메라, -1 = 후방 카메라, 2~ = 초음파"""
    li, cam = P['lidar'], P['camera']
    a0 = np.radians(np.arange(-180, 180))
    a1 = cam['yaw'] + np.linspace(-cam['hfov'] / 2, cam['hfov'] / 2, 71)
    org = [np.tile([li['x'], 0.0], (len(a0), 1)), np.tile([cam['x'], 0.0], (len(a1), 1))]
    ang, idx = [a0, a1], [np.zeros(len(a0), int), np.ones(len(a1), int)]
    a2 = np.pi + np.linspace(-1.1, 1.1, 71)              # 화면에 실제로 들어오는지는 visible이 거른다
    org.append(np.tile([P['rear_camera']['x'], 0.0], (len(a2), 1)))
    ang.append(a2)
    idx.append(np.full(len(a2), -1))
    for k, (x, y, h) in enumerate(P['ultrasonic']):
        a = h + np.linspace(-P['ultrasonic_cone'], P['ultrasonic_cone'], 5)
        org.append(np.tile([x, y], (5, 1)))
        ang.append(a)
        idx.append(np.full(5, 2 + k))
    ang = np.concatenate(ang)
    return np.vstack(org), np.c_[np.cos(ang), np.sin(ang)], np.concatenate(idx), ang


ORG, DIR, SENSOR, ANG = build_rays()


def raycast_owner(polys):
    """센서에 실제로 잡히는 다각형 번호들(노이즈 없음)"""
    dist, edge = raycast(polys, True)
    near = np.isfinite(dist)
    ok = near & visible(np.where(near, dist, 99.0))
    return set(np.repeat(np.arange(len(polys)), [len(p) for p in polys])[edge[ok]])


def raycast(polys, with_edge=False):
    """광선마다 가장 가까운 다각형 변까지 거리(없으면 inf)"""
    a = np.vstack(polys)
    e = np.vstack([np.roll(p, -1, 0) - p for p in polys])
    w = a[None] - ORG[:, None]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    den = cross(DIR[:, None], e[None])
    with np.errstate(divide='ignore', invalid='ignore'):
        t, u = cross(w, e[None]) / den, cross(w, DIR[:, None]) / den
    t = np.where((t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    return (t.min(1), t.argmin(1)) if with_edge else t.min(1)


def rear_seen(back, side):
    """후방 카메라에서 뒤로 back, 오른쪽으로 side(m) 떨어진 바닥 점이 화면(16:9)에 들어오는지"""
    c = P['rear_camera']
    cp, sp, t = np.cos(c['pitch']), np.sin(c['pitch']), np.tan(c['hfov'] / 2)
    depth, down = back * cp + c['z'] * sp, c['z'] * cp - back * sp
    return (depth > 0.1) & (np.abs(side) < depth * t) & (np.abs(down) < depth * t * 9 / 16)


def behind(cam, pts, polys):
    """[추가 2026-12-12 밤] 카메라(cam)에서 바닥 점(pts)으로 가는 시선이 장애물 다각형 변을 지나면 참(그 점은 가려 안 보임)"""
    hid = np.zeros(len(pts), bool)
    if not polys or not len(pts):
        return hid
    e0 = np.vstack([p for p in polys])
    e1 = np.vstack([np.roll(p, -1, 0) for p in polys])
    d = pts - cam
    f = e1 - e0
    den = d[:, None, 0] * f[None, :, 1] - d[:, None, 1] * f[None, :, 0]
    w = e0[None] - cam
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (w[..., 0] * f[None, :, 1] - w[..., 1] * f[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    return ((t > 0) & (t < 1) & (u >= 0) & (u <= 1)).any(1)
    # ↑ 시선(cam→점, t는 0~1)과 변(u는 0~1)이 만나면 가림


def visible(dist, h=P['obstacle_height']):
    """센서별로 실제 감지되는 광선. h = 장애물 높이(광선마다 다르게 줄 수 있음)"""
    # [수정 2026-12-11] 이유: Gazebo 장면의 장애물은 높이가 제각각(0.30~0.50m)이라 정답 계산에서 높이를 따로 주려고
    li, cam = P['lidar'], P['camera']
    # 기울어진 라이다: 빛 높이가 바닥~장애물 높이 사이여야 맞음. 바로 뒤는 차체에 가림
    z = li['z'] - dist * np.sin(li['pitch']) * DIR[:, 0]
    ok = (SENSOR == 0) & (np.abs(ANG) < li['fov']) & (dist > li['range'][0]) & (dist < li['range'][1]) & (z > 0) & (z < h)
    # 카메라: 장애물 바닥이 화면에 들어오는 거리까지
    ok |= (SENSOR == 1) & (cam['x'] + dist * DIR[:, 0] < cam['floor'][1])
    ok |= (SENSOR == -1) & rear_seen(dist * -DIR[:, 0], dist * -DIR[:, 1])
    return ok | ((SENSOR >= 2) & (dist > P['ultrasonic_range'][0]) & (dist < P['ultrasonic_range'][1]))


# [추가 2026-12-13 사용자] 실제 인지 오류 흉내(학습 주행만, decide.rollout이 켬). Gazebo 재비교에서 본 인지 실수를 일부러 더 자주(사용자 결정):
#   hard2 실패 사진 비율 약 2%(장애물 0.9%, 차선 5cm 0.7%, 신호 0.4%) → 여기선 선 한 줄이 틀리는 시간 약 8%, 장애물 놓침 약 2.5%.
#   한 번 틀리면 잠깐 이어진다(실제 실수도 몇 장 연속). 정답 운전사는 진짜 상태를 보므로, 그물은 틀린 인지 속에서 바르게 가는 법을 배운다.
#   빼둔 것: 없는 초록불(헛보임)은 판단부가 한 장면만 보고 진짜와 가를 방법이 없어 인지·기억(memory._light 두 번 연속) 쪽에서 막는다
REAL_ERR = False
ERR = dict(lane_p=0.004, lane_dur=(0.3, 1.5), lane_shift=(0.05, 0.12), lane_drop=0.4,   # 선 한 줄: 걸음당 시작 확률, 이어지는 초, 밀림(m), 그중 아예 안 보임 비율
           obs_p=0.005, obs_dur=(0.2, 0.8),                                            # 장애물 새로 못 봄(기억한 점은 남음)
           light_p=0.3, light_extra=(0.3, 1.5),                                        # 신호 바뀜을 더 늦게 앎(확률, 더 늦는 초)
           conf_sd=0.2, conf_rand=0.1)                                                 # 차선 신뢰도 흔들기(잡음 표준편차, 아예 무작위 값 비율)


class FakePerception:
    def __init__(self, track, rng, noise=True):
        self.tr, self.rng, self.k = track, rng, float(noise)
        self.mem = np.zeros((0, 3))      # 본 장애물 점: 월드 x, y, 본 시각
        self.lmem = np.zeros((0, 4))     # 본 선·정지선 점: 월드 x, y, 채널(1 왼쪽 실선, 2 점선, 3 오른쪽 실선, 4 정지선), 본 시각
        self.stop = None                 # 화면에서 사라진 정지선 추적: [다음 정지선 거리, 오차]
        self.light = [NONE, NONE, 0.0]   # 내보내는 값, 바뀔 값, 바뀔 시각
        self.clutter, self.walker = make_clutter(track, rng) if noise else ([], None)   # 차선 밖 물체(판단부는 무시해야 함)
        self.err, self.bursts = bool(noise) and REAL_ERR, {}
        self.lamps = {}
        if self.err:
            # [추가 2026-12-13 사용자] 신호등 자리: 촬영 장면(scene.py)과 같은 무작위 규칙. 정지선 뒤 1.2~2.0m 도로 위, 높이 0.70~1.05m,
            #   크기 1.0~2.15배, 불 순서 좌우 뒤집기 50%. 켜진 등이 카메라 화면 안일 때만 신호를 안다(Gazebo에서 빨강을 정지선 2m 앞에서야 봄,
            #   docs/mission1/추적/신호_2m앞에서봄/)
            for st in track.stops:
                if st.kind == 'light':
                    back, z, size, flip = rng.uniform(1.2, 2.0), rng.uniform(.70, 1.05), rng.uniform(1.0, 2.15), rng.random() < .5
                    (p, h) = track.xy(st.s + back, 0.0)
                    nor = np.array([-np.sin(h), np.cos(h)])          # 다가오는 차에서 볼 때 왼쪽
                    self.lamps[st.s] = {c: (p + nor * y * size * (-1 if flip else 1), z) for c, y in ((RED, .11), (GREEN, -.11))}

    # ■ 역할: 켜진 등(색 c)이 전방 카메라 화면 안인가. 등 중심이 화각(가로·세로) 안, 등 반지름만큼 여유
    def lamp_seen(self, state, nxt_d, c):
        if not self.lamps:
            return True
        (s0,), _ = self.tr.project(state.to_world([[FRONT, 0.0]]))
        key = min(self.lamps, key=lambda q: abs((q - s0) % self.tr.length - nxt_d))   # 남은 거리가 맞는 정지선
        if c not in self.lamps[key]:
            return True
        (x, y), z = state.to_body(self.lamps[key][c][0][None])[0], self.lamps[key][c][1]
        cam = P['camera']
        cy, sy, cp, sp = np.cos(cam['yaw']), np.sin(cam['yaw']), np.cos(cam['pitch']), np.sin(cam['pitch'])
        fwd, left, up = cy * (x - cam['x']) + sy * y, cy * y - sy * (x - cam['x']), z - cam['z']
        depth, v = fwd * cp - up * sp, up * cp + fwd * sp            # 카메라는 pitch만큼 아래를 본다
        r = .04                                                      # 등 반지름 쯤(m) [추정]
        th, tv = np.tan(cam['hfov'] / 2), np.tan(cam['hfov'] / 2) * 9 / 16
        return depth > 0 and abs(left) + r < depth * th and abs(v) + r < depth * tv

    # ■ 역할: 이어지는 인지 실수. 진행 중이면 그 값, 아니면 확률 p로 새로 시작(dur초 동안 make()의 값), 없으면 None
    def burst(self, key, t, p, dur, make):
        e = self.bursts.get(key)
        if e is not None and t < e[0]:
            return e[1]
        self.bursts.pop(key, None)
        if self.err and self.rng.random() < p:
            self.bursts[key] = (t + self.rng.uniform(*dur), make())
            return self.bursts[key][1]
        return None

    # ■ 역할: 감독관 위치(월드 다각형). 차와 같이 움직이며 앞뒤 위치가 천천히 바뀐다. 다른 도로 구간과 겹치면 None
    def walker_poly(self, state):
        w, c = self.walker, P['clutter']
        if w is None:
            return None
        w['ahead'] = float(np.clip(w['ahead'] + self.rng.normal(0, .05), *c['walker_ahead']))
        s = self.tr.project([[state.x, state.y]])[0][0] + w['ahead']
        if 'edge' in w:
            # [추가 2026-12-13 사용자: 확 꺾기 단계부터] 다리 두 개(반지름 6cm, 좌우 18cm, 걸음에 따라 앞뒤 번갈아).
            #   인지 격자가 사람을 다리 두 점으로 칠하는 것에 맞춤. edge = 오른쪽 실선 바깥 가장자리 → 안쪽 다리 가장자리(m)
            w['phase'] += .5
            d0 = self.tr.lane_pitch + LINE_HALF + w['edge'] + LEG_R           # 안쪽 다리 중심(중앙선에서 오른쪽으로)
            legs = []
            for dd, sgn in ((d0, 1), (d0 + LEG_GAP, -1)):
                q, _ = self.tr.xy(s + sgn * .12 * np.sin(w['phase']), -dd)
                legs.append(q + LEG_R * np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)])
            poly = np.vstack(legs)
            return legs if (np.abs(self.tr.project(poly)[1]) > self.tr.lane_pitch + LINE_HALF).all() else None
        p, _ = self.tr.xy(s, -(self.tr.lane_pitch + w['gap']))
        poly = p + .2 * np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)]
        return poly if (np.abs(self.tr.project(poly)[1]) > self.tr.lane_pitch + .1).all() else None

    def obstacle_points(self, state):
        wp = self.walker_poly(state)
        extra = self.clutter + ([] if wp is None else wp if isinstance(wp, list) else [wp])   # 다리 두 개면 목록
        polys = [state.to_body(p) for p in [o.poly for o in self.tr.obstacles] + extra]
        polys = [p for p in polys if np.hypot(*p.mean(0)) < 6.0]
        if not polys:
            return np.zeros((0, 2))
        dist = raycast(polys)
        near = np.isfinite(dist)
        dist = np.where(near, dist, 99.0)
        ok = near & visible(dist)
        # 초음파는 원뿔 안에서 가장 가까운 거리 하나만 알고, 방향은 가운데로 본다
        ang, use = ANG.copy(), ok & (SENSOR < 2)
        for k, (_, _, h) in enumerate(P['ultrasonic']):
            i = np.flatnonzero((SENSOR == 2 + k) & ok)
            if len(i):
                j = i[dist[i].argmin()]
                use[j], ang[j] = True, h
        sd = np.where(SENSOR == 0, P['lidar']['noise'], np.where(np.abs(SENSOR) == 1, P['camera_noise'], P['ultrasonic_noise']))
        d = dist + self.k * self.rng.normal(size=len(dist)) * sd
        return filter_hits((ORG + d[:, None] * np.c_[np.cos(ang), np.sin(ang)])[use], polys)
        # ↑ [추가 2026-12-13 사용자] 인지 정답과 같은 규칙: 점 1개만 닿은 물체, 차체에서 2m 넘게 떨어진 작은 물체는 뺀다(bev.filter_hits)

    def occupancy(self, state, t):
        pts = state.to_world(self.obstacle_points(state))
        if self.burst('obs', t, ERR['obs_p'], ERR['obs_dur'], lambda: True):
            pts = pts[:0]                                    # 실제 인지 오류: 이번에 본 장애물을 놓침
        self.mem = np.vstack([self.mem[self.mem[:, 2] > t - P['memory']], np.c_[pts, np.full(len(pts), t)]])
        g = np.zeros(GRID_SHAPE, np.float32)
        p = state.to_body(self.mem[:, :2])
        i = np.floor((p - [GRID_X[0], GRID_Y[0]]) / CELL).astype(int)
        i = i[((i >= 0) & (i < GRID_SHAPE)).all(1)]
        g[i[:, 0], i[:, 1]] = 1.0
        if self.k:
            r = self.rng.random(GRID_SHAPE)
            g[(g > 0) & (r < P['grid_miss'])] = 0.0
            g[r > 1 - P['grid_false']] = 1.0
        return g

    def lanes(self, out, state):
        tr, n, cam = self.tr, P['lane_noise'], P['camera']
        s0 = tr.project([[state.x, state.y]])[0][0]
        idx = (int(s0 / tr.ds) + np.arange(0, int(7.0 / tr.ds))) % len(tr.center)
        cy, sy = np.cos(cam['yaw']), np.sin(cam['yaw'])
        for k, d in enumerate((tr.lane_pitch, 0.0, -tr.lane_pitch)):
            p = state.to_body(tr.center[idx] + d * tr.nor[idx])
            x, y = p[:, 0], p[:, 1]
            hit = (x[:-1, None] <= LANE_X) & (x[1:, None] > LANE_X)     # 차 앞으로 처음 지나는 곳
            i = hit.argmax(0)
            f = (LANE_X - x[i]) / np.where(hit.any(0), x[i + 1] - x[i], 1.0)
            ly = y[i] + f * (y[i + 1] - y[i])
            # 카메라가 왼쪽으로 yaw만큼 돌아가 있어 좌우로 보이는 폭이 다르다
            fwd, left = cy * (LANE_X - cam['x']) + sy * ly, cy * ly - sy * (LANE_X - cam['x'])
            depth = fwd * np.cos(cam['pitch']) + cam['z'] * np.sin(cam['pitch'])
            vis = hit.any(0) & (np.abs(left) < depth * np.tan(cam['hfov'] / 2))
            if self.k:
                ly = ly + self.rng.normal(0, n['line']) + self.rng.normal(0, n['point'], len(ly))
                vis &= (self.rng.random(len(ly)) > n['drop_point']) & (self.rng.random() > n['drop_line'])
            out.lane_vis[k], out.lane_y[k] = vis, np.where(vis, ly, 0.0)
            out.lane_type[k] = float((k == 1) != (self.k > 0 and self.rng.random() < n['type_error']))

    def stopline(self, out, nxt, t, state=None):
        """nxt = (정지선까지 거리, 신호) 또는 None"""
        near, far = (v - FRONT for v in P['camera']['floor'])
        true_light = NONE
        if nxt and nxt[0] < far:
            d = nxt[0]
            if d >= near or self.stop is None:
                # 화면에 보이는 동안은 매번 새로 측정. 사라진 뒤(d < near)는 마지막 오차에 이동 거리 오차를 더한다
                err = self.k * self.rng.normal(0, P['stop_noise'])
                drift = self.k * self.rng.normal(0, P['stop_drift'])
                self.stop = (err, drift)
            out.stopline_exists = 1
            out.stopline_dist = d + self.stop[0] + self.stop[1] * max(0.0, near - d)
            if d < P['light_range']:
                true_light = nxt[1]
                if d > 1.0 and not self.lamp_seen(state, d, true_light):
                    # shortcut: 1m 안(정지선 앞에 선 자리)은 화면 밖이어도 보인다고 친다. 무작위 배치의 10%는 선 자리에서 등이 화면 위로 벗어나
                    #   초록을 영영 못 봐 멈춰 버림. 실차에서도 같은 위험이 있으니 대회장 신호등을 재면 카메라 각도와 함께 다시 볼 것
                    true_light = self.light[1]                   # 등이 화면 밖: 아직 몰랐으면 없음, 본 적 있으면 그대로(Gazebo 기억 모듈처럼)
        else:
            self.stop = None
        if true_light != self.light[1]:
            late = self.rng.uniform(*ERR['light_extra']) if self.err and self.rng.random() < ERR['light_p'] else 0.0
            self.light[1:] = [true_light, t + self.k * self.rng.uniform(*P['light_delay']) + late]
        if t >= self.light[2]:
            self.light[0] = self.light[1]
        out.light_state = int(self.light[0])

    def rear_lane(self, out, state):
        """후방 카메라: 차 뒤 0.75m에서 가장 가까운 차로 중심과 차의 위치·방향 차이"""
        tr, n, back = self.tr, P['rear_lane_noise'], 0.75
        (s,), (d,) = tr.project(state.to_world([[-back, 0.0]]))
        _, h = tr.xy(s)
        off = min((d - tr.lane_d(k) for k in (0, 1)), key=abs)
        # 양옆 선(차로 폭의 절반) 중 하나라도 화면에 들어와야 안다
        half = tr.lane_pitch / 2
        if not rear_seen(1.15 + P['rear_camera']['x'], half - abs(off)):
            return
        head = (state.yaw - h + np.pi) % (2 * np.pi) - np.pi
        out.rear_lane[:] = 1, off + self.k * self.rng.normal(0, n['offset']), head + self.k * self.rng.normal(0, n['heading'])

    # ■ 역할: [추가 2026-12-12 밤, 격자 형식] 카메라에 보이는 선·정지선 점을 잡음과 함께 만들고 3초 기억한다(장애물 기억과 같은 방식).
    #   그래서 카메라가 못 보는 차 옆(앞 1.15m ~ 뒤 0.35m)에도 지나온 선이 남는다. 장애물 뒤에 가린 선은 안 보인다
    #   (예전 가짜 인지에는 가림이 없어 Gazebo 정답과 달랐음). 결과는 self.src(채널별 칸 번호, mission1/bev.py)
    def bev(self, state, t):
        tr, n, cam, rc = self.tr, P['lane_noise'], P['camera'], P['rear_camera']
        s0 = tr.project([[state.x, state.y]])[0][0]
        idx = (int(s0 / tr.ds) + np.arange(-int(2.0 / tr.ds), int(5.0 / tr.ds))) % len(tr.center)
        c, nr = tr.center[idx], tr.nor[idx]
        c, nr = np.vstack([c, (c[:-1] + c[1:]) / 2]), np.vstack([nr, (nr[:-1] + nr[1:]) / 2])
        # ↑ 차 뒤 2m ~ 앞 5m의 도로 중심선. 점 사이(5cm)에 가운데 점을 더해 2.5cm 간격으로
        polys = [state.to_body(p) for p in [o.poly for o in tr.obstacles] + self.clutter]
        seen = []
        lr = (3, 1) if self.k and self.rng.random() < n['type_error'] else (1, 3)
        # ↑ 가끔(type_error) 왼쪽·오른쪽 실선을 뒤바꿔 칠한다: 인지부가 실선 하나만 볼 때 헷갈리는 실수 흉내
        for j, (ch, d) in enumerate(((lr[0], tr.lane_pitch), (2, 0.0), (lr[1], -tr.lane_pitch))):
            if self.k and self.rng.random() < n['drop_line']:
                continue
            e = self.burst(('lane', j), t, ERR['lane_p'], ERR['lane_dur'],
                           lambda: 'drop' if self.rng.random() < ERR['lane_drop'] else self.rng.choice([-1, 1]) * self.rng.uniform(*ERR['lane_shift']))
            if e == 'drop':
                continue                                     # 실제 인지 오류: 선 한 줄을 잠깐 못 봄
            off = d + (e or 0.0) + self.k * (self.rng.normal(0, n['line']) + self.rng.normal(0, n['point'] / 2, len(c)))
            # ↑ e = 실제 인지 오류: 선 한 줄이 5~12cm 통째로 밀림
            # ↑ 선마다 이번 걸음 오차(통째로 밀림) + 점마다 작은 오차
            seen.append((ch, c + off[:, None] * nr if np.ndim(off) else c + off * nr))
        for st in tr.stops:
            if abs((st.s - s0 + tr.length / 2) % tr.length - tr.length / 2) < 5.0:
                (p0, h), dd = tr.xy(st.s), np.arange(-tr.lane_pitch, tr.lane_pitch, 0.02)
                e = self.k * self.rng.normal(0, P['stop_noise'])
                seen.append((4, p0 + np.c_[np.cos(h), np.sin(h)] * e + dd[:, None] * np.c_[-np.sin(h), np.cos(h)]))
                # ↑ 정지선: 도로 폭 전체를 가로지르는 선(앞뒤 오차 stop_noise)
        add = []
        for ch, w in seen:
            b = state.to_body(w)
            x, y = b[:, 0], b[:, 1]
            cy_, sy_ = np.cos(cam['yaw']), np.sin(cam['yaw'])
            fwd, left = cy_ * (x - cam['x']) + sy_ * y, cy_ * y - sy_ * (x - cam['x'])
            depth = fwd * np.cos(cam['pitch']) + cam['z'] * np.sin(cam['pitch'])
            front = (x >= cam['floor'][0]) & (x <= cam['floor'][1]) & (np.abs(left) < depth * np.tan(cam['hfov'] / 2))
            if ch == 4:                                      # [바꿈 2026-12-14 사용자] 차선(1~3)은 장애물에 가려도 그림(인지가 보이는 선으로 가려진 선을 예측), 정지선만 가림
                front &= ~behind(np.array([cam['x'], 0.0]), b, polys)
            rear = rear_seen(rc['x'] - x, y) & ~behind(np.array([rc['x'], 0.0]), b, polys)
            # ↑ 전방 카메라(바닥이 보이는 거리·화각 안, 정지선은 장애물에 안 가림) 또는 후방 카메라에 보이는 점만
            ok = front | rear
            if self.k:
                ok &= self.rng.random(len(b)) > n['drop_point']
            add.append(np.c_[w[ok], np.full(ok.sum(), ch), np.full(ok.sum(), t)])
        self.lmem = np.vstack([self.lmem[self.lmem[:, 3] > t - P['memory']]] + add)
        b = state.to_body(self.lmem[:, :2])
        pts = state.to_body(self.mem[:, :2])
        if self.k:
            pts = pts[self.rng.random(len(pts)) > P['grid_miss']]
            m = self.rng.poisson(P['grid_false'] * GRID_SHAPE[0] * GRID_SHAPE[1])
            pts = np.vstack([pts, np.c_[self.rng.uniform(*BEV_X, m), self.rng.uniform(*BEV_Y, m)]])
            # ↑ 장애물 놓침·헛보임(5cm 칸 기준 비율을 같은 넓이로)
        self.src = dict(obs=cells(pts), **{k: cells(b[self.lmem[:, 2] == i]) for i, k in ((1, 'left'), (2, 'dash'), (3, 'right'), (4, 'stop'))})

    def observe(self, state, nxt, t):
        out = PerceptionOutput()
        self.lanes(out, state)
        self.rear_lane(out, state)
        self.stopline(out, nxt, t, state)
        out.occ_grid = self.occupancy(state, t)
        self.bev(state, t)
        out.conf[:] = [out.lane_vis.mean(), out.stopline_exists, out.light_state != NONE, 1.0]
        if self.err:                                          # 신뢰도 흔들기: 판단부가 차선 신뢰도 숫자에 덜 기대게(추적: r17 배치 A에서 지우면 10→3/10)
            out.conf[0] = self.rng.uniform(0, 1) if self.rng.random() < ERR['conf_rand'] else np.clip(out.conf[0] + self.rng.normal(0, ERR['conf_sd']), 0, 1)
        return out


# ■ 역할: 차선 밖 물체(벽·기둥·가구 흉내 상자)와 감독관 설정을 만든다. 상자는 모든 꼭짓점이 바깥 실선에서
#   0.2m 넘게 떨어진 것만 남긴다(급커브 안쪽에서 다른 도로 구간을 덮지 않게).
LEG_R, LEG_GAP, LINE_HALF = .06, .18, .025                    # 감독관 다리 반지름, 두 다리 중심 좌우 간격, 실선 반폭(m). 다리 크기는 추정값
NEAR_OBS = 0.0                                               # 장애물 옆 차선 밖 물체 확률(학습 주행 일부만)


def make_clutter(tr, rng):
    c = P['clutter']
    k = float(os.environ.get('CLUTTER', '1'))                # 차선 밖 물체 양(0~1). 판단부 학습을 적게→많게 늘리려고(2026-12-12)
    polys = []
    for _ in range(rng.poisson(k * tr.length / c['every'])):
        s, side = rng.uniform(0, tr.length), rng.choice([-1, 1])
        p, h = tr.xy(s, side * (tr.lane_pitch + rng.uniform(*c['gap'])))
        a, b = rng.uniform(*c['size'], 2) / 2
        yaw = h + rng.uniform(-.5, .5)
        box = p + np.array([[a, b], [-a, b], [-a, -b], [a, -b]]) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        if (np.abs(tr.project(box)[1]) > tr.lane_pitch + .2).all():
            polys.append(box)
    # [추가 2026-12-12] 장애물 차 바로 옆(앞뒤 1.5m 안) 차선 밖에 물체를 더 둔다. 근접 실패 30개 중 26개가 차선 밖 물체를 넣었을 때만
    #   생겼고(물체 없으면 같은 맵 완주) 그때 가장 가까운 물체가 1.5~2.5m 안에 있었다 → 이런 자리를 많이 보여 준다(사용자 방침:
    #   원인 요소가 많은 맵 추가). NEAR_OBS = 장애물마다 붙일 확률. 학습 주행 일부에서만 켠다(decide.rollout)
    for o in tr.obstacles:
        if rng.random() < NEAR_OBS * k:
            for _ in range(rng.integers(1, 3)):
                s, side = o.s + rng.uniform(-1.5, 1.5), rng.choice([-1, 1])
                p, h = tr.xy(s, side * (tr.lane_pitch + rng.uniform(.25, 1.0)))
                a, b = rng.uniform(*c['size'], 2) / 2
                yaw = h + rng.uniform(-.5, .5)
                box = p + np.array([[a, b], [-a, b], [-a, -b], [a, -b]]) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
                if (np.abs(tr.project(box)[1]) > tr.lane_pitch + .2).all():
                    polys.append(box)
    walker = dict(ahead=rng.uniform(*c['walker_ahead']), gap=rng.uniform(*c['walker_gap'])) if rng.random() < c['walker'] else None
    # ↑ [수정 2026-12-13 사용자: 감독관은 단계식에서도 차를 따라다녀야 함] 감독관 비율은 물체 양(k)과 상관없이 c['walker'].
    #   k=1이면 전과 같다(같은 난수, 같은 비교)
    if walker and os.environ.get('WALKER2') == '1':
        # [추가 2026-12-13 사용자] 다리 두 개 감독관. 절반은 실선 바로 밖(0~10cm), 절반은 10~90cm. 차선 밖 상자 배치는 그대로(이 뒤 난수 순서는 바뀜)
        r2 = np.random.default_rng([int(rng.integers(1 << 30)), 41])
        walker.update(edge=float(r2.uniform(0, .10) if r2.random() < .5 else r2.uniform(.10, .90)), phase=float(r2.uniform(0, 6.3)))
    if os.environ.get('WALKER2') == '1':
        polys += hugging_clutter(tr, np.random.default_rng([int(rng.integers(1 << 30)), 43]), k)
    return polys, walker


# ■ 역할: [추가 2026-12-13 사용자] 좌우 실선 밖에 붙어 선 사람(다리 두 개)·기둥. 실선 밖이면 어느 쪽이든 무시하도록(오른쪽 감독관만 있으면
#   '오른쪽만 무시'로 배울 수 있음). 트랙 8m마다 평균 1개, 절반은 실선 바로 밖 1~10cm·절반 10~100cm. 사진 촬영(scene.add_people)과 같은 방식
def hugging_clutter(tr, rng, k=1.0):
    out = []
    ring = lambda c, r, n=8: c + r * np.c_[np.cos(np.arange(n) * 2 * np.pi / n), np.sin(np.arange(n) * 2 * np.pi / n)]
    for _ in range(rng.poisson(k * tr.length / 8.0)):
        s, side = rng.uniform(0, tr.length), rng.choice([-1, 1])
        edge = rng.uniform(.01, .10) if rng.random() < .5 else rng.uniform(.10, 1.0)
        if rng.random() < .5:                                                # 사람: 길 방향으로 서서 다리가 좌우로 나란히
            c0, _ = tr.xy(s, side * (tr.lane_pitch + LINE_HALF + edge + LEG_R))
            c1, _ = tr.xy(s + rng.uniform(-.1, .1), side * (tr.lane_pitch + LINE_HALF + edge + LEG_R + LEG_GAP))
            parts = [ring(c0, LEG_R), ring(c1, LEG_R)]
        else:                                                                # 기둥: 둥근 것·네모난 것, 반지름(반변) 4~30cm
            r = rng.uniform(.04, .30)
            c0, h = tr.xy(s, side * (tr.lane_pitch + LINE_HALF + edge + r * 1.42))
            parts = [ring(c0, r, 12)] if rng.random() < .5 else [ring(c0, r * 1.414, 4)]
        if all((np.abs(tr.project(q)[1]) > tr.lane_pitch + LINE_HALF).all() for q in parts):
            out += parts
    return out
