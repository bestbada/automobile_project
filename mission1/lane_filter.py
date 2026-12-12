"""차선 밖 칸 거르개(2026-12-12 사용자 결정): 인지부가 본 차선으로 도로 바깥 실선보다 바깥에 있는 장애물 칸을 지운다.
판단 그물은 그대로 두고 그 앞에 끼운다. 정답 지도는 쓰지 않는다(실차와 같은 조건).
■ 원칙: 애매하면 지우지 않는다(못 지우면 그물이 판단, 잘못 지우면 충돌).
■ 순서
  1. 앞쪽 거리(LANE_X 10곳)마다, 보이는 선(왼쪽 실선·가운데 점선·오른쪽 실선 아무거나)으로 '가운데 점선 자리'를 구한다.
     세 선은 늘 PITCH 간격으로 나란하다 → 선 하나만 보여도 나머지 자리를 안다(가려진 실선 채우기).
     간격은 선 방향에 직각으로 잰다: 차가 도로와 비스듬하면 같은 앞쪽 거리에서 잰 좌우 간격은 PITCH/cos(각)로 커 보인다.
  2. 간격 확인: 한 거리에서 선이 둘 이상 보이면 각자 가리키는 점선 자리가 SPREAD 안에서 맞아야 한다(점선을 실선 자리에 넣은 실수 등).
  3. 기억 확인: 점선 자리는 0.1초에 몇 cm밖에 안 움직인다. 직전 값과 JUMP 넘게 다르면 선 자리 뒤바뀜으로 보고 거르지 않는다.
     (3번 연속이면 새 값을 믿는다: 처음 기억이 틀렸을 때 계속 막히지 않게)
  4. 보이는 거리 사이는 GAP 이하만 잇는다. 차 옆(앞 1.2m보다 가까운 곳)은 후방 차선이 보일 때만 후방~앞 첫 점을 잇는다.
  5. 경계가 있는 곳에서만, 바깥 실선 중심에서 MARGIN 넘게 바깥인 칸을 지운다."""
import warnings

import numpy as np

from common.config import load
from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y, LANE_X

PITCH = load('maps/track.yaml')['road']['lane_pitch']
# ↑ 이웃한 선 중심 사이 거리 0.86m(트랙 실측). 바깥 실선 사이 = 2배
MARGIN = 0.15
# ↑ 실선 중심에서 이만큼 넘게 바깥인 칸만 지운다. 인지 차선 오차(약 6cm) + 차체가 바퀴보다 튀어나온 폭(약 6cm) + 여유.
#   사용자 2026-12-12: 일단 15cm, 인지 학습3 끝나면 실제 흔들림 보고 다시 정함
SPREAD = 0.15
# ↑ 간격 확인: 선들이 가리키는 점선 자리가 이보다 더 다르면 그 거리는 거르지 않는다(사용자 2026-12-12: 일단 15cm)
JUMP, JUMP_N = 0.35, 3
# ↑ 기억 확인: 점선 자리가 0.1초 사이 35cm 넘게 뛰면 의심(선 자리 뒤바뀜은 약 86cm 뜀). 3번 연속이면 새 값을 믿음
GAP = 0.6
# ↑ 보이는 점 사이 빈 곳이 이보다 길면 잇지 않는다(급커브에서 직선으로 이으면 실제 선과 어긋나서)
REAR_X = -0.75
# ↑ 후방 차선 값이 재는 곳: 뒷바퀴 축에서 뒤로 0.75m
CX = GRID_X[0] + (np.arange(GRID_SHAPE[0]) + .5) * CELL
# ↑ 격자 각 줄(앞뒤 방향)의 가운데 x(m)
CY = GRID_Y[0] + (np.arange(GRID_SHAPE[1]) + .5) * CELL
# ↑ 격자 각 칸(좌우 방향)의 가운데 y(m)


# ■ 역할: 앞쪽 거리 10곳마다 '가운데 점선 자리'(y)와 도로 방향 기울기(dy/dx)를 구한다. 모르면 NaN
def center_line(lane_y, lane_vis):
    vis = lane_vis > 0
    slope = np.full(10, np.nan)
    for k in range(3):
        v = np.flatnonzero(vis[k])
        if len(v) >= 2:
            s = np.interp(LANE_X, LANE_X[v][1:] / 2 + LANE_X[v][:-1] / 2, np.diff(lane_y[k][v]) / np.diff(LANE_X[v]))
            # ↑ 이 선의 보이는 점끼리 기울기를 구해 10곳에 채운다
            slope = np.where(np.isnan(slope), s, slope)
            # ↑ 먼저 구한 선의 기울기를 쓰고, 없으면 이 선 값으로(세 선은 나란해서 아무 선이나 같다)
    sec = np.sqrt(1 + np.nan_to_num(slope) ** 2)
    # ↑ 1/cos(각). 같은 앞쪽 거리에서 잰 좌우 간격 = 직각 간격 × 이 값
    c = (lane_y - np.array([[1.0], [0.0], [-1.0]]) * PITCH * sec)
    # ↑ 선마다 '가운데 점선 자리'로 옮긴다: 왼쪽 실선 − 간격, 점선 그대로, 오른쪽 실선 + 간격
    c = np.where(vis, c, np.nan)
    n = vis.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        # ↑ 선이 하나도 안 보이는 거리는 NaN 평균 경고가 나는데, 그 거리는 아래에서 '모름'으로 처리하므로 경고를 끈다
        mid = np.nanmean(c, 0)
        ok = (n > 0) & ((n < 2) | ((np.nanmax(c, 0) - np.nanmin(c, 0)) / sec < SPREAD))
    # ↑ 간격 확인: 선이 둘 이상 보이는데 서로 가리키는 자리가 다르면(직각 기준 SPREAD 초과) 그 거리는 모름
    return np.where(ok, mid, np.nan), np.nan_to_num(slope)


class LaneFilter:
    def __init__(self):
        self.last, self.odd = None, 0
        # ↑ 기억: 직전 점선 자리(10곳), 연속으로 '튀었다'고 본 횟수

    def __call__(self, p):
        """p = PerceptionOutput. 돌려주는 것: (거른 격자, 지운 칸 수)"""
        c, slope = center_line(p.lane_y, p.lane_vis)
        both = ~np.isnan(c) & (~np.isnan(self.last) if self.last is not None else False)
        # ↑ 이번과 직전 둘 다 아는 거리
        if both.any() and np.median(np.abs(c[both] - self.last[both])) > JUMP:
            self.odd += 1
            # ↑ 직전과 크게 다름 = 선 자리 뒤바뀜 의심
            if self.odd < JUMP_N:
                return p.occ_grid, 0
                # ↑ 이번엔 거르지 않는다(기억은 그대로 둠)
        self.odd = 0
        if not np.all(np.isnan(c)):
            self.last = c
        # 앞쪽 거리 사이를 잇는다: 보이는 두 거리 사이가 GAP 이하일 때만
        xs, cs, ss = [], [], []
        v = np.flatnonzero(~np.isnan(c))
        for a, b in zip(v[:-1], v[1:]):
            if LANE_X[b] - LANE_X[a] <= GAP + 1e-6:
                xs += [LANE_X[a], LANE_X[b]]
                cs += [c[a], c[b]]
                ss += [slope[a], slope[b]]
        if len(v):
            xs += [LANE_X[v[0]], LANE_X[v[-1]]]
            cs += [c[v[0]], c[v[-1]]]
            ss += [slope[v[0]], slope[v[-1]]]
            # ↑ 혼자 보이는 점도 그 자리 ±GAP/2만큼은 쓴다(아래 거리 판정에서)
        # 차 옆: 후방 차선이 보이면 뒤 0.75m의 점선 자리를 구해 앞 첫 점과 잇는다
        near = None
        if p.rear_lane[0] > 0 and len(v) and LANE_X[v[0]] - REAR_X <= 2.5:
            off, head = float(p.rear_lane[1]), float(p.rear_lane[2])
            # ↑ 차 뒤 0.75m 지점이 가까운 차로 중심에서 off만큼 왼쪽, 차가 도로보다 head만큼 왼쪽으로 틀어짐
            s = np.tan(-head)
            # ↑ 차 기준으로 본 도로 방향 기울기
            back = c[v[0]] - s * (LANE_X[v[0]] - REAR_X)
            # ↑ 앞 첫 점의 점선 자리를 도로 방향으로 뒤 0.75m까지 옮긴 값(어느 차로인지 고르는 기준)
            cand = np.array([-off + PITCH / 2, -off - PITCH / 2]) * np.sqrt(1 + s * s)
            # ↑ 후방이 본 내 차로 중심(-off)의 왼쪽·오른쪽 선 = 점선 후보 둘(내가 오른쪽 차로면 왼쪽 것)
            rc = cand[np.argmin(np.abs(cand - back))]
            if abs(rc - back) < SPREAD:
                near = (rc, s)
                # ↑ 앞과 뒤가 서로 맞을 때만 쓴다
        g = p.occ_grid.copy()
        i = np.argwhere(g >= 0.5)
        if not len(i):
            return g, 0
        x, y = CX[i[:, 0]], CY[i[:, 1]]
        cx, sx = np.full(len(x), np.nan), np.zeros(len(x))
        if len(xs):
            xs, cs, ss = map(np.array, (xs, cs, ss))
            o = np.argsort(xs)
            xs, cs, ss = xs[o], cs[o], ss[o]
            ok = np.zeros(len(x), bool)
            for a in range(len(xs) - 1):
                if xs[a + 1] - xs[a] <= GAP + 1e-6:
                    ok |= (x >= xs[a]) & (x <= xs[a + 1])
            ok |= (np.abs(x[:, None] - xs[None]) <= GAP / 2).any(1)
            # ↑ 경계가 있는 칸: 이어진 구간 안이거나 보이는 점에서 GAP/2 안
            cx = np.where(ok, np.interp(x, xs, cs), np.nan)
            sx = np.interp(x, xs, ss)
        if near is not None:
            m = (x < LANE_X[v[0]]) & np.isnan(cx)
            first = c[v[0]]
            t = np.clip((x[m] - REAR_X) / (LANE_X[v[0]] - REAR_X), None, 1.0)
            cx[m] = near[0] + t * (first - near[0])
            # ↑ 뒤 0.75m의 점선 자리와 앞 첫 점 사이를 곧게 잇는다(뒤 0.75m보다 더 뒤는 같은 기울기로 늘림)
            sx[m] = near[1]
        half = (PITCH + MARGIN) * np.sqrt(1 + sx ** 2)
        # ↑ 점선에서 바깥 실선까지 + 여유, 비스듬한 만큼 늘림
        out = ~np.isnan(cx) & (np.abs(y - cx) > half)
        # ↑ 점선 자리에서 (간격 + 여유)보다 먼 칸 = 바깥 실선 밖. 경계를 모르는 칸(NaN)은 남긴다
        g[i[out, 0], i[out, 1]] = 0.0
        return g, int(out.sum())
