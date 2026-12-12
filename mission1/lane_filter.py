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


OUTLIER = 0.064 + 0.06
# ↑ 튀는 점 기준(m, 선에 직각): 가장 급한 선(반지름 약 0.74m)이 0.6m 사이에서 직선과 벌어지는 폭 6.4cm + 인지 잡음 약 6cm.
#   이보다 더 벗어난 점만 버린다(고정 기울기 기준이면 진짜 급커브 점을 버리게 되므로)
OUTLIER_END = 0.12 + 0.06
# ↑ 끝점은 안쪽 두 점으로 늘려 본 자리와 비교한다. 늘린 직선과 급커브의 차이(0.74m 반지름, 0.3·0.6m 거리) 약 12cm + 잡음


# ■ 역할: 한 선의 보이는 점들 중 튀는 점을 지운다(2026-12-12 사용자 제안). 양옆 점으로 짐작한 자리에서 가장 많이 벗어난 점부터 하나씩
def drop_outliers(y, vis):
    vis = vis.copy()
    while vis.sum() >= 3:
        v = np.flatnonzero(vis)
        x = LANE_X[v]
        worst, bad = 0.0, -1
        for j in range(len(v)):
            if 0 < j < len(v) - 1:
                a, b, lim = j - 1, j + 1, OUTLIER
                # ↑ 가운데 점: 양옆 점을 이은 직선과 비교
            else:
                a, b, lim = (1, 2, OUTLIER_END) if j == 0 else (len(v) - 3, len(v) - 2, OUTLIER_END)
                # ↑ 끝점: 안쪽 두 점을 이은 직선을 늘려 비교
            k = (y[v[b]] - y[v[a]]) / (x[b] - x[a])
            e = abs(y[v[j]] - (y[v[a]] + k * (x[j] - x[a]))) / np.sqrt(1 + k * k)
            # ↑ 짐작한 자리에서 선에 직각으로 벗어난 거리
            if e > lim and e - lim > worst:
                worst, bad = e - lim, v[j]
        if bad < 0:
            break
        vis[bad] = False
        # ↑ 가장 심한 점 하나만 버리고 다시 본다(튀는 점 하나가 이웃 점까지 이상해 보이게 하므로)
    return vis


# ■ 역할: 앞쪽 거리 10곳마다 '가운데 점선 자리'(y)와 도로 방향 기울기(dy/dx)를 구한다. 모르면 NaN
def center_line(lane_y, lane_vis):
    vis = np.array([drop_outliers(lane_y[k], lane_vis[k] > 0) for k in range(3)])
    # ↑ [추가 2026-12-12 사용자] 튀는 점을 먼저 지운다: 반사광 등으로 한 점이 튀어 그 거리 전체를 버리는 일을 줄이려고
    # [수정 2026-12-12] 선마다 자기 기울기로, 점을 선에 직각(법선) 방향으로 옮겨 점선 자리를 구한다.
    #   전에는 다른 선의 기울기로 '같은 앞쪽 거리에서 옆으로' 옮겨서, 급커브에서 경계가 안쪽으로 들어와 장애물 모서리를 지웠다(맵 9052).
    #   커브에서는 안쪽·바깥 선의 기울기가 서로 달라 그 근사가 틀린다
    est = np.full((3, 10), np.nan)
    for k, d in enumerate((1.0, 0.0, -1.0)):
        # ↑ d: 이 선이 점선보다 몇 간격 왼쪽인가(왼쪽 실선 +1, 점선 0, 오른쪽 실선 -1)
        v = np.flatnonzero(vis[k])
        if len(v) < 2:
            continue
            # ↑ 점 하나로는 방향을 몰라 직각으로 옮길 수 없다
        x, y = LANE_X[v], lane_y[k][v]
        sk = np.gradient(y, x, edge_order=2 if len(v) >= 3 else 1)
        # ↑ 점마다 기울기(끝점도 세 점으로 정확히. 전에는 끝점에 옆 구간 평균을 써서 커브에서 틀렸다)
        n = np.sqrt(1 + sk ** 2)
        cx, cy = x + d * PITCH * sk / n, y - d * PITCH / n
        # ↑ 선에 직각으로 d × 간격만큼 옮긴 자리 = 점선 위의 점(앞쪽 거리 cx가 조금 달라진다)
        o = np.argsort(cx)
        cx, cy = cx[o], cy[o]
        inside = (LANE_X >= cx[0] - 1e-6) & (LANE_X <= cx[-1] + 1e-6)
        est[k] = np.where(inside, np.interp(LANE_X, cx, cy), np.nan)
        # ↑ 옮긴 점들을 다시 앞쪽 거리 10곳에 맞춘다(옮긴 점 범위 밖은 모름)
    n = (~np.isnan(est)).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        # ↑ 선이 하나도 없는 거리는 NaN 평균 경고가 나는데, 그 거리는 아래에서 '모름'으로 처리하므로 경고를 끈다
        mid = np.nanmean(est, 0)
        spread = np.nanmax(est, 0) - np.nanmin(est, 0)
    v = np.flatnonzero(n > 0)
    slope = np.zeros(10)
    if len(v) >= 2:
        slope[v] = np.gradient(mid[v], LANE_X[v], edge_order=2 if len(v) >= 3 else 1)
        # ↑ 점선 자리의 기울기(차 옆 잇기·경계 폭에 씀)
    sec = np.sqrt(1 + slope ** 2)
    ok = (n > 0) & ((n < 2) | (spread / sec < SPREAD))
    # ↑ 간격 확인: 선이 둘 이상인데 서로 가리키는 점선 자리가 직각 기준 SPREAD 넘게 다르면 그 거리는 모름
    return np.where(ok, mid, np.nan), slope


class LaneFilter:
    def __init__(self):
        self.last, self.odd = None, 0
        self.row_c, self.row_half = np.full(len(CX), np.nan), np.zeros(len(CX))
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
                self.row_c = np.full(len(CX), np.nan)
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
            sr, sf = np.tan(-head), slope[v[0]]
            # ↑ 차 기준으로 본 도로 방향 기울기: 뒤(후방 차선)와 앞(전방 첫 점)
            back = c[v[0]] - (sr + sf) / 2 * (LANE_X[v[0]] - REAR_X)
            # ↑ 앞 첫 점의 점선 자리를 뒤 0.75m까지 옮긴 값(어느 차로인지 고르는 기준).
            #   [수정 2026-12-12] 앞쪽 기울기만으로 곧게 옮기던 것을 앞뒤 기울기 평균으로: 휘는 정도가 일정한 커브에서 정확(사용자: 직선인지 곡선인지)
            cand = np.array([-off + PITCH / 2, -off - PITCH / 2]) * np.sqrt(1 + sr * sr)
            # ↑ 후방이 본 내 차로 중심(-off)의 왼쪽·오른쪽 선 = 점선 후보 둘(내가 오른쪽 차로면 왼쪽 것)
            rc = cand[np.argmin(np.abs(cand - back))]
            if abs(rc - back) < SPREAD:
                near = (rc, sr, c[v[0]], sf, LANE_X[v[0]])
                # ↑ 앞과 뒤가 서로 맞을 때만 쓴다: (뒤 자리, 뒤 기울기, 앞 자리, 앞 기울기, 앞 거리)
        # 격자 줄(앞뒤 거리 CX)마다 점선 자리 rc와 도로 기울기 rs를 정한다. 모르면 NaN
        # [수정 2026-12-12] 칠해진 칸마다 계산하던 것을 줄마다로 바꿈: 결과는 같고, 경계를 그림으로 띄워 확인하려고(self.row_c)
        rc, rs = np.full(len(CX), np.nan), np.zeros(len(CX))
        if len(xs):
            xs, cs, ss = map(np.array, (xs, cs, ss))
            o = np.argsort(xs)
            xs, cs, ss = xs[o], cs[o], ss[o]
            ok = np.zeros(len(CX), bool)
            for a in range(len(xs) - 1):
                if xs[a + 1] - xs[a] <= GAP + 1e-6:
                    ok |= (CX >= xs[a]) & (CX <= xs[a + 1])
            ok |= (np.abs(CX[:, None] - xs[None]) <= GAP / 2).any(1)
            # ↑ 경계가 있는 줄: 이어진 구간 안이거나 보이는 점에서 GAP/2 안
            rc = np.where(ok, np.interp(CX, xs, cs), np.nan)
            rs = np.interp(CX, xs, ss)
        if near is not None:
            y0, s0, y1, s1, x1 = near
            m = (CX < x1) & np.isnan(rc)
            h = x1 - REAR_X
            t = np.clip((CX[m] - REAR_X) / h, 0.0, 1.0)
            # [수정 2026-12-12] 직선 대신 양 끝의 자리와 방향을 모두 맞추는 곡선(3차 에르밋)으로 잇는다.
            #   직선으로 잇으면 반지름 2.2m 커브에서 2m 구간 가운데가 약 24cm 어긋나 앞뒤 확인에 걸려 차 옆을 못 걸렀다(맵 9006 등)
            h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
            rc[m] = h00 * y0 + h10 * h * s0 + h01 * y1 + h11 * h * s1
            rs[m] = ((6 * t**2 - 6 * t) * y0 + (3 * t**2 - 4 * t + 1) * h * s0 + (-6 * t**2 + 6 * t) * y1 + (3 * t**2 - 2 * t) * h * s1) / h
            # ↑ 곡선의 기울기(경계 폭을 비스듬한 만큼 늘리는 데 씀)
            back = CX[m] < REAR_X
            rc[m] = np.where(back, y0 + s0 * (CX[m] - REAR_X), rc[m])
            rs[m] = np.where(back, s0, rs[m])
            # ↑ 뒤 0.75m보다 더 뒤는 뒤쪽 방향으로 곧게 늘림
        half = (PITCH + MARGIN) * np.sqrt(1 + rs ** 2)
        # ↑ 점선에서 바깥 실선까지 + 여유, 비스듬한 만큼 늘림
        self.row_c, self.row_half = rc, half
        # ↑ 확인용으로 남긴다: 줄마다 점선 자리, 지우는 경계까지 거리(그림 그릴 때 씀)
        g = p.occ_grid.copy()
        i = np.argwhere(g >= 0.5)
        if not len(i):
            return g, 0
        cx = rc[i[:, 0]]
        out = ~np.isnan(cx) & (np.abs(CY[i[:, 1]] - cx) > half[i[:, 0]])
        # ↑ 점선 자리에서 (간격 + 여유)보다 먼 칸 = 바깥 실선 밖. 경계를 모르는 칸(NaN)은 남긴다
        g[i[out, 0], i[out, 1]] = 0.0
        return g, int(out.sum())
