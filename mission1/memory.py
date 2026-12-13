"""기억 장치: 사진 한 장만 보는 AI의 답에 '조금 전에 본 것'을 더한다.
- 장애물: 본 자리를 3초 동안 기억(옆·뒤로 지나간 차도 잊지 않게)
- 정지선: 화면 아래로 사라져도 움직인 거리를 빼서 남은 거리를 계속 계산
- 신호등: 정지선이 가까울 때만 쓰고, 두 번 연속 같은 색이어야 믿음
움직인 거리와 돈 각도는 제어기(common/controller.py)가 모터·조향 명령으로 추정한 값을 받는다."""
# [수정 2026-12-11] 이유: 처음에 '엔코더·IMU에서 받는다'고 적었는데, 대회 때는 둘 다 떼고 달린다
from dataclasses import replace
# ↑ 자료를 복사하면서 일부 값만 바꾸는 도구.

import cv2
# ↑ 격자에서 칸을 한 칸씩 넓히는 데 쓴다.
import numpy as np
# ↑ 수학 도구.

from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y, NONE, PerceptionOutput, VehicleState
# ↑ 격자 크기, '신호 없음' 값, AI 답 양식, 차 위치 양식.
from mission1.bev import BEV_CELL, BEV_X, BEV_Y, CHANNELS, cells
from mission1.fake_perception import FRONT, P
# ↑ 뒷바퀴 축에서 차 앞끝까지 거리, 센서 설정표.

NEAR = P['camera']['floor'][0] - FRONT + 0.3
HIDE = P['camera']['floor'][0] - FRONT + 0.1   # [추가 2026-12-13] 이보다 가까운 정지선은 화면 밖(보닛 아래). 인지 그물이 이 거리를 배운 적이 없다
# ↑ 차 앞끝에서 이 거리 안쪽의 정지선은 화면에서 사라질 수 있다(약 0.6m, 여유 30cm 포함).
LOST = 0.5
# ↑ 화면에 보여야 할 정지선이 이 시간(초) 동안 안 보이면 잘못 본 것으로 여기고 잊는다.


# ■ 역할: 격자에서 '장애물 있음' 칸들의 가운데 위치(차 기준, m)를 구한다.
def cells_to_points(grid):
    # ↑ grid=장애물 격자(칸마다 0~1).
    return (np.argwhere(grid > 0.5) + 0.5) * CELL + [GRID_X[0], GRID_Y[0]]
    # ↑ 0.5보다 큰 칸의 번호를 찾아 실제 거리(m)로 바꾼다.


# ■ 역할: 위의 반대. 위치들을 격자 칸에 표시한다.
def points_to_cells(p):
    # ↑ p=차 기준 위치들.
    g = np.zeros(GRID_SHAPE, np.float32)
    # ↑ 빈 격자를 만든다.
    i = np.floor((p - [GRID_X[0], GRID_Y[0]]) / CELL).astype(int)
    # ↑ 위치마다 몇 번째 칸인지 계산한다.
    i = i[((i >= 0) & (i < GRID_SHAPE)).all(1)]
    # ↑ 격자 밖은 버린다.
    g[i[:, 0], i[:, 1]] = 1.0
    # ↑ 해당 칸을 1로 표시한다.
    return g
    # ↑ 격자를 돌려준다.


# ■ 역할: 기억 장치 본체. 사진을 볼 때마다 update를 한 번씩 부른다.
class Memory:
    def __init__(self):
        # ↑ 처음 만들 때: 아무것도 기억하지 않는 상태로 시작한다.
        self.me = VehicleState()
        # ↑ 출발한 자리를 (0, 0)으로 했을 때 지금 내 위치.
        self.pts = np.zeros((0, 3))
        # ↑ 기억한 장애물 자리들: [x, y, 본 시각].
        self.prev = np.zeros((0, 2))
        # ↑ 바로 전 사진에서 본 장애물 자리들.
        self.stop = None
        # ↑ 기억한 정지선까지 남은 거리(없으면 None).
        self.seen_t = 0.0
        # ↑ 정지선을 마지막으로 눈으로 본 시각.
        self.light, self.last_raw = NONE, NONE
        self.bev_pts = np.zeros((0, 4))     # [추가 2026-12-13 격자 형식] 본 격자 칸: 월드 x, y, 채널 번호(CHANNELS 순서), 본 시각
        self.hist = [(0.0, self.me)]         # [추가 2026-12-14] 판단 주기마다 (시각, 추정 위치) 최근 1초: 사진을 찍은 시각의 위치를 찾는 데 씀

    # ■ 역할: [추가 2026-12-13 격자 형식] 인지 격자(채널별 칸 번호)를 지금 추정 위치 기준으로 월드에 놓고 3초 기억한다.
    #   2D 가짜 인지(fake_perception.occupancy·bev)와 같은 방식: 장애물·선·정지선 모두 본 자리를 기억해, 카메라가 못 보는 차 옆·뒤에도 남는다.
    #   [바꿈 2026-12-14 사용자] 위치는 사진을 찍은 시각 t의 추정 위치(at). 전에는 받은 순간의 위치로 놓아, 인지 지연(0.1~0.3초) 동안
    #   차가 움직인 만큼 사진마다 다른 자리에 놓여 선이 3초 기억에서 6~7cm 띠로 번졌고(사진 한 장은 3cm), 판단 그물이 그 띠를 보고
    #   장애물을 덜 비켜 갔다(docs/mission1/추적/, Gazebo 근접 실패 6.7cm, 정답 인지는 19.8cm)
    def add_bev(self, src, t):
        me = self.at(t)
        add = [np.c_[me.to_world((src[k] + 0.5) * BEV_CELL + [BEV_X[0], BEV_Y[0]]), np.full(len(src[k]), c), np.full(len(src[k]), t)]
               for c, k in enumerate(CHANNELS) if len(src.get(k, ()))]
        self.bev_pts = np.vstack([self.bev_pts[self.bev_pts[:, 3] > t - P['memory']]] + add)

    # ■ 역할: [추가 2026-12-14] 시각 t의 추정 위치. 기록 사이는 이어서(직선으로) 구하고, 기록보다 늦으면 마지막 위치, 이르면 가장 오래된 위치
    def at(self, t):
        ts = np.array([h[0] for h in self.hist])
        if t >= ts[-1] or len(ts) == 1:
            return self.hist[-1][1]
        if t <= ts[0]:
            return self.hist[0][1]
        i = int(np.searchsorted(ts, t))
        (t0, a), (t1, b) = self.hist[i - 1], self.hist[i]
        f = (t - t0) / (t1 - t0)
        return VehicleState(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.yaw + f * (b.yaw - a.yaw))

    # ■ 역할: 기억한 격자 칸 → 지금 차 기준 칸 번호(판단 그물 입력, bev.render로 그림)
    def bev_src(self):
        b = self.me.to_body(self.bev_pts[:, :2])
        return {k: cells(b[self.bev_pts[:, 2] == c]) for c, k in enumerate(CHANNELS)}
        # ↑ 믿고 있는 신호등 색과, 바로 전 사진에서 본 색.

    # ■ 역할: AI의 답 + 움직인 거리 → 기억을 더한 답.
    def update(self, out, ds, dyaw, t):
        # ↑ out=AI의 답, ds=지난번 이후 달린 거리(m), dyaw=돈 각도(라디안, 왼쪽이 +), t=지금 시각(초).
        a = self.me.yaw + dyaw / 2
        # ↑ 움직이는 동안의 평균 방향.
        self.me = VehicleState(self.me.x + ds * np.cos(a), self.me.y + ds * np.sin(a), self.me.yaw + dyaw)
        self.hist = [h for h in self.hist if h[0] > t - 1.0] + [(t, self.me)]
        # ↑ 그 방향으로 ds만큼 간 곳으로 내 위치를 옮긴다.
        exists, dist = self._stopline(out, ds, t)
        # ↑ 정지선이 있는지와 남은 거리를 구한다.
        light = self._light(out.light_state, exists and dist < P['light_range'])
        # ↑ 신호등 색을 구한다. 정지선이 3.3m 안에 있을 때만 쓴다.
        grid = self._obstacles(out.occ_grid, t)
        # ↑ 기억을 더한 장애물 격자를 구한다.
        conf = np.array([out.lane_vis.mean(), exists, light != NONE, 1.0], np.float32)
        # ↑ 판단부가 쓰는 '믿을 만한 정도' 4칸(차선·정지선·신호등·장애물)을 채운다.
        return replace(out, stopline_exists=int(exists), stopline_dist=float(dist), light_state=int(light), occ_grid=grid, conf=conf)
        # ↑ AI의 답에서 위 값들만 바꿔 돌려준다(차선은 그대로).

    # ■ 역할: 정지선 기억.
    def _stopline(self, out, ds, t):
        if self.stop is not None:
            # ↑ 기억한 정지선이 있으면 아래를 실행한다.
            self.stop -= ds
            # ↑ 달린 만큼 남은 거리를 줄인다.
            if self.stop < 0 or (self.stop > NEAR and t - self.seen_t > LOST):
                # ↑ 이미 지나갔거나, 화면에 보여야 할 거리인데 0.5초 넘게 안 보이면 아래를 실행한다.
                self.stop = None
                # ↑ 잊는다.
        # [고침 2026-12-13] 기억한 정지선이 화면 밖 거리(HIDE 안)면 인지 값으로 덮지 않고 달린 거리로만 줄인다.
        #   Gazebo에서 실제 2~16cm 앞에 섰는데 인지가 0.19~0.30m를 내 기억을 덮었고, 판단부가 더 다가가 빨간불을 넘었다
        if out.stopline_exists and (self.stop is None or self.stop > NEAR or (self.stop > HIDE and out.stopline_dist < self.stop + 1.0)):
            # ↑ AI가 정지선을 봤으면 아래를 실행한다. 단, 코앞의 정지선을 기억하는 중에 1m 넘게 먼 '다음' 정지선이 보이면 무시한다.
            self.stop, self.seen_t = float(out.stopline_dist), t
            # ↑ 방금 본 거리로 기억을 고치고, 본 시각을 적어 둔다.
        return self.stop is not None, self.stop or 0.0
        # ↑ (정지선이 있는지, 남은 거리)를 돌려준다.

    # ■ 역할: 신호등 기억.
    def _light(self, raw, near):
        # ↑ raw=이번 사진에서 본 색, near=정지선이 가까이 있는지.
        if not near:
            # ↑ 가까운 정지선이 없으면 아래를 실행한다.
            self.light = NONE
            # ↑ 신호등을 무시한다. 멀리 있는 다른 신호등 때문에 서지 않게 하려는 것이다.
        elif raw != NONE and raw == self.last_raw:
            # ↑ 두 번 연속 같은 색을 봤으면 아래를 실행한다.
            self.light = raw
            # ↑ 그 색을 믿는다. 안 보이게 되면(NONE) 마지막에 믿은 색을 유지한다.
        self.last_raw = raw
        # ↑ 다음번 비교를 위해 이번 색을 적어 둔다.
        return self.light
        # ↑ 믿는 색을 돌려준다.

    # ■ 역할: 장애물 기억.
    def _obstacles(self, grid, t):
        new = cells_to_points(grid)
        # ↑ 이번 사진에서 본 장애물 자리들(차 기준).
        before = cv2.dilate(points_to_cells(self.me.to_body(self.prev)), np.ones((3, 3)))
        # ↑ 바로 전 사진에서 본 자리들을 지금 차 기준으로 옮겨 그리고, 한 칸(5cm)씩 넓힌다.
        sure = new[before[grid > 0.5] > 0]
        # ↑ 전에도 같은 자리에서 본 것만 '확실한 장애물'로 남긴다. 한 번만 번쩍 잘못 본 것은 걸러진다.
        self.prev = self.me.to_world(new)
        # ↑ 다음번 비교를 위해 이번에 본 자리를 적어 둔다.
        w = self.me.to_world(sure)
        # ↑ 확실한 자리를 출발점 기준 위치로 바꾼다. 차가 움직여도 변하지 않는 값이다.
        self.pts = np.vstack([self.pts[self.pts[:, 2] > t - P['memory']], np.c_[w, np.full(len(w), t)]])
        # ↑ 3초가 지난 기억은 지우고, 새로 본 자리를 더한다.
        return points_to_cells(self.me.to_body(self.pts[:, :2]))
        # ↑ 기억한 자리를 모두 지금 차 기준 격자에 그려 돌려준다.
