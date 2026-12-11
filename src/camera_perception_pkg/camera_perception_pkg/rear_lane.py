"""후방 카메라로 지나온 차선을 보고 차의 위치·방향을 잰다. 엔코더·IMU 없이 '명령한 만큼 돌고 있는지' 확인하는 용도.
좌표: 차량(뒷바퀴 축) 기준 y 왼쪽(m). 거리 back은 뒷바퀴 축에서 뒤로 잰 거리(m)."""
import math
from collections import deque

import cv2
import numpy as np

try:
    from .lane_cv import FX, IH, IW, LANE_OFF, line_mask
except ImportError:                          # 파일만 따로 불러 시험할 때
    from lane_cv import FX, IH, IW, LANE_OFF, line_mask

# 후방 카메라[실측]: 뒷바퀴 축에서 뒤로 0.17, 높이 0.288, 숙임 37도. 화각은 전방과 같은 기종이라 같은 값(FX)
CAM_BACK, CAM_H, PITCH = 0.17, 0.288, 0.64577
RES, B0, B1, Y1 = 0.01, 0.36, 1.16, 0.80     # 위에서 본 그림: 뒤로 0.36~1.16m, 좌우 ±0.8m, 1px = 1cm
REF = 0.75                                   # 위치를 재는 기준 거리(뒤로 m)


def _build_map():
    back, y = np.meshgrid(np.arange(B0, B1, RES), np.arange(Y1, -Y1, -RES), indexing='ij')
    d, c, s = back - CAM_BACK, math.cos(PITCH), math.sin(PITCH)
    depth = d * c + CAM_H * s
    # 뒤를 보므로 차의 왼쪽이 화면 오른쪽이다
    return (IW / 2 + FX * y / depth).astype(np.float32), (IH / 2 + FX * (CAM_H * c - d * s) / depth).astype(np.float32)


MAP_U, MAP_V = _build_map()


def rear_lane(img):
    """후방 사진 → (차로 중심에서 벗어난 거리 m(+왼쪽), 차로와 차의 방향 차이 rad(+왼쪽), 선이 보인 곳의 평균 back m). 선이 안 보이면 None"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.convertScaleAbs(g, alpha=min(110 / max(float(g.mean()), 1.0), 6.0))      # 어두운 시뮬 화면도 같은 밝기로
    b = cv2.remap(np.maximum(g, 1), MAP_U, MAP_V, cv2.INTER_LINEAR, borderValue=0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(line_mask(b))
    found = []
    for k in range(1, n):
        rows, area = st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_AREA]
        if rows < 15:
            continue
        r, c = np.nonzero(lab == k)
        a, c0 = np.polyfit(r, c, 1)          # 열 = a × 행 + c0
        width = area / rows * RES / math.hypot(1, a)
        if not 0.02 < width < 0.10 or np.std(c - a * r - c0) > 4:
            continue
        head = -math.atan(a)                 # 뒤로 갈수록 선이 왼쪽(열 감소, a < 0)으로 가면 차는 왼쪽으로 틀어진 것
        y = Y1 - (a * (REF - B0) / RES + c0) * RES
        off = -(y - math.copysign(LANE_OFF / math.cos(head), y)) * math.cos(head)
        if abs(off) < 0.40 and abs(head) < 0.5:
            found.append((off, head, B0 + r.mean() * RES, rows))
    # 선이 여럿이면 길게 보이는 선을 더 믿는다. 두 선의 답이 서로 다르면 잘못 본 것으로 여긴다
    if not found or np.ptp([f[0] for f in found]) > 0.15:
        return None
    f = np.array(found)
    return tuple(float(v) for v in np.average(f[:, :3], axis=0, weights=f[:, 3]))


class TurnCheck:
    """명령대로라면 돌았을 각도와 실제로 돈 각도를 비교한다.
    전방 카메라가 본 길의 한 지점을 약 3초 뒤 후방 카메라가 다시 본다. 길은 그대로이므로 차와 길의 방향 차이가
    변한 만큼이 실제로 돈 각도다(길이 얼마나 휘었는지는 몰라도 된다)."""
    AHEAD = 1.4                              # 전방에서 방향을 재는 거리(m)

    def __init__(self):
        self.seen = deque(maxlen=80)         # (그 지점까지의 누적 거리, 차와 길의 방향 차이, 그때까지 명령으로 돈 각도)
        self.last = deque()                  # 최근 20초의 (시각, 실제로 돈 각도, 명령한 각도)

    def front(self, dist, curve, cmd):
        """전방 차로 중심 곡선(x, y)을 본 순간 부른다. dist·cmd: 지금까지 간 거리와 명령으로 돈 각도"""
        c = curve[(curve[:, 0] > 0.9) & (curve[:, 0] < 2.4)]
        if len(c) >= 15:
            p = np.polyfit(c[:, 0], c[:, 1], 2)
            self.seen.append((dist + self.AHEAD, -math.atan(2 * p[0] * self.AHEAD + p[1]), cmd))

    def rear(self, t, dist, head, back, cmd):
        """후방 차선을 본 순간 부른다. 아직 모르면 None, 알면 다음 둘:
        - 약 3초 동안 (실제로 돈 각도 - 명령한 각도) rad. 최근 1초 중앙값
        - 회전 비율 = 실제 ÷ 명령. 최근 20초 평균(1.0이면 명령대로, 0.9면 10% 덜 돎). 거의 안 돌았으면 NaN"""
        m = [f for f in self.seen if abs(f[0] - (dist - back)) < 0.12]
        if len(m) < 2:
            return None
        m = np.array(m)
        self.last.append((t, head - float(np.median(m[:, 1])), cmd - float(m[:, 2].mean())))
        while t - self.last[0][0] > 20.0:
            self.last.popleft()
        a = np.array(self.last)
        new = a[a[:, 0] > t - 1.0]
        turned = (a[:, 2] ** 2).mean() > 0.05
        return float(np.median(new[:, 1] - new[:, 2])), float((a[:, 1] * a[:, 2]).sum() / (a[:, 2] ** 2).sum()) if turned else math.nan


def _selftest():
    """선을 직접 그려 넣어 거리·방향 부호와 크기를 확인한다"""
    for off, head in ((0.0, 0.0), (0.1, 0.0), (-0.1, 0.08), (0.05, -0.08)):
        img = np.full((IH, IW, 3), 60, np.uint8)
        for side in (1, -1):                 # 차 좌표에서 차로의 왼쪽·오른쪽 선
            p = []
            for e in (-0.025, 0.025):
                for back in (0.3, 1.5) if e < 0 else (1.5, 0.3):
                    # 차로 기준 점을 차 좌표로: 기준점(뒤 REF)에서 차가 차로 중심보다 off 왼쪽, head만큼 왼쪽으로 틀어짐
                    s = -(back - REF)
                    lx, ly = s, side * LANE_OFF + e - off
                    y = -math.sin(head) * lx + math.cos(head) * ly
                    x = math.cos(head) * lx + math.sin(head) * ly
                    d = REF - x - CAM_BACK
                    z = d * math.cos(PITCH) + CAM_H * math.sin(PITCH)
                    p.append((IW / 2 + FX * y / z, IH / 2 + FX * (CAM_H * math.cos(PITCH) - d * math.sin(PITCH)) / z))
            cv2.fillPoly(img, [np.int32(np.round(p))], (200, 200, 200))
        r = rear_lane(img)
        assert r and abs(r[0] - off) < 0.02 and abs(r[1] - head) < 0.03, (off, head, r)
    # 곧은 길에서 0.3 돌라고 명령했는데 0.25만 돈 경우 → -0.05
    c, road = TurnCheck(), np.c_[np.linspace(0.3, 2.5, 100), np.zeros(100)]
    for d in (0.0, 0.05):
        c.front(d, road, 0.0)
    q = c.rear(3.0, 1.4 + 0.75, 0.25, 0.75, 0.3)
    assert q is not None and abs(q[0] + 0.05) < 1e-6 and abs(q[1] - 0.25 / 0.3) < 1e-6
    print('후방 차선 자체 점검 통과')


if __name__ == '__main__':
    _selftest()
