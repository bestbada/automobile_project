"""중앙 점선의 끝을 표식으로 써서 달린 거리를 바로잡는다(엔코더 없이).
앞 화면: 같은 점선 끝이 다음 화면까지 다가온 거리 = 실제로 달린 거리.
뒤 화면의 점선 끝으로 남은 오차까지 고치는 방법도 시험했으나, 커브에서 16cm쯤 잘못 재 오히려 나빠져 뺐다(2026-12-12).
shortcut: 2차선(점선이 차 왼쪽) 주행만 다룬다. 1차선을 달리게 되면 점선이 오른쪽이 되므로 SIDE를 바꿀 것."""
import math

import cv2
import numpy as np

SIDE = 0.435                                 # 차로 중심 → 점선(왼쪽 m)


def visible_mask(u, v, w, v_max):
    """위에서 본 그림에서 카메라에 실제로 찍힌 칸. 가장자리는 잘린 점선을 끝으로 잘못 보지 않게 조금 깎는다"""
    ok = ((u > 0) & (u < w - 1) & (v > 0) & (v < v_max)).astype(np.uint8)
    return cv2.erode(ok, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def dash_ends(mask, seen):
    """선 그림에서 선 조각의 양 끝 → [(행, 열, 위쪽 끝이면 -1 아래쪽 끝이면 1)]. 화면 가장자리에서 잘린 끝은 뺀다"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 30 or st[k, cv2.CC_STAT_HEIGHT] < 8:
            continue
        r, c = np.nonzero(lab == k)
        for e, kind in ((r.min(), -1), (r.max(), 1)):
            col = c[np.abs(r - e) <= 1].mean()
            if seen[e, int(col)]:
                out.append((int(e), float(col), kind))
    return out


def beside(curve, x, y):
    """점 (x, y)가 차로 중심 곡선에서 왼쪽으로 떨어진 거리(m)"""
    i = int(np.argmin((curve[:, 0] - x) ** 2 + (curve[:, 1] - y) ** 2))
    t = curve[min(i + 1, len(curve) - 1)] - curve[max(i - 1, 0)]
    t = t / max(math.hypot(*t), 1e-6)
    return float(t[0] * (y - curve[i, 1]) - t[1] * (x - curve[i, 0]))


class DashOdom:
    def __init__(self):
        self.prev = []                       # 직전 화면의 점선 끝 (x, y, 종류)
        self.gain = 1.0                      # 실제 거리 ÷ 명령으로 추정한 거리

    def step(self, ends, est, dyaw):
        """ends: 이번 앞 화면의 점선 끝(차 좌표). est·dyaw: 직전 화면 뒤로 명령으로 추정한 거리·회전 → 고친 거리(m)"""
        d = est * self.gain
        if est > 0.005:                      # 서 있을 때는 화면 잡음이 거리로 쌓이지 않게 한다
            c, s = math.cos(dyaw), math.sin(dyaw)
            m = [x - (x2 * c - y2 * s) for x, y, k in self.prev for x2, y2, k2 in ends if k == k2]
            m = [v for v in m if abs(v - d) < max(0.06, 0.3 * est)]      # 예상과 크게 다르면 옆 점선으로 본다
            if m:
                d = float(np.median(m))
                if est > 0.03:
                    self.gain = min(1.6, max(0.6, self.gain + 0.05 * (d / est - self.gain)))
        self.prev = ends
        return d


def _selftest():
    img = np.zeros((200, 320), np.uint8)
    img[50:100, 100:105] = 1                 # 점선 조각 하나(끝 2개)
    img[150:200, 100:105] = 1                # 아래쪽이 잘린 조각(끝 1개)
    seen = np.ones_like(img); seen[195:] = 0
    assert [(r, k) for r, _, k in dash_ends(img, seen)] == [(50, -1), (99, 1), (150, -1)]
    o = DashOdom()                           # 속도를 20% 느리게 알고 있어도(추정 0.08, 실제 0.1) 실제에 맞춰 간다
    pos, total = 0.0, 0.0
    ends = lambda: [(x - pos, 0.4, k) for q in range(20) for x, k in ((q, 1), (q + 0.5, -1)) if 1.1 < x - pos < 2.7]
    o.step(ends(), 0.0, 0.0)
    for _ in range(100):
        pos += 0.1
        total += o.step(ends(), 0.08, 0.0)
    assert abs(total - pos) < 0.05 and abs(o.gain - 1.25) < 0.02, (total, pos, o.gain)
    straight = np.c_[np.arange(0.3, 2.8, 0.02), np.zeros(125)]
    assert abs(beside(straight, 1.5, 0.4) - 0.4) < 0.01
    print('점선 거리 자체 점검 통과')


if __name__ == '__main__':
    _selftest()
