"""차선 밖 칸 거르개(mission1/lane_filter.py) 확인: 곧은 길, 오른쪽 차로 가운데를 달리는 차"""
import numpy as np

from common.interfaces import CELL, GRID_X, GRID_Y, LANE_X, PerceptionOutput
from mission1.lane_filter import PITCH, LaneFilter


def scene(slope=0.0, right_vis=None, swap=False):
    # 점선이 차 왼쪽 PITCH/2, 도로 방향 기울기 slope(차가 도로와 비스듬)
    p = PerceptionOutput()
    sec = np.sqrt(1 + slope ** 2)
    for k, d in enumerate((1.5, 0.5, -0.5)):
        p.lane_y[k] = d * PITCH * sec + slope * LANE_X
    p.lane_vis[:] = 1.0
    if right_vis is not None:
        p.lane_vis[2] = right_vis
        p.lane_y[2] *= right_vis
    if swap:                                             # 인지 실수: 점선을 오른쪽 실선 자리에 넣고 나머지는 못 봄
        p.lane_y[2], p.lane_vis[:2] = p.lane_y[1].copy(), 0.0
    return p


def put(p, x, y):
    p.occ_grid[int((x - GRID_X[0]) / CELL), int((y - GRID_Y[0]) / CELL)] = 1.0


def kept(g, x, y):
    return g[int((x - GRID_X[0]) / CELL), int((y - GRID_Y[0]) / CELL)] > 0


def test_hidden_right_line_keeps_obstacle():
    f = LaneFilter()
    p = scene(right_vis=(LANE_X < 2.1).astype(np.float32))    # 오른쪽 실선이 2.1m부터 장애물에 가려 안 보임
    put(p, 2.5, -0.2)                                    # 내 차로 장애물(실선 안쪽)
    put(p, 2.5, -0.43 - 0.35)                            # 실선 35cm 밖 사람 → 지움
    put(p, 2.5, -0.43 - 0.10)                            # 실선 10cm 밖 → 여유(15cm) 안이라 남김
    put(p, 2.5, 1.29 + 0.35)                             # 왼쪽 실선 밖 → 지움
    g, n = f(p)
    assert kept(g, 2.5, -0.2) and not kept(g, 2.5, -0.78) and kept(g, 2.5, -0.53) and not kept(g, 2.5, 1.64) and n == 2


def test_slanted_road():
    # 차가 도로와 30도 틀어짐: 같은 앞쪽 거리에서 잰 간격이 1/cos30 = 1.15배로 커 보여도 간격 확인에 안 걸려야 한다
    f = LaneFilter()
    s = np.tan(np.radians(30))
    p = scene(slope=s)
    put(p, 2.0, -0.5 * PITCH * 1.155 + s * 2.0 - 0.40)   # 오른쪽 실선 40cm(좌우 방향) 밖
    put(p, 2.0, -0.5 * PITCH * 1.155 + s * 2.0 + 0.10)   # 실선 안쪽
    g, n = f(p)
    assert n == 1 and kept(g, 2.0, -0.5 * PITCH * 1.155 + s * 2.0 + 0.10)


def test_swapped_line_not_trusted():
    f = LaneFilter()
    f(scene())                                           # 정상으로 한 번 보고 기억
    p = scene(swap=True)
    put(p, 2.5, -0.2)                                    # 내 차로 장애물. 뒤바뀐 선을 믿으면 '오른쪽 실선(+0.43) 밖'이 되어 지워진다
    g, n = f(p)
    assert n == 0 and kept(g, 2.5, -0.2)                 # 기억과 86cm 어긋남 → 이번엔 거르지 않음
