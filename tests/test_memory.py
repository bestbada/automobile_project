"""기억 장치(mission1/memory.py) 시험"""
import numpy as np

from common.interfaces import GREEN, NONE, RED, PerceptionOutput
from mission1.memory import Memory, cells_to_points


def see(stop=None, light=NONE, cell=None):
    o = PerceptionOutput(stopline_exists=int(stop is not None), stopline_dist=stop or 0.0, light_state=light)
    if cell:
        o.occ_grid[cell] = 1.0
    return o


def test_stopline_kept_after_leaving_view():
    # 1m 앞에서 본 정지선이 0.5m부터 안 보여도 계속 줄어들고, 지나가면 잊는다
    m, d = Memory(), 1.0
    for k in range(25):
        o = m.update(see(d if d > 0.5 else None), 0.05, 0.0, k * 0.1)
        if d > 0.01:
            assert o.stopline_exists and abs(o.stopline_dist - d) < 1e-6
        d -= 0.05
    assert not o.stopline_exists


def test_false_stopline_forgotten():
    # 3m 앞에 있다고 한 번 잘못 본 정지선은 0.5초 뒤 잊는다
    m = Memory()
    m.update(see(3.0), 0.0, 0.0, 0.0)
    assert m.update(see(), 0.0, 0.0, 0.4).stopline_exists
    assert not m.update(see(), 0.0, 0.0, 0.6).stopline_exists


def test_waiting_at_red():
    # 정지선도 신호등도 안 보여도 빨간불을 기억하고, 초록불이 두 번 보이면 바뀐다
    m = Memory()
    for k in range(3):
        o = m.update(see(0.5, RED), 0.0, 0.0, k * 0.1)
    assert o.light_state == RED
    o = m.update(see(), 0.15, 0.0, 0.3)
    for k in range(100):
        o = m.update(see(), 0.0, 0.0, 0.4 + k * 0.1)
    assert o.stopline_exists and o.light_state == RED
    assert m.update(see(None, GREEN), 0.0, 0.0, 11.0).light_state == RED
    assert m.update(see(None, GREEN), 0.0, 0.0, 11.1).light_state == GREEN


def test_light_ignored_without_stopline():
    m = Memory()
    for k in range(5):
        assert m.update(see(None, RED), 0.0, 0.0, k * 0.1).light_state == NONE


def test_obstacle_remembered_and_moved():
    # 앞 1.5m에 본 장애물이 1m 달린 뒤 안 보여도 0.5m 앞에 남고, 3초 뒤 사라진다
    m = Memory()
    for k in range(2):
        o = m.update(see(cell=(50, 50)), 0.0, 0.0, k * 0.1)
    p0 = cells_to_points(o.occ_grid)[0]
    p1 = cells_to_points(m.update(see(), 1.0, 0.0, 1.0).occ_grid)
    assert len(p1) == 1 and np.abs(p1[0] - (p0 - [1.0, 0.0])).max() < 0.051
    # 왼쪽으로 90도 돌면 앞에 있던 것은 오른쪽(-y)으로 간다
    p2 = cells_to_points(m.update(see(), 0.0, np.pi / 2, 1.1).occ_grid)
    assert len(p2) == 1 and abs(p2[0][0]) < 0.06 and abs(p2[0][1] + p1[0][0]) < 0.06
    assert not m.update(see(), 0.0, 0.0, 4.0).occ_grid.any()


def test_single_flash_ignored():
    m = Memory()
    assert not m.update(see(cell=(50, 50)), 0.0, 0.0, 0.0).occ_grid.any()
    assert not m.update(see(), 0.0, 0.0, 0.1).occ_grid.any()


def test_bev_remembered_and_moved():
    # [격자 형식 2026-12-13] 앞 1.5m에 본 장애물 칸과 선 칸이 1m 달린 뒤 0.5m 앞에 남고, 3초 뒤 사라진다(2D 가짜 인지와 같은 기억)
    from mission1.bev import BEV_CELL, BEV_X, BEV_Y, cells
    m = Memory()
    m.update(see(), 0.0, 0.0, 0.0)
    m.add_bev(dict(obs=cells([[1.5, 0.2]]), left=cells([[1.5, 0.5], [1.6, 0.5]])), 0.0)
    m.update(see(), 1.0, 0.0, 1.0)
    s = m.bev_src()
    at = lambda ij: (ij + 0.5) * BEV_CELL + [BEV_X[0], BEV_Y[0]]
    assert len(s['obs']) == 1 and np.abs(at(s['obs'][0]) - [0.5, 0.2]).max() < 0.03
    assert len(s['left']) == 2 and not len(s['dash'])
    m.update(see(), 0.0, 0.0, 3.5)
    m.add_bev({}, 3.5)
    assert not len(m.bev_src()['obs'])


def test_net_cells_thins_lines():
    # 그물이 낸 3칸 굵기 선 띠 → 가운데 1칸만, 1칸짜리 가는 선은 그대로, 장애물은 0.5 넘는 칸 그대로
    from mission1.bev import BEV_SHAPE, CHANNELS, net_cells
    p = np.zeros((len(CHANNELS), *BEV_SHAPE), np.float32)
    p[0, 10, 10] = .9
    p[1, 50:150, 99:102] = .9          # 3칸 띠
    p[2, 50:150, 40] = .9              # 1칸 선
    s = net_cells(p)
    assert len(s['obs']) == 1
    assert set(s['left'][:, 1]) == {100} and len(s['left']) >= 98
    assert len(s['dash']) == 100


def test_hidden_stopline_not_overwritten():
    # [2026-12-13] 정지선이 화면 밖(보닛 아래)으로 들어간 뒤 인지가 '0.27m'를 계속 내도 기억은 달린 거리로만 줄어든다(Gazebo 빨간불 통과 원인)
    m, d = Memory(), 1.0
    for k in range(18):
        o = m.update(see(d if d > 0.44 else 0.27, RED), 0.05, 0.0, k * 0.1)
        d -= 0.05
    assert abs(o.stopline_dist - (d + 0.05)) < 1e-6 and o.stopline_dist < 0.2
