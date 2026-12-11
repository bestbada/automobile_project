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
