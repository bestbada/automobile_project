"""어려운 맵(바둑판 90도 꺾임·연속 S자)과 그 장면 시험"""
import numpy as np

from maps.trackgen import CFG, make_track
from mission1.hard_scene import make_hard_scene
from mission1.scene import scene_track


def test_hard_map_keeps_base_config():
    # 어려운 맵을 만든 뒤에도 기본 설정이 그대로 돌아와야 한다(기본 맵 결과가 바뀌면 안 됨)
    before = repr(CFG)
    t = make_track(3, hard=True)
    assert repr(CFG) == before
    assert t.length > 75 and np.abs(t.curv).max() <= 1 / CFG['road']['r_min'] * 1.05


def test_hard_obstacles_off_tight_corners():
    # 급커브(곡률 > curv_max) 앞뒤 2m 안에는 장애물이 없어야 한다
    t = make_track(9038, hard=True)
    lim = CFG['hard']['obstacle']['curv_max']
    for o in t.obstacles:
        i = ((np.arange(-2.0, 2.0, t.ds) + o.s) % t.length / t.ds).astype(int)
        assert np.abs(t.curv[i]).max() <= lim


def test_hard_scene_centered():
    # 장면은 고른 구간이 원점에 오도록 옮겨지고, scene_track이 같은 모양을 되살린다
    sc = make_hard_scene(2)
    tr = scene_track(sc)
    assert np.hypot(*tr.center.T).min() < 0.05
    assert len(sc['stops']) >= 1 and len(sc['obstacles']) >= 1
