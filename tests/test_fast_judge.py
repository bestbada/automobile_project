"""[2026-12-15 속도] 빠른 판이 원래와 같은 값인지: judge.min_clearance = min(clearance), bev.cells = unique(axis=0) 판"""
import numpy as np

from common.interfaces import VehicleState
from maps.trackgen import make_track
from mission1 import bev
from mission1.judge import clearance, min_clearance


def test_min_clearance_same():
    rng = np.random.default_rng(0)
    for seed, var in ((100005, 'extreme'), (9001, 'hard')):
        tr = make_track(seed, variant=var)
        for _ in range(400):
            o = tr.obstacles[rng.integers(len(tr.obstacles))]
            c = np.asarray(o.poly).mean(0) + rng.normal(0, 0.4, 2)          # 장애물 근처(겹침 포함)
            st = VehicleState(x=c[0], y=c[1], yaw=rng.uniform(-np.pi, np.pi))
            assert min_clearance(st, tr.obstacles) == min((clearance(st, ob.poly) for ob in tr.obstacles), default=np.inf)


def test_cells_same():
    rng = np.random.default_rng(1)
    for _ in range(200):
        pts = rng.uniform([-1, -3], [6, 3], (rng.integers(0, 400), 2))
        i = np.floor((pts - [bev.BEV_X[0], bev.BEV_Y[0]]) / bev.BEV_CELL).astype(int)
        i = i[((i >= 0) & (i < bev.BEV_SHAPE)).all(1)]
        old = np.unique(i, axis=0).astype(np.uint8).reshape(-1, 2)
        assert np.array_equal(bev.cells(pts), old)
