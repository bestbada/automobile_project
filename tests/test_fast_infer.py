"""[2026-12-15 속도] 실행용 빠른 판이 원래 판과 같은 값인지: sensor_grid_fast(넘파이) = sensor_grid, prep_gpu = prep"""
import json
import os

import cv2
import numpy as np
import pytest
import torch

from mission1.bev import BEV_CELL, BEV_SHAPE
from mission1.model import prep, prep_gpu, sensor_grid, sensor_grid_fast

D = os.path.expanduser('~/cle53_data/review_rear_R2/noon_A/shots')


def _samples():
    rng = np.random.default_rng(0)
    out = []
    for _ in range(30):                      # 무작위 라이다·초음파(감지 없음 0 섞음)
        scan = rng.uniform(0, 6, 360).astype(np.float32) * (rng.random(360) > .3)
        us = rng.uniform(0, 4, 6).astype(np.float32) * (rng.random(6) > .4)
        out.append((scan, us))
    if os.path.exists(D + '/samples.jsonl'):  # 실제 검토 기록이 있으면 그것도
        for l in list(open(D + '/samples.jsonl'))[:100]:
            r = json.loads(l)
            out.append((np.float32(r['scan']), np.float32(r['us'])))
    return out


@pytest.mark.parametrize('size_shape', [(), (BEV_CELL, BEV_SHAPE)])
def test_sensor_grid_fast_same(size_shape):
    diff = on = 0
    for scan, us in _samples():
        a = sensor_grid(torch.tensor(scan[None]), torch.tensor(us[None]), *size_shape).numpy()
        b = sensor_grid_fast(torch.tensor(scan[None]), torch.tensor(us[None]), *size_shape).numpy()
        diff += ((a[:, [0, 2]] > 0) != (b[:, [0, 2]] > 0)).sum()
        on += (a[:, [0, 2]] > 0).sum()
        both = (a[:, 0] > 0) & (b[:, 0] > 0)
        assert np.abs(a[:, 1] - b[:, 1])[both].max(initial=0) < 1e-4
    assert diff <= max(2, on * 1e-3), (diff, on)   # 칸 경계 위 float 반올림으로 아주 드물게 한 칸 차이


def test_prep_gpu_same():
    img = np.random.default_rng(1).integers(0, 256, (576, 1024, 3), dtype=np.uint8)
    a, b = prep(img)[None], prep_gpu(img, 'cpu')
    assert a.shape == b.shape and torch.allclose(a, b, atol=1e-5)
