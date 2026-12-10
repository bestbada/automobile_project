import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src/simulation_pkg'))   # install/ 쪽 옛 사본 대신 소스를 쓴다


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return yaml.safe_load(f)


CFG = load('common/vehicle.yaml')


def swing(kappa, x=CFG['vehicle']['front'], y=CFG['vehicle']['width'] / 2):
    """곡률 kappa(뒷축 기준)로 돌 때 차의 점 (x, y)가 바깥으로 더 튀어나오는 길이. 기본은 앞 모서리"""
    if abs(kappa) < 1e-3:
        return 0.0
    r = 1 / abs(kappa) + y
    return float(np.hypot(r, x) - r)
