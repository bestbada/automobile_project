import numpy as np
import torch

from common.interfaces import STOP, DecisionOutput, GRID_SHAPE
from mission1.decide import Net, features, rollout, target, to_decision
from mission1.env import Mission1Env


def test_features_and_net_shapes():
    obs, _ = Mission1Env().reset(1)
    obs['perception'].occ_grid[:] = 0
    obs['perception'].occ_grid[3, 5] = 1.0              # 5cm 칸 (3,5) → 10cm 칸 (1,2)
    g, v = features(obs)
    assert g.shape == (GRID_SHAPE[0] // 2, GRID_SHAPE[1] // 2) and g[1, 2] == 1 and g.sum() == 1
    y = Net(len(v))(torch.tensor(g[None]), torch.tensor(v[None]))
    assert y.shape == (1, 12)


def test_target_round_trip():
    d = DecisionOutput(np.linspace(0, .2, 10).astype(np.float32), 0.6, STOP)
    y = target(d)
    y[11] = 3.0                                         # 그물 출력은 점수(로짓): 0보다 크면 정지
    back = to_decision(y)
    assert np.allclose(back.path_y, d.path_y) and abs(back.v_target - 0.6) < 1e-6 and back.mode == STOP


def test_expert_rollout_finishes():
    g, v, y, result = rollout((3, 1.0, None, False))
    assert result == 'finish' and len(g) == len(v) == len(y) > 100
