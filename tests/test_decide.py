import numpy as np
import torch

from common.interfaces import STOP, DecisionOutput
from mission1.decide import Net, features, rollout, target, to_decision
from mission1.env import Mission1Env


def test_features_and_net_shapes():
    from mission1.bev import BEV_SHAPE, render, pack, unpack
    obs, _ = Mission1Env().reset(1)
    src, v = features(obs)
    g = render(src)
    assert g.shape == (5, *BEV_SHAPE) and g[2].max() > .9 and g[3].max() > .9   # 출발 자리(오른쪽 차로)에서 점선·오른쪽 실선이 보인다
    flat, n = pack([src, src])
    assert all((unpack(flat, n, 1)[k] == src[k]).all() for k in src)   # 저장 형식으로 묶었다 풀어도 같다
    y = Net(len(v))(torch.tensor(g[None]), torch.tensor(v[None]))
    assert y.shape == (1, 12)


def test_target_round_trip():
    d = DecisionOutput(np.linspace(0, .2, 10).astype(np.float32), 0.6, STOP)
    y = target(d)
    y[11] = 3.0                                         # 그물 출력은 점수(로짓): 0보다 크면 정지
    back = to_decision(y)
    assert np.allclose(back.path_y, d.path_y) and abs(back.v_target - 0.6) < 1e-6 and back.mode == STOP


def test_expert_rollout_finishes():
    (flat, n), v, y, result = rollout((3, 1.0, None, False))
    assert result == 'finish' and len(n) == len(v) == len(y) > 100 and len(flat) == n.sum()
