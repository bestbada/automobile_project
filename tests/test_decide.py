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


def test_load_round_mmap(tmp_path):
    """[2026-12-13] 회차 데이터를 디스크 배열(mmap)로 열어도 npz와 값이 같다"""
    import numpy as np
    import mission1.decide as d
    rng = np.random.default_rng(0)
    arrs = dict(flat=rng.integers(0, 200, (50, 2), dtype=np.uint8), n=rng.integers(0, 5, (10, 5)).astype(np.int32),
                vec=rng.random((10, 25), dtype=np.float32), y=rng.random((10, 12), dtype=np.float32))
    np.savez_compressed(tmp_path / 'round0.npz', **arrs)
    for _ in range(2):                                           # 두 번째는 이미 만든 .npy를 연다
        got = d.load_round(str(tmp_path), 0)
        assert all(isinstance(g, np.memmap) and np.array_equal(g, arrs[k]) for g, k in zip(got, d.ROUND_KEYS))


def test_yawkick_flag(monkeypatch):
    # YAWKICK=1이면 차체 방향을 순간적으로 돌리고, 꺼져 있으면 같은 시드 주행이 원래와 똑같다
    import mission1.decide as d
    import mission1.env as e
    jumps = []
    orig = e.Mission1Env.step
    def step(self, act):
        y0 = self.vehicle.pose[2]
        out = orig(self, act)
        jumps.append(abs(self.vehicle.pose[2] - y0))
        return out
    monkeypatch.setattr(e.Mission1Env, 'step', step)
    monkeypatch.setattr(d, 'YAWKICK', False)
    a = d.rollout((9000, 1.0, None, 2))
    monkeypatch.setattr(d, 'YAWKICK', True)
    jumps.clear()
    b = d.rollout((9000, 1.0, None, 2))
    assert len(a[2]) and a[3] in ('finish', 'too_close', 'off_road', 'red_run', 'timeout')
    assert len(b[2])                                     # 틀기를 켜도 주행은 돈다
    import numpy as np
    assert len(a[2]) != len(b[2]) or not np.allclose(a[2], b[2])   # 켜면 주행이 달라진다(틀기가 실제로 일어남)
    monkeypatch.setattr(d, 'YAWKICK', False)
    c = d.rollout((9000, 1.0, None, 2))
    assert len(a[2]) == len(c[2]) and np.allclose(a[2], c[2])      # 끄면 그대로(난수 순서도 안 바뀜)


def test_net_g_load_roundtrip():
    # [2026-12-16] 큰 그물 G: 출력 모양, 저장 → load_net이 구조를 알아보고 같은 출력
    import torch
    from mission1.decide import Net, NetG, load_net
    torch.manual_seed(0)
    g, v = torch.rand(2, 5, 180, 200), torch.rand(2, 25)
    for k in (Net, NetG):
        net = k(25).eval()
        y = net(g, v)
        assert y.shape == (2, 12)
        net2 = load_net(net.state_dict())
        assert type(net2) is k and torch.allclose(net2(g, v), y)
