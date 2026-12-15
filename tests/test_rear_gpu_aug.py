"""후방 GPU 사진 변형(rear_net.plan → finish_gpu)이 CPU판(augment → to_input)과 같은 결과를 내는지 시험(2026-12-14 사용자: 후방 변형도 GPU로).
화소 노이즈는 GPU판이 GPU 난수로 만들므로(의도된 차이) 양쪽 다 0으로 둔다. ROS가 없으면 건너뛴다."""
import numpy as np
import pytest
import torch

pytest.importorskip('rclpy')
from mission1.gpu_aug import I  # noqa: E402
from mission1.rear_net import augment, finish_gpu, plan, to_input  # noqa: E402


# ■ 역할: 화소 노이즈만 0으로 내는 난수 생성기(나머지 난수는 그대로, 노이즈를 뽑아도 상태가 안 바뀜)
class ZeroNoise:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def standard_normal(self, shape, dtype=np.float64):
        return np.zeros(shape, dtype)

    def __getattr__(self, name):
        return getattr(self.g, name)


def test_rear_gpu_matches_cpu():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    sc = dict(sun=dict(direction=[.6, .3, -.7], diffuse=[.24, .23, .21]))
    # ↑ 차 뒤쪽 하늘의 해(후방 카메라 역광이 생기게)
    raw = np.random.default_rng(7).integers(30, 200, (576, 1024, 3)).astype(np.uint8)
    seen = {}
    for seed in range(24):
        pose = [0.0, 0.0, 0.3 * seed]                                    # 차 방향을 돌려 해 위치를 바꿈
        cpu = to_input(augment(raw, sc, pose, ZeroNoise(seed)))
        pl = plan(raw, sc, pose, ZeroNoise(seed))
        b = {k: torch.from_numpy(v)[None] for k, v in pl.items()}
        b['raw'] = torch.from_numpy(raw)[None]
        with torch.no_grad():
            gpu = finish_gpu(b, dev, noise=False)[0].cpu()
        d = (gpu - cpu).abs() * 255
        assert d.mean() < 0.05 and d.max() <= 1.0 + 1e-4, (seed, float(d.mean()), float(d.max()))
        for n in ('glare', 'red_on', 'wr_on', 'warp_on', 'refl_on', 'blur_on'):
            seen[n] = seen.get(n, 0) + int(pl['pv'][I[n]])
    assert all(seen[n] > 0 for n in seen), seen
    # ↑ 주요 효과가 한 번 이상 켜진 상태로 비교했는지
