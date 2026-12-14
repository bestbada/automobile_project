# 판단부 학습 격자: GPU 흐림(blur_gpu(render_dots)) = CPU render 인지 확인(2026-12-14)
import numpy as np, pytest, torch
from mission1.bev import BEV_SHAPE, CHANNELS, blur_gpu, render, render_dots


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU 없음')
def test_same_as_cpu():
    rng = np.random.default_rng(0)
    srcs = []
    for _ in range(16):
        src = {}
        for name in CHANNELS:
            n = rng.integers(0, 300)
            ij = np.stack([rng.integers(0, BEV_SHAPE[0], n), rng.integers(0, BEV_SHAPE[1], n)], 1).astype(np.uint8)
            ij[:5] = [[0, 0], [0, BEV_SHAPE[1] - 1], [BEV_SHAPE[0] - 1, 3], [1, 1], [2, 2]][:len(ij[:5])] if n >= 5 else ij[:5]  # 가장자리 포함
            src[name] = ij
        srcs.append(src)
    cpu = np.stack([render(s) for s in srcs])
    gpu = blur_gpu(torch.from_numpy(np.stack([render_dots(s) for s in srcs])).cuda()).cpu().numpy()
    assert np.abs(cpu - gpu).max() < 1e-5
