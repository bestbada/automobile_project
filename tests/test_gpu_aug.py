"""GPU 사진 변형(mission1/gpu_aug.py)이 CPU판(augment.py)과 같은 결과를 내는지 시험(2026-12-13 사용자: 같은 결과 목표).
같은 씨앗으로 CPU판(augment_image → augment_sensors → lane_washout → prep)과 GPU판(plan → finish)을 돌려 비교한다.
화소 노이즈는 GPU판이 GPU 난수로 만들므로(의도된 차이) 양쪽 다 0으로 둔다. ROS가 없으면 건너뛴다."""
import numpy as np
import pytest
import torch

pytest.importorskip('rclpy')
from mission1.augment import augment_image, augment_sensors, lane_washout  # noqa: E402
from mission1.bev import BEV_SHAPE, CHANNELS, render  # noqa: E402
from mission1.gpu_aug import I, finish, plan_image, plan_washout  # noqa: E402
from mission1.labels import bev_label, label  # noqa: E402
from mission1.model import prep  # noqa: E402
from mission1.scene import cached_track, make_scene  # noqa: E402


# ■ 역할: 화소 노이즈만 0으로 내는 난수 생성기(나머지 난수는 그대로, 노이즈를 뽑아도 상태가 안 바뀜)
class ZeroNoise:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def standard_normal(self, shape, dtype=np.float64):
        return np.zeros(shape, dtype)

    def __getattr__(self, name):
        return getattr(self.g, name)


def test_gpu_matches_cpu():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    sc = make_scene(0)
    sc['sun'] = dict(direction=[-.5, -.5, -.7], diffuse=[.24, .23, .21])
    tr = cached_track(sc)
    p, h = tr.xy(np.array([2.0]), np.array([tr.lane_d(0)]))
    pose = [float(p[0, 0]), float(p[0, 1]), float(h[0])]
    # [추가 2026-12-13] 신호등 앞 자리(홀수 씨앗): 켜진 등 번짐·하얀 가운데(lamp_bloom core)도 CPU·GPU가 같은지
    k = next(i for i, t in enumerate(sc['stops']) if t['state'] != 'none')
    q, hq = tr.xy(np.array([sc['stops'][k]['s'] - 1.5]), np.array([tr.lane_d(0)]))
    pose_l = [float(q[0, 0]), float(q[0, 1]), float(hq[0])]
    # ↑ 1차로 가운데, 도로 방향(차선이 보이는 자리)
    rng0 = np.random.default_rng(7)
    raw = rng0.integers(30, 200, (576, 1024, 3)).astype(np.uint8)
    # ↑ 무늬가 있는 가짜 사진(흐림·휘게 하기의 차이가 드러나게)
    seen, drops, pose_r = {}, 0, pose
    for seed in range(24):            # [2026-12-13] 16 → 24: 등 하얀 가운데(core) 난수가 늘어 16번 안에 흐림이 안 나옴
        out, pose = [], (pose_l if seed % 2 else pose_r)
        for side in ('cpu', 'gpu'):
            r, lab, src = ZeroNoise(seed), label(sc, pose, tr), bev_label(sc, pose, tr)
            if side == 'cpu':
                img = augment_image(raw, sc, pose, r)
                augment_sensors([1.] * 360, [1.] * 6, r)
                img = lane_washout(img, lab, r, 1.0, src)
                out.append((prep(img), torch.from_numpy(render(src)), lab.lane_vis.copy()))
                drops += int(sum(len(v) for k, v in bev_label(sc, pose, tr).items() if k != 'obs') - sum(len(v) for k, v in src.items() if k != 'obs'))
            else:
                pl = plan_image(raw, sc, pose, r, lab)
                augment_sensors([1.] * 360, [1.] * 6, r)
                pl = plan_washout(pl, lab, r, 1.0)
                hard = np.zeros((len(CHANNELS), *BEV_SHAPE), np.uint8)
                for c, n in enumerate(CHANNELS):
                    hard[c, src[n][:, 0], src[n][:, 1]] = 1
                b = {k: torch.from_numpy(v)[None].to(dev) for k, v in pl.items()}
                b.update(img=torch.from_numpy(raw)[None].to(dev), bev=torch.from_numpy(hard)[None].to(dev),
                         lane_vis=torch.from_numpy(lab.lane_vis.copy())[None].to(dev), lane_y=torch.from_numpy(lab.lane_y.copy())[None].to(dev))
                with torch.no_grad():
                    b = finish(b, noise=False)
                out.append((b['img'][0].cpu(), b['bev'][0].cpu(), b['lane_vis'][0].cpu().numpy()))
                for n in ('glare', 'red_on', 'wr_on', 'warp_on', 'refl_on', 'blur_on', 'wo_on', 'bloom_on', 'core_on'):
                    seen[n] = seen.get(n, 0) + int(pl['pv'][I[n]])
        (ci, cb, cv), (gi, gb, gv) = out
        pix = (gi - ci).abs() * torch.tensor([.229, .224, .225]).view(3, 1, 1) * 255
        # ↑ 화소 값(0~255) 단위 차이
        assert pix.mean() < 0.05 and pix.max() <= 2.0 + 1e-4, (seed, float(pix.mean()), float(pix.max()))   # 1e-4: 2단계 차이의 부동소수 반올림(2.000002)
        assert (gb - cb).abs().max() < 1e-4 and (gv == cv).all(), seed
        # ↑ 격자 정답(반사광으로 지운 칸 포함)과 차선 '보임' 정답은 같아야 한다
    assert all(seen.get(n, 0) > 0 for n in ('wr_on', 'warp_on', 'refl_on', 'blur_on', 'wo_on', 'bloom_on', 'core_on')), seen
    # ↑ 주요 효과가 한 번 이상 켜진 상태로 비교했는지
    assert drops > 0, '반사광으로 지워진 격자 칸이 한 번도 없었음(지우기 비교가 안 됨)'
