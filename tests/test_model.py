"""인지부 그물(mission1/model.py) 시험. 미리 배운 값 없이 만들므로 인터넷·GPU 없이 몇 초면 끝난다."""
import numpy as np
# ↑ 수학 도구.
import torch
# ↑ 신경망 도구.

from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y, LANE_X, PerceptionOutput
# ↑ 격자 크기·범위, 차선 점의 x 위치, 인지 결과 양식.
from mission1.labels import H, W, pixel
# ↑ 사진 크기와 '3D 점 → 사진 속 위치' 계산 함수(기준이 되는 식).
from mission1.bev import BEV_SHAPE, CHANNELS
from mission1.memory import Memory
# ↑ 기억 장치(그물의 답이 바로 들어가는지 확인용).
from mission1.model import COLS, IMG_H, IMG_W, LANE_Y_AT, LI, ROWS, Model, lane_col, loss_fn, sensor_grid, to_output
# ↑ 시험할 대상들.

torch.manual_seed(0)
# ↑ 난수를 고정해 시험 결과가 매번 같게 한다.
NET = Model(pretrained=False).eval()
# ↑ 시험용 그물 하나(미리 배운 값 없이).


# ■ 역할: 손실 시험에 쓸 가짜 정답 묶음(사진 2장분)을 만든다.
def target():
    return dict(lane_y=torch.rand(2, 3, 10) - .5, lane_vis=torch.ones(2, 3, 10), stop_exists=torch.ones(2),
                stop_dist=torch.rand(2) * 3, light=torch.tensor([1, 2]), grid=(torch.rand(2, *GRID_SHAPE) > .9).float(),
                conf=torch.ones(2, 4), bev=(torch.rand(2, len(CHANNELS), *BEV_SHAPE) > .95).float())
    # ↑ 모든 항목을 채점(conf=1)하는 무작위 정답. bev = 격자 형식 5장(2026-12-13 추가)


# ■ 역할: 그물을 한 번 돌려 답 묶음을 얻는다(사진 2장, 센서값은 무작위).
def run():
    with torch.no_grad():
        # ↑ 배우지 않고 계산만 한다.
        return NET(torch.randn(2, 3, IMG_H, IMG_W), torch.rand(2, 360) * 3, torch.rand(2, 6) * 3)
        # ↑ 답 묶음을 돌려준다.


# ■ 역할: 바닥면 투영이 labels.pixel과 같은 자리를 가리키는지 확인한다.
def test_bev_matches_pixel():
    u = ((torch.arange(COLS) + .5) * W / COLS).expand(ROWS, COLS)
    # ↑ 특징 지도 칸마다 '원본 사진에서의 가로 위치'를 값으로 적은 그림.
    v = ((torch.arange(ROWS) + .5) * H / ROWS)[:, None].expand(ROWS, COLS)
    # ↑ 같은 방식으로 세로 위치를 적은 그림.
    got = NET.bev(torch.stack([u, v])[None])[0].numpy()
    # ↑ 이 두 그림을 격자로 옮긴다 → 격자 칸마다 '어느 사진 위치에서 뽑았는지'가 나온다.
    i, j = np.mgrid[0:GRID_SHAPE[0], 0:GRID_SHAPE[1]]
    # ↑ 격자 모든 칸의 번호.
    uv, ok = pixel(np.c_[GRID_X[0] + (i.ravel() + .5) * CELL, GRID_Y[0] + (j.ravel() + .5) * CELL, np.zeros(i.size)])
    # ↑ 기준 식으로 구한, 칸 가운데 바닥 점의 사진 속 위치.
    inside = ok & (uv > 8).all(1) & (uv < [W - 8, H - 8]).all(1)
    # ↑ 사진 가장자리 8픽셀 안쪽에 찍히는 칸만 비교한다(가장자리는 0과 섞여 값이 달라진다).
    assert inside.sum() > 500 and np.abs(got.reshape(2, -1).T[inside] - uv[inside]).max() < 0.01
    # ↑ 비교할 칸이 충분히 많고, 뽑은 자리가 기준 식과 0.01픽셀 안에서 같아야 한다.
    assert (got.reshape(2, -1).T[~ok] == 0).all() and (NET.cam_ok.numpy().ravel() == ok).all()
    # ↑ 사진에 안 보이는 칸은 0이 뽑히고, 카메라 유효영역 그림도 기준 식과 같아야 한다.


# ■ 역할: 차선 머리의 '행'과 '열 ↔ y' 계산이 labels.pixel과 맞는지 확인한다.
def test_lane_rows_and_columns():
    y = np.linspace(-.4, .4, 10)
    # ↑ 시험할 좌우 위치들.
    uv, _ = pixel(np.c_[LANE_X, y, np.zeros(10)])
    # ↑ 기준 식으로 구한 사진 속 위치.
    c = uv[:, 0] / W * COLS
    k = np.round(c - .5).astype(int)
    p, _ = pixel(np.c_[LANE_X, LANE_Y_AT.numpy()[range(10), k], np.zeros(10)])
    assert np.allclose(NET.lane_at[0, range(10), k].numpy(), p / [W, H] * 2 - 1, atol=1e-4)
    # ↑ 그물이 뽑는 행이 차선 점 바닥이 찍히는 행과 같아야 한다.
    assert np.allclose(lane_col(torch.tensor(y, dtype=torch.float32)).numpy(), c, atol=1e-3)
    # ↑ 사진 속 가로 위치를 y로 되돌리면 원래 y가 나와야 한다(오차 0.1mm 이내).


# ■ 역할: 라이다·초음파가 올바른 칸에 그려지는지(거리, 좌우 방향) 확인한다.
def test_sensor_grid_direction():
    scan, us = torch.zeros(1, 360), torch.zeros(1, 6)
    # ↑ 아무것도 감지하지 않은 센서값.
    scan[0, 180] = (2.02 - 0.75) / np.cos(LI['pitch'])
    # ↑ 정면(0°) 광선이 차 기준 x=2.02m 지점에 맞았다고 한다(라이다는 x=0.75에 있고 LI['pitch']만큼 숙여져 있다).
    scan[0, 180 + 45] = 1.0
    # ↑ 왼쪽 45° 광선이 1m에서 맞았다고 한다.
    scan[0, 180 - 178] = 1.0
    # ↑ 오른쪽 뒤 120° 광선(±100° 밖이라 버려져야 한다).
    us[0, 1] = 1.0
    # ↑ 왼쪽 초음파(위치 x 0.39, y 0.243, 왼쪽을 봄)가 1m에서 감지했다고 한다.
    g = sensor_grid(scan, us)[0].numpy()
    # ↑ 격자 그림 3장.
    assert sorted(map(tuple, np.argwhere(g[0]))) == [(48, 64), (60, 50)]
    # ↑ 정면 2m → 앞뒤 칸 (2.02+1)/0.05=60, 좌우 가운데 칸 50. 왼쪽 45° → 좌우 칸이 50보다 큰 64(왼쪽). 뒤쪽 광선은 없음.
    assert abs(g[1, 60, 50] - 4 * (LI['z'] - 1.27 * np.tan(LI['pitch']))) < 1e-4
    # ↑ 높이 그림에는 맞은 높이(라이다 높이에서 숙인 만큼 내려간 값)의 4배가 적혀야 한다.
    assert g[2].sum() > 0 and (np.argwhere(g[2])[:, 1] == int((0.243 + 1.0 + 2.5) / CELL)).all()
    # ↑ 왼쪽 초음파는 y=1.243m 줄(좌우 칸 54)에 표시돼야 한다.


# ■ 역할: 그물의 답이 PerceptionOutput 양식에 맞고 기억 장치에 바로 들어가는지 확인한다.
def test_output_shape():
    out = to_output(run(), 1)
    # ↑ 두 번째 사진의 답을 양식으로 바꾼다.
    assert out.lane_y.shape == out.lane_vis.shape == (3, 10) and out.occ_grid.shape == GRID_SHAPE
    # ↑ 차선과 격자의 모양.
    assert (out.lane_y[out.lane_vis == 0] == 0).all() and list(out.lane_type) == [0, 1, 0]
    # ↑ 안 보이는 점의 y는 0, 차선 종류는 상수.
    assert 0 <= out.occ_grid.min() and out.occ_grid.max() <= 1 and out.light_state in (0, 1, 2)
    # ↑ 격자는 0~1 확률, 신호는 세 값 중 하나.
    assert np.allclose(out.conf, [out.lane_vis.mean(), out.stopline_exists, out.light_state != 0, 1.0])
    # ↑ conf 공식.
    assert PerceptionOutput.from_array(out.to_array()).stopline_dist >= 0
    # ↑ 한 줄 배열로 바꿨다가 되돌릴 수 있어야 한다(길이가 맞는지).
    assert Memory().update(out, 0.0, 0.0, 0.0).occ_grid.shape == GRID_SHAPE
    # ↑ 기억 장치가 오류 없이 받아야 한다.


# ■ 역할: 정답의 conf가 0인 항목은 정답이 무엇이든 손실에 영향을 주지 않는지 확인한다.
def test_conf_zero_is_ignored():
    out, tgt = run(), target()
    # ↑ 그물의 답과 가짜 정답.
    base = loss_fn(out, tgt)[1]
    # ↑ 모두 채점했을 때의 항목별 손실.
    assert all(float(v) > 0 for v in base.values())
    # ↑ 네 항목 모두 0보다 커야 한다.
    wrong = dict(lane=dict(lane_y=tgt['lane_y'] + 1), stop=dict(stop_dist=tgt['stop_dist'] + 5),
                 light=dict(light=torch.tensor([2, 1])), grid=dict(grid=1 - tgt['grid']))
    # ↑ 항목마다 정답을 엉뚱하게 바꾼 것.
    for k, name in enumerate(wrong):
        # ↑ 차선·정지선·신호등·장애물을 하나씩.
        conf = torch.ones(2, 4)
        # ↑ 모두 채점하는 conf에서,
        conf[0, k] = 0
        # ↑ 첫 번째 사진의 이 항목만 채점하지 않게 한다.
        a = loss_fn(out, dict(tgt, conf=conf))[1]
        # ↑ 정답을 그대로 둔 손실.
        bad = {n: torch.cat([v[:1], tgt[n][1:]]) for n, v in wrong[name].items()}
        # ↑ 첫 번째 사진의 정답만 엉뚱한 값으로 바꾼다.
        b = loss_fn(out, dict(tgt, conf=conf, **bad))[1]
        # ↑ 그때의 손실.
        assert all(torch.allclose(a[n], b[n]) for n in base), name
        # ↑ 채점하지 않는 항목의 정답을 바꿔도 손실이 달라지지 않아야 한다.
        conf[1, k] = 0
        # ↑ 두 사진 모두 채점하지 않으면,
        assert float(loss_fn(out, dict(tgt, conf=conf))[1][name]) == 0
        # ↑ 그 항목의 손실은 0이어야 한다.


# ■ 역할: [추가 2026-12-13] 격자 형식 손실도 채점 여부를 따르는지: 장애물=conf[3], 선 3장=conf[0], 정지선=conf[1]
def test_bev_loss_follows_conf():
    out, tgt = run(), target()
    assert out['bev'].shape == (2, len(CHANNELS), *BEV_SHAPE)
    for ch, k in ((0, 3), (1, 0), (2, 0), (3, 0), (4, 1)):
        conf = torch.ones(2, 4)
        conf[0, k] = 0
        bad = tgt['bev'].clone()
        bad[0, ch] = 1 - bad[0, ch]
        # ↑ 첫 사진의 이 채널 정답만 뒤집는다
        a, b = loss_fn(out, dict(tgt, conf=conf))[1]['bev'], loss_fn(out, dict(tgt, conf=conf, bev=bad))[1]['bev']
        assert torch.allclose(a, b), CHANNELS[ch]
        # ↑ 채점하지 않는 채널은 정답을 바꿔도 손실이 같다
        conf[0, k] = 1
        assert not torch.allclose(loss_fn(out, dict(tgt, conf=conf, bev=bad))[1]['bev'], a), CHANNELS[ch]
        # ↑ 채점하면 달라진다
