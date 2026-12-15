"""인지 학습 사진 변형을 GPU에서 한다(2026-12-13 사용자 결정: 반복 작업 중 GPU로 할 수 있는 것은 GPU로, 결과는 CPU판과 같게).
왜: 사진 한 장 준비 약 0.2초 중 사진 변형(augment.augment_image)이 66%, 그물 입력 만들기(prep)가 11%였다.
   CPU 일꾼이 못 따라가 GPU가 31%만 일했다.
어떻게: 일꾼(CPU)은 plan_image·plan_washout으로 무작위 값과 작은 그림(타원·주름 1/4 크기·역광 1/8 크기)만 만든다.
   난수는 augment.augment_image·lane_washout과 같은 순서로 뽑으므로 같은 씨앗이면 같은 변형이 나온다.
   원본 크기(1024×576) 화소 계산은 finish가 GPU에서 묶음째로 한다. OpenCV 계산(가우스 흐림 창 크기·가장자리 처리,
   INTER_AREA 줄이기, remap 좌표 1/32 반올림, uint8 버림)을 그대로 따라 한다.
다른 점(의도): 화소 노이즈는 GPU 난수로 만든다(분포는 같고 값만 다름. CPU에서 만들면 그게 다시 병목).
CPU판(augment.py)은 그대로 둔다: 그림 확인(augment main)과 이 파일의 같은 결과 시험(tests/test_gpu_aug.py)의 기준."""
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common.interfaces import LANE_X, VehicleState
from mission1.augment import FLOOR_MASK, HORIZON, RENDER_K, sun_in_camera
from mission1.bev import BEV_CELL, BEV_SHAPE, BEV_X, BEV_Y, SIGMA, _PEAK
from mission1.labels import H, W, pixel
from mission1.model import IMG_H, IMG_W, MEAN, STD
from mission1.scene import LAMP, lamp_y

# 무작위 값 묶음(pv)의 자리 번호. 꺼진 효과는 0
HARD = float(os.environ.get('AUG_HARD', '1.0'))
# ↑ [추가 2026-12-13 사용자: 인지 정확도가 올라오면 역광·반사광을 키운다] 역광 세기, 바닥 반사광 타원 크기·밝기, 차선 지움 반사 타원 크기에 곱하는 배율.
#   기본 1.0이면 난수 순서·값이 전과 같다(CPU판 augment와 같은지 보는 시험 그대로). 학습 때 환경 변수 AUG_HARD=1.5처럼 준다
PV = ('aug glare gain_u blue green red_on red_k wr_on wr_s warp_on warp_amp refl_on refl_sig refl_str '
      'bloom_on bu bv br ba bb bc0 bc1 bc2 core_on cr cs hot_str blur_on blur_sig noise wo_on wo_sig wo_str').split()
I = {n: k for k, n in enumerate(PV)}
QH, QW = H // 4, W // 4
# ↑ 주름 그림 크기(1/4)
GH, GW = H // 8, W // 8
# ↑ 역광 그림 크기(1/8, camera_sim_node.LOW)


# ■ 역할: 변형 없는 사진용 빈 계획(모든 값 0). 묶음에 섞일 때 모양을 맞추려고 항상 같은 이름·크기로 낸다
def blank():
    return dict(pv=np.zeros(len(PV), np.float32), masks=np.zeros((H, W), np.uint8), quart=np.zeros((3, QH, QW), np.float32),
                zone=np.zeros((3, 4), np.float32), glow=np.zeros((GH, GW), np.float32), lane_uv=np.zeros((30, 3), np.int32))
    # ↑ masks 비트: 1 = 장애물 자리(주름 안 그림), 2 = 바닥 반사광 타원, 4 = 차선 반사광(하얗게 지움) 타원


# ■ 역할: augment.glare의 '확대 전' 1/8 그림. 확대는 GPU가 한다(시험에서 glare와 같은지 확인)
def glare_low(sc, strength):
    from simulation_pkg.camera_sim_node import RAYS, FX, IW, IH, _u, _v
    ang = np.arccos(np.clip(RAYS @ sc, -1, 1))
    g = 400 * strength / (1 + (ang / 0.15) ** 2)
    g += 40 * strength * max(sc[0], 0) ** 2
    if sc[0] > 0.5:
        su, sv = IW / 2 - FX * sc[1] / sc[0], IH / 2 - FX * sc[2] / sc[0]
        k = 60 * strength * ((sc[0] - 0.5) / 0.5) ** 2
        for t, r in ((0.4, 20), (0.9, 40), (1.4, 70)):
            gu, gv = IW / 2 - t * (su - IW / 2), IH / 2 - t * (sv - IH / 2)
            g += k * np.exp(-((_u - gu) ** 2 + (_v - gv) ** 2) / (2 * r * r))
    return g.astype(np.float32)
    # ↑ camera_sim_node.glare와 같은 식(그 함수는 끝에 cv2.resize로 키움)


# ■ 역할: augment_image가 뽑는 난수를 같은 순서로 뽑아 계획을 만든다(일꾼에서). lab = 그 사진의 정답(신호등 유무에 씀)
def plan_image(raw, scene, pose, rng, lab):
    from mission1.augment import obstacle_mask
    p = blank()
    v = p['pv']
    v[I['aug']] = 1
    q = (0.0, 0.0, np.sin(pose[2] / 2), np.cos(pose[2] / 2))
    sun = rng.uniform(0, 1.5) * max(scene['sun']['diffuse']) / RENDER_K * HARD
    # ↑ 역광 세기(augment_image 첫 난수)
    if sun > 0:
        # ↑ glare는 세기가 0 이하면 None(역광 없음)
        v[I['glare']] = 1
        p['glow'] = glare_low(sun_in_camera(scene['sun']['direction'], q), sun)
    v[I['gain_u']] = rng.uniform(95, 190)
    # ↑ 측광 목표(밝기 맞추기). 실제 배율은 GPU가 사진 밝기로 계산
    v[I['blue']] = rng.uniform(-.06, .24)
    v[I['green']] = rng.uniform(-.1, .1)
    # --- venue_look(같은 순서) ---
    p['masks'] |= obstacle_mask(scene, pose).astype(np.uint8)
    # ↑ 장애물 자리(주름을 그리지 않을 곳)
    if rng.random() < .25:
        v[I['red_on']], v[I['red_k']] = 1, rng.uniform(.1, .35)
    if rng.random() < .7:
        c = np.zeros((QH, QW), np.float32)
        for _ in range(rng.integers(2, 9)):
            pts = rng.uniform([0, 0], [W // 4, H // 4], (rng.integers(3, 6), 2)).astype(np.int32)
            cv2.polylines(c, [pts], False, 1.0, int(rng.integers(1, 4)))
        if rng.random() < .3:
            pts = rng.uniform([0, 0], [W // 4, H // 4], (3, 2)).astype(np.int32)
            cv2.polylines(c, [pts], False, 2.5, int(rng.integers(5, 10)))
        c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1.5, 4))
        a = rng.uniform(0, 2 * np.pi)
        e = np.cos(a) * cv2.Sobel(c, cv2.CV_32F, 1, 0) + np.sin(a) * cv2.Sobel(c, cv2.CV_32F, 0, 1)
        p['quart'][0] = e / (np.abs(e).max() + 1e-6)
        # ↑ 주름 밝음·그늘 무늬(1/4 크기). 원본 크기로 키우는 것은 GPU
        v[I['wr_on']], v[I['wr_s']] = 1, rng.uniform(.06, .30)
        if rng.random() < .4:
            p['quart'][1], p['quart'][2] = cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1)
            p['zone'] = rng.uniform(0, 1, (3, 4)).astype(np.float32)
            v[I['warp_on']], v[I['warp_amp']] = 1, rng.uniform(4, 20)
            # ↑ 주름 따라 바닥 밀기(차선 휨)
    if rng.random() < .4:
        s = np.zeros((H, W), np.float32)
        for _ in range(rng.integers(1, 4)):
            cv2.ellipse(s, (int(rng.uniform(0, W)), int(rng.uniform(H * .3, H))),
                        (int(rng.uniform(20, 120) * HARD), int(rng.uniform(4, 25) * HARD)), rng.uniform(-40, 40), 0, 360, 1.0, -1)
        p['masks'] |= (s > 0).astype(np.uint8) * 2
        v[I['refl_on']], v[I['refl_sig']], v[I['refl_str']] = 1, rng.uniform(6, 20), rng.uniform(20, 90) * HARD
    # --- lamp_bloom(같은 순서) ---
    if lab.light_state != 0:
        st, spots = VehicleState(*pose), []
        for t in scene['stops']:
            if t['state'] == 'none' or np.cos(st.yaw - t['yaw']) < 0.5:
                continue
            y = lamp_y(t['state'], t)
            xy = st.to_body([[t['x'] - y * np.sin(t['yaw']), t['y'] + y * np.cos(t['yaw'])]])[0]
            uv, ok = pixel(np.r_[xy, t['z']][None])
            if ok[0]:
                rpx = abs(float(pixel(np.r_[xy, t['z'] + .052 * t.get('size', 1.0)][None])[0][0, 1]) - float(uv[0, 1]))
                spots.append((float(np.hypot(*xy)), uv[0], t['state'], rpx))
        if spots:
            dist, (u, vv), state, rpx = min(spots, key=lambda a: a[0])
            r = rng.uniform(60, 250) / max(dist, 1.0)
            a = rng.uniform(0, 250)
            b = rng.uniform(0, 60) / max(dist, 1.5)                # 화면 물듦: 거리에 반비례(augment.lamp_bloom 주석)
            v[[I[n] for n in ('bloom_on', 'bu', 'bv', 'br', 'ba', 'bb')]] = 1, u, vv, r, a, b
            v[I['bc0']:I['bc2'] + 1] = np.array(LAMP[state][::-1])
            if rng.random() < .5:                                 # 켜진 등 가운데 하얗게(augment.lamp_bloom과 같은 순서)
                v[[I['core_on'], I['cr'], I['cs']]] = 1, max(rpx, 1.0) * rng.uniform(.7, 1.1), rng.uniform(120, 255)
    v[I['hot_str']] = rng.uniform(0, .6)
    if rng.random() < .3:
        v[I['blur_on']], v[I['blur_sig']] = 1, rng.uniform(.6, 1.8)
    # CPU판은 여기서 rng.standard_normal(사진 크기)을 뽑는다. GPU판은 노이즈를 GPU 난수로 만들어 뽑지 않는다
    v[I['noise']] = rng.uniform(0, 6)
    return p


# ■ 역할: augment.lane_washout이 뽑는 난수를 같은 순서로 뽑아 계획에 더한다. 지워진 선 정답 빼기는 GPU가 한다
def plan_washout(p, lab, rng, prob):
    uv, _ = pixel(np.c_[np.tile(LANE_X, 3), lab.lane_y.ravel(), np.zeros(30)])
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (lab.lane_vis.ravel() > 0) & (v >= 0) & (v < H) & (u >= 0) & (u < W)
    p['lane_uv'] = np.c_[np.clip(u, 0, W - 1), np.clip(v, 0, H - 1), ok].astype(np.int32)
    # ↑ 차선 점 30개의 사진 위치와 '보이고 사진 안'인지(lane_washout의 확인 조건)
    if rng.random() > prob or not lab.lane_vis.any():
        return p
    k = rng.choice(np.flatnonzero(lab.lane_vis.ravel()))
    s = np.zeros((H, W), np.float32)
    for _ in range(rng.integers(1, 3)):
        c = uv[k] + rng.normal(0, 25, 2)
        if rng.random() < .6:
            ax, ang = (int(rng.uniform(4, 40) * HARD), int(rng.uniform(30, 200) * HARD)), rng.uniform(-15, 15)
        else:
            ax, ang = (int(rng.uniform(40, 300) * HARD), int(rng.uniform(20, 120) * HARD)), rng.uniform(-30, 30)
        cv2.ellipse(s, (int(c[0]), int(c[1])), ax, ang, 0, 360, 1.0, -1)
    p['masks'] |= (s > 0).astype(np.uint8) * 4
    pv = p['pv']
    pv[I['wo_on']], pv[I['wo_sig']], pv[I['wo_str']] = 1, rng.uniform(3, 12), rng.uniform(150, 320)
    return p


# ---------------- GPU 쪽 ----------------
_C = {}
# ↑ 장치별 고정 표 모음(처음 쓸 때 만든다)


def _consts(dev):
    if dev in _C:
        return _C[dev]
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    from simulation_pkg.camera_sim_node import METER_W
    c = dict(meter=t(METER_W), floor=t(FLOOR_MASK), near=t(np.clip((np.arange(H) - HORIZON) / (H - HORIZON), 0, 1)[:, None]),
             mean=t(MEAN).view(3, 1, 1), std=t(STD).view(3, 1, 1))
    # ↑ 측광 무게, 바닥 줄(높이별 (H, 1)), 먼 곳일수록 덜 미는 비율, 정규화 값(RGB 순서)
    ay, ax = _area(H, IMG_H), _area(W, IMG_W)
    c['ay'], c['ax'] = t(ay), t(ax)
    # ↑ prep의 cv2.INTER_AREA 줄이기를 행렬 곱으로(겹치는 넓이 비율)
    i, j = np.mgrid[0:BEV_SHAPE[0], 0:BEV_SHAPE[1]]
    uv, ok = pixel(np.c_[BEV_X[0] + (i.ravel() + .5) * BEV_CELL, BEV_Y[0] + (j.ravel() + .5) * BEV_CELL, np.zeros(i.size)])
    bu, bv = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1), np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1)
    c['bev_pix'] = torch.as_tensor(bv * W + bu, device=dev)
    c['bev_ok'] = torch.as_tensor(ok, device=dev).view(BEV_SHAPE)
    # ↑ 격자 칸 → 사진 화소(augment.lane_washout의 격자 정답 빼기와 같은 계산)
    k = cv2.getGaussianKernel(int(round(SIGMA * 8 + 1)) | 1, SIGMA).astype(np.float32).ravel()
    c['bev_k'] = t(k)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    c['xx'], c['yy'] = t(xx), t(yy)
    _C[dev] = c
    return c


# ■ 역할: cv2.INTER_AREA(줄이기) 무게 행렬. OpenCV computeResizeAreaTab과 같은 계산
def _area(src, dst):
    scale, m = src / dst, np.zeros((dst, src), np.float64)
    for d in range(dst):
        f1, f2 = d * scale, (d + 1) * scale
        s1, s2 = math.ceil(f1), math.floor(f2)
        cell = min(scale, src - f1)
        if s1 - f1 > 1e-3:
            m[d, s1 - 1] = (s1 - f1) / cell
        m[d, s1:s2] = 1 / cell
        if f2 - s2 > 1e-3 and s2 < src:
            m[d, s2] = min(min(f2 - s2, 1.0), cell) / cell
    return m


# ■ 역할: cv2.GaussianBlur(x, (0,0), sigma)와 같은 흐림. x=(C, H, W). 창 크기 규칙·가장자리(REFLECT_101)를 OpenCV와 맞춤
def blur(x, sigma, k=None):
    if k is None:
        k = torch.as_tensor(cv2.getGaussianKernel(int(round(sigma * 8 + 1)) | 1, sigma).astype(np.float32).ravel(), device=x.device)
    n, c = len(k), x.shape[0]
    x = F.pad(x[None], (0, 0, n // 2, n // 2), mode='reflect')
    x = F.conv2d(x, k.view(1, 1, n, 1).expand(c, 1, n, 1), groups=c)
    x = F.pad(x, (n // 2, n // 2, 0, 0), mode='reflect')
    return F.conv2d(x, k.view(1, 1, 1, n).expand(c, 1, 1, n), groups=c)[0]


def _up(x, size, mode='bilinear'):
    # ↑ cv2.resize 키우기(INTER_LINEAR / INTER_CUBIC)와 같은 계산: 화소 가운데 기준, 가장자리는 끝 값
    return F.interpolate(x[None, None] if x.dim() == 2 else x[None], size=size, mode=mode, align_corners=False)[0]


# ■ 역할: 일꾼이 만든 계획대로 사진 한 장을 변형한다(GPU). img=(3, H, W) float, BGR. augment_image + lane_washout과 같은 순서
def _one(img, pv, masks, quart, zone, glow, c, noise=True):
    g = lambda n: float(pv[I[n]])
    if g('glare'):
        img = img + _up(glow, (H, W))[0] * RENDER_K
    gray = (torch.clamp(img, 0, 255) * torch.tensor([.114, .587, .299], device=img.device).view(3, 1, 1)).sum(0)
    img = img * float(np.clip(g('gain_u') / max(float((gray * c['meter']).sum()), 1.0), 0.5, 15))
    img = img * torch.tensor([1 + g('blue'), 1 + g('green'), 1 - g('blue') * .4], device=img.device).view(3, 1, 1)
    floor = c['floor'] * (1 - (masks & 1).float())
    if g('red_on'):
        k = g('red_k')
        dark = torch.clamp(1 - img.mean(0, keepdim=True) / 200, 0, 1)
        img = img * (1 + dark * torch.tensor([-k / 2, -k / 4, k], device=img.device).view(3, 1, 1))
    if g('wr_on'):
        e = _up(quart[0], (H, W))[0]
        img = img * (1 + g('wr_s') * e * floor)[None]
        if g('warp_on'):
            gx, gy = _up(quart[1], (H, W))[0], _up(quart[2], (H, W))[0]
            zn = _up(zone, (H, W), 'bicubic')[0].clamp(0, 1) ** 2
            m = g('warp_amp') / (torch.maximum(gx.abs().max(), gy.abs().max()) + 1e-6) * c['near'] * zn / (zn.max() + 1e-6) * (floor > 0)
            mx, my = c['xx'] + gx * m, c['yy'] + gy * m
            mx, my = torch.round(mx * 32) / 32, torch.round(my * 32) / 32
            # ↑ cv2.remap은 좌표를 1/32 화소로 반올림해 쓴다
            grid = torch.stack([(2 * mx + 1) / W - 1, (2 * my + 1) / H - 1], -1)[None]
            img = F.grid_sample(img[None], grid, mode='bilinear', padding_mode='reflection', align_corners=False)[0]
    if g('refl_on'):
        s = blur((masks & 2).float()[None] / 2, g('refl_sig'))[0]
        img = img + (g('refl_str') * s)[None] * torch.tensor([.95, 1., 1.], device=img.device).view(3, 1, 1)
    if g('bloom_on'):
        glw = g('ba') * torch.exp(-torch.sqrt((c['xx'] - g('bu'))**2 + (c['yy'] - g('bv'))**2) / g('br')) + g('bb')
        img = img + glw[None] * torch.tensor([g('bc0'), g('bc1'), g('bc2')], device=img.device).view(3, 1, 1)
    if g('core_on'):
        img = img + (g('cs') * torch.exp(-(torch.sqrt((c['xx'] - g('bu'))**2 + (c['yy'] - g('bv'))**2) / g('cr'))**4))[None]
    hot = F.avg_pool2d(torch.clamp(img - 230, min=0)[None], 8)[0]
    img = img + g('hot_str') * _up(blur(hot, 3.0), (H, W))
    if g('blur_on'):
        img = blur(img, g('blur_sig'))
    if noise:
        img = img + torch.randn_like(img) * g('noise')
    return torch.floor(torch.clamp(img, 0, 255))
    # ↑ np.clip(...).astype(np.uint8)(버림)과 같게


# ■ 역할: 묶음 마무리(GPU). 변형(aug인 사진만) → 반사광으로 지워진 선 정답 빼기 → 격자 정답 그리기 → 그물 입력(prep).
#   b의 'img'는 원본 uint8 (B, H, W, 3)에서 그물 입력 (B, 3, 432, 768)로, 'bev'는 칸 그림(uint8)에서 부드러운 띠(0~1)로 바뀐다
def finish(b, noise=True):
    dev = b['img'].device
    c = _consts(dev)
    imgs, hard = [], b['bev'].clone()
    for n in range(len(b['img'])):
        img = b['img'][n].permute(2, 0, 1).float()
        pv = b['pv'][n].cpu().numpy()
        if pv[I['aug']]:
            img = _one(img, pv, b['masks'][n], b['quart'][n], b['zone'][n], b['glow'][n], c, noise)
        if pv[I['wo_on']]:
            s = blur((b['masks'][n] & 4).float()[None] / 4, float(pv[I['wo_sig']]))[0]
            img = torch.floor(torch.clamp(img + float(pv[I['wo_str']]) * s[None], 0, 255))
            white = (img.min(0).values >= 245).float()
            frac = F.avg_pool2d(F.pad(white[None, None], (4, 4, 4, 4), mode='reflect'), 9, 1)[0, 0]
            # ↑ cv2.blur(9×9, 가장자리 REFLECT_101)
            luv = b['lane_uv'][n]
            gone = (luv[:, 2] > 0) & (frac[luv[:, 1], luv[:, 0]] > .7)
            b['lane_vis'][n].view(-1)[gone] = 0
            b['lane_y'][n].view(-1)[gone] = 0
            cut = c['bev_ok'] & (frac.view(-1)[c['bev_pix']].view(BEV_SHAPE) > .7)
            hard[n, 1:] = hard[n, 1:] * ~cut
            # ↑ 선·정지선 칸 중 하얗게 지워진 곳은 정답에서 뺀다
        imgs.append(img)
    img = torch.stack(imgs)
    img = torch.round(c['ay'] @ img @ c['ax'].T)
    # ↑ prep: INTER_AREA로 768×432(uint8 반올림)
    b['img'] = ((img.flip(1) / 255 - c['mean']) / c['std']).float()
    # ↑ BGR → RGB, 0~1, ImageNet 정규화(prep과 같음)
    bev = hard.float()
    lines = bev[:, 1:].reshape(-1, *BEV_SHAPE)
    lines = torch.clamp(blur(lines, SIGMA, c['bev_k']) / _PEAK, max=1.0)
    b['bev'] = torch.cat([bev[:, :1], lines.view(len(bev), -1, *BEV_SHAPE)], 1)
    # ↑ bev.render와 같은 그림(선 채널만 부드러운 띠)
    return b
