"""미션 1 인지부 원인 추적: 격자 출력(장애물·실선·점선·정지선 칸)을 Grad-CAM 등으로 거슬러 올라간다(2026-12-13, 사용자).
Gazebo 시험에서 같은 자리 실패(장애물 옆 근접, 차로 이탈)가 인지 탓인지, 인지 탓이면 사진·라이다·초음파 중 무엇 때문인지 본다.

고르는 숫자(목표) = 한 채널의 한 구역 안 칸 점수(로짓) 합. 구역 = 상자(차 기준 m) 안에서 정답 또는 그물이 '있음'이라 한 칸.
보는 것 3가지
  1) 사진 Grad-CAM: 목표의 기울기로 특징 지도 P(64×108×192)의 어디에 기댔는지 → 사진 위에 겹침
  2) 격자 기울기×입력: bev_head 입력 68장(사진 펼친 특징 64 | 라이다 2 | 초음파 1 | 카메라 유효 1)을 칸마다 사진 몫·라이다 몫으로 나눠 그림
  3) 지우기: 사진(평균색) / 라이다 / 초음파를 하나씩 지우고 구역의 '있음' 칸 수가 어떻게 바뀌는지
그물 입력은 시험 때 인지 노드와 같게 만든다(config.json의 BRIGHTEN이 '0'이면 밝기 보정 없음, perception_node.py와 같음).

사용(저장소 루트): python3 -m mission1.explain_bev <인지 .pt> <시험 폴더> <출력 .jpg> <심판 시각 시작> <끝>
                     [--ch=obs|left|dash|right|stop] [--box=x0,x1,y0,y1] [--max=6]
  심판 시각 = nets.csv·결과의 t(출발 기준 초). 상자 기본 x 0~1.5m, y -1~1m(차 기준, +y 왼쪽)."""
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common.interfaces import GRID_X, GRID_Y
from mission1.bev import BEV_CELL, BEV_SHAPE, CHANNELS
from mission1.gz_failures import fix_poses, run_scenes
from mission1.labels import brighten
from mission1.model import prep, sensor_grid
from mission1.train import Shots
from mission1.view_perception import load_net


def judge_offset(out, rows):
    """사진 시각(t, 시뮬 절대 시각) - 심판 시각(nets.csv, 출발 기준). fix_poses와 같은 방법(달리는 중 같은 점의 시각 차 중앙값)"""
    a = np.genfromtxt(os.path.join(out, 'nets.csv'), delimiter=',', skip_header=1, invalid_raise=False)
    a = a[np.isfinite(a).all(1)]
    off = [r['t_pose'] - a[i, 0] for r in rows
           for i in [int(np.hypot(a[:, 1] - r['pose'][0], a[:, 2] - r['pose'][1]).argmin())]
           if np.hypot(a[i, 1] - r['pose'][0], a[i, 2] - r['pose'][1]) < .01 and a[i, 4] > .3]
    return float(np.median(off))


def forward_bev(net, img, scan, us):
    """model.forward의 격자 형식 길만 그대로 다시 밟는다(중간값 P·bev_head 입력 x를 꺼내려고)"""
    c1 = net.layer1(net.stem(img)); c2 = net.layer2(c1); c3 = net.layer3(c2)
    up = lambda t: F.interpolate(t, size=c1.shape[2:], mode='bilinear', align_corners=False)
    p = net.smooth(net.lat[0](c1) + up(net.lat[1](c2)) + up(net.lat[2](c3)))
    x = torch.cat([net.bev(p, '2'), sensor_grid(scan, us, BEV_CELL, BEV_SHAPE).to(p.dtype),
                   net.cam_ok2.expand(len(p), -1, -1, -1).to(p.dtype)], 1)
    return p, x, net.bev_head(x).float()


def box_mask(box):
    i, j = np.mgrid[0:BEV_SHAPE[0], 0:BEV_SHAPE[1]]
    x, y = GRID_X[0] + (i + .5) * BEV_CELL, GRID_Y[0] + (j + .5) * BEV_CELL
    return (x >= box[0]) & (x < box[1]) & (y >= box[2]) & (y < box[3])


def to_view(a):
    """격자(앞뒤 i, 좌우 j: +j가 왼쪽) → 그림(앞이 위, 왼쪽이 왼쪽), 2배 크기"""
    return cv2.resize(np.ascontiguousarray(a[::-1, ::-1]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def diverge(a, lim):
    """+는 빨강(있음 쪽 근거), -는 파랑(없음 쪽 근거)"""
    t = np.clip(a / max(lim, 1e-9), -1, 1)
    out = np.full((*a.shape, 3), 255, np.float32)
    out[..., 0] -= np.clip(t, 0, 1) * 255; out[..., 1] -= np.abs(t) * 255; out[..., 2] -= np.clip(-t, 0, 1) * 255
    return out.astype(np.uint8)


def label(im, s, y=22):
    cv2.putText(im, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
    cv2.putText(im, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict(x[2:].split('=', 1) for x in sys.argv[1:] if x.startswith('--'))
    pt, out, dst, t0, t1 = a[0], a[1].rstrip('/'), a[2], float(a[3]), float(a[4])
    ch = CHANNELS.index(opt.get('ch', 'obs'))
    box = [float(v) for v in opt.get('box', '0,1.5,-1,1').split(',')]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(pt, dev)
    cfg = json.load(open(os.path.join(out, 'config.json')))
    bright = cfg.get('BRIGHTEN') != '0'
    scenes, seed_at = run_scenes(out, 0)
    rows = [json.loads(l) for l in open(os.path.join(out, 'shots', 'samples.jsonl'))]
    off = judge_offset(out, rows)
    rows = fix_poses(out, rows)
    rows = [dict(r, scene=seed_at(r['t']), tj=r['t'] - off) for r in rows if t0 <= r['t'] - off <= t1]
    k = max(1, len(rows) // int(opt.get('max', 6)))
    rows = rows[::k][:int(opt.get('max', 6))]
    assert rows, f'{t0}~{t1}초 사진 없음'
    with open(os.path.join(out, 'shots', 'scenes.jsonl'), 'w') as f:
        f.writelines(json.dumps(s) + '\n' for s in scenes)
    ds = Shots(os.path.join(out, 'shots'), rows, False)            # 정답 격자만 쓴다(사진은 아래에서 노드와 같게 다시 만듦)
    inbox = torch.tensor(box_mask(box), device=dev)
    lines, tiles = [], []
    for n, r in enumerate(rows):
        raw = cv2.imread(os.path.join(out, 'shots', r['img']))
        img = prep(brighten(raw) if bright else raw)[None].to(dev)
        scan = torch.tensor(np.float32(r['scan']))[None].to(dev); us = torch.tensor(np.float32(r['us']))[None].to(dev)
        truth = ds[n]['bev'][ch].to(dev).bool()
        p, x, bev = forward_bev(net, img, scan, us)
        p.retain_grad(); x.retain_grad()
        pred = bev[0, ch] > 0
        reg = inbox & (truth | pred)
        if not reg.any():
            lines.append(f"{r['tj']:.1f}초: 구역에 정답·예측 칸 없음"); continue
        bev[0, ch][reg].sum().backward()
        # 1) 사진 Grad-CAM (P 층)
        cam = torch.relu((p.grad.mean((2, 3), keepdim=True) * p).sum(1))[0].detach().float().cpu().numpy()
        cam = cv2.resize(cam / max(cam.max(), 1e-9), (raw.shape[1], raw.shape[0]))
        vis = brighten(raw)                                           # 보기 편하게 밝혀서 그림(그물 입력과는 별개)
        hm = cv2.addWeighted(vis, .5, cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), .5, 0)
        # 2) 격자 기울기×입력: 칸마다 사진 몫(0~63)·라이다 몫(64,65)·초음파 몫(66)
        gi = (x.grad * x)[0].detach().float()
        part = dict(cam=gi[:64].sum(0), lidar=gi[64:66].sum(0), us=gi[66])
        tot = {kk: float(v.sum()) for kk, v in part.items()}
        lim = float(max(v.abs().max() for v in part.values()))
        # 3) 지우기
        with torch.no_grad():
            cnt = lambda b: int(((b[0, ch] > 0) & reg).sum())
            zero_img = prep(np.full_like(raw, 0) + np.uint8([104, 116, 124]))[None].to(dev)   # ImageNet 평균색(BGR) = 그물 입력 0
            base = cnt(bev)
            no_img = cnt(forward_bev(net, zero_img, scan, us)[2])
            no_li = cnt(forward_bev(net, img, torch.zeros_like(scan), us)[2])
            no_us = cnt(forward_bev(net, img, scan, torch.zeros_like(us))[2])
        tr_n, pr_n = int((truth & inbox).sum()), int((pred & inbox).sum())
        hit = int((truth & pred & inbox).sum())
        s = (f"{r['tj']:.1f}초 {CHANNELS[ch]}: 상자 안 정답 {tr_n}칸, 예측 {pr_n}칸(맞음 {hit}) | 근거 합 사진 {tot['cam']:+.1f} 라이다 {tot['lidar']:+.1f} "
             f"초음파 {tot['us']:+.1f} | 지우면 예측 {base}칸 → 사진 없음 {no_img}, 라이다 없음 {no_li}, 초음파 없음 {no_us}")
        lines.append(s)
        # 그림: 정답·예측 겹침(초록=정답만, 빨강=예측만, 노랑=둘 다) + 상자
        t_np, p_np, b_np = truth.cpu().numpy(), pred.cpu().numpy(), box_mask(box)
        ov = np.full((*BEV_SHAPE, 3), 40, np.uint8)
        ov[t_np & ~p_np] = (0, 200, 0); ov[p_np & ~t_np] = (0, 0, 230); ov[t_np & p_np] = (0, 230, 230)
        edge = b_np ^ cv2.erode(b_np.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ov[edge] = (255, 255, 255)
        car = np.zeros(BEV_SHAPE, bool); ci, cj = int(-GRID_X[0] / BEV_CELL), int(-GRID_Y[0] / BEV_CELL)
        car[ci - 4:ci + 4, cj - 2:cj + 3] = True; ov[car] = (255, 0, 255)          # 뒷축 가운데(차 기준 원점)
        panels = [to_view(ov), to_view(diverge(part['cam'].cpu().numpy(), lim)), to_view(diverge(part['lidar'].cpu().numpy(), lim))]
        for im, tt in zip(panels, (f'{CHANNELS[ch]} truth(G) pred(R) both(Y)', 'grad*input: camera', 'grad*input: lidar')):
            label(im, tt)
        H = panels[0].shape[0]
        hm = cv2.resize(hm, (int(hm.shape[1] * H / hm.shape[0]), H))
        label(hm, f"{r['tj']:.1f}s  {os.path.basename(r['img'])}  Grad-CAM(P)")
        tiles.append(np.hstack([hm] + panels))
        print(s, flush=True)
    if tiles:
        w = max(t.shape[1] for t in tiles)
        cv2.imwrite(dst, np.vstack([np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.splitext(dst)[0] + '.txt', 'w') as f:
        f.write(f'{pt}\n{out}  채널 {CHANNELS[ch]}  상자 {box}  밝기보정 {bright}\n' + '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
