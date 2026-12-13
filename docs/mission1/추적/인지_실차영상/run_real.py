"""실차 측정 주행 영상(640×480)에 인지 그물을 돌려, 시뮬에서만 배운 그물이 실제 카메라에서도 선·장애물·신호를 보는지 확인한다.
사용(저장소 루트, ROS 환경): python3 docs/mission1/추적/인지_실차영상/run_real.py <인지 .pt> <결과 폴더> [몇 장마다=15]
- 640×480은 16:9 센서의 가운데 4:3을 자른 것(화면 속 라이다 폭으로 확인, README 1절) → 1.2배 키워 1024×576 가운데에 놓고 좌우 128px은 검정.
- 초음파는 기록이 없어 0(학습에서 '못 잼'과 같은 값). 라이다는 같은 시각에 가장 가까운 한 바퀴(1080 → 360).
- 결과: 장면 그림(왼쪽 그물 입력 + 선·장애물 칸을 화면에 되비춤, 오른쪽 위에서 본 격자 + 라이다 점), 숫자 요약 summary.json"""
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from mission1.bev import BEV_CELL, BEV_SHAPE, BEV_X, BEV_Y, CHANNELS  # noqa: E402
from mission1.labels import brighten, pixel  # noqa: E402
from mission1.model import prep, to_output  # noqa: E402
from mission1.view_perception import load_net  # noqa: E402

DATA = 'common/calibration/measure_20261211/data/20261211'
PAD = 128                       # 1024 폭에서 실차 4:3 화면이 차지하지 못하는 좌우 폭
LIDAR_X = 0.75                  # sim2d.yaml lidar x
COLORS = {'obs': (0, 0, 255), 'left': (0, 220, 255), 'dash': (255, 255, 255), 'right': (255, 120, 0), 'stop': (255, 0, 255)}
LIGHT = ['없음', '빨강', '초록']

# 격자 칸 가운데 → 화면 화소(바닥 높이 0)
i, j = np.mgrid[0:BEV_SHAPE[0], 0:BEV_SHAPE[1]]
XY = np.c_[BEV_X[0] + (i.ravel() + .5) * BEV_CELL, BEV_Y[0] + (j.ravel() + .5) * BEV_CELL]
UV, OK = pixel(np.c_[XY, np.zeros(len(XY))])
SEEN = (OK & (UV[:, 0] >= PAD) & (UV[:, 0] < 1024 - PAD)).reshape(BEV_SHAPE)   # 실차 화면에 실제로 들어오는 칸
UV = UV.reshape(*BEV_SHAPE, 2)


def to_input(frame):
    big = cv2.resize(frame, (768, 576), interpolation=cv2.INTER_LINEAR)
    img = np.zeros((576, 1024, 3), np.uint8)
    img[:, PAD:1024 - PAD] = brighten(big)      # 밝기는 실제 화면만으로 맞춘다(검은 띠가 평균을 끌어내리지 않게)
    return img


def scan360(r):
    return np.nan_to_num(np.asarray(r[::3][:360], np.float32), posinf=0.0)   # perception_node와 같은 변환


def white(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170)).astype(np.uint8)
    return cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0


def on_white(prob, img, xmax=2.5):
    """선 채널(실선·점선·정지선) 칸 중 화면에서 흰 화소 위에 떨어지는 비율. 매트 밖 복도 바닥(밝음)을 피하려 앞 xmax m 안만"""
    w, hit, n = white(img), 0, 0
    near = (XY[:, 0] < xmax).reshape(BEV_SHAPE) & SEEN
    for c in range(1, len(CHANNELS)):
        k = (prob[c] > .5) & near
        uv = np.clip(np.round(UV[k]).astype(int), 0, [1023, 575])
        hit += int(w[uv[:, 1], uv[:, 0]].sum())
        n += len(uv)
    return hit, n


def recall(prob, img, xmax=2.5):
    """흰 테이프 칸(화면에서 흰 화소에 떨어지는 바닥 칸) 중 그물 선 칸 5cm 안에 있는 비율. 매트 안 앞 xmax m만"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    w = (hsv[..., 1] < 60) & (hsv[..., 2] > 170)
    near = (XY[:, 0] < xmax).reshape(BEV_SHAPE) & SEEN
    uv = np.clip(np.round(UV).astype(int), 0, [1023, 575])
    tape = w[uv[..., 1], uv[..., 0]] & near
    lines = (prob[1:] > .5).any(0).astype(np.uint8)
    got = cv2.dilate(lines, np.ones((5, 5), np.uint8)) > 0
    return int((tape & got).sum()), int(tape.sum())


def top_view(prob, scan, scale=2):
    v = np.full((*BEV_SHAPE, 3), 40, np.uint8)
    v[~SEEN] = 15
    for c, name in enumerate(CHANNELS):
        v[prob[c] > .5] = COLORS[name]
    a = np.deg2rad(np.linspace(-180, 180, 360, endpoint=False))
    keep = scan > 0
    px, py = LIDAR_X + scan[keep] * np.cos(a[keep]), scan[keep] * np.sin(a[keep])
    ii, jj = ((px - BEV_X[0]) / BEV_CELL).astype(int), ((py - BEV_Y[0]) / BEV_CELL).astype(int)
    m = (ii >= 0) & (ii < BEV_SHAPE[0]) & (jj >= 0) & (jj < BEV_SHAPE[1])
    v[ii[m], jj[m]] = (0, 255, 0)
    v = v[::-1, ::-1]                            # 위 = 앞(+x), 왼쪽 = +y
    return cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def overlay(img, prob):
    out = img.copy()
    for c, name in enumerate(CHANNELS):
        k = (prob[c] > .5) & SEEN
        for u, v in np.round(UV[k]).astype(int):
            cv2.circle(out, (u, v), 2, COLORS[name], -1)
    return out


def main():
    pt, out = sys.argv[1], sys.argv[2]
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    os.makedirs(out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(pt, dev)
    f = lambda v: torch.tensor(v[None], dtype=torch.float32, device=dev)
    runs, total = {}, dict(frames=0, light=[0, 0, 0], stop=0, obs_cells=[], white_hit=0, white_n=0, tape_hit=0, tape_n=0)
    for d in sorted(glob.glob(f'{DATA}/run_*')):
        if not os.path.exists(f'{d}/cam.mp4'):
            continue
        name = os.path.basename(d)
        ft = np.array([float(r['t']) for r in csv.DictReader(open(f'{d}/frames.csv'))])
        li = np.load(f'{d}/lidar.npz')
        cap = cv2.VideoCapture(f'{d}/cam.mp4')
        st = dict(frames=0, light=[0, 0, 0], stop=0, white_hit=0, white_n=0, tape_hit=0, tape_n=0)
        for k in range(len(ft)):
            ok, fr = cap.read()
            if not ok:
                break
            if k % every:
                continue
            img = to_input(fr)
            scan = scan360(li['r'][np.argmin(np.abs(li['t'] - ft[k]))])
            us = np.zeros(6, np.float32)
            with torch.no_grad():
                raw = net(prep(img)[None].to(dev), f(scan), f(us))
            o = to_output(raw)
            prob = raw['bev'][0].float().sigmoid().cpu().numpy()
            h, n = on_white(prob, img)
            st['frames'] += 1
            st['light'][o.light_state] += 1
            st['stop'] += o.stopline_exists
            st['white_hit'] += h
            st['white_n'] += n
            h, n = recall(prob, img)
            st['tape_hit'] += h
            st['tape_n'] += n
            total['obs_cells'].append(int(((prob[0] > .5) & SEEN).sum()))
            if k % (every * 10) == 0:            # 장면 그림은 열 장에 한 장
                left = overlay(img, prob)
                txt = f'{name} #{k}  신호 {LIGHT[o.light_state]}  정지선 {"있음" if o.stopline_exists else "없음"}'
                right = top_view(prob, scan)
                canvas = np.zeros((576, 1024 + right.shape[1], 3), np.uint8)
                canvas[:, :1024] = left
                canvas[:right.shape[0], 1024:] = right
                cv2.putText(canvas, f'{name} #{k}', (PAD + 8, 30), 0, .9, (0, 255, 255), 2)
                cv2.imwrite(f'{out}/{name}_{k:04d}.jpg', canvas)
                print(txt, flush=True)
        runs[name] = st
        for key in ('frames', 'stop', 'white_hit', 'white_n', 'tape_hit', 'tape_n'):
            total[key] += st[key]
        total['light'] = [a + b for a, b in zip(total['light'], st['light'])]
    oc = np.array(total.pop('obs_cells'))
    total['obs_cells_median'] = float(np.median(oc))
    total['white_ratio'] = total['white_hit'] / max(total['white_n'], 1)
    total['tape_recall'] = total['tape_hit'] / max(total['tape_n'], 1)
    json.dump(dict(total=total, runs=runs), open(f'{out}/summary.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(total, ensure_ascii=False))


if __name__ == '__main__':
    main()
