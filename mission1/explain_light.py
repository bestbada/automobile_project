"""미션 1 인지부 원인 추적: 신호 출력(없음·빨강·초록)이 틀린 사진을 거슬러 올라간다(2026-12-13, 사용자).
Gazebo 시험의 인지 실패 사진(gz_failures 폴더)에서 신호가 틀린 장을 골라 그림 한 줄씩 만든다.

보는 것 3가지(한 줄 = 사진 한 장)
  1) 원본: 사진과 정답·예측, 세 점수(로짓)
  2) 신호 머리 점수 지도: 그물은 사진 위쪽 40% 칸마다 '없음·빨강·초록' 점수를 내고 가장 큰 칸을 쓴다(model.light_head).
     예측한 색의 칸별 점수를 겹쳐 '어디를 보고 그 색이라 했나'를 본다. 흰 십자 = 가장 큰 칸(실제로 답을 정한 곳)
  3) Grad-CAM(layer2 특징): 예측한 색 점수가 사진의 어디에 기댔나. 신호 머리가 '가장 큰 칸'만 쓰므로(amax) 기울기는 그 칸 한 점에 몰린다
  4) 확대: 가장 큰 칸 주변(원본 해상도)을 4배로. 그물이 무엇을 신호등으로 봤는지 눈으로 확인
그물 입력은 시험 때 인지 노드와 같다(밝기 보정 없음, BRIGHTEN=0 시험).

사용(저장소 루트): python3 -m mission1.explain_light <인지 .pt> <gz_failures 폴더> <출력 .jpg> <사진 이름> ...
  사진 이름 = samples.jsonl의 img 끝부분(예: long1_night_A_00030). 같은 이름 .txt에 숫자를 남긴다."""
import json
import os
import sys

import cv2
import numpy as np
import torch

from mission1.model import prep
from mission1.train import Shots
from mission1.gpu_aug import finish
from mission1.view_perception import load_net

NAMES = ['없음', '빨강', '초록']
EN = ['none', 'RED', 'GREEN']


def heat(img, m):
    """m(0~1 지도)을 사진 크기로 키워 붉게 겹친다"""
    m = cv2.resize(m.astype(np.float32), (img.shape[1], img.shape[0]))
    c = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, .55, c, .45, 0)


def main():
    pt, src, out, want = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    net = load_net(pt, 'cpu')
    rows = [json.loads(l) for l in open(f'{src}/samples.jsonl')]
    pick = [r for r in rows if any(r['img'].endswith(w + '.png') for w in want)]
    ds = Shots(src, pick, False)                                       # 정답(신호 상태)만 쓰려고. 그물 입력은 아래에서 원본으로
    feat = {}
    net.layer2.register_forward_hook(lambda m, i, o: feat.__setitem__('c2', o))
    tiles, txt = [], []
    for k, r in enumerate(pick):
        lab = int(finish({kk: v[None] for kk, v in ds[k].items()}, noise=False)['light'][0])
        raw = cv2.imread(os.path.join(src, r['img']))
        img = prep(raw)[None].requires_grad_(False)
        o = net(img, torch.tensor([r['scan']], dtype=torch.float32), torch.tensor([r['us']], dtype=torch.float32))
        c2 = feat['c2']; top = c2[:, :, :c2.shape[2] * 2 // 5]
        smap = net.light_head(top)[0].detach()                          # (3, h, w) 칸별 점수
        logit = o['light'][0]; pred = int(logit.argmax())
        vis = cv2.resize(raw, (512, 288))
        H = int(288 * 2 / 5)                                            # 신호 머리가 보는 위쪽 40%
        # 2) 예측 색 칸별 점수 지도(0~1로), 가장 큰 칸 표시
        cls = pred if pred != 0 else lab                                # '없음'으로 놓친 장은 정답 색 지도를 본다(어디서 그 색을 못 찾았나)
        m = smap[cls].numpy(); mm = (m - m.min()) / (m.max() - m.min() + 1e-6)
        sm = vis.copy(); sm[:H] = heat(vis[:H], mm)
        iy, ix = np.unravel_index(m.argmax(), m.shape)
        cy, cx = int((iy + .5) * H / m.shape[0]), int((ix + .5) * 512 / m.shape[1])
        cv2.drawMarker(sm, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.line(sm, (0, H), (512, H), (255, 255, 255), 1)

        # 3) Grad-CAM: 목표 점수의 layer2 특징 기울기
        def cam(cls):
            net.zero_grad()
            o2 = net(img, torch.tensor([r['scan']], dtype=torch.float32), torch.tensor([r['us']], dtype=torch.float32))
            f = feat['c2']; f.retain_grad()
            o2['light'][0, cls].backward()
            w = f.grad[0].mean((1, 2))
            g = torch.relu((w[:, None, None] * f[0]).sum(0)).detach().numpy()
            return heat(vis, g / (g.max() + 1e-6))
        g_pred = cam(cls)
        X, Y = int(cx * raw.shape[1] / 512), int(cy * raw.shape[0] / 288)    # 가장 큰 칸(원본 좌표)
        x0, y0 = min(max(X - 64, 0), raw.shape[1] - 128), min(max(Y - 36, 0), raw.shape[0] - 72)
        g_lab = cv2.resize(raw[y0:y0 + 72, x0:x0 + 128], (512, 288), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(g_lab, ((X - x0) * 4, (Y - y0) * 4), (255, 255, 255), cv2.MARKER_CROSS, 40, 2)
        s = ' '.join(f'{EN[i]} {float(logit[i]):+.1f}' for i in range(3))
        cv2.putText(vis, f'label {EN[lab]} / pred {EN[pred]}', (6, 24), 0, .7, (0, 255, 255), 2)
        cv2.putText(vis, s, (6, 50), 0, .55, (0, 255, 255), 2)
        cv2.putText(sm, f'{EN[cls]} score map (top 40%)', (6, 24), 0, .6, (255, 255, 255), 2)
        cv2.putText(g_pred, f'Grad-CAM: {EN[cls]}', (6, 24), 0, .6, (255, 255, 255), 2)
        cv2.putText(g_lab, 'zoom x4 at max cell', (6, 24), 0, .6, (255, 255, 255), 2)
        tiles.append(np.hstack([vis, sm, g_pred, g_lab]))
        txt.append(f"{os.path.basename(r['img'])}: 정답 {NAMES[lab]}, 예측 {NAMES[pred]} | 점수 {s} | "
                   f"{NAMES[cls]} 점수가 가장 큰 칸: 사진 위쪽 40% 안 ({cx}, {cy})/512×{H}")
    cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    open(out.rsplit('.', 1)[0] + '.txt', 'w').write(f'{pt}\n{src}\n' + '\n'.join(txt) + '\n')
    print('\n'.join(txt))


if __name__ == '__main__':
    main()
