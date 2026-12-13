"""미션 1 인지부 원인 추적: 신호 판단을 Grad-CAM과 칸별 점수 지도로 그린다(2026-12-13, Gazebo 합친 시험에서 초록불을 빨강으로 읽음).
신호 머리(model.light_head)는 layer2 특징의 위쪽 2/5에서 칸마다 (없음, 빨강, 초록) 점수를 내고 가장 큰 칸 값을 답으로 쓴다.
→ 칸별 점수 지도가 곧 '어느 자리를 그 색으로 봤는지'. Grad-CAM은 답(가장 높은 색)의 기울기로 layer2 전체에서 근거가 된 자리를 본다.
사용(저장소 루트): python3 -m mission1.explain_perception <인지 .pt> <출력 .jpg> <사진...>
  사진은 Gazebo 원본(/camera/image_sim, 어두움)이면 --bright(노드와 같게 brighten), 이미 밝은 사진이면 빼고."""
import os
import sys

import cv2
import numpy as np
import torch

from mission1.labels import brighten
from mission1.model import prep
from mission1.view_perception import load_net

NAMES = ('none', 'RED', 'GREEN')


# ■ 역할: 사진 한 장 → 신호 확률, 칸별 빨강·초록 점수 지도, Grad-CAM 지도(모두 사진 크기)
def explain(net, img, dev):
    x = prep(img)[None].to(dev)
    c2 = net.layer2(net.layer1(net.stem(x)))                   # model.forward와 같은 길(신호 머리에 필요한 부분만)
    c2.retain_grad()
    m = net.light_head(c2[:, :, :c2.shape[2] * 2 // 5]).float()  # (1, 3, h, w) 칸별 점수
    logit = m.amax((2, 3))[0]
    k = int(logit.argmax())
    logit[k].backward()
    w = c2.grad.mean((2, 3), keepdim=True)                     # Grad-CAM: 채널별 평균 기울기 = 무게
    cam = torch.relu((w * c2).sum(1))[0].detach().float().cpu().numpy()
    H, W = img.shape[:2]
    up = lambda a, rows: cv2.resize(a, (W, int(H * rows)), interpolation=cv2.INTER_LINEAR)
    score = m[0].detach().cpu().numpy()                          # 칸별 (없음, 빨강, 초록)
    prob = torch.softmax(logit.detach(), 0).cpu().numpy()
    full = lambda a: np.vstack([up(a, 2 / 5), np.full((H - int(H * 2 / 5), W), a.min(), np.float32)])
    return prob, k, full(score[1]), full(score[2]), up(cam, 1.0)


def heat(img, a, lo=None, hi=None):
    lo, hi = (a.min() if lo is None else lo), (a.max() if hi is None else hi)
    c = cv2.applyColorMap((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.5, c, 0.5, 0)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    pt, out, files = a[0], a[1], a[2:]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(pt, dev)
    rows = []
    for f in files:
        img = cv2.imread(f)
        img = brighten(img) if '--bright' in sys.argv else img
        prob, k, red, green, cam = explain(net, img, dev)
        lo, hi = min(red.min(), green.min()), max(red.max(), green.max())   # 빨강·초록 지도는 같은 눈금
        t = [img.copy(), heat(img, red, lo, hi), heat(img, green, lo, hi), heat(img, cam)]
        lab = [f"{os.path.basename(f)}  ->  {NAMES[k]}  (none {prob[0]:.2f} red {prob[1]:.2f} green {prob[2]:.2f})",
               f'RED score map (max {red.max():.1f})', f'GREEN score map (max {green.max():.1f})', f'Grad-CAM for {NAMES[k]} (layer2)']
        for im, s in zip(t, lab):
            cv2.putText(im, s, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(im, s, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        rows.append(cv2.resize(np.hstack(t), None, fx=0.5, fy=0.5))
        print(f'{os.path.basename(f)}: {NAMES[k]}  확률 없음 {prob[0]:.3f} 빨강 {prob[1]:.3f} 초록 {prob[2]:.3f}')
    cv2.imwrite(out, np.vstack(rows))


if __name__ == '__main__':
    main()
