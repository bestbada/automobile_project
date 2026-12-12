"""인지부 결과를 창으로 본다: Gazebo에서 찍은 카메라 사진마다 정답과 그물 예측을 나란히.
사용(저장소 루트, ROS 환경): python3 -m mission1.view_perception <촬영 폴더> <인지 .pt> [첫 번호=0]
키: → / 스페이스 다음, ← 이전, a 자동 넘김 켜기/끄기, q 닫기.
위 왼쪽 = 지금 인지한 내용(예측), 위 오른쪽 = 인지·정답 비교표(틀린 항목 빨강),
아래 왼쪽 = 정답(차선 빨·노·파 점, 정지선 분홍, 장애물 초록 점),
아래 오른쪽 = 위에서 본 장애물 격자(초록 맞음, 빨강 놓침, 파랑 헛것, 차는 주황)."""
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from common.interfaces import GREEN, GRID_X, GRID_Y, LANE_X, RED
from mission1.labels import brighten, draw, label
from mission1.model import Model, prep, to_output
from mission1.scene import scene_track

LIGHT = {RED: '빨강', GREEN: '초록'}
LANE_TOL_CM = 2.0        # 선 사이 최대 좌우 차이가 이보다 크면 비교표에서 빨갛게


# ■ 역할: 사진 한 장과 센서값으로 인지 그물을 돌려 인지 출력을 만든다(학습 때와 같은 전처리).
def predict(net, dev, raw, scan, us):
    f = lambda v: torch.tensor([v], dtype=torch.float32, device=dev)
    with torch.no_grad():
        pred = to_output(net(prep(brighten(raw))[None].to(dev), f(scan), f(us)))
    pred.occ_grid = (pred.occ_grid > 0.5).astype(np.float32)      # draw는 0이 아닌 칸을 다 그리므로 확률을 0/1로 바꾼다
    pred.conf[2] = 1.0                                              # 신호 없음을 'ignore'가 아닌 '-'로 그리게
    return pred


# ■ 역할: 2×2 창에 그린다. 위 왼쪽 인지, 위 오른쪽 비교표, 아래 왼쪽 정답, 아래 오른쪽 장애물 격자.
def render(ax, raw, sc, pose, truth, pred, head):
    for a, lab, name in ((ax[0, 0], pred, '지금 인지한 내용'), (ax[1, 0], truth, '정답')):
        a.clear()
        a.imshow(draw(raw.copy(), lab, sc, pose)[..., ::-1])
        a.set_title(name)
        a.axis('off')

    t, p = truth.occ_grid > 0, pred.occ_grid > 0
    rgb = np.full(t.shape + (3,), 0.15)
    rgb[t & p], rgb[t & ~p], rgb[~t & p] = (0.2, 0.9, 0.2), (1, 0.2, 0.2), (0.3, 0.5, 1)
    a = ax[1, 1]
    a.clear()
    # 격자 [x, y]를 위가 앞(+x), 왼쪽이 +y가 되게 돌려 그린다
    a.imshow(rgb[::-1, ::-1], extent=(GRID_Y[1], GRID_Y[0], GRID_X[0], GRID_X[1]))
    a.add_patch(plt.Rectangle((-0.15, -0.2), 0.3, 0.75, color='orange'))
    a.set_title('장애물 격자 (초록 맞음 / 빨강 놓침 / 파랑 헛것)')
    a.set_xlabel('왼쪽 ← y(m) → 오른쪽')

    # 차선: 차 앞 고정 거리 10곳(LANE_X)에서 예측 선과 정답 선이 옆으로 얼마나 떨어졌는지, 선마다 평균·최대(cm)
    span = lambda o, i: (f'{LANE_X[o.lane_vis[i] > 0].min():.1f}~{LANE_X[o.lane_vis[i] > 0].max():.1f} m'
                         if o.lane_vis[i].any() else '안 보임')
    lanes = []
    for i, n in enumerate(('왼쪽 선', '가운데 선', '오른쪽 선')):
        both = (truth.lane_vis[i] > 0) & (pred.lane_vis[i] > 0)
        gap = np.abs(truth.lane_y[i] - pred.lane_y[i])[both] * 100
        diff = f'평균 {gap.mean():.1f} / 최대 {gap.max():.1f} cm' if both.any() else ''
        lanes.append((n, span(pred, i), span(truth, i), diff, bool(both.any()) and gap.max() > LANE_TOL_CM))
    stop = lambda o: f'{o.stopline_dist:.2f} m' if o.stopline_exists else '없음'
    both = truth.stopline_exists and pred.stopline_exists
    light = lambda o: LIGHT.get(o.light_state, '없음')
    # (항목, 인지, 정답, 차이, 틀림 여부)
    table = lanes + [
             ('정지선', stop(pred), stop(truth),
              f'{abs(pred.stopline_dist - truth.stopline_dist) * 100:.1f} cm' if both else ('' if pred.stopline_exists == truth.stopline_exists else '틀림'),
              pred.stopline_exists != truth.stopline_exists or (both and abs(pred.stopline_dist - truth.stopline_dist) > 0.05)),
             ('신호', light(pred), light(truth), '' if pred.light_state == truth.light_state else '틀림', pred.light_state != truth.light_state),
             ('장애물 칸', f'{p.sum()}', f'{t.sum()}', f'놓침 {(t & ~p).sum()} / 헛것 {(~t & p).sum()}', (t ^ p).sum() > 0)]
    a = ax[0, 1]
    a.clear()
    a.axis('off')
    tb = a.table(cellText=[r[:4] for r in table], colLabels=['항목', '인지', '정답', '차이'], loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(12)
    tb.scale(1, 1.8)
    for i, r in enumerate(table, 1):
        for j in range(4):
            tb[i, j].set_text_props(color='red' if r[4] else 'black', fontweight='bold' if r[4] else 'normal')
    a.set_title(head, fontsize=10)


def load_net(pt, dev):
    net = Model().to(dev)
    net.load_state_dict(torch.load(pt, map_location=dev))
    return net.eval()


def setup_fig():
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    plt.rcParams['figure.raise_window'] = False      # plt.pause가 매번 창을 맨 앞으로 끌어올리지 않게
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for a in ax.flat:
        a.axis('off')
    return fig, ax


def main():
    src, pt = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    scenes = {s['seed']: s for s in map(json.loads, open(os.path.join(src, 'scenes.jsonl')))}
    rows = [json.loads(l) for l in open(os.path.join(src, 'samples.jsonl'))]
    tracks = {}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(pt, dev)
    fig, ax = setup_fig()
    state = dict(k=k, auto=False)

    def show():
        r = rows[state['k']]
        sc = scenes[r['scene']]
        tr = tracks.setdefault(r['scene'], scene_track(sc))
        raw = cv2.imread(os.path.join(src, r['img']))
        render(ax, raw, sc, r['pose'], label(sc, r['pose'], tr), predict(net, dev, raw, r['scan'], r['us']),
               f'인지 vs 정답   사진 {state["k"] + 1}/{len(rows)}  장면 {r["scene"]}\n'
               '→/스페이스 다음   ← 이전   a 자동 넘김' + (' (켜짐)' if state['auto'] else '') + '   q 닫기')
        fig.canvas.draw_idle()

    def key(e):
        if e.key in ('right', ' '):
            state['k'] = (state['k'] + 1) % len(rows)
        elif e.key == 'left':
            state['k'] = (state['k'] - 1) % len(rows)
        elif e.key == 'a':
            state['auto'] = not state['auto']
        else:
            return
        show()

    fig.canvas.mpl_connect('key_press_event', key)
    show()
    fig.tight_layout()
    while plt.fignum_exists(fig.number):
        plt.pause(1.0)
        if state['auto'] and plt.fignum_exists(fig.number):
            state['k'] = (state['k'] + 1) % len(rows)
            show()


if __name__ == '__main__':
    main()
