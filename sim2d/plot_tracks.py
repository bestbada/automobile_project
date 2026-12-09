"""맵 미리보기. 사용(저장소 루트): python3 -m sim2d.plot_tracks <출력.png> [맵 수=18] [첫 시드=0]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sim2d.trackgen import make_track, official_track

COLOR = {'green': 'limegreen', 'red': 'red', 'plain': 'white'}


def draw(ax, tr):
    w = tr.lane_pitch
    closed = lambda p: np.vstack([p, p[:1]])
    inner, outer = closed(tr.line(w)), closed(tr.line(-w))
    ax.fill(*outer.T, color='#4d4a4a')
    ax.fill(*inner.T, color='#8a8f8a')
    ax.plot(*inner.T, 'w', lw=1)
    ax.plot(*outer.T, 'w', lw=1)
    ax.plot(*closed(tr.center).T, 'w--', lw=.7)
    for t in tr.stops:
        # 신호등은 마지막 통과 때의 색, 정차구역은 노란 테두리
        ax.plot(*tr.xy(np.full(2, t.s), np.array([-w, w]))[0].T, color=COLOR[t.states[-1] if t.states else 'plain'], lw=3)
        if t.zone_len:
            s = t.s - np.array([0, 0, 1, 1, 0]) * t.zone_len
            ax.plot(*tr.xy(s, np.array([-w, w, w, -w, -w]))[0].T, color='gold', lw=.8)
    for i, o in enumerate(tr.obstacles, 1):
        ax.fill(*o.poly.T, color='deepskyblue')
        ax.annotate(str(i), o.poly.mean(0), ha='center', va='center', fontsize=6)
    p, h = tr.xy(tr.start_s, tr.lane_d(tr.home_lane))
    ax.quiver(*p, np.cos(h), np.sin(h), color='orange', scale=12, width=.012)
    ax.set_title(f'{tr.name}  {tr.length:.0f}m', fontsize=8)
    ax.set_aspect('equal')
    ax.axis('off')


def main():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 18
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tracks = [official_track('A'), official_track('B')] + [make_track(first + i) for i in range(n)]
    cols = 5
    rows = -(-len(tracks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.8), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, tr in zip(axes.flat, tracks):
        draw(ax, tr)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=110)


if __name__ == '__main__':
    main()
