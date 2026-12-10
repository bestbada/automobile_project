"""주행 결과 그림: 맵 위에 궤적(색 = 속도)과 판정 이벤트. 사용: plot_run(env, 'out.png')"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common.config import CFG
from maps.plot_tracks import draw

SPEC = CFG['vehicle']


def plot_run(env, path):
    fig, ax = plt.subplots(figsize=(9, 8))
    draw(ax, env.track)
    log = np.array(env.log)
    sc = ax.scatter(log[:, 1], log[:, 2], c=log[:, 4], s=6, cmap='plasma', vmin=0, vmax=SPEC['v_max'], zorder=3)
    fig.colorbar(sc, ax=ax, label='speed m/s', shrink=.6)
    for t, name, v in env.judge.events:
        i = min(np.searchsorted(log[:, 0], t), len(log) - 1)
        ax.annotate(f'{name} {v:.2f}', log[i, 1:3], color='yellow', fontsize=8, zorder=4)
    x0, x1, y = SPEC['rear'], SPEC['front'], SPEC['width'] / 2
    box = np.array([[x0, y], [x1, y], [x1, -y], [x0, -y]])
    c, s = np.cos(log[-1, 3]), np.sin(log[-1, 3])
    ax.fill(*(box @ np.array([[c, s], [-s, c]]) + log[-1, 1:3]).T, color='orange', zorder=4)
    fig.savefig(path, dpi=100)
    plt.close(fig)
