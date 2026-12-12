"""2D 시뮬 주행을 창에 실시간으로 보여준다(가제보 대신 눈으로 확인용).
사용(저장소 루트): python3 -m mission1.view [시드 또는 A/B=1000] [배속=1] [slip] [--model <판단부 model.pt>]
한 판이 끝나면 같은 창에서 다음 맵으로 넘어가고, 창을 닫으면 끝난다. --model이 없으면 정답 운전사(expert)가 운전한다.
--model 파일이 새로 저장되면(판단부 학습이 다음 회차를 저장) 다음 판부터 새 그물로 달린다.
초록 선 = 판단부가 낸 계획 경로, 빨간 점 = 판단부가 받은 장애물 격자(인지 출력)."""
import collections
import itertools
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from common.config import CFG
from common.interfaces import GREEN, PATH_X, RED
from maps.plot_tracks import draw
from maps.trackgen import official_track
from mission1.env import Mission1Env
from mission1.expert import expert
from mission1.memory import cells_to_points

SPEC = CFG['vehicle']
LIGHT = {RED: ('빨강', 'red'), GREEN: ('초록', 'limegreen')}
RESULT = dict(finish='완주', off_road='도로 이탈', collision='충돌', too_close='장애물에 너무 가까움',
              red_run='빨간불 통과', stuck='이유 없이 멈춤', timeout='시간 초과')


# ■ 역할: 운전사. 판단부 그물 파일을 주면 그물, 없으면 정답 운전사.
#   그물 파일이 새로 저장되면(학습이 다음 회차를 저장) 다음 판부터 새 그물로 바꾼다.
class Driver:
    def __init__(self, path):
        self.path, self.net, self.stamp = path, None, None

    def reload(self):
        """새 그물이 저장됐으면 불러오고 참을 돌려준다"""
        if not self.path or not os.path.exists(self.path) or os.path.getmtime(self.path) == self.stamp:
            return False
        import torch
        from mission1.decide import Net
        self.stamp = os.path.getmtime(self.path)
        sd = torch.load(self.path)
        self.net = Net(sd['mlp.0.weight'].shape[1] - 512)
        self.net.load_state_dict(sd)
        self.net.eval()
        return True

    def name(self):
        if self.net is None:
            return '정답 운전사' + (f' (그물 {os.path.basename(self.path)} 저장 대기 중)' if self.path else '')
        return f'그물 {os.path.basename(self.path)} (저장 {time.strftime("%H:%M:%S", time.localtime(self.stamp))})'

    def __call__(self, env, obs):
        if self.net is None:
            return expert(env.vehicle.state, env.track, env.judge.next_stop())
        import torch
        from mission1.decide import features, to_decision
        g, v = features(obs)
        with torch.no_grad():
            return to_decision(self.net(torch.tensor(g[None]), torch.tensor(v[None]))[0].numpy())


# ■ 역할: 맵 순서. A/B로 시작하면 A, B를 번갈아, 숫자면 그 시드부터 하나씩 늘려 간다.
def maps(key):
    if key in ('A', 'B'):
        while True:
            yield key, 0, official_track(key)
            key = 'B' if key == 'A' else 'A'
    for seed in itertools.count(int(key)):
        yield str(seed), seed, None


def main():
    a = sys.argv[1:]
    key = a[0] if a else '1000'
    speed = float(a[1]) if len(a) > 1 and a[1][0].isdigit() else 1.0
    drive = Driver(a[a.index('--model') + 1] if '--model' in a else None)
    drive.reload()

    plt.switch_backend('TkAgg')      # plot_tracks가 Agg(창 없음)로 바꿔 두므로 창 모드로 되돌린다
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    plt.rcParams['figure.raise_window'] = False      # plt.pause가 매번 창을 맨 앞으로 끌어올리지 않게
    fig, ax = plt.subplots(figsize=(10, 8))
    plt.show(block=False)
    x0, x1, y = SPEC['rear'], SPEC['front'], SPEC['width'] / 2
    box = np.array([[x0, y], [x1, y], [x1, -y], [x0, -y]])
    tally = collections.Counter()

    # 창을 닫을 때까지 맵을 바꿔 가며 계속 달린다
    for name, seed, track in maps(key):
        if not plt.fignum_exists(fig.number):
            break
        if drive.reload():
            tally.clear()                    # 새 그물이면 완주 집계를 새로 센다
        env = Mission1Env()
        obs, _ = env.reset(seed, track, slip='slip' in a)
        ax.clear()
        draw(ax, env.track)
        trail, = ax.plot([], [], color='orange', lw=1, zorder=3)
        car, = ax.fill([0], [0], color='orange', zorder=4)
        plan, = ax.plot([], [], color='lime', lw=2, zorder=5)
        occ, = ax.plot([], [], 'r.', ms=2, zorder=5)
        info = ax.text(0.01, 0.99, '', transform=ax.transAxes, va='top', fontsize=10, color='w',
                       bbox=dict(facecolor='black', alpha=.6), zorder=5)
        head = f'{drive.name()}   맵 {name}   이 그물 완주 {tally["finish"]}/{sum(tally.values())}'
        done = False
        while plt.fignum_exists(fig.number) and not done:
            obs, _, done, trunc, res = env.step(drive(env, obs))
            done = done or trunc
            st = env.vehicle.state
            c, s = np.cos(st.yaw), np.sin(st.yaw)
            car.set_xy(box @ np.array([[c, s], [-s, c]]) + [st.x, st.y])
            log = np.array(env.log)
            trail.set_data(log[:, 1], log[:, 2])
            plan.set_data(*st.to_world(np.c_[PATH_X, env.last.path_y]).T)
            pts = cells_to_points(obs['perception'].occ_grid)
            occ.set_data(*(st.to_world(pts).T if len(pts) else ([], [])))
            ns = env.judge.next_stop()
            stop = f'다음 정지선 {ns[0]:.2f}m  신호 {LIGHT.get(ns[1], ("없음",))[0]}' if ns else '정지선 없음'
            info.set_text(f'{head}\nt {env.judge.t:5.1f}s   속도 {st.v:4.2f}m/s   조향 {np.degrees(st.steer):5.1f}°\n{stop}   '
                          f'모드 {"정지" if env.last.mode else "주행"}  목표 {env.last.v_target:.2f}m/s\n장애물 최소 간격 {env.judge.min_clear:.2f}m')
            plt.pause(max(CFG['dt'] / speed, 1e-3))
        if not plt.fignum_exists(fig.number):
            break
        r = env.judge.result
        tally[r] += 1
        ax.text(0.5, 0.5, f'주행 끝: {RESULT.get(r, r)}  {env.judge.t:.1f}초\n2초 뒤 다음 맵', transform=ax.transAxes,
                ha='center', va='center', fontsize=20, color='w', zorder=6,
                bbox=dict(facecolor='green' if r == 'finish' else 'red', alpha=.85))
        print('맵', name, '결과', r, f'{env.judge.t:.1f}초', flush=True)
        plt.pause(2.0)


if __name__ == '__main__':
    main()
