"""2D 시뮬 주행을 창에 실시간으로 보여준다(가제보 대신 눈으로 확인용).
사용(저장소 루트): python3 -m mission1.view [시드 또는 A/B=1000] [배속=1] [slip] [hard] [--model <판단부 model.pt>]
hard: 어려운 맵(판단부 학습 3단계의 맵, 시간 제한 900초).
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
def maps(key, hard=False):
    if hard:
        from maps.trackgen import make_track
        for seed in itertools.count(int(key)):
            yield f'어려운 {seed}', seed, make_track(seed, hard=True)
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
    fig, ax = plt.subplots(figsize=(15, 8))
    fig.subplots_adjust(left=0.31, right=0.99, top=0.97, bottom=0.03)   # 왼쪽은 정보 상자 자리(맵을 가리지 않게)
    plt.show(block=False)
    x0, x1, y = SPEC['rear'], SPEC['front'], SPEC['width'] / 2
    box = np.array([[x0, y], [x1, y], [x1, -y], [x0, -y]])
    tally = collections.Counter()

    # 창을 닫을 때까지 맵을 바꿔 가며 계속 달린다
    if 'hard' in a:
        import mission1.judge as J
        J.C['time_limit'] = 900                  # 어려운 맵은 길어서(decide.py --hard와 같게)
    for name, seed, track in maps(key, 'hard' in a):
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
        info = fig.text(0.01, 0.97, '', va='top', ha='left', fontsize=9, color='w', bbox=dict(facecolor='black', alpha=.75))
        # 신호등 정지선: 지금 신호 색으로 다시 칠한다(draw는 마지막 통과 때 색 하나로만 칠함). 선 오른쪽 끝에 신호등 동그라미
        lights, shown = [], {}                             # shown: 정지선별 마지막 색과 시각
        for t in env.track.stops:
            if t.states:
                (a, b), _ = env.track.xy(np.full(2, t.s), np.array([-1.0, 1.0]) * env.track.lane_pitch)
                ln, = ax.plot([a[0], b[0]], [a[1], b[1]], lw=4, zorder=4)
                dot, = ax.plot([a[0]], [a[1]], 'o', ms=9, mec='k', zorder=6)
                lights.append((t, ln, dot))
        head = f'{drive.name()}\n맵 {name}   이 그물 완주 {tally["finish"]}/{sum(tally.values())}'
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
            for t, ln, dot in lights:
                q = next((q for q in env.judge.queue if q['stop'] is t), None)          # 이 정지선을 다음에 지날 때의 신호(지금 상태)
                col = {RED: 'red', GREEN: 'limegreen'}.get(q['light'], 'gray') if q else 'gray'
                # 지나간 뒤에도 그 맵을 도는 동안 마지막 색을 남긴다(2026-12-12 사용자: 초록이 된 뒤 1초 안에 선을 지나 회색이 되어
                #   '꺼져야 출발'처럼 보였다. 실제로는 초록이 된 0.2~0.4초 뒤 출발함)
                if q:
                    shown[id(t)] = col
                elif id(t) in shown:
                    col = shown[id(t)]
                ln.set_color(col)
                dot.set_color(col)
                dot.set_markeredgecolor('k')
            ns = env.judge.next_stop()
            stop = f'다음 정지선 {ns[0]:.2f}m  신호 {LIGHT.get(ns[1], ("없음",))[0]}' if ns else '정지선 없음'
            info.set_text(f'{head}\nt {env.judge.t:5.1f}s   속도 {st.v:4.2f}m/s   조향 {np.degrees(st.steer):5.1f}°\n{stop}\n'
                          f'모드 {"정지" if env.last.mode else "주행"}  목표 {env.last.v_target:.2f}m/s\n장애물 최소 간격 {env.judge.min_clear:.2f}m'
                          '\n\n[그림 보는 법]\n굵은 선 = 정지선(색 = 지금 신호, 회색 = 다시 안 지남)\n동그라미 = 신호등\n'
                          '노란 테두리 = 정차구역(정지선 앞 1.46m)\n초록 선 = 계획 경로, 빨간 점 = 장애물 격자\n하늘색 = 장애물 차량')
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
