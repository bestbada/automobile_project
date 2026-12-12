"""인지 차선 거르개(mission1/lane_filter.py)를 단 판단 그물을 2D 평가 맵에서 달려 본다(2026-12-12 사용자 결정).
정답 지도는 운전에 쓰지 않고, 거르개가 맞게 지웠는지 채점할 때만 쓴다.
사용(저장소 루트): CLUTTER=0.25 timeout 7200 nice python3 -m mission1.check_filter <결과 폴더> <이름>=<그물.pt> ... [--maps=100] [--procs=4] [--base=<explain_decide의 runs.json>]
--base: 같은 맵을 거르개 없이 달린 결과. 주면 '그때 실패했던 맵'만 따로 센다(이름이 같은 그물끼리).
결과: <폴더>/summary.txt, filter_runs.json"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import mission1.judge as judge
from common.interfaces import CELL, GRID_X, GRID_Y
from maps.trackgen import make_track
from mission1.decide import EVAL_SEEDS, OCC_THRESH, Net, features, to_decision
from mission1.env import Mission1Env
from mission1.explain_decide import MARGIN as MAP_MARGIN
from mission1.lane_filter import LaneFilter


# ■ 역할: 맵 하나를 '거르개 단 그물'로 달린다. 걸음마다 거르개가 지운 칸을 정답 지도로 채점한다.
def drive(args):
    seed, path = args
    torch.set_num_threads(1)
    judge.C['time_limit'] = 900.0
    # ↑ 어려운 맵 판정 시간 제한(decide --hard와 같게)
    sd = torch.load(path)
    net = Net(sd['mlp.0.weight'].shape[1] - 512)
    net.load_state_dict(sd)
    net.eval()
    env = Mission1Env()
    obs, _ = env.reset(seed, make_track(seed, variant='hard'))
    lf = LaneFilter()
    # ↑ 맵마다 새 거르개(차로 기억을 비우고 시작)
    st = collections.Counter()
    done = trunc = False
    while not (done or trunc):
        p = obs['perception']
        orig = p.occ_grid
        g, _ = lf(p)
        i = np.argwhere(orig >= OCC_THRESH)
        if len(i):
            body = np.c_[GRID_X[0] + (i[:, 0] + .5) * CELL, GRID_Y[0] + (i[:, 1] + .5) * CELL]
            sc, d = env.track.project(env.vehicle.state.to_world(body))
            s0 = env.track.project([[env.vehicle.state.x, env.vehicle.state.y]])[0][0]
            ds = np.abs((sc - s0 + env.track.length / 2) % env.track.length - env.track.length / 2)
            # ↑ 칸이 도로를 따라 차에서 얼마나 떨어진 곳인지. 격자는 차 주변 몇 m뿐이라 이게 5m 넘으면 '옆을 지나가는 다른 도로 구간'
            d = np.abs(d)
            # ↑ 칠해진 칸마다 가장 가까운 도로 중앙선에서 떨어진 거리(정답 지도)
            gone = g[i[:, 0], i[:, 1]] < OCC_THRESH
            # ↑ 거르개가 지운 칸
            inside = d <= env.track.lane_pitch
            # ↑ 정답으로 도로 안(바깥 실선 중심 안쪽) 칸
            outside = d > env.track.lane_pitch + MAP_MARGIN
            # ↑ 정답으로 차선 밖 칸(explain_decide의 정답 지도 거르개와 같은 기준)
            st['도로 안 칸'] += int(inside.sum())
            st['도로 안 칸을 잘못 지움'] += int((gone & inside).sum())
            st['잘못 지운 걸음'] += int((gone & inside).any())
            w = gone & inside
            if w.any():
                pts = env.vehicle.state.to_world(body[w])
                near = min((np.hypot(*(pts[:, None] - o.poly[None]).transpose(2, 0, 1)).min(1) for o in env.track.obstacles),
                           key=lambda q: q.min(), default=np.full(len(pts), np.inf))
                # ↑ 잘못 지운 칸마다 가장 가까운 진짜 장애물 꼭짓점까지 거리(꼭짓점 기준이라 조금 크게 나옴)
                st['그중 진짜 장애물 근처(25cm 안)'] += int((near < 0.25).sum())
                st['그중 실선 안쪽 10cm 안'] += int((d[w] > env.track.lane_pitch - 0.10).sum())
                st['그중 다른 도로 구간'] += int((ds[w] > 5.0).sum())
                st['그중 차 옆(앞 1.2m 안, 후방 차선으로 이은 곳)'] += int((body[w][:, 0] < 1.2).sum())
                depth = env.track.lane_pitch - d[w][ds[w] <= 5.0]
                # ↑ 같은 도로 구간에서 잘못 지운 칸이 실선에서 몇 m 안쪽인지
                for lo, hi in ((.1, .2), (.2, .4), (.4, 9)):
                    st[f'안쪽 {lo:.1f}~{hi:.1f}m'] += int(((depth > lo) & (depth <= hi)).sum())
            st['차선 밖 칸'] += int(outside.sum())
            st['차선 밖 칸을 지움'] += int((gone & outside).sum())
        st['걸음'] += 1
        p.occ_grid = g
        x, v = features(obs)
        # ↑ 거른 격자로 그물 입력을 만든다
        p.occ_grid = orig
        with torch.no_grad():
            y = net(torch.tensor(x[None]), torch.tensor(v[None]))[0].numpy()
        obs, _, done, trunc, _ = env.step(to_decision(y))
    return env.judge.result, dict(st)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict((x[2:] + '=').split('=')[:2] for x in sys.argv[1:] if x.startswith('--'))
    out, nets = a[0], dict(x.split('=', 1) for x in a[1:])
    seeds = list(EVAL_SEEDS)[:int(opt.get('maps', 100))]
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault('CLUTTER', '0.25')
    # ↑ 차선 밖 물체 양(explain_decide와 같게). 작업 프로세스가 물려받도록 Pool 전에 정한다
    base = json.load(open(opt['base'])) if opt.get('base') else {}
    f = open(os.path.join(out, 'summary.txt'), 'w', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    log(f'인지 차선 거르개 시험: CLUTTER={os.environ["CLUTTER"]}, 맵 {len(seeds)}개, 그물 {nets}')
    res = {}
    with Pool(int(opt.get('procs', 4))) as pool:
        for name, path in nets.items():
            r = pool.map(drive, [(s, path) for s in seeds])
            res[name] = [x[0] for x in r]
            st = sum((collections.Counter(x[1]) for x in r), collections.Counter())
            log(f'[{name}] 거르개 단 결과: {dict(collections.Counter(res[name]))}')
            log(f'  거르개 채점: 도로 안 칸 {st["도로 안 칸"]}개 중 잘못 지움 {st["도로 안 칸을 잘못 지움"]}개'
                f'({st["잘못 지운 걸음"]}걸음 / 전체 {st["걸음"]}걸음; 그중 진짜 장애물 근처 {st["그중 진짜 장애물 근처(25cm 안)"]}, 실선 안쪽 10cm 안 {st["그중 실선 안쪽 10cm 안"]}, 다른 도로 구간 {st["그중 다른 도로 구간"]}, 차 옆 {st["그중 차 옆(앞 1.2m 안, 후방 차선으로 이은 곳)"]}), '
                f'차선 밖 칸 {st["차선 밖 칸"]}개 중 지움 {st["차선 밖 칸을 지움"]}개'
                f'({100 * st["차선 밖 칸을 지움"] / max(st["차선 밖 칸"], 1):.1f}%)')
            log('  잘못 지운 칸 깊이(같은 도로 구간, 실선 안쪽): ' + ', '.join(f'{k} {v}' for k, v in st.items() if k.startswith('안쪽')))
            key = f'{name}|False'
            if key in base:
                was = [s for s, x in zip(seeds, base[key]) if x != 'finish']
                now = collections.Counter(x for s, x in zip(seeds, res[name]) if s in was)
                log(f'  거르개 없이 실패했던 맵 {len(was)}개 → 거르개 달고: {dict(now)}')
                worse = [s for s, x, y in zip(seeds, base[key], res[name]) if x == 'finish' and y != 'finish']
                log(f'  거르개 없이 완주했는데 거르개 달고 실패: {len(worse)}개 {worse[:20]}')
    json.dump(res, open(os.path.join(out, 'filter_runs.json'), 'w'))


if __name__ == '__main__':
    main()
