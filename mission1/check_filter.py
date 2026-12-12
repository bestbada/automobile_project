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
from matplotlib.path import Path

import mission1.judge as judge
from common.interfaces import CELL, GRID_X, GRID_Y
from maps.trackgen import make_track
from mission1.decide import EVAL_SEEDS, OCC_THRESH, Net, features, to_decision
from mission1.env import Mission1Env
from mission1.explain_decide import MARGIN as MAP_MARGIN
import mission1.lane_filter as lane_filter
from mission1.lane_filter import LaneFilter


# ■ 역할: 점들(N, 2)에서 다각형 테두리까지 가장 짧은 거리. 다각형 안에 있는 점은 0
def seg_dist(pts, poly):
    a, b = poly, np.roll(poly, -1, 0)
    # ↑ 테두리의 각 변: a → b
    ab = b - a
    t = np.clip(((pts[:, None] - a) * ab).sum(2) / (ab * ab).sum(1), 0, 1)
    # ↑ 점에서 변에 수직으로 내린 발의 위치(변 밖이면 양 끝으로 자름)
    d = np.hypot(*(pts[:, None] - (a + t[..., None] * ab)).transpose(2, 0, 1)).min(1)
    inside = Path(poly).contains_points(pts)
    return np.where(inside, 0.0, d)


# ■ 역할: 맵 하나를 '거르개 단 그물'로 달린다. 걸음마다 거르개가 지운 칸을 정답 지도로 채점한다.
def drive(args):
    seed, path, *rest = args
    finish_off = bool(rest and rest[0])
    # ↑ True면 거르개가 남긴 차선 밖 칸까지 정답 지도로 마저 지운다(실패 원인이 '덜 지운 칸'인지 가리는 실험, 실차에선 못 씀)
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
                near = np.min([seg_dist(pts, o.poly) for o in env.track.obstacles], 0) if env.track.obstacles else np.full(len(pts), np.inf)
                # ↑ 잘못 지운 칸마다 가장 가까운 진짜 장애물 테두리까지 거리
                # [수정 2026-12-12] 처음엔 꼭짓점까지 거리로 재서, 장애물 차 긴 옆면 가운데(꼭짓점에서 약 40cm) 칸을 '근처 아님'으로 셀 수 있었다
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
            left = ~gone & outside
            # ↑ 거르개가 남긴 차선 밖 칸
            band = d <= env.track.lane_pitch + lane_filter.MARGIN + MAP_MARGIN
            st['남은 차선 밖 칸: 여유 띠 안'] += int((left & band).sum())
            st['남은 차선 밖 칸: 차 옆(앞 1.2m 안)'] += int((left & ~band & (body[:, 0] < 1.2)).sum())
            st['남은 차선 밖 칸: 그 밖(경계 모름)'] += int((left & ~band & (body[:, 0] >= 1.2)).sum())
            if finish_off and left.any():
                g[i[left, 0], i[left, 1]] = 0.0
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
    if opt.get('seeds'):
        seeds = [int(x) for x in opt['seeds'].split(',')]
        # ↑ --seeds=9006,9008,...: 이 맵들만(실패한 맵 다시 보기)
    if opt.get('margin'):
        lane_filter.MARGIN = float(opt['margin'])
        # ↑ --margin=0.05: 여유 폭 바꿔 보기. Pool 전에 바꿔야 작업 프로세스가 물려받는다
    finish_off = 'finish_off' in opt
    # ↑ --finish_off: 거르개가 남긴 차선 밖 칸까지 정답 지도로 마저 지움(원인 가리기 실험)
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault('CLUTTER', '0.25')
    # ↑ 차선 밖 물체 양(explain_decide와 같게). 작업 프로세스가 물려받도록 Pool 전에 정한다
    base = json.load(open(opt['base'])) if opt.get('base') else {}
    f = open(os.path.join(out, 'summary.txt'), 'w', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    log(f'인지 차선 거르개 시험: CLUTTER={os.environ["CLUTTER"]}, 맵 {len(seeds)}개, 여유 {lane_filter.MARGIN}m'
        f'{", 남은 차선 밖 칸 정답 지도로 마저 지움" if finish_off else ""}, 그물 {nets}')
    res, per = {}, {}
    with Pool(int(opt.get('procs', 4))) as pool:
        for name, path in nets.items():
            r = pool.map(drive, [(s, path, finish_off) for s in seeds])
            res[name] = [x[0] for x in r]
            per[name] = [x[1] for x in r]
            # ↑ 맵별 채점 값(실패 원인이 거르개인지 그물인지 나눠 볼 때 쓴다)
            st = sum((collections.Counter(x[1]) for x in r), collections.Counter())
            log(f'[{name}] 거르개 단 결과: {dict(collections.Counter(res[name]))}')
            log(f'  거르개 채점: 도로 안 칸 {st["도로 안 칸"]}개 중 잘못 지움 {st["도로 안 칸을 잘못 지움"]}개'
                f'({st["잘못 지운 걸음"]}걸음 / 전체 {st["걸음"]}걸음; 그중 진짜 장애물 근처 {st["그중 진짜 장애물 근처(25cm 안)"]}, 실선 안쪽 10cm 안 {st["그중 실선 안쪽 10cm 안"]}, 다른 도로 구간 {st["그중 다른 도로 구간"]}, 차 옆 {st["그중 차 옆(앞 1.2m 안, 후방 차선으로 이은 곳)"]}), '
                f'차선 밖 칸 {st["차선 밖 칸"]}개 중 지움 {st["차선 밖 칸을 지움"]}개'
                f'({100 * st["차선 밖 칸을 지움"] / max(st["차선 밖 칸"], 1):.1f}%)')
            log('  남은 차선 밖 칸: ' + ', '.join(f'{k[10:]} {v}' for k, v in st.items() if k.startswith('남은 차선 밖 칸')))
            log('  잘못 지운 칸 깊이(같은 도로 구간, 실선 안쪽): ' + ', '.join(f'{k} {v}' for k, v in st.items() if k.startswith('안쪽')))
            key = f'{name}|False'
            ref = dict(zip(EVAL_SEEDS, base.get(key, [])))
            # ↑ 맵 번호 → 거르개 없이 달린 결과(--seeds로 일부 맵만 돌려도 맞게)
            if key in base:
                was = [s for s in seeds if ref[s] != 'finish']
                now = collections.Counter(x for s, x in zip(seeds, res[name]) if s in was)
                log(f'  거르개 없이 실패했던 맵 {len(was)}개 → 거르개 달고: {dict(now)}')
                worse = [s for s, y in zip(seeds, res[name]) if ref[s] == 'finish' and y != 'finish']
                log(f'  거르개 없이 완주했는데 거르개 달고 실패: {len(worse)}개 {worse[:20]}')
            key = f'{name}|True'
            if key in base:
                ref = dict(zip(EVAL_SEEDS, base[key]))
                gap = [(s, y) for s, y in zip(seeds, res[name]) if ref[s] == 'finish' and y != 'finish']
                log(f'  정답 지도로 거르면 완주인데 인지 차선 거르개로는 실패: {len(gap)}개 {gap[:20]}')
    json.dump({'seeds': seeds, 'result': res, 'stats': per}, open(os.path.join(out, 'filter_runs.json'), 'w'))


if __name__ == '__main__':
    main()
