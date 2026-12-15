"""미션 1 판단부 원인 추적: Gazebo 실패 지점(장애물 옆 근접, 커브 이탈)을 2D에서 다시 달리며 입력을 하나씩 지운다(2026-12-13, 사용자).
판단부가 '무엇을 보고' 그 자리에서 실패하는지 본다. 인지는 2D 가짜 인지(정답 + 잡음), 판단 그물 혼자 운전.

  - 같은 시작 상태(실패 지점 2~4m 앞, mission1/fail_spot.start) N번을 '원래 입력'과 '입력 묶음 하나를 지운 입력'으로 각각 달린다.
  - 지우기: 격자 5장(장애물·왼쪽 실선·점선·오른쪽 실선·정지선) 중 하나를 0으로, 숫자 묶음(정지선·신호, 신뢰도, 후방 차선,
    지금 속도·조향, 직전 경로, 직전 속도·정지) 중 하나를 0으로.
  - 지웠더니 결과가 바뀌면(실패 → 완주, 또는 반대) 그 입력이 그 자리 판단에 크게 기여한 것.
  - 덧붙여 실패 직전 1초 동안 지우기별로 경로(1m 앞 옆 위치)가 얼마나 바뀌는지(열린 고리, 같은 순간에 출력만 비교).
사용(저장소 루트): python3 -m mission1.explain_spot <출력 폴더> <이름>=<판단 .pt> ... [--n=10]
결과: <폴더>/표.md(지점 × 그물 × 지우기별 결과), 기여도.png"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

from common.interfaces import PATH_X
from mission1.bev import CHANNELS, render
from mission1.decide import FEAT, Net, features, to_decision
from mission1.env import Mission1Env
import mission1.fail_spot as fail_spot

VEC = {'정지선·신호': range(0, 4), '신뢰도': range(4, 8), '후방 차선': range(8, 11), '지금 속도·조향': range(11, 13),
       '직전 경로': range(13, 23), '직전 속도·정지': range(23, 25)}
# ↑ decide.features의 vec 순서(정지선 있음·거리·빨강·초록 | conf 4 | 후방 차선 3 | 속도·조향 | 직전 경로 10 | 직전 속도·정지)
GRID = {f'격자: {n}': c for c, n in enumerate(['장애물', '왼쪽 실선', '점선', '오른쪽 실선', '정지선'])}
ABL = ['원래'] + list(GRID) + list(VEC)
I1M = int(np.argmin(np.abs(np.asarray(PATH_X) - 1.0)))          # 경로 10점 중 1m 앞 점


def run(args):
    pt, layout, k, abl = args
    torch.set_num_threads(1)
    sd = torch.load(pt, map_location='cpu'); net = Net(sd['mlp.0.weight'].shape[1] - FEAT); net.load_state_dict(sd); net.eval()
    spots = [s for s in fail_spot.load() if s['layout'] == layout]
    tr, st0, sp = fail_spot.start(np.random.default_rng([k, 9]), spots)
    env = Mission1Env(); obs, _ = env.reset(9500 + k, tr, start=st0)
    done = trunc = False; side = []
    while not (done or trunc):
        g, v = features(obs)
        x = render(g); v = v.copy()
        if abl in GRID:
            x[GRID[abl]] = 0
        elif abl in VEC:
            v[list(VEC[abl])] = 0
        with torch.no_grad():
            y = net(torch.from_numpy(x[None]), torch.tensor(v[None]))[0].numpy()
        side.append(float(y[I1M]))
        obs, _, done, trunc, _ = env.step(to_decision(y))
    return layout, k, abl, env.judge.result, side


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    nets = dict(a.split('=', 1) for a in sys.argv[2:] if not a.startswith('--') and '=' in a)
    n = int(next((a[4:] for a in sys.argv if a.startswith('--n=')), 10))
    layouts = sorted({s['layout'] for s in fail_spot.load()})
    jobs = [(pt, L, k, a) for pt in nets.values() for L in layouts for k in range(n) for a in ABL]
    with Pool(int(os.environ.get('PROCS', 4))) as pool:
        res = pool.map(run, jobs, chunksize=4)
    name = {v: k for k, v in nets.items()}
    rows = {}
    for (pt, L, k, a), (_, _, _, r, side) in zip(jobs, res):
        rows.setdefault((name[pt], L, a), []).append((r, side))
    json.dump({f'{k[0]}|{k[1]}|{k[2]}': [r for r, _ in v] for k, v in rows.items()}, open(os.path.join(out, 'results.json'), 'w'), ensure_ascii=False)
    spots = {s['layout']: s['s'] for s in fail_spot.load()}
    md = ['# 판단부 실패 지점 지우기 시험(2D, 판단 그물 혼자)', '',
          f'시작: 실패 지점 2~4m 앞(fail_spot.start), 지점마다 같은 시작 {n}번. 칸 = 완주 수/{n}(괄호: 실패 종류). '
          '경로 차이 = 원래 입력과 비교한 1m 앞 경로 옆 위치 평균 차이(cm, 같은 시작의 처음 2초)', '']
    for nm in nets:
        for L in layouts:
            md += [f'## {nm}, 배치 {L} (지점 s={spots[L]:.2f}m)', '', '| 지운 입력 | 완주 | 실패 | 경로 차이(cm) |', '|---|---|---|---|']
            base = rows[(nm, L, '원래')]
            for a in ABL:
                rs = rows[(nm, L, a)]
                fin = sum(r == 'finish' for r, _ in rs)
                bad = {}
                for r, _ in rs:
                    if r != 'finish':
                        bad[r] = bad.get(r, 0) + 1
                d = np.mean([np.mean(np.abs(np.array(s[:m]) - np.array(b[:m]))) * 100 for (_, s), (_, b) in zip(rs, base) for m in [min(20, len(s), len(b))]])
                md.append(f'| {a} | {fin}/{n} | {", ".join(f"{k} {v}" for k, v in bad.items()) or "-"} | {d:.1f} |')
            md.append('')
    open(os.path.join(out, '표.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    # 그림: 지점·그물별 막대(완주 수)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    fig, axs = plt.subplots(len(nets), len(layouts), figsize=(7 * len(layouts), 0.45 * len(ABL) * len(nets) + 1), squeeze=False)
    for i, nm in enumerate(nets):
        for j, L in enumerate(layouts):
            fin = [sum(r == 'finish' for r, _ in rows[(nm, L, a)]) for a in ABL]
            ax = axs[i][j]; ax.barh(range(len(ABL)), fin, color=['#555'] + ['#3a7'] * len(GRID) + ['#37a'] * len(VEC))
            ax.set_yticks(range(len(ABL))); ax.set_yticklabels(ABL); ax.invert_yaxis(); ax.set_xlim(0, n)
            ax.axvline(fin[0], color='r', ls='--', lw=1); ax.set_title(f'{nm}, 배치 {L} 실패 지점: 지운 입력별 완주 수/{n}')
    fig.tight_layout(); fig.savefig(os.path.join(out, '기여도.png'), dpi=110)


if __name__ == '__main__':
    main()


def scene(pt, layout, k, abls, out):
    """한 시작 상태를 지우기별로 달려 그림 한 장: 왼쪽 = 위에서 본 길(차 궤적), 오른쪽 = 원래 실패 1초 전 그물 입력 격자와 지우기별 경로.
    사용: python3 -c "from mission1.explain_spot import scene; scene(<pt>, 'A', <시작 번호>, ['격자: 점선', ...], <출력 .png>)" """
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from mission1.bev import BEV_X, BEV_Y
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    sd = torch.load(pt, map_location='cpu'); net = Net(sd['mlp.0.weight'].shape[1] - FEAT); net.load_state_dict(sd); net.eval()
    spots = [s for s in fail_spot.load() if s['layout'] == layout]
    runs = {}
    for a in ['원래'] + abls:
        tr, st0, sp = fail_spot.start(np.random.default_rng([k, 9]), spots)    # run()과 같은 시작
        env = Mission1Env(); obs, _ = env.reset(9500 + k, tr, start=st0)
        done = trunc = False; xy, ins = [], []
        while not (done or trunc):
            g, v = features(obs); x = render(g); v = v.copy()
            if a in GRID:
                x[GRID[a]] = 0
            elif a in VEC:
                v[list(VEC[a])] = 0
            ins.append((render(g), features(obs)[1]))
            with torch.no_grad():
                y = net(torch.from_numpy(x[None]), torch.tensor(v[None]))[0].numpy()
            xy.append(env.vehicle.pose[:2].copy())
            obs, _, done, trunc, _ = env.step(to_decision(y))
        runs[a] = (np.array(xy), env.judge.result, env.judge.min_clear, ins)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6.5))
    s = np.linspace(sp['s'] - 5, sp['s'] + 3, 300)
    for d, st in [(tr.lane_pitch, '-'), (0, '--'), (-tr.lane_pitch, '-')]:
        p = tr.xy(s, d)[0]; ax.plot(p[:, 0], p[:, 1], 'k' + st, lw=1.5 if st == '-' else 1)
    for o in tr.obstacles:
        q = np.asarray(o.poly.exterior.coords) if hasattr(o.poly, 'exterior') else np.asarray(o.poly)
        ax.fill(q[:, 0], q[:, 1], color='#d55', alpha=.7)
    col = dict(zip(['원래'] + abls, ['r', 'c', 'g', 'm', 'b']))
    for a, (p, r, c, _) in runs.items():
        ax.plot(p[:, 0], p[:, 1], col[a] + '-', lw=2, label=f'{a}: {r} (최소 간격 {c * 100:.1f}cm)')
        ax.plot(*p[-1], col[a] + 'x', ms=10)
    ax.set_aspect('equal'); ax.legend(fontsize=9, loc='best'); ax.set_title(f'배치 {layout} 실패 지점(s={sp["s"]:.1f}m): 위에서 본 차 궤적, 빨강 상자 = 장애물')
    p0, r0, _, ins = runs['원래']
    j = max(len(ins) - 11, 0)                                         # 원래 주행이 끝나기 1초 전
    g, v = ins[j]
    img = np.ones(g.shape[1:] + (3,))
    for c, rgb in zip(range(5), [(0, 0, 0), (.1, .3, 1), (1, .6, 0), (.1, .3, 1), (.8, 0, .8)]):
        img[g[c] > .3] = rgb
    bx.imshow(img, origin='lower', extent=[BEV_Y[0], BEV_Y[1], BEV_X[0], BEV_X[1]]); bx.invert_xaxis()
    for a in ['원래'] + abls:
        x = g.copy(); vv = v.copy()
        if a in GRID:
            x[GRID[a]] = 0
        elif a in VEC:
            vv[list(VEC[a])] = 0
        with torch.no_grad():
            y = net(torch.from_numpy(x[None]), torch.tensor(vv[None]))[0].numpy()
        bx.plot(y[:10], PATH_X, col[a] + '.-', lw=2, label=f'{a}로 낸 경로')
    bx.plot(0, 0, 'y^', ms=12); bx.set_xlabel('왼쪽 ← 좌우(m) → 오른쪽'); bx.set_ylabel('앞(m)')
    bx.set_title(f'원래 주행 {r0} 1초 전 그물 입력(같은 순간에 지우기만 바꿈)\n검정 = 장애물, 파랑 = 실선, 주황 = 점선, 보라 = 정지선', fontsize=10)
    bx.legend(fontsize=9, loc='lower right')
    fig.tight_layout(); fig.savefig(out, dpi=110)
    return {a: (r, c) for a, (_, r, c, _) in runs.items()}
