"""판단부 추적(2026-12-12 사용자 결정): 차선 밖 물체를 넣자 그물이 무너진(98% → 2%) 원인을 찾는다.
■ 이 파일이 하는 일 두 가지
  (1) 다시 달리기: 같은 평가 맵 100개를 '원래 격자'와 '차선 밖 칸을 지운 격자'로 각각 달려 완주 수를 비교한다.
      지웠더니 완주가 늘면 → 그물이 차선 밖 물체에 반응해서 실패한 것.
  (2) 입력 묶음 지우기(Feature Ablation): 그물이 실제로 겪은 순간(특히 실패 직전 3초)에서 입력을 묶음별로 지우고
      출력(경로·속도·정지)이 얼마나 바뀌는지 잰다. 많이 바뀌는 묶음 = 그 순간 그물이 기대고 있던 입력.
사용(저장소 루트): CLUTTER=0.25 timeout 7200 nice python3 -m mission1.explain_decide <결과 폴더> <이름>=<그물.pt> ... [--maps=100] [--procs=4]
결과: <폴더>/summary.txt(표), rollout.png, ablation.png, example.png(실패 순간 한 장면), states.npz(재분석용)"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import mission1.judge as judge
from common.interfaces import CELL, GRID_X, GRID_Y, PATH_X
from maps.trackgen import make_track
from mission1.decide import EVAL_SEEDS, OCC_THRESH, Net, features, to_decision
from mission1.env import Mission1Env

MARGIN = 0.05
# ↑ 바깥 실선에서 5cm 넘게 밖에 있는 칸만 '차선 밖'으로 본다(선 위에 걸친 장애물 차는 남기려고)
EVERY, LAST = 50, 30
# ↑ 상황 기록: 평소에는 50걸음(5초)마다 하나, 실패한 주행은 끝나기 직전 30걸음(3초)을 모두 남긴다
# 판단 그물의 숫자 입력(88개) 순서. decide.features의 vec 순서와 같아야 한다
GROUPS = {'차선 위치': range(0, 30), '차선 보임': range(30, 60), '차선 종류': range(60, 63),
          '정지선·신호': range(63, 67), '신뢰도': range(67, 71), '후방 차선': range(71, 74),
          '지금 속도·조향': range(74, 76), '직전 경로': range(76, 86), '직전 속도·정지': range(86, 88)}
# [추가 2026-12-12 사용자] 현실적인 지우기: 위 묶음 지우기는 '차선 전부 안 보임'처럼 실제로는 드문 경우라,
#   인지부가 실제로 자주 놓치는 경우만 따로 본다. 이름 앞에 '(현실)'
for k, side in enumerate(['왼쪽', '가운데', '오른쪽']):
    GROUPS[f'(현실) {side} 선 한 줄 안 보임'] = [*range(k * 10, k * 10 + 10), *range(30 + k * 10, 40 + k * 10)]
    # ↑ 그 선의 위치 10개 + 보임 10개(decide.lane_dropout과 같은 방식)
GROUPS['(현실) 먼 차선 안 보임(2.7m 넘어)'] = [j for k in range(3) for j in (k * 10 + 6, k * 10 + 7, k * 10 + 8, k * 10 + 9, 30 + k * 10 + 6, 30 + k * 10 + 7, 30 + k * 10 + 8, 30 + k * 10 + 9)]
# ↑ 차선 점은 앞 1.2~3.9m에 10개(LANE_X). 6~9번째 = 2.7m 넘어. 반사광·급커브로 먼 쪽을 놓치는 경우
GROUPS['(현실) 신호만 안 보임'] = [65, 66]
# ↑ 빨강·초록 둘 다 0 = 신호등을 못 봄(정지선은 그대로)


# ■ 역할: 인지 격자(5cm 칸)에서 도로 밖 칸을 지운 복사본을 만든다. 실제 장애물 차는 도로 안에 있으니 남는다.
def off_road_removed(env, occ):
    i = np.argwhere(occ >= OCC_THRESH)
    # ↑ 장애물로 칠해진 칸의 번호(앞뒤 번호, 좌우 번호)만 뽑는다. 빈 칸은 볼 필요 없음(계산을 줄이려고)
    if not len(i):
        return occ
        # ↑ 칠해진 칸이 없으면 지울 것도 없다
    body = np.c_[GRID_X[0] + (i[:, 0] + .5) * CELL, GRID_Y[0] + (i[:, 1] + .5) * CELL]
    # ↑ 칸 번호 → 차 기준 위치(m). 앞 +x, 왼쪽 +y, 칸 가운데 점
    _, d = env.track.project(env.vehicle.state.to_world(body))
    # ↑ 그 점을 지도 위 위치로 옮긴 뒤, 가장 가까운 도로 중앙선에서 옆으로 얼마나 떨어졌는지(d) 구한다.
    #   어려운 맵에서 다른 도로 구간이 옆을 지나가도 '가장 가까운 중앙선' 기준이라 그 구간의 칸은 도로 안으로 남는다
    out = i[np.abs(d) > env.track.lane_pitch + MARGIN]
    # ↑ 중앙선에서 바깥 실선(차로 폭 하나 = lane_pitch)보다 더 먼 칸 = 차선 밖
    g = occ.copy()
    g[out[:, 0], out[:, 1]] = 0.0
    # ↑ 원본은 그대로 두고 복사본에서만 지운다
    return g


# ■ 역할: 맵 하나를 그물 혼자 달린다(흔들기 없음, decide.evaluate와 같은 조건). mask=True면 차선 밖 칸을 지운 격자를 보고 운전.
#   돌려주는 것: 결과, 기록한 상황들(원래 격자, 지운 격자, 숫자 입력, 끝에서 몇 걸음 전인지)
def drive(args):
    seed, path, mask = args
    torch.set_num_threads(1)
    # ↑ 프로세스 여러 개가 동시에 돌므로 각자 CPU 하나만 쓰게 한다
    judge.C['time_limit'] = 900.0
    # ↑ 어려운 맵 판정 시간 제한(decide --hard와 같게)
    sd = torch.load(path)
    net = Net(sd['mlp.0.weight'].shape[1] - 512)
    # ↑ 숫자 입력 크기는 저장된 그물에서 읽는다(격자 쪽이 512개라 그만큼 뺀다)
    net.load_state_dict(sd)
    net.eval()
    env = Mission1Env()
    obs, _ = env.reset(seed, make_track(seed, variant='hard'))
    # ↑ 평가와 같은 어려운 맵. 차선 밖 물체 양은 환경변수 CLUTTER로 정해진다
    rec, done, trunc = [], False, False
    while not (done or trunc):
        g, v = features(obs)
        # ↑ 원래 그물 입력
        p = obs['perception']
        orig = p.occ_grid
        p.occ_grid = off_road_removed(env, orig)
        gm, _ = features(obs)
        # ↑ 차선 밖 칸을 지운 격자로 만든 입력(숫자 입력은 같음)
        p.occ_grid = orig
        # ↑ 인지 출력은 원래대로 돌려놓는다
        rec.append((g.astype(np.uint8), gm.astype(np.uint8), v))
        # ↑ 격자는 0/1뿐이라 1바이트로 저장(메모리 절약)
        with torch.no_grad():
            y = net(torch.tensor((gm if mask else g)[None]), torch.tensor(v[None]))[0].numpy()
        obs, _, done, trunc, _ = env.step(to_decision(y))
    res = env.judge.result
    n = len(rec)
    keep = [k for k in range(n) if (res != 'finish' and k >= n - LAST) or k % EVERY == 0]
    # ↑ 남길 상황: 실패했으면 마지막 3초 전부 + 평소 5초마다 하나
    states = [(*rec[k], seed, n - 1 - k) for k in keep]
    # ↑ (원래 격자, 지운 격자, 숫자 입력, 맵 번호, 끝에서 몇 걸음 전)
    return res, states


# ■ 역할: 상황 묶음에서 입력 묶음을 하나씩 지웠을 때 그물 출력이 얼마나 바뀌는지 잰다.
#   지운다 = 0으로 바꾼다(차선 '안 보임', 장애물 '없음'과 같은 뜻). 격자는 '차선 밖 칸만', '도로 안 칸만', '전부' 세 가지
def ablate(path, G, GM, V):
    sd = torch.load(path)
    net = Net(sd['mlp.0.weight'].shape[1] - 512)
    net.load_state_dict(sd)
    net.eval()
    G, GM, V = (torch.tensor(a, dtype=torch.float32) for a in (G, GM, V))
    with torch.no_grad():
        base = net(G, V)
        # ↑ 아무것도 안 지웠을 때 출력(기준)
        cases = {'격자: 차선 밖 칸': (GM, V), '격자: 도로 안 칸': (G - GM, V), '격자 전부': (torch.zeros_like(G), V)}
        # ↑ G - GM = 차선 밖 칸만 남은 격자(도로 안 칸을 지운 것)
        for name, idx in GROUPS.items():
            v = V.clone()
            v[:, list(idx)] = 0.0
            cases[name] = (G, v)
        out = {}
        for name, (g, v) in cases.items():
            y = net(g, v)
            out[name] = (float((y[:, :10] - base[:, :10]).abs().mean() * 100),
                         # ↑ 경로 10점의 옆 위치가 평균 몇 cm 바뀌었나
                         float((y[:, 10] - base[:, 10]).abs().mean() * 100),
                         # ↑ 목표 속도가 최고 속도의 몇 % 바뀌었나
                         float(((y[:, 11] > 0) != (base[:, 11] > 0)).float().mean() * 100))
                         # ↑ 정지/주행 판단이 뒤집힌 상황이 몇 %인가
    return out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict((x[2:] + '=').split('=')[:2] for x in sys.argv[1:] if x.startswith('--'))
    # ↑ --이름=값 옵션. 값 없는 옵션(--reuse)은 빈 값
    out, nets = a[0], dict(x.split('=', 1) for x in a[1:])
    # ↑ nets: {이름: 그물 파일}. 이름은 그림·표에 쓴다
    seeds = list(EVAL_SEEDS)[:int(opt.get('maps', 100))]
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault('CLUTTER', '0.25')
    # ↑ 차선 밖 물체 양. 자동4의 지금 단계(0.25)와 같게(작업 프로세스가 물려받도록 Pool 전에 정한다)
    reuse = 'reuse' in opt
    # ↑ --reuse: 다시 달리지 않고 앞서 저장한 주행 결과(runs.json)·상황(states.npz)으로 묶음 지우기·그림만 다시 한다
    f = open(os.path.join(out, 'summary.txt'), 'a' if reuse else 'w', buffering=1)
    # ↑ 다시 할 때는 표를 지우지 않고 뒤에 이어 쓴다

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    if reuse:
        runs = {(k.rsplit('|', 1)[0], k.endswith('True')): v for k, v in json.load(open(os.path.join(out, 'runs.json'))).items()}
        z = np.load(os.path.join(out, 'states.npz'))
        G, GM, V, S, K, W = (z[k] for k in 'G GM V S K W'.split())
        log(f'\n[다시 계산(--reuse)] 저장한 주행 결과·상황 {len(V)}개로 묶음 지우기만 다시')
    else:
        log(f'차선 밖 물체 양 CLUTTER={os.environ["CLUTTER"]}, 맵 {len(seeds)}개(시드 {seeds[0]}~{seeds[-1]}), 그물 {nets}')
        runs, pool_states = {}, []
        with Pool(int(opt.get('procs', 4))) as pool:
            for name, path in nets.items():
                for mask in (False, True):
                    r = pool.map(drive, [(s, path, mask) for s in seeds])
                    runs[name, mask] = [x[0] for x in r]
                    # ↑ 맵별 결과(finish, off_road, too_close, red_run 등)
                    if not mask:
                        pool_states += [st + (name,) for x in r for st in x[1]]
                        # ↑ 원래 격자로 달린 주행의 상황만 묶음 지우기에 쓴다
                    log(f'[다시 달리기] {name} {"차선 밖 칸 지움" if mask else "원래 격자"}: {dict(collections.Counter(runs[name, mask]))}')
        # 다시 달리기 결과: 맵별로 바뀐 것(실패→완주, 완주→실패) 수
        for name in nets:
            a0, a1 = runs[name, False], runs[name, True]
            fix = [s for s, x, y in zip(seeds, a0, a1) if x != 'finish' and y == 'finish']
            brk = [s for s, x, y in zip(seeds, a0, a1) if x == 'finish' and y != 'finish']
            log(f'  {name}: 지웠더니 완주로 바뀐 맵 {len(fix)}개 {fix[:15]}, 완주였다가 실패로 바뀐 맵 {len(brk)}개 {brk[:15]}')
        json.dump({f'{n}|{m}': v for (n, m), v in runs.items()}, open(os.path.join(out, 'runs.json'), 'w'))
        # 묶음 지우기: 모든 그물을 '같은 상황 묶음'에 넣어 비교한다
        G, GM, V, S, K, W = (np.array(c) for c in zip(*pool_states))
        # ↑ G 원래 격자, GM 지운 격자, V 숫자 입력, S 맵 번호, K 끝에서 몇 걸음 전, W 그 상황을 만든 그물 이름
        np.savez_compressed(os.path.join(out, 'states.npz'), G=G, GM=GM, V=V, S=S, K=K, W=W)
    fail = np.array([runs[w, False][seeds.index(s)] != 'finish' for w, s in zip(W, S)]) & (K < LAST)
    # ↑ 실패 직전 3초 상황인지
    sets = {'실패 직전 3초': fail, '평소(5초마다)': ~fail}
    abl = {}
    for sname, m in sets.items():
        log(f'[묶음 지우기] {sname}: 상황 {int(m.sum())}개. 값 = 경로 변화 cm / 속도 변화 % / 정지·주행 뒤집힘 %')
        for name, path in nets.items():
            abl[sname, name] = r = ablate(path, G[m], GM[m], V[m])
            log(f'  {name}: ' + ', '.join(f'{k} {v[0]:.1f}/{v[1]:.1f}/{v[2]:.1f}' for k, v in sorted(r.items(), key=lambda kv: -kv[1][0])))
    plots(out, nets, runs, abl, G, GM, V, W, K, fail)


# ■ 역할: 깃허브 정리용 그림 세 장(다시 달리기 막대, 묶음 지우기 막대, 실패 순간 한 장면)
def plots(out, nets, runs, abl, G, GM, V, W, K, fail):
    import matplotlib
    matplotlib.use('Agg')
    # ↑ 창을 띄우지 않고 파일로만 그린다
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    # ↑ 한글 글꼴(mission1/view.py와 같은 것)
    names = list(nets)
    # (1) 다시 달리기: 그물마다 원래/지움 완주 수
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(names))
    for j, (mask, lab) in enumerate([(False, '원래 격자'), (True, '차선 밖 칸 지움')]):
        h = [sum(r == 'finish' for r in runs[n, mask]) for n in names]
        b = ax.bar(x + (j - .5) * .38, h, .38, label=lab, color=['#4c72b0', '#dd8452'][j])
        ax.bar_label(b)
        # ↑ 막대 위에 숫자
    ax.set_xticks(x, names)
    ax.set_ylabel('완주한 맵 수 (100개 중)')
    ax.set_title('차선 밖 칸을 지우면 완주가 늘어나는가')
    ax.set_ylim(0, 112)
    # ↑ 막대 위 숫자(100)가 잘리지 않게 위쪽 여유
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
    # ↑ 범례를 그림 아래로(막대 위 숫자를 가리지 않게)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'rollout.png'), dpi=120)
    # (2) 묶음 지우기: 실패 직전 3초에서 경로가 몇 cm 바뀌나, 그물별 막대
    groups = list(abl['실패 직전 3초', names[0]])
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, (sname, k, lab) in zip(axs, [('실패 직전 3초', 0, '경로 변화 (cm)'), ('실패 직전 3초', 1, '목표 속도 변화 (최고 속도의 %)')]):
        y = np.arange(len(groups))
        for j, n in enumerate(names):
            ax.barh(y + (j - (len(names) - 1) / 2) * .8 / len(names), [abl[sname, n][g][k] for g in groups], .8 / len(names), label=n)
        ax.set_yticks(y, groups)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.grid(axis='x', alpha=.3)
    axs[0].legend()
    fig.suptitle('실패 직전 3초: 입력 묶음을 지우면 판단이 얼마나 바뀌나 (클수록 그 입력에 기대고 있음)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'ablation.png'), dpi=120)
    # (3) 실패 순간 한 장면: 차선 밖 칸을 지웠을 때 경로가 가장 크게 바뀐 상황
    sd = torch.load(nets[names[-1]])
    # ↑ 마지막에 적은 그물(보통 무너진 그물)로 그린다
    net = Net(sd['mlp.0.weight'].shape[1] - 512)
    net.load_state_dict(sd)
    net.eval()
    i = np.flatnonzero(fail & (W == names[-1]))
    if not len(i):
        return
    with torch.no_grad():
        t = lambda a: torch.tensor(a[i], dtype=torch.float32)
        y0, y1 = net(t(G), t(V)).numpy(), net(t(GM), t(V)).numpy()
    k = int(np.abs(y0[:, :10] - y1[:, :10]).mean(1).argmax())
    # ↑ 지운 효과가 가장 큰 순간
    g, gm = G[i[k]].astype(float), GM[i[k]].astype(float)
    img = np.zeros(g.shape + (3,))
    img[g > 0] = [1, .55, 0]
    # ↑ 차선 밖 칸(지운 칸) = 주황
    img[gm > 0] = [1, 1, 1]
    # ↑ 도로 안 장애물 칸 = 흰색
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.imshow(img, origin='lower', extent=[GRID_Y[0], GRID_Y[1], GRID_X[0], GRID_X[1]])
    # ↑ 격자 [앞뒤, 좌우] → 세로가 앞(위로 갈수록 앞), 가로가 좌우
    ax.invert_xaxis()
    # ↑ 차의 왼쪽(+y)이 그림의 왼쪽에 오게
    ax.plot(y0[k, :10], PATH_X, 'r.-', label='원래 격자로 낸 경로')
    ax.plot(y1[k, :10], PATH_X, 'c.-', label='차선 밖 칸 지우고 낸 경로')
    ax.plot(0, 0, 'y^', ms=12, label='차(뒷바퀴 축)')
    ax.set_xlabel('왼쪽 ← 좌우 (m) → 오른쪽')
    ax.set_ylabel('앞 (m)')
    ax.set_title(f'{names[-1]}: 실패 {int(K[i[k]])}걸음(0.1초) 전\n주황=차선 밖 칸, 흰색=도로 안 장애물', fontsize=10)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'example.png'), dpi=120)



if __name__ == '__main__':
    main()
