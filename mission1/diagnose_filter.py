"""인지 차선 거르개를 달고 실패한 맵의 원인 가리기(2026-12-12 사용자 결정).
같은 맵을 정답 지도로 거르면 완주하는데 인지 차선 거르개로는 실패한 경우, 원인이 셋 중 어디인지 본다.
  ① 인지부가 차선을 잘못 봄  ② 거르개가 잘못 지움/덜 지움  ③ 판단부가 이상한 명령
■ 하는 일(맵마다)
  1. 세 가지로 다시 달리기
     A 그대로(인지 차선 거르개)  B 거르개가 남긴 차선 밖 칸까지 정답 지도로 마저 지움  C 거르개에만 정답 차선을 넣음(판단부 입력은 그대로)
     B가 완주 → 남은 차선 밖 칸이 원인. 그중 C도 완주 → 인지 차선 잡음 때문에 경계가 틀림(①), C는 실패 → 거르개 규칙이 남김(②)
     B도 실패 → 남은 칸이 원인이 아님 → 잘못 지운 칸(②)이나 판단부(③)
  2. A의 실패 직전 3초에서
     Feature Ablation: 거른 격자를 정답 지도로 거른 격자로 바꾸면 경로가 얼마나 바뀌나
     Integrated Gradients(기준 = 정답 지도로 거른 격자): 그 경로 차이를 '남은 차선 밖 칸'과 '잘못 지운 도로 안 칸'의 몫으로 나눈다.
     (기준에서 지금 입력까지 곧게 가며 기울기를 더하는 방법이라, 칸별 몫을 다 더하면 경로 차이와 같다)
  3. 그림: 경로 차이가 가장 큰 순간의 격자·정답 차선·거르개 경계·두 경로, IG 칸별 몫
사용: CLUTTER=0.25 timeout 3600 nice python3 -m mission1.diagnose_filter <결과 폴더> <그물.pt> <시드,시드,...> [--procs=8]"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import mission1.judge as judge
from common.interfaces import GRID_X, GRID_Y, PATH_X, PerceptionOutput
from maps.trackgen import make_track
from mission1.decide import OCC_THRESH, Net, features, to_decision
from mission1.env import Mission1Env
from mission1.explain_decide import MARGIN as MAP_MARGIN
from mission1.fake_perception import FakePerception
from mission1.lane_filter import CX, CY, LaneFilter

LAST = 30
# ↑ 실패 직전 3초(0.1초 × 30걸음)를 기록한다
STEPS = 32
# ↑ IG에서 기준 → 지금 입력 사이를 몇 단계로 나눠 기울기를 더하나


def load(path):
    sd = torch.load(path)
    net = Net(sd['mlp.0.weight'].shape[1] - 512)
    net.load_state_dict(sd)
    return net.eval()


# ■ 역할: 칠해진 칸마다 정답 지도로 도로 중앙선에서 떨어진 거리. 돌려주는 것: 칸 번호, |d|
def road_d(env, occ):
    i = np.argwhere(occ >= OCC_THRESH)
    if not len(i):
        return i, np.zeros(0)
    body = np.c_[CX[i[:, 0]], CY[i[:, 1]]]
    _, d = env.track.project(env.vehicle.state.to_world(body))
    return i, np.abs(d)


# ■ 역할: 맵 하나를 달린다. mode: 'A' 그대로, 'B' 남은 차선 밖 칸 마저 지움, 'C' 거르개에 정답 차선
def drive(args):
    seed, path, mode = args
    torch.set_num_threads(1)
    judge.C['time_limit'] = 900.0
    net = load(path)
    env = Mission1Env()
    obs, _ = env.reset(seed, make_track(seed, variant='hard'))
    lf = LaneFilter()
    truth = FakePerception(env.track, np.random.default_rng(0), noise=False)
    # ↑ 잡음 없는 가짜 인지 = 정답 차선(C에서 거르개에 넣고, 그림에도 씀)
    rec, done, trunc = [], False, False
    while not (done or trunc):
        p, st = obs['perception'], env.vehicle.state
        orig = p.occ_grid
        tp = PerceptionOutput()
        truth.lanes(tp, st)
        truth.rear_lane(tp, st)
        # ↑ 이 순간의 정답 차선·후방 차선
        if mode == 'C':
            q = PerceptionOutput(lane_y=tp.lane_y, lane_vis=tp.lane_vis, rear_lane=tp.rear_lane, occ_grid=orig)
            g, _ = lf(q)
        else:
            g, _ = lf(p)
        i, d = road_d(env, orig)
        out = d > env.track.lane_pitch + MAP_MARGIN
        # ↑ 정답으로 차선 밖 칸(explain_decide의 정답 지도 거르개와 같은 기준)
        gm = orig.copy()
        gm[i[out, 0], i[out, 1]] = 0.0
        # ↑ 정답 지도로 거른 격자(비교 기준)
        if mode == 'B':
            g = g.copy()
            g[i[out, 0], i[out, 1]] = 0.0
        p.occ_grid = g
        x, v = features(obs)
        p.occ_grid = gm
        xm, _ = features(obs)
        # ↑ 같은 순간 '정답 지도로 거른' 그물 입력(IG 기준)
        p.occ_grid = orig
        if mode == 'A':
            rec.append(dict(orig=orig.astype(np.uint8), g=g.astype(np.uint8), gm=gm.astype(np.uint8), x=x.astype(np.uint8),
                            xm=xm.astype(np.uint8), v=v, pose=(st.x, st.y, st.yaw), lane_y=p.lane_y.copy(), lane_vis=p.lane_vis.copy(),
                            row_c=lf.row_c.copy(), row_half=lf.row_half.copy()))
            rec = rec[-LAST:]
            # ↑ 실패 직전 3초만 들고 있는다(메모리 절약)
        with torch.no_grad():
            y = net(torch.tensor(x[None]), torch.tensor(v[None]))[0].numpy()
        obs, _, done, trunc, _ = env.step(to_decision(y))
    return env.judge.result, rec


# ■ 역할: 실패 직전 기록에 Feature Ablation과 Integrated Gradients를 계산한다
def attribute(net, rec):
    X = torch.tensor(np.array([r['x'] for r in rec]), dtype=torch.float32)
    XM = torch.tensor(np.array([r['xm'] for r in rec]), dtype=torch.float32)
    V = torch.tensor(np.array([r['v'] for r in rec]))
    with torch.no_grad():
        y, ym = net(X, V), net(XM, V)
    fa = (y[:, :10] - ym[:, :10]).mean(1).numpy() * 100
    # ↑ Feature Ablation: 거른 격자 → 정답 지도로 거른 격자로 바꾸면 경로(10점 평균 옆 위치)가 몇 cm 바뀌나. +면 지금 경로가 더 왼쪽
    ig = torch.zeros_like(X)
    for a in (np.arange(STEPS) + .5) / STEPS:
        z = (XM + a * (X - XM)).requires_grad_(True)
        net(z, V)[:, :10].mean(1).sum().backward()
        ig += z.grad / STEPS
    ig = (ig * (X - XM)).numpy() * 100
    # ↑ Integrated Gradients: 칸마다 경로(cm)에 준 몫. 다 더하면 fa와 같다(기준과 같은 칸은 몫 0)
    left = (X > XM).numpy()
    # ↑ 남은 차선 밖 칸(거르개는 남겼는데 정답 지도는 지운 10cm 칸)
    wrong = (X < XM).numpy()
    # ↑ 잘못 지운 도로 안 칸
    return fa, ig, (ig * left).sum((1, 2)), (ig * wrong).sum((1, 2))


def picture(fn, seed, r, ig_k, fa, y, ym, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    o, g, gm = r['orig'] > 0, r['g'] > 0, r['gm'] > 0
    img = np.zeros(o.shape + (3,))
    img[o & g & gm] = [1, 1, 1]
    # ↑ 흰색: 남긴 도로 안 장애물 칸(맞음)
    img[o & ~g & ~gm] = [.35, .35, .35]
    # ↑ 회색: 맞게 지운 차선 밖 칸
    img[o & g & ~gm] = [1, .55, 0]
    # ↑ 주황: 거르개가 남긴 차선 밖 칸(덜 지움)
    img[o & ~g & gm] = [1, 0, 0]
    # ↑ 빨강: 거르개가 잘못 지운 도로 안 칸
    tr = make_track(seed, variant='hard')
    from common.interfaces import VehicleState
    st = VehicleState(*r['pose'])
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.5))
    ax = axs[0]
    ex = [GRID_Y[0], GRID_Y[1], GRID_X[0], GRID_X[1]]
    ax.imshow(img, origin='lower', extent=ex)
    for k, d in enumerate((tr.lane_pitch, 0.0, -tr.lane_pitch)):
        b = st.to_body(tr.line(d))
        b = b[(b[:, 0] > GRID_X[0]) & (b[:, 0] < GRID_X[1]) & (np.abs(b[:, 1]) < GRID_Y[1])]
        ax.plot(b[:, 1], b[:, 0], '.', color='lime', ms=1, label='정답 차선' if k == 0 else None)
    for sgn in (1, -1):
        ax.plot(r['row_c'] + sgn * r['row_half'], CX, 'c-', lw=1, label='거르개 경계(실선+여유)' if sgn == 1 else None)
    vis = r['lane_vis'] > 0
    from common.interfaces import LANE_X
    for k in range(3):
        ax.plot(r['lane_y'][k][vis[k]], LANE_X[vis[k]], 'mx', ms=5, label='인지가 본 차선 점' if k == 0 else None)
    ax.plot(y, PATH_X, 'r.-', label='거르개로 낸 경로')
    ax.plot(ym, PATH_X, 'y.-', label='정답 지도로 걸렀을 때 경로')
    ax.plot(0, 0, 'y^', ms=10)
    ax.set_xlim(GRID_Y[1], GRID_Y[0])
    ax.set_ylim(*GRID_X)
    ax.set_xlabel('왼쪽 ← 좌우 (m) → 오른쪽')
    ax.set_ylabel('앞 (m)')
    ax.set_title(f'맵 {seed}: {label}\n흰=남긴 장애물, 회색=맞게 지움, 주황=덜 지움, 빨강=잘못 지움', fontsize=9)
    ax.legend(loc='lower left', fontsize=7)
    ax = axs[1]
    m = np.abs(ig_k).max() or 1
    im = ax.imshow(ig_k, origin='lower', extent=ex, cmap='coolwarm', vmin=-m, vmax=m)
    ax.set_xlim(GRID_Y[1], GRID_Y[0])
    ax.set_title(f'Integrated Gradients: 칸별로 경로를 민 몫(cm)\n합계 {fa:+.1f}cm (+왼쪽). 빨강=왼쪽으로, 파랑=오른쪽으로', fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    fig.savefig(fn, dpi=110)
    plt.close(fig)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict((x[2:] + '=').split('=')[:2] for x in sys.argv[1:] if x.startswith('--'))
    out, path, seeds = a[0], a[1], [int(s) for s in a[2].split(',')]
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault('CLUTTER', '0.25')
    with Pool(int(opt.get('procs', 8))) as pool:
        r = pool.map(drive, [(s, path, m) for s in seeds for m in 'ABC'])
    res = {(s, m): x for (s, m), x in zip([(s, m) for s in seeds for m in 'ABC'], r)}
    net = load(path)
    f = open(os.path.join(out, 'summary.txt'), 'w', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    log(f'그물 {path}, 맵 {len(seeds)}개. A 그대로 / B 남은 차선 밖 칸 마저 지움 / C 거르개에 정답 차선')
    kinds, rows = collections.Counter(), []
    for s in seeds:
        A, B, C = (res[s, m][0] for m in 'ABC')
        if A == 'finish':
            kind = 'A 완주(실패 재현 안 됨)'
        elif B == 'finish':
            kind = '① 인지 차선 잡음 → 경계 틀려 덜 지움' if C == 'finish' else '② 거르개 규칙이 남긴 칸(여유 띠·경계 모름)'
        else:
            kind = '②/③ 남은 칸 탓 아님(잘못 지운 칸 또는 판단부)'
        kinds[kind] += 1
        line = f'맵 {s}: A {A}, B {B}, C {C} → {kind}'
        rec = res[s, 'A'][1]
        if A != 'finish' and rec:
            fa, ig, ig_left, ig_wrong = attribute(net, rec)
            k = int(np.abs(fa).argmax())
            # ↑ 실패 직전 3초 중 두 경로 차이가 가장 큰 순간
            line += (f' | 실패 직전 3초 경로 차이 평균 {np.abs(fa).mean():.1f}cm, 최대 {fa[k]:+.1f}cm({LAST - k}걸음 전):'
                     f' 남은 차선 밖 칸 몫 {ig_left[k]:+.1f}, 잘못 지운 칸 몫 {ig_wrong[k]:+.1f}')
            with torch.no_grad():
                t = lambda key: torch.tensor(rec[k][key][None], dtype=torch.float32)
                V = torch.tensor(rec[k]['v'][None])
                y, ym = net(t('x'), V)[0, :10].numpy(), net(t('xm'), V)[0, :10].numpy()
            picture(os.path.join(out, f'map{s}.png'), s, rec[k], ig[k], fa[k], y, ym, f'A {A}, B {B}, C {C} → {kind}')
            rows.append(dict(seed=s, A=A, B=B, C=C, kind=kind, fa_max=float(fa[k]), ig_left=float(ig_left[k]), ig_wrong=float(ig_wrong[k])))
        log(line)
    log('분류: ' + ', '.join(f'{k} {v}' for k, v in kinds.items()))
    json.dump(rows, open(os.path.join(out, 'diagnose.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
