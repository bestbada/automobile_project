"""판단부 실패 원인 가리기(2026-12-15 사용자): 큰 평가에서 틀린 판을 같은 씨앗으로 다시 달려, 실패 직전 3초에
Feature Ablation(입력 묶음 하나를 지우면 출력이 얼마나 바뀌나)과 Integrated Gradients(출력을 칸·숫자마다 몇 cm씩 나눠 갖나)를 구한다.

■ 무엇을 '출력'으로 보나 (실패 종류마다 숫자 하나)
  - 근접(too_close)·이탈(off_road): 경로 10점의 평균 옆 위치(cm, + = 왼쪽)
  - 빨간불 통과(red_run): 정지 점수(로짓, + = 서라)
  비교 기준 = 같은 순간 정답 운전사의 값(같은 입력을 보고 정답 운전사라면 낸 경로·정지)
■ 하는 일(판마다)
  1. 다시 달리기: 큰 평가와 같은 조건(흔들기·지연 없음)으로 판단부 혼자. 결과가 큰 평가와 같은지 확인(같아야 믿을 수 있음)
  2. 실패 직전 3초(30걸음)에서 '그물 - 정답 운전사' 차이가 가장 큰 순간 = 결정적 순간
  3. Feature Ablation(30걸음 평균): 격자 5장·숫자 묶음 6개를 하나씩 0으로 → '정답 운전사와의 차이'가 몇 줄어드나.
     많이 줄어들면 = 그 입력이 그물을 틀린 쪽으로 끌고 있었다
  4. Integrated Gradients(결정적 순간): 기준 = 아무것도 안 보이는 입력(격자 0, 숫자 0). 기준 → 실제 입력을 128단계로 나눠
     기울기를 평균하고 (실제 - 기준)을 곱해 칸·숫자마다 몫. 몫을 다 더하면 '실제 출력 - 기준 출력'과 같다(완비성, 표에 오차 적음)
■ 결과: <폴더>/표.md(판마다 한 줄 + 종류별 묶음), 그림 <씨앗>.png(격자·두 경로 | IG 칸별 몫 | Feature Ablation 막대), rows.json
사용(저장소 루트): timeout 7200 nice python3 -m mission1.explain_fail <판단 .pt> <큰 평가 .jsonl> <출력 폴더> [--procs=1] [--max=60] [--variant=offrand|hard|redwait|extreme]
정답 운전사 혼자 같은 맵도 달려(rows의 expert), 정답은 완주한 실패 씨앗을 spot_seeds.txt에 남긴다(실패 지점 연습 후보)"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import mission1.decide as D
import mission1.judge as J
from common.interfaces import PATH_X
from maps import trackgen as T
from mission1.bev import BEV_X, BEV_Y, render
from mission1.env import Mission1Env
from mission1.explain_spot import GRID, VEC

LAST, STEPS = 30, 128
# ↑ 실패 직전 3초(0.1초 × 30걸음), IG 단계 수(64단계는 완비성 오차가 합의 7%라 늘림)


_make_track = D.make_track


def make(seed, variant):
    """큰 평가(~/cle53_data/eval_decide_big.py)와 같은 맵. offrand = 공식 트랙 + 장애물 무작위, hard·redwait = decide와 같은 맵"""
    if variant != 'offrand':
        return _make_track(seed, variant=variant)
    rng = np.random.default_rng([seed, 77])
    for _ in range(200):
        tr, _ = T.build_official(f'offrand_{seed}', T.official_center(), np.random.default_rng(0))
        try:
            T.random_obstacles(rng, tr); T.check_obstacles(tr); return tr
        except T.Reject:
            pass
    raise RuntimeError(seed)


def load(pt):
    sd = torch.load(pt, map_location='cpu')
    net = D.load_net(sd)
    return net


def value(y, kind):
    """출력 12개 → 보는 숫자 하나(경로 옆 위치 cm 또는 정지 점수). y: (..., 12) 텐서·배열"""
    return y[..., 11] if kind == 'red_run' else y[..., :10].mean(-1) * 100


def drive(a):
    """큰 평가와 같은 조건으로 다시 달려 마지막 30걸음의 (격자, 숫자, 정답 운전사 출력)을 남긴다"""
    seed, pt, variant = a
    torch.set_num_threads(1)
    D.HARD = True; J.C['time_limit'] = 900.0
    import mission1.fake_perception as fpm
    fpm.NEAR_OBS, fpm.REAL_ERR = 0.0, False
    # ↑ 평가 조건(decide.rollout에서 rest가 하나뿐일 때와 같음)
    net = D._Remote(pt) if pt.startswith('\0') else load(pt)
    # ↑ [추가 2026-12-16 사용자] 큰 그물 G면 주 프로세스의 GPU 묶음 추론 창구(decide.serving)에 물어봄. 기록은 CPU로 그린 격자 그대로
    env = Mission1Env()
    obs, _ = env.reset(seed, make(seed, variant))
    rec = collections.deque(maxlen=LAST); done = trunc = False
    while not (done or trunc):
        g, v = D.features(obs)
        good = D.expert(env.vehicle.state, env.track, D.expert_stop(env))
        rec.append((render(g), v, D.target(good)))
        obs, _, done, trunc, _ = env.step(D.decide_step(net, g, v))
    D.make_track = lambda s, hard=False, variant=None: make(s, variant) if variant == 'offrand' else _make_track(s, hard, variant)
    exp = D.rollout((seed, 1.0, None, 0, variant))[3]
    # ↑ [추가 2026-12-15 사용자: 반복] 정답 운전사 혼자 같은 맵. 완주해야 판단부 탓(실패 지점 연습에 넣을 후보)
    return seed, env.judge.result, float(env.judge.progress), list(rec), exp


def attribute(net, rec, kind):
    """그물이 있는 장치(GPU·CPU)에서 계산하고 결과는 numpy로. Feature Ablation(30걸음) + IG(결정적 순간). 돌려줌: 결정적 순간 번호, FA 표, IG 격자 몫, IG 묶음 몫, 완비성 오차"""
    G, V, E = (torch.tensor(np.array([r[i] for r in rec]), device=next(net.parameters()).device) for i in range(3))
    E = value(E, kind)
    if kind == 'red_run':
        E = torch.where(E > .5, 5.0, -5.0)
        # ↑ 정답 운전사의 정지는 0/1이라 로짓 ±5로 둔다(그물이 '서라' 쪽으로 얼마나 가야 하나)
    with torch.no_grad():
        f = value(net(G, V), kind)
        gap = (f - E).abs()
        fa = {}
        for name, c in GRID.items():
            g = G.clone(); g[:, c] = 0
            fa[name] = float((gap - (value(net(g, V), kind) - E).abs()).mean())
        for name, idx in VEC.items():
            v = V.clone(); v[:, list(idx)] = 0
            fa[name] = float((gap - (value(net(G, v), kind) - E).abs()).mean())
        # ↑ + = 지우면 정답 운전사에 가까워짐 = 그 입력이 그물을 틀린 쪽으로 끌었다
    k = int(gap.argmax())
    x, v = G[k:k + 1], V[k:k + 1]
    ig_g, ig_v = torch.zeros_like(x), torch.zeros_like(v)
    for a in (np.arange(STEPS) + .5) / STEPS:
        zg, zv = (a * x).requires_grad_(True), (a * v).requires_grad_(True)
        value(net(zg, zv), kind).sum().backward()
        ig_g += zg.grad / STEPS; ig_v += zv.grad / STEPS
    ig_g, ig_v = (ig_g * x)[0].cpu().numpy(), (ig_v * v)[0].cpu().numpy()
    with torch.no_grad():
        total = float(value(net(x, v), kind) - value(net(torch.zeros_like(x), torch.zeros_like(v)), kind))
    err = total - float(ig_g.sum() + ig_v.sum())
    # ↑ 완비성 확인: 몫의 합 = 실제 출력 - 기준 출력. 오차가 크면 단계 수를 늘려야 함
    parts = {n: float(ig_g[c].sum()) for n, c in GRID.items()} | {n: float(ig_v[list(i)].sum()) for n, i in VEC.items()}
    return k, fa, ig_g, parts, total, err


def picture(fn, seed, res, rec, k, fa, ig_g, parts, net, kind):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    g, v, e = rec[k]
    with torch.no_grad():
        y = net(torch.from_numpy(g[None]), torch.from_numpy(v[None]))[0].numpy()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(18, 6.5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    ext = [BEV_Y[0], BEV_Y[1], BEV_X[0], BEV_X[1]]
    img = np.ones(g.shape[1:] + (3,))
    for c, rgb in zip(range(5), [(0, 0, 0), (.1, .3, 1), (1, .6, 0), (.1, .3, 1), (.8, 0, .8)]):
        img[g[c] > .3] = rgb
    ax.imshow(img, origin='lower', extent=ext); ax.invert_xaxis()
    ax.plot(y[:10], PATH_X, 'r.-', lw=2, label='판단부가 낸 경로')
    ax.plot(e[:10], PATH_X, 'g.-', lw=2, label='정답 운전사 경로')
    ax.plot(0, 0, 'y^', ms=12)
    ax.set_title(f'씨앗 {seed} {res}: 끝나기 {LAST - 1 - k}걸음({(LAST - 1 - k) / 10:.1f}초) 전 판단부 입력\n'
                 f'검정 장애물, 파랑 실선, 주황 점선, 보라 정지선 | 속도 판단부 {y[10]:.2f}·정답 {e[10]:.2f}, 정지 점수 {y[11]:+.1f}', fontsize=10)
    ax.set_xlabel('왼쪽 ← 좌우(m) → 오른쪽'); ax.set_ylabel('앞(m)'); ax.legend(fontsize=9, loc='lower right')
    m = ig_g.sum(0); lim = max(np.abs(m).max(), 1e-6)
    im = bx.imshow(m, origin='lower', extent=ext, cmap='coolwarm', vmin=-lim, vmax=lim); bx.invert_xaxis()
    bx.contour(np.linspace(*BEV_Y, m.shape[1]), np.linspace(*BEV_X, m.shape[0]), g[0], [.5], colors='k', linewidths=.6)
    plt.colorbar(im, ax=bx, fraction=.046)
    unit = '정지 점수' if kind == 'red_run' else 'cm(+ 왼쪽)'
    bx.set_title(f'Integrated Gradients: 칸마다 {unit}에 준 몫\n빨강 = 왼쪽(정지) 쪽, 파랑 = 오른쪽(달리기) 쪽, 검정 테두리 = 장애물', fontsize=10)
    names = list(fa)
    cx.barh(names, [fa[n] for n in names], color=['#3a7' if n in GRID else '#37a' for n in names])
    cx.invert_yaxis(); cx.axvline(0, color='k', lw=.8)
    for i, n in enumerate(names):
        cx.text(fa[n], i, f'  IG {parts[n]:+.1f}', va='center', fontsize=8)
    cx.set_title(f'Feature Ablation: 지우면 정답 운전사와 차이가 얼마나 줄어드나({unit}, 3초 평균)\n+ = 그 입력이 틀린 쪽으로 끌었다 | 옆 숫자 = IG 묶음 합', fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=100); plt.close(fig)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict(x[2:].split('=', 1) for x in sys.argv[1:] if x.startswith('--'))
    pt, src, out = a
    variant = opt.get('variant', next((v for v in ('offrand', 'redwait', 'extreme') if v in os.path.basename(src)), 'hard'))
    os.makedirs(out, exist_ok=True)
    big = {r[0]: r for r in map(json.loads, open(src))}
    fails = [s for s, r in sorted(big.items()) if r[1] != 'finish'][:int(opt.get('max', 60))]
    net = load(pt)
    rows = []
    sd = torch.load(pt, map_location='cpu')
    with Pool(int(opt.get('procs', 1))) as pool, D.serving(sd) as tok:
        fast = net if tok is sd else load(pt).cuda()              # [추가 2026-12-17 사용자] FA·IG도 주행 추론과 같은 장치(DECIDE_INFER=auto|gpu|cpu)
        # ↑ Pool을 먼저 만들어(fork) 일꾼에 창구 스레드·CUDA가 안 들어가게. tok = 창구 주소(G·GPU) 또는 sd(CPU, 전과 같음)
        for seed, res, prog, rec, exp in pool.imap_unordered(drive, [(s, pt if tok is sd else tok, variant) for s in fails]):
            same = res == big[seed][1] and abs(prog - big[seed][4]) < .2
            kind = res if res != 'finish' else big[seed][1]
            if res == 'finish' or len(rec) < 2:
                rows.append(dict(seed=seed, res=res, big=big[seed][1], same=False, expert=exp)); continue
            try:
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):   # CPU와 같은 값이 나오게(decide._infer와 같음)
                    k, fa, ig_g, parts, total, err = attribute(fast, rec, kind)
            except torch.cuda.OutOfMemoryError:                      # 판단부 학습과 GPU를 나눠 쓰다 모자라면 그 판만 CPU로
                torch.cuda.empty_cache()
                k, fa, ig_g, parts, total, err = attribute(net, rec, kind)
            picture(os.path.join(out, f'{seed}.png'), seed, res, rec, k, fa, ig_g, parts, net, kind)
            rows.append(dict(seed=seed, res=res, big=big[seed][1], same=same, prog=prog, k=k, fa=fa, ig=parts, total=total, err=err, expert=exp))
            print(seed, res, '같음' if same else f'다름(큰 평가 {big[seed][1]})', max(fa, key=fa.get), flush=True)
    json.dump(rows, open(os.path.join(out, 'rows.json'), 'w'), ensure_ascii=False)
    open(os.path.join(out, 'spot_seeds.txt'), 'w').write(' '.join(str(r['seed']) for r in rows if r.get('expert') == 'finish'))
    # ↑ 정답 운전사는 완주한 실패 = 판단부 탓 → 실패 지점 연습 후보(fail_spot --2d)
    names = list(GRID) + list(VEC)
    L = [f'# 판단부 실패 원인: Feature Ablation + Integrated Gradients\n\n그물 `{pt}`, 큰 평가 `{src}`, 실패 {len(fails)}판\n',
         '칸 = Feature Ablation(지우면 정답 운전사와의 차이가 줄어드는 양, 3초 평균. 경로는 cm, 빨간불은 정지 점수). + 클수록 그 입력이 틀린 쪽으로 끈 것\n']
    for kind in sorted({r['res'] for r in rows if 'fa' in r}):
        rs = [r for r in rows if r.get('res') == kind and 'fa' in r]
        top = collections.Counter(max(r['fa'], key=r['fa'].get) for r in rs)
        L += [f'\n## {kind} {len(rs)}판\n', '| 입력 | FA 평균 | 1위인 판 |', '|---|---|---|']
        L += [f'| {n} | {np.mean([r["fa"][n] for r in rs]):+.2f} | {top.get(n, 0)} |' for n in names]
    L += [f'\n정답 운전사 혼자 같은 맵: {dict(collections.Counter(r.get("expert") for r in rows))}\n']
    L += ['\n## 판마다\n', '| 씨앗 | 결과 | 큰 평가와 같음 | 결정적 순간(끝나기 전 초) | FA 1위 | FA 2위 | IG 완비성 오차 |', '|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: r['seed']):
        if 'fa' not in r:
            L.append(f'| {r["seed"]} | {r["res"]} | 아님(큰 평가 {r["big"]}) | - | - | - | - |'); continue
        o = sorted(r['fa'], key=r['fa'].get, reverse=True)
        L.append(f'| {r["seed"]} | {r["res"]} | {"예" if r["same"] else "아니오"} | {(LAST - 1 - r["k"]) / 10:.1f} | '
                 f'{o[0]} {r["fa"][o[0]]:+.1f} | {o[1]} {r["fa"][o[1]]:+.1f} | {r["err"]:+.2f} |')
    open(os.path.join(out, '표.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
