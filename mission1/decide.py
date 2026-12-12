"""미션 1 판단부: 그물, 2D 시뮬 데이터 모으기, BC + DAgger 학습.
사용(저장소 루트): timeout 3600 python3 -m mission1.decide <저장 폴더> [DAgger 회차=4] [회차당 맵=60] [프로세스=6] [--resume]
저장: <폴더>/round{n}.npz(회차별 데이터), model.pt(마지막 그물), log.txt. 평가는 학습에 안 쓴 맵(시드 9000~9099)으로 한다.
--resume: 폴더의 model.pt와 round*.npz를 읽어 이어서 회차를 더 돌린다(회차 수만큼 추가, 정답 운전 비율은 회차 번호대로: 3회차부터 0).
--nokick: 학습 주행에서 확 꺾기를 끈다(천천히 밀기는 그대로, 튼튼함 평가는 늘 켬).
--hard: 학습·평가 모두 어려운 맵(maps.trackgen.make_track(seed, hard=True): 90도 꺾임·연속 S자, 길이 약 3배). 판정 시간 제한 900초.
판단부는 가짜 인지 출력을 받으므로 인지부 학습과 동시에 돌려도 된다(GPU 안 씀)."""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.config import CFG
from common.interfaces import DRIVE, GREEN, PATH_X, RED, STOP, DecisionOutput
import mission1.judge as judge
from maps.trackgen import make_track
from mission1.env import Mission1Env
from mission1.expert import expert

V_MAX = CFG['vehicle']['v_max']
BETA = [1.0, 0.5, 0.25, 0.0]          # 회차별 정답 운전사가 직접 운전하는 비율(그 뒤 회차는 0)
EVAL_SEEDS = range(9000, 9100)
HARD = False                          # --hard: 어려운 맵. main에서 Pool을 만들기 전에 정해 작업 프로세스가 물려받는다
KICK = True                           # --nokick: 학습 주행에서 확 꺾기를 끈다(천천히 밀기는 그대로). 튼튼함 평가는 늘 켬


OCC_THRESH = 0.5                                  # 인지 격자 확률을 장애물로 볼 기준(실주행 보고 조정)


# ■ 역할: 관측 하나를 그물 입력 두 가지(장애물 지도 10cm 칸, 숫자 벡터)로 바꾼다.
def features(obs):
    p, last = obs['perception'], obs['last']
    g = np.asarray(p.occ_grid) >= OCC_THRESH
    # ↑ 인지 그물은 칸마다 장애물 확률(0~1)을 내지만 판단부는 0/1로만 배웠다 → 0.5 이상만 장애물로(2026-12-12 사용자: 주행하며 조정)
    grid = g.reshape(g.shape[0] // 2, 2, g.shape[1] // 2, 2).max((1, 3))      # 5cm 칸 → 10cm 칸(2×2 중 큰 값)
    vec = np.concatenate([p.lane_y.ravel(), p.lane_vis.ravel(), p.lane_type,
                          [p.stopline_exists, p.stopline_dist, p.light_state == RED, p.light_state == GREEN],
                          p.conf, p.rear_lane, [obs['v_cmd'] / V_MAX, obs['steer']],
                          last.path_y, [last.v_target / V_MAX, last.mode == STOP]])
    return grid.astype(np.float16), vec.astype(np.float32)


# ■ 역할: 판단부 그물. 장애물 지도 → 작은 CNN, 숫자 벡터와 합쳐 MLP → 경로 10점·목표 속도·정지 점수.
class Net(nn.Module):
    def __init__(self, n_vec):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(512 + n_vec, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 12))

    def forward(self, grid, vec):
        return self.mlp(torch.cat([self.cnn(grid[:, None].float()), vec], 1))


# ■ 역할: 그물 출력 한 줄을 판단 출력 양식으로 바꾼다.
def to_decision(y):
    mode, v = (STOP if y[11] > 0 else DRIVE), float(np.clip(y[10], 0, 1) * V_MAX)
    # [추가 2026-12-12] 정지 모드에서 정답 운전사는 0 또는 약 0.14m/s 이상만 낸다(sqrt(2·a_stop·0.02)). 그물이 0 근처의
    #   애매한 값(0.02~0.06)을 내면 정지선 앞에서 조금씩 밀려 빨간불을 넘었다(어려운 맵 9079) → 0.1 미만은 0
    if mode == STOP and v < 0.1:
        v = 0.0
    return DecisionOutput(y[:10].astype(np.float32), v, mode)


# ■ 역할: 정답(판단 출력)을 그물이 배우는 12개 숫자로 바꾼다.
def target(d):
    return np.r_[d.path_y, d.v_target / V_MAX, d.mode == STOP].astype(np.float32)


def loss_fn(out, y):
    return F.smooth_l1_loss(out[:, :10], y[:, :10], beta=0.05) + F.smooth_l1_loss(out[:, 10], y[:, 10], beta=0.05) \
        + 0.1 * F.binary_cross_entropy_with_logits(out[:, 11], y[:, 11])


# ■ 역할: 맵 하나를 달리며 (입력, 정답 운전사 답)을 모은다. 운전은 정답 운전사·그물을 beta 비율로 섞고,
#   일부 주행은 실행만 흔든다(정답은 깨끗하게). 끝내는 것은 판정기(도로 이탈·충돌 등)에 맡긴다.
#   (설계의 '차로 중앙 35cm 이탈 시 종료'는 차로 변경 중 두 차로 사이를 지날 때도 걸려 뺐다)
def rollout(args):
    seed, beta, state_dict, shake, *rest = args
    variant = (rest[0] if rest and rest[0] else ('hard' if HARD else None))   # 맵 변형(maps/track.yaml의 묶음 이름). 어려운 맵 기본은 hard
    import mission1.fake_perception as fpm
    fpm.NEAR_OBS = rest[1] if len(rest) > 1 else 0.0           # 장애물 옆 차선 밖 물체(학습 주행 3개 중 1개, 2026-12-12)
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, 5])
    net = None
    if state_dict is not None:
        net = Net(state_dict['mlp.0.weight'].shape[1] - 512)          # 입력 크기는 저장된 그물에서 읽는다
        net.load_state_dict(state_dict)
        net.eval()
    env = Mission1Env()
    obs, _ = env.reset(seed, make_track(seed, variant=variant) if variant else None)
    grids, vecs, ys, off, kick = [], [], [], 0.0, 0.0
    done = trunc = False
    while not (done or trunc):
        g, v = features(obs)
        good = expert(env.vehicle.state, env.track, env.judge.next_stop())
        grids.append(g), vecs.append(v), ys.append(target(good))
        if net is None or rng.random() < beta:
            act = good
        else:
            with torch.no_grad():
                act = to_decision(net(torch.tensor(g[None]), torch.tensor(v[None]))[0].numpy())
        if shake:
            off = 0.9 * off + rng.normal(0, 0.01)         # 천천히 변하는 옆 밀림
            # [추가 2026-12-12] 확 꺾기: 평균 8초(판단 0.1초 × 80번)에 한 번 경로를 8~20cm 한쪽으로(15~35cm는 정답 운전사도 10맵 중 3번 이탈) 틀고 1초 안팎에 사라지게.
            #   정답(ys)은 정답 운전사 값이라, 크게 벗어난 자리에서 돌아오는 법을 배운다
            if shake == 2 and rng.random() < 1 / 80:              # shake: 0 없음, 1 천천히 밀기만, 2 밀기 + 확 꺾기
                kick = rng.choice([-1, 1]) * rng.uniform(.08, .20)
            kick *= 0.7
            act = DecisionOutput(act.path_y + (off + kick) * np.minimum(PATH_X, 1.0), act.v_target, act.mode)
        obs, _, done, trunc, _ = env.step(act)
    return np.array(grids), np.array(vecs), np.array(ys), env.judge.result


# ■ 역할: 그물 혼자 운전시켜 결과를 센다(섞기 없음). shake=True면 학습 때와 같은 흔들기·확 꺾기를 넣는다(튼튼함 평가).
def evaluate(pool, state_dict, shake=False):
    r = pool.map(rollout, [(s, 0.0, state_dict, 2 if shake else 0) for s in EVAL_SEEDS])
    return collections.Counter(x[3] for x in r), [(s, x[3]) for s, x in zip(EVAL_SEEDS, r) if x[3] != 'finish']


# [추가 2026-12-12] 빨간불에 서 있다가 차선 한 줄이 '안 보임→보임'으로 바뀌자 정지 점수가 +4 → -2.5로 뒤집혀 출발했다
#   (어려운 맵 9037·9051, 신호·정지선 입력은 그대로). 정답 행동은 차선 보임과 무관하므로, 학습 때 묶음의 30%에서
#   차선 한 줄(위치 10개+보임 10개)을 지우고 차선 신뢰도를 흔들어 그물이 이 연관을 쓰지 못하게 한다.
#   입력 순서: lane_y 0~29(3줄×10), lane_vis 30~59, lane_type 60~62, 정지·신호 63~66, conf 67~70
def lane_dropout(vb, p=0.3):
    vb = vb.clone()
    pick = torch.rand(len(vb)) < p
    line = torch.randint(0, 3, (len(vb),))
    for k in range(3):
        r = pick & (line == k)
        vb[r, k * 10:(k + 1) * 10] = 0.0                       # 그 줄 위치
        vb[r, 30 + k * 10:30 + (k + 1) * 10] = 0.0             # 그 줄 보임
    vb[pick, 67] = (vb[pick, 67] + (torch.rand(int(pick.sum())) - .5) * .6).clamp(0, 1)   # 차선 신뢰도
    return vb


def train(net, data, epochs, log, dup=None):
    # [수정 2026-12-12] 회차별 배열을 합치지 않고 묶음마다 골라 쓴다. 합치면 잠깐 두 벌(103만 개에서 5.8GB)이 돼 메모리 부족으로 꺼졌다
    gs, vs, ys = zip(*data)
    offs = np.cumsum([0] + [len(y) for y in ys])
    n = int(offs[-1])

    def pick(parts, b, k):                                       # 전체 번호 b → 회차 k의 배열에서 꺼내 순서대로 이어 붙임
        return torch.from_numpy(np.concatenate([parts[j][b[k == j] - offs[j]] for j in np.unique(k)]))
    # dup=(회차, 배수): 그 회차부터의 데이터를 에폭마다 배수만큼 뽑는다(2026-12-12 사용자 결정: 차선 밖 물체 실패 기록 3배)
    idx = np.arange(n) if dup is None else np.concatenate([np.arange(offs[min(dup[0], len(ys))])] + [np.arange(offs[min(dup[0], len(ys))], n)] * dup[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm, tot = np.random.permutation(idx), 0.0
        for i in range(0, len(perm), 256):
            b = np.sort(perm[i:i + 256])
            k = np.searchsorted(offs, b, 'right') - 1
            vb = lane_dropout(pick(vs, b, k))
            loss = loss_fn(net(pick(gs, b, k), vb), pick(ys, b, k))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % 5 == 4 or ep == epochs - 1:
            log(f'  에폭 {ep + 1}/{epochs} 손실 {tot / len(perm):.4f} ({n}개{"" if dup is None else f", 회차 {dup[0]}부터 {dup[1]}배"})')


def main():
    global HARD, KICK
    resume, HARD, KICK = '--resume' in sys.argv, '--hard' in sys.argv, '--nokick' not in sys.argv
    if HARD:
        judge.C['time_limit'] = 900.0
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    out = a[0]
    rounds, n_map, procs = (int(a[i]) if len(a) > i else v for i, v in ((1, 4), (2, 60), (3, 6)))
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(procs)
    f = open(os.path.join(out, 'log.txt'), 'a', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    net, data, start = None, [], 0
    if resume:
        sd = torch.load(os.path.join(out, 'model.pt'))
        net = Net(sd['mlp.0.weight'].shape[1] - 512)
        net.load_state_dict(sd)
        while os.path.exists(os.path.join(out, f'round{start}.npz')):
            z = np.load(os.path.join(out, f'round{start}.npz'))
            data.append((z['grid'].astype(np.uint8), z['vec'], z['y']))   # 격자는 0/1뿐 → 1바이트로(메모리 절반)
            start += 1
        log(f'이어서: 회차 {start}개 데이터 {sum(len(d[2]) for d in data)}개, 그물 {out}/model.pt')
    with Pool(procs) as pool:
        for r in range(start, start + rounds if resume else rounds + 1):
            beta = float(os.environ.get('BETA', BETA[min(r, len(BETA) - 1)]))
            # ↑ BETA 환경변수로 덮어쓰기(2026-12-12 사용자 제안): 차선 밖 물체를 새로 배울 때 그물 혼자 달리면 금방 이탈해 한 바퀴 데이터가 적다
            #   (회차 23: 30맵 1만 1천 개, 평소 4만 8천 개) → 정답 운전사가 절반을 운전해 물체가 있는 정상 주행을 끝까지 보여 준다
            sd = None if net is None else {k: t.clone() for k, t in net.state_dict().items()}
            seeds = range(r * n_map, (r + 1) * n_map)
            # 앞의 40%는 실행을 흔든다(설계: 30~50%)
            # [추가 2026-12-12] 기본 맵 학습 주행의 1/3은 빨간불 대기 많은 맵(redwait). 빨간불 앞에서 기다리다 출발한 실수 대책.
            #   평가 맵(EVAL_SEEDS)은 그대로 두어 98% 기준이 바뀌지 않게 한다
            jobs = [(s, beta, sd, (2 if KICK else 1) if i < 0.4 * n_map else 0, ('bigobs' if HARD else 'redwait') if i % 3 == 2 else None, .8 if i % 3 == 1 else 0.0) for i, s in enumerate(seeds)]   # 어려운 맵에서는 3개 중 1개를 큰 차 많은 맵으로
            # [추가 2026-12-12 사용자 제안] 직전 회차 학습 주행에서 실패한 맵을 다시 달린다(맵 수의 1/3까지, 새 맵 자리를 대신함).
            #   평가 맵(EVAL_SEEDS)은 학습 주행에 없으니 섞이지 않는다. 회차마다 새로 실행되므로 파일로 넘긴다
            failf = os.path.join(out, 'failed_maps.json')
            # 각 항목 [시드, 맵 변형, 장애물 옆 물체, 연속 실패 수]. 3회차 연속 실패하면 빼서 stuck_maps.json에 남긴다(원인 따로 확인, 사용자 결정)
            saved = [a + [1] * (4 - len(a)) for a in json.load(open(failf))] if os.path.exists(failf) else []
            again, later = saved[:n_map // 3], saved[n_map // 3:]     # 못 다 달린 것은 다음 회차로 넘긴다
            for j, (s, var, near, _) in enumerate(again):
                k = n_map - 1 - j                                     # 뒤쪽(흔들기 안 하는 자리)부터 바꾼다
                jobs[k] = (s, beta, sd, jobs[k][3], var, near)
            res = pool.map(rollout, jobs)
            count = {a[0]: a[3] for a in again}
            fails = [[j[0], j[4], j[5], count.get(j[0], 0) + 1] for j, x in zip(jobs, res) if x[3] != 'finish']
            stuck = [f for f in fails if f[3] >= 3]
            if stuck:
                stf = os.path.join(out, 'stuck_maps.json')
                old = json.load(open(stf)) if os.path.exists(stf) else []
                json.dump(old + [f + [r] for f in stuck], open(stf, 'w'))
                log(f'  3회차 연속 실패해 다시 달리기에서 뺀 맵: {[f[0] for f in stuck]} (stuck_maps.json)')
            json.dump(later + [f for f in fails if f[3] < 3], open(failf, 'w'))
            g, v, y = (np.concatenate(k) for k in zip(*[x[:3] for x in res]))
            g = g.astype(np.uint8)                            # 격자는 0/1뿐 → 1바이트로(메모리 절반)
            np.savez_compressed(os.path.join(out, f'round{r}.npz'), grid=g, vec=v, y=y)
            data.append((g, v, y))                            # 회차별로 하나씩
            log(f'회차 {r}(정답 운전 비율 {beta}{", 어려운 맵" if HARD else ""}{"" if KICK else ", 확 꺾기 끔"}, 차선 밖 물체 {os.environ.get("CLUTTER", "1")}): 맵 {n_map}개, {len(y)}개 모음, 주행 결과 {dict(collections.Counter(x[3] for x in res))}, 실패 맵 다시 {len(again)}개')
            res = None                                        # 맵별 조각을 놓아 메모리를 비운다
            if net is None:
                net = Net(v.shape[1])
            net.train()
            # 회차당 에폭 15→10(2026-12-12 사용자: 3배 뽑기로 한 회차가 1시간 넘게 걸림)
            dupf = os.path.join(out, 'oversample.txt')                # 있으면 '회차 배수'(예: 23 3). 자동 스크립트 밖에서 켜고 끈다
            train(net, data, 30 if r == 0 else 10, log, tuple(map(int, open(dupf).read().split())) if os.path.exists(dupf) else None)
            net.eval()
            torch.save(net.state_dict(), os.path.join(out, 'model.pt'))
            cnt, fails = evaluate(pool, net.state_dict())
            log(f'  평가(처음 보는 {"어려운 " if HARD else ""}맵 {len(EVAL_SEEDS)}개, 그물 혼자): {dict(cnt)}  실패 {fails}')
            # 튼튼함 평가: 같은 맵에 확 꺾기를 켜고. 자동 스크립트가 읽는 위 줄과 문구가 겹치지 않게 한다
            cnt, fails = evaluate(pool, net.state_dict(), shake=True)
            log(f'  튼튼함(확 꺾기 켬, 같은 맵 {len(EVAL_SEEDS)}개): {dict(cnt)}  실패 {fails}')


if __name__ == '__main__':
    main()
