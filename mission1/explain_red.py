"""판단부 추적(2026-12-13 사용자): Gazebo에서 빨간불에 선 뒤 3~5초 만에 기어 나가 빨간불을 넘은 원인을 찾는다.
explain_decide.py(옛 차선 숫자 입력)와 같은 방식을 격자 형식 판단 그물(숫자 25개 + 격자 5장)에 맞춰 새로 만든 것.
  (1) 2D 재현: 빨간불 대기 많은 맵(redwait, 초록까지 6~20초)을 그물 혼자 달려, 빨간불에 선 뒤 다시 움직인 일(기어 나감)을 센다.
      2D에서 안 나오면 '신호 시간을 늘려 학습'은 소용없고 원인은 2D와 Gazebo 입력 차이다.
  (2) 입력 묶음 지우기: 기어 나간 순간과 잘 기다린 순간에서 묶음을 하나씩 지우고(0) 속도 출력·정지 점수가 얼마나 바뀌는지.
      (3) Gazebo 비교: Gazebo 기록(decision_rec.npy)의 정지 중 인지 값과 2D 정지 중 값을 나란히 적는다.
사용(저장소 루트): timeout 3600 nice python3 -m mission1.explain_red <결과 폴더> <판단 그물.pt> [--maps=40] [--procs=4] [--gz=<Gazebo 시험 폴더>,...]
결과: <폴더>/summary.txt"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

import mission1.judge as judge
from common.interfaces import RED, STOP, DecisionOutput, PerceptionOutput
from maps.trackgen import make_track
from mission1.bev import render
from mission1.decide import FEAT, V_MAX, Net, features, to_decision
from mission1.env import Mission1Env

# 숫자 입력 25개 순서(decide.features와 같아야 함)
GROUPS = {'정지선 있음': [0], '정지선 거리': [1], '신호 빨강': [2], '신호 초록': [3], '신뢰도 4개': [4, 5, 6, 7],
          '후방 차선': [8, 9, 10], '지금 속도 명령': [11], '지금 조향': [12], '직전 경로': list(range(13, 23)),
          '직전 목표 속도': [23], '직전 정지 모드': [24]}
BEV_GROUPS = {'격자: 장애물': 0, '격자: 왼 실선': 1, '격자: 점선': 2, '격자: 오른 실선': 3, '격자: 정지선': 4}
MAP0 = 7000                       # 학습 회차 맵과 겹치지 않게 따로 뗀 번호


def load(path):
    sd = torch.load(path, map_location='cpu')
    net = Net(sd['mlp.0.weight'].shape[1] - FEAT)
    net.load_state_dict(sd)
    return net.eval()


def drive(args):
    """맵 하나를 그물 혼자 달리며 빨간불 정지 구간의 걸음마다 (격자 칸, 숫자, 출력, 정지 뒤 시간, 기어 나감 여부)를 남긴다"""
    seed, path = args
    torch.set_num_threads(1)
    net = load(path)
    env = Mission1Env()
    obs, _ = env.reset(seed, make_track(seed, variant='redwait'))
    dt = env.controller.dt if hasattr(env.controller, 'dt') else 0.1
    rec, waits, t_stop, moved = [], [], None, False
    done = trunc = False
    while not (done or trunc):
        g, v = features(obs)
        with torch.no_grad():
            y = net(torch.from_numpy(render(g)[None]), torch.tensor(v[None]))[0].numpy()
        nxt = env.judge.next_stop()
        red_near = nxt is not None and nxt[1] == RED and nxt[0] < 1.5
        speed = abs(env.vehicle.state.v)
        if red_near and speed < judge.C['stop_speed']:
            t_stop = env.judge.t if t_stop is None else t_stop
        elif not red_near:
            if t_stop is not None:
                waits.append(dict(seed=seed, waited=round(env.judge.t - t_stop, 1), crept=moved))
            t_stop, moved = None, False
        d = to_decision(y)
        if t_stop is not None:
            crept = d.v_target > 0
            if crept and not moved:
                moved = True
            rec.append((g, v, y, env.judge.t - t_stop, crept, nxt[0]))
        obs, _, done, trunc, _ = env.step(d)
    if t_stop is not None:
        waits.append(dict(seed=seed, waited=round(env.judge.t - t_stop, 1), crept=moved))
    return env.judge.result, waits, rec


def ablate(net, rec):
    """기록한 걸음들에서 묶음마다 0으로 지우고 (속도 출력 평균 변화 m/s, 정지 점수 부호가 바뀐 비율 %)"""
    B = torch.from_numpy(np.stack([render(r[0]) for r in rec]))
    V = torch.tensor(np.stack([r[1] for r in rec]))
    out = {}
    with torch.no_grad():
        base = net(B, V)
        for name, idx in GROUPS.items():
            v = V.clone()
            v[:, idx] = 0.0
            out[name] = net(B, v)
        for name, c in BEV_GROUPS.items():
            b = B.clone()
            b[:, c] = 0.0
            out[name] = net(b, V)
        # 지우기 말고 '정지 상태로 바꿔 넣기': 직전 출력을 정지(속도 0, 정지 모드)로
        v = V.clone()
        v[:, 23], v[:, 24] = 0.0, 1.0
        out['(바꿔 넣기) 직전=정지·속도0'] = net(B, v)
    return {k: (float((y[:, 10] - base[:, 10]).mean() * V_MAX), float(((y[:, 11] > 0) != (base[:, 11] > 0)).float().mean() * 100))
            for k, y in out.items()}, base


def gz_stops(folder):
    """Gazebo 기록에서 빨간불 정지 중(속도 명령 0) 인지 값: 정지선 있음·거리·빨강·신뢰도"""
    d = np.load(os.path.join(folder, 'decision_rec.npy'))
    n = PerceptionOutput().to_array().size
    rows = []
    for r in d:
        p = PerceptionOutput.from_array(r[1:1 + n])
        if p.light_state == RED and p.stopline_exists and p.stopline_dist < 0.5:
            dd = DecisionOutput.from_array(r[1 + n:-2])
            rows.append((r[0] - d[0, 0], p.stopline_dist, *p.conf, dd.v_target, dd.mode == STOP))
    return np.array(rows)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict((x[2:] + '=').split('=')[:2] for x in sys.argv[1:] if x.startswith('--'))
    out, path = a[0], a[1]
    os.makedirs(out, exist_ok=True)
    n, procs = int(opt.get('maps') or 40), int(opt.get('procs') or 4)
    with Pool(procs) as pool:
        runs = pool.map(drive, [(MAP0 + k, path) for k in range(n)])
    res = collections.Counter(r[0] for r in runs)
    waits = [w for r in runs for w in r[1]]
    rec = [x for r in runs for x in r[2]]
    lines = [f'그물 {path}', f'2D redwait 맵 {n}개(시드 {MAP0}~): 결과 {dict(res)}',
             f'빨간불 정지 {len(waits)}번 중 기어 나감 {sum(w["crept"] for w in waits)}번',
             '기어 나간 정지의 대기 시간(초): ' + str(sorted(w['waited'] for w in waits if w['crept'])[:30]),
             f'정지 중 걸음 {len(rec)}개, 그중 속도 명령 > 0 {sum(r[4] for r in rec)}개']
    creep = [r for r in rec if r[4]]
    hold = [r for r in rec if not r[4]][::max(1, len(rec) // 400)]
    net = load(path)
    for name, part in (('기어 나간 걸음', creep), ('잘 기다린 걸음(일부)', hold)):
        if not part:
            continue
        ab, base = ablate(net, part)
        V = np.stack([r[1] for r in part])
        lines += ['', f'■ {name} {len(part)}개: 속도 출력 평균 {float(base[:, 10].mean() * V_MAX):.3f}m/s, 정지 점수 > 0 비율 {float((base[:, 11] > 0).float().mean() * 100):.0f}%',
                  f'  숫자 입력 평균: 정지선 있음 {V[:, 0].mean():.2f}, 거리 {V[:, 1].mean():.2f}m, 빨강 {V[:, 2].mean():.2f}, 신뢰도 {np.round(V[:, 4:8].mean(0), 2)}, '
                  f'직전 속도 {V[:, 23].mean() * V_MAX:.3f}, 직전 정지 {V[:, 24].mean():.2f}, 정지 뒤 {np.mean([r[3] for r in part]):.1f}초',
                  '  지운 묶음 → 속도 출력 변화(m/s) / 정지 점수 부호 바뀜(%)']
        lines += [f'    {k:<24} {dv:+.3f}  {fl:5.1f}%' for k, (dv, fl) in sorted(ab.items(), key=lambda kv: -abs(kv[1][0]))]
    for f in [x for x in (opt.get('gz') or '').split(',') if x]:
        g = gz_stops(f)
        if len(g) and (g[:, 6] == 0).any():
            g = g[np.argmax(g[:, 6] == 0):]                   # 처음 멈춘(속도 명령 0) 뒤부터
            lines += ['', f'■ Gazebo {os.path.basename(f.rstrip("/"))}: 빨강·정지선 0.5m 안 {len(g)}걸음, 거리 {g[:, 1].mean():.2f}m, '
                          f'신뢰도 {np.round(g[:, 2:6].mean(0), 2)}, 속도 명령 > 0 {int((g[:, 6] > 0).sum())}걸음(처음 {g[g[:, 6] > 0, 0].min() - g[0, 0] if (g[:, 6] > 0).any() else 0:.1f}초 뒤)']
    open(os.path.join(out, 'summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
