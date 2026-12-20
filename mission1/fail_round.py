"""판단부(G)가 틀린 장면을 측정된 실패 비율대로 모아 학습 데이터의 15%를 채운다(2026-12-17 사용자).
1. list : 최근 큰 평가의 실패 → 실패 지점 목록 fail_spots_G.json. 회차마다 하는 연습(decide SPOT2D)이 여기서 고르게 뽑으므로, 줄을 복사해
          종류별 비율 = 새 매우 어려운 맵에서 잰 실패 비율, 옛 그물 실패 = 9줄 중 1줄이 되게 맞춘다
2. drive: 그 지점들 앞에서 판단부 혼자 여러 번 달려(정답 = 정답 운전사 출력) 비율대로 걸음 수를 채우고 <out>/round_fail0.npz로 저장
사용(저장소 루트, 환경 변수는 decide_env와 같게): python3 -m mission1.fail_round list | drive <out> <판단 .pt> [일꾼=11] [비율=0.15]"""
import collections
import glob
import json
import math
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

import mission1.decide as D
import mission1.fail_spot as F
from mission1 import judge

LOOP = os.path.expanduser('~/cle53_data/loop/')
SPOTS_G = os.path.expanduser('~/cle53_data/fail_spots_G.json')
OLD = os.path.expanduser('~/cle53_data/fail_spots_2d.json')


def rows(path):
    return [json.loads(x) for x in open(path)]


def sources():
    """가장 최근 반복의 결과 파일들과 비율을 잴 파일들. 그 반복의 추가 맵 1000(fail_cycle.sh, 36만 이름이 m1000)이 끝났으면 함께"""
    n = max(int(m[1]) for p in glob.glob(LOOP + 'r*_new_extreme.json') if (m := re.search(r'/r(\d+)_new', p)))
    # ↑ .json은 그 평가가 끝나야 생김(도중인 .jsonl을 쓰지 않게)
    m1000 = LOOP + ('m1000' if n == 36 else f'r{n}_m1000') + '_extreme.json'
    more = [m1000 + 'l'] if os.path.exists(m1000) else []
    return sorted(glob.glob(f'{LOOP}r{n}_new_*.jsonl') + glob.glob(f'{LOOP}r{n}_reg_*.jsonl')) + more, [f'{LOOP}r{n}_new_extreme.jsonl', f'{LOOP}r{n}_new_offrand.jsonl'] + more
    # ↑ [바꿈 2026-12-20 사용자] 비율에 공식 장애물 맵도 셈. 전에는 매우 어려운 맵 비율만 써서 공식 맵 빨간불 통과 91판(반복 44)이 빨간불 몫 0.7%를 100곳이 나눠 가짐


def shares(paths):
    c = collections.Counter(r[1] for p in paths for r in rows(p) if r[1] != 'finish')
    return {k: v / sum(c.values()) for k, v in c.items()}


def spots(paths):
    out = {}
    for p in paths:
        kind, why = p[:-6].split('_')[-1], p[:-6] + '_why/spot_seeds.txt'
        ok = set(map(int, open(why).read().split())) if os.path.exists(why) else None
        # ↑ 원인 분석에서 정답 운전사도 실패한 맵은 뺌(판단부 탓이 아님)
        for seed, res, _, _, prog, *_ in rows(p):
            if res == 'finish' or (ok is not None and seed not in ok):
                continue
            tr = F.track_of(f'{kind}:{seed}')
            out[kind, seed] = dict(layout=f'{kind}:{seed}', s=round(float((tr.start_s + prog) % tr.length), 2), kind=res, **{'from': [f'{os.path.basename(p)}:{res}']})
    return list(out.values())


def weighted(new, share, old, lines=9000):
    """줄을 복사해 고르게 뽑아도 종류별 몫이 share, 옛 실패가 1/9이 되게. 지점이 없는 종류의 몫은 나머지가 나눠 가짐"""
    by = collections.defaultdict(list)
    for s in new:
        by[s['kind']].append(s)
    tot = sum(share.get(k, 0) for k in by)
    want = [(v, lines * (8 / 9 if old else 1) * share.get(k, 0) / tot) for k, v in by.items()] + ([(old, lines / 9)] if old else [])
    return [v[i % len(v)] for v, n in want for i in range(round(n))]


def job(a):
    """한 지점을 시작 상태를 바꿔 k번. 정답 운전사가 완주한 시작만 씀"""
    spot, seed0, k, tok = a
    F.load = lambda *_: [spot]
    out, bad = [], 0
    for i in range(k):
        s = seed0 + i
        try:
            ok = D.expert_ok(s, 'spot2d')
        except ValueError as e:                                  # 이 지점 2~4m 앞에 달리는 시작 자리가 없음(fail_spot.start) → 이 지점만 건너뜀
            print(f'건너뜀 {spot["layout"]} {spot["kind"]} s {spot["s"]}: {e}', flush=True)
            return spot['kind'], out, bad + k - i
        if not ok:
            bad += 1; continue
        out.append(D.rollout((s, 0.0, tok, 0, 'spot2d', 0.0)))     # 인자 6개 = 학습 주행 조건(인지 지연·오류 흉내)
    return spot['kind'], out, bad


def fit(n, base, frac):
    """[2026-12-21 사용자] 모은 걸음 n이 비율 frac(15%)을 못 채우면 5%p씩 낮춘 비율(최소 5%). 다음 반복은 다시 15%부터 해 보므로 차면 저절로 올라감"""
    f = frac
    while f > .05 + 1e-9 and n < .99 * f / (1 - f) * base:
        f = round(f - .05, 2)
    return f


def drive(out, pt, procs=11, frac=0.15):
    D.HARD = True; judge.C['time_limit'] = 900.0
    paths, ratio = sources()
    share, new = shares(ratio), spots(paths)
    share = {k: v for k, v in share.items() if any(s['kind'] == k for s in new)}
    n0 = 0
    while os.path.exists(os.path.join(out, f'round{n0}.npz')):
        n0 += 1
    base = sum(len(D.load_round(out, r)[2]) for r in range(n0))
    goal = {k: frac / (1 - frac) * base * v / sum(share.values()) for k, v in share.items()}
    print(f'전체 {base}걸음, 비율 {share}, 목표 {goal}, 지점 {collections.Counter(s["kind"] for s in new)}', flush=True)
    got, keep, res, bad, seed = collections.Counter(), [], collections.Counter(), 0, 800_000_000
    sd = torch.load(pt, map_location='cpu')
    with Pool(procs) as pool, D.serving(sd) as tok:
        for turn in range(12):
            jobs = []
            for kind, g in goal.items():
                v = [s for s in new if s['kind'] == kind]
                k = math.ceil(max(0, g - got[kind]) / (90 * len(v)))     # 한 구간 평균 약 90걸음
                for s in v if k else []:
                    jobs.append((s, seed, min(k, 8), tok)); seed += 100
            if not jobs:
                break
            np.random.default_rng(turn).shuffle(jobs)
            for i, (kind, xs, b) in enumerate(pool.imap_unordered(job, jobs), 1):
                bad += b
                for x in xs:
                    if got[kind] < goal[kind] and len(x[2]):
                        keep.append((kind, x)); got[kind] += len(x[2]); res[kind, x[3]] += 1
                if all(got[k] >= g for k, g in goal.items()):
                    break                                       # 다 채움(나머지 일은 Pool이 닫히며 버려짐)
                if i % 50 == 0:
                    print(f'{time.strftime("%H:%M")} 바퀴 {turn} {i}/{len(jobs)} {dict(got)}', flush=True)
    assert keep, '모은 걸음이 없음'
    f = fit(sum(got.values()), base, frac)
    if f < frac:                                                 # 15%를 못 채움 → 낮춘 비율에 맞게 종류별 몫을 줄여 자름
        cut, got = {k: g * f / (1 - f) / (frac / (1 - frac)) for k, g in goal.items()}, collections.Counter()
        keep = [(k, x) for k, x in keep if got[k] < cut[k] and not got.update({k: len(x[2])})]
    keep = [x for _, x in keep]
    tmp, dst = os.path.join(out, 'round_fail0.tmp.npz'), os.path.join(out, 'round_fail0.npz')
    np.savez_compressed(tmp, flat=np.concatenate([x[0][0] for x in keep]), n=np.concatenate([x[0][1] for x in keep]),
                        vec=np.concatenate([x[1] for x in keep]), y=np.concatenate([x[2] for x in keep]))
    os.replace(tmp, dst)
    for k in D.ROUND_KEYS:                                       # 지난번 데이터의 캐시(.npy)를 지워야 다시 켤 때 새 npz를 읽음
        if os.path.exists(c := os.path.join(out, f'round_fail0_{k}.npy')):
            os.remove(c)
    n = sum(got.values())
    stop = {k: round(float(np.concatenate([x[2] for x in keep])[:, 11].mean()), 3) for k in ['all']}
    print(f'끝: {n}걸음 = 전체의 {100 * n / (base + n):.1f}%, 비율 {f}, 종류별 {dict(got)}, 판단부 결과 {dict(res)}, 정답 운전사 실패로 뺀 시작 {bad}번, 정지 정답 비율 {stop["all"]}', flush=True)


def make_list():
    paths, ratio = sources()
    new, share = spots(paths), shares(ratio)
    old = [s for s in F.load(OLD) if not s.get('dup') and not re.match(r'(r(3[6-9]|[4-9]\d)_|m1000)', s['from'][0])]
    out = weighted(new, share, old)
    json.dump(out, open(SPOTS_G + '.tmp', 'w'), ensure_ascii=False); os.replace(SPOTS_G + '.tmp', SPOTS_G)
    print(f'G 실패 지점 {len(new)}곳 + 옛 {len(old)}곳 → {len(out)}줄 {dict(collections.Counter(s.get("kind", "옛") for s in out))}, 잰 비율 {share}')


if __name__ == '__main__':
    # 자기 확인: 복사한 줄의 몫이 원하는 비율과 같은가
    t = collections.Counter(s['kind'] for s in weighted([dict(kind='a')] * 3 + [dict(kind='b')], {'a': .25, 'b': .75}, [dict(kind='o')] * 5))
    assert t == {'a': 2000, 'b': 6000, 'o': 1000}, t
    assert (fit(200, 900, .15), fit(100, 900, .15), fit(50, 900, .15), fit(10, 900, .15)) == (.15, .1, .05, .05)
    if sys.argv[1] == 'list':
        make_list()
    else:
        drive(sys.argv[2], sys.argv[3], *(f(x) for f, x in zip((int, float), sys.argv[4:])))
