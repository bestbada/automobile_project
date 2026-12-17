"""매우 어려운 맵(maps/track.yaml extreme) 고르기(2026-12-15 사용자): 정답 운전사 혼자 달려 실제로 완주하는 시드만 남긴다.
  python3 -m mission1.extreme_maps <첫 시드> <끝 시드> <출력.json> [--procs=3] [--need=100] [--expert=키:값,...(정답 운전사 설정 시험)] [--variant=hard(기본 extreme)]
도중에 꺼져도 <출력.json>.part에 남은 데까지 건너뛰고 이어서 함(2026-12-18 학습과 동시에 거르기: 메모리를 양보하며 꺼졌다 켜짐)
출력: 시드마다 결과·실선 밟음·최소 간격(cm)·시간, 완주한 시드 목록(앞에서부터 need개)."""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import mission1.decide as D
import mission1.expert as X
from mission1 import judge as J

J.C['time_limit'] = 900.0
LAST = {}
_init, _upd = J.Judge.__init__, J.Judge.update


def init(self, track, lw):
    # 실선 밟음 세기(평가 eval_decide_big.py와 같은 정의: 차체가 바깥 실선 안쪽 끝을 넘은 횟수, 판은 안 끝냄)
    _init(self, track, lw)
    self.line_in, self.touch, self.on = track.lane_pitch - lw / 2, 0, False
    LAST['j'] = self


def upd(self, state, dt):
    if not self.result:
        on = np.abs(self.tr.project(state.to_world(J.BODY))[1]).max() > self.line_in
        self.touch += on and not self.on
        self.on = on
    return _upd(self, state, dt)


J.Judge.__init__, J.Judge.update = init, upd


VARIANT = 'extreme'


def one(seed):
    try:
        r = D.rollout((seed, 1.0, None, 0, VARIANT))          # 그물 없음 = 정답 운전사 혼자, 흔들기 없음
    except RuntimeError as e:                                  # 조건에 맞는 맵을 못 만든 시드
        return dict(seed=seed, result='nomap', err=str(e))
    j = LAST['j']
    return dict(seed=int(seed), result=str(r[3]), touch=int(j.touch), min_clear=round(float(j.min_clear) * 100, 1),
                t=round(float(j.t), 1), stop_ok=sum(e[1] == 'stop_ok' for e in j.events), stop_short=sum(e[1] == 'stop_short' for e in j.events))


def load_part(path, key, s0):
    # 앞에서 하다 만 결과. 조건이 다르면 버리고, 쓰다 만 줄이나 시드가 건너뛴 줄부터는 버림
    rows = []
    try:
        with open(path) as f:
            if json.loads(f.readline()) != key:
                return []
            for line in f:
                r = json.loads(line)
                if r['seed'] != s0 + len(rows):
                    break
                rows.append(r)
    except (OSError, ValueError):
        pass
    return rows


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    opt = dict(x[2:].split('=', 1) for x in sys.argv[1:] if x.startswith('--'))
    s0, s1, out = int(a[0]), int(a[1]), a[2]
    for kv in opt.get('expert', '').split(',') if opt.get('expert') else []:   # 정답 운전사 설정 시험: --expert=pass_gap=0.1,side_gap=0.09
        k, v = kv.split(':') if ':' in kv else kv.split('=', 1)
        X.E[k] = float(v)
    global VARIANT
    VARIANT = opt.get('variant', VARIANT)        # 정답 운전사 설정이 기존 맵(hard 등)에서 나빠지지 않는지 볼 때
    t0, need, part = time.time(), int(opt.get('need', 100)), out + '.part'
    key = [s0, VARIANT, opt.get('expert', '')]
    rows = load_part(part, key, s0)
    with open(part + '.tmp', 'w') as f:
        f.writelines(json.dumps(x) + '\n' for x in [key] + rows)
    os.replace(part + '.tmp', part)
    full = sum(x['result'] == 'finish' for x in rows) >= need
    with Pool(int(opt.get('procs', 3))) as pool, open(part, 'a', buffering=1) as fo:
        for k, r in enumerate(pool.imap(one, range(s1 if full else s0 + len(rows), s1)), len(rows) + 1):
            rows.append(r)
            fo.write(json.dumps(r) + '\n')
            if sum(x['result'] == 'finish' for x in rows) >= need:   # [추가 2026-12-15 속도] 완주가 다 차면 멈춤(imap은 순서대로라 고른 목록은 같음)
                print(f'{k}/{s1 - s0} 완주 {need}개 참 → 멈춤 {time.time() - t0:.0f}초', flush=True)
                break
            if k % 10 == 0:
                print(f'{k}/{s1 - s0} {collections.Counter(x["result"] for x in rows)} {time.time() - t0:.0f}초', flush=True)
    ok = [r['seed'] for r in rows if r['result'] == 'finish'][:int(opt.get('need', 100))]
    with open(out + '.tmp', 'w') as f:
        json.dump(dict(rows=rows, finish=ok), f, indent=0)
    os.replace(out + '.tmp', out)
    os.remove(part)
    print('결과', dict(collections.Counter(r['result'] for r in rows)), '완주', len(ok))


if __name__ == '__main__':
    main()
