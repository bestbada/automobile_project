"""미션 1 실패 지점 연습(2026-12-13 사용자): Gazebo에서 같은 자리 실패가 반복되면 그 지점 앞에서 차를 놓고 그 구간만 판단부에 반복 연습시킨다.

실패 지점 목록 = ~/cle53_data/fail_spots.json  [{"layout": "A"|"B"|"hard:<씨앗>", "s": 실패한 곳(트랙 s, 차 앞 끝 m), "from": [시험 폴더...]}]
  [추가 2026-12-14 사용자] "hard:<씨앗>" = 2D 어려운 맵(make_track(씨앗, variant='hard'))의 실패 자리. 규칙 7대로 원인을 가린 실패만 넣는다
  더하기: python3 -m mission1.fail_spot --2d <큰 평가 결과 json> <씨앗...>  (결과 줄 = [씨앗, 결과, 실선 밟음, 최소 간격 cm, 간 거리 m])
    → fail_spots_2d.json(학습 연습만). 파일 이름에 offrand가 있으면 "offrand:<씨앗>"(공식 트랙 + 장애물 무작위)
  더하기(저장소 루트): python3 -m mission1.fail_spot <Gazebo 시험 폴더...>   (config.json의 OBST, nets.csv 마지막 위치)
  1.5m 안에 이미 있는 지점이면 새로 만들지 않고 from에만 더한다.
시작 상태: 정답 운전사가 같은 공식 배치를 처음부터 달린 궤적에서, 실패 지점 2~4m 앞 상태 하나를 골라
  옆 ±5cm·방향 ±3°·속도 0.8~1.1배로 흔든다(같은 장면만 외우지 않게). 지점 3m 뒤까지 가면 완주로 친다.
  2~4m 앞에서 시작하는 이유: 판단부 기억(정지선·직전 출력)이 그 구간에 들어가기 전에 채워지게."""
import json
import os
import sys

import numpy as np

from common.config import CFG
from maps.trackgen import official_track

SPOTS = os.path.expanduser(os.environ.get('SPOTS', '~/cle53_data/fail_spots.json'))
SPOTS_2D = os.path.expanduser(os.environ.get('SPOTS_2D', '~/cle53_data/fail_spots_2d.json'))
# ↑ [추가 2026-12-15 사용자] 2D 큰 평가 실패 지점은 따로: 학습 연습(decide SPOT2D)에만 쓰고, 실패 지점 평가(Gazebo 자리)는 그대로 두어 회차끼리 비교되게
FRONT = CFG['vehicle']['front']
BEFORE, AFTER = (2.0, 4.0), 3.0
_traj = {}                                             # 공식 배치마다 정답 운전사 궤적(일꾼 프로세스 안에서 한 번)


def load(path=SPOTS):
    return json.load(open(path)) if os.path.exists(path) else []


def track_of(layout):
    if layout.startswith('hard:'):
        from maps.trackgen import make_track
        return make_track(int(layout[5:]), variant='hard')
    if layout.startswith('redwait:'):                  # [추가 2026-12-15] 빨간불 많은 어려운 맵(decide 학습 주행과 같음)
        from maps.trackgen import make_track
        return make_track(int(layout[8:]), variant='redwait')
    if layout.startswith('extreme:'):                  # [추가 2026-12-15 사용자] 매우 어려운 맵(maps/track.yaml extreme)
        from maps.trackgen import make_track
        return make_track(int(layout[8:]), variant='extreme')
    if layout.startswith('offrand:'):                  # [추가 2026-12-15] 공식 트랙 + 장애물 무작위(큰 평가 ②와 같은 맵)
        from mission1.explain_fail import make
        return make(int(layout[8:]), 'offrand')
    return official_track(layout)


def expert_traj(layout):
    """정답 운전사로 공식 배치 한 바퀴: [(차 앞 끝 s, x, y, 방향, 속도)]"""
    if layout not in _traj:
        from mission1.env import Mission1Env
        from mission1.expert import expert
        from mission1.decide import expert_stop
        env = Mission1Env()
        env.reset(0, track_of(layout), noise=False)
        out, done, trunc = [], False, False
        while not (done or trunc) and env.judge.progress < env.track.length:
            st = env.vehicle.state
            s = float(env.track.project(st.to_world([[FRONT, 0.0]]))[0][0])
            out.append((s, st.x, st.y, st.yaw, st.v))
            _, _, done, trunc, _ = env.step(expert(st, env.track, expert_stop(env)))
        _traj[layout] = out
    return _traj[layout]


def start(rng, spots=None):
    """실패 지점 하나를 골라 (트랙, 시작 상태)를 돌려준다. 트랙의 출발·도착을 이 구간에 맞춘다"""
    spots = spots if spots is not None else load()
    # [고침 2026-12-15 코드 검토] 정답 운전사가 그 지점 2~4m 앞까지 못 가면(또는 거기서 거의 섬) 시작 후보가 비어 회차 전체가 죽음 → 다른 지점을 다시 뽑음
    for i in rng.permutation(len(spots)):
        sp = spots[i]
        tr = track_of(sp['layout'])
        L = tr.length
        ahead = lambda s: (sp['s'] - s) % L             # 지점까지 남은 거리
        cand = [t for t in expert_traj(sp['layout']) if BEFORE[0] <= ahead(t[0]) <= BEFORE[1] and t[4] > 0.2]
        if cand:
            break
    else:
        raise ValueError('실패 지점 목록에 정답 운전사가 앞까지 가는 지점이 없음')
    s0, x, y, yaw, v = cand[rng.integers(len(cand))]
    d = rng.uniform(-.05, .05)
    x, y = x - d * np.sin(yaw), y + d * np.cos(yaw)    # 차 왼쪽(+)으로 d만큼
    yaw += np.radians(rng.uniform(-3, 3))
    tr.start_s = s0
    tr.end_s = s0 + ahead(s0) + AFTER
    return tr, (x, y, yaw, v * rng.uniform(.8, 1.1)), sp


def add(runs):
    """Gazebo 시험 폴더들의 마지막 위치(실패한 곳)를 실패 지점 목록에 더한다"""
    spots = load()
    for run in runs:
        cfg = json.load(open(os.path.join(run, 'config.json')))
        lay = cfg.get('OBST')
        if not lay:
            print(f'{run}: 장애물 배치(OBST)가 없어 건너뜀'); continue
        a = np.genfromtxt(os.path.join(run, 'nets.csv'), delimiter=',', skip_header=1, invalid_raise=False)
        a = a[np.isfinite(a).all(1)]
        x, y, yaw = a[-1, 1:4]
        tr = official_track(lay)
        s = float(tr.project(np.array([[x + FRONT * np.cos(yaw), y + FRONT * np.sin(yaw)]]))[0][0])
        near = [p for p in spots if p['layout'] == lay and abs((p['s'] - s + tr.length / 2) % tr.length - tr.length / 2) < 1.5]
        name = os.path.basename(run.rstrip('/'))
        if near:
            near[0]['from'] = sorted(set(near[0]['from'] + [name]))
        else:
            spots.append(dict(layout=lay, s=round(s, 2), **{'from': [name]}))
        print(f'{name}: 배치 {lay}, s {s:.2f}m')
    json.dump(spots, open(SPOTS, 'w'), ensure_ascii=False, indent=1)
    print(f'실패 지점 {len(spots)}곳 → {SPOTS}')


def add_2d(path, seeds):
    """2D 큰 평가(eval_decide_big.py) 결과에서 고른 어려운 맵 실패를 더한다. 실패 자리 = 출발 s + 간 거리"""
    spots, rows = load(SPOTS_2D), {r[0]: r for r in json.load(open(path))}
    kind = next((v for v in ('offrand', 'redwait', 'extreme') if v in os.path.basename(path)), 'hard')
    for seed in seeds:
        r = rows[seed]
        if r[1] == 'finish':
            print(f'{seed}: 완주라 건너뜀'); continue
        lay = f'{kind}:{seed}'; tr = track_of(lay)
        s = round(float((tr.start_s + r[4]) % tr.length), 2)
        if not any(p['layout'] == lay and abs(p['s'] - s) < 1.5 for p in spots):
            spots.append(dict(layout=lay, s=s, **{'from': [f'{os.path.basename(path)}:{r[1]}']}))
        print(f'{seed}: {r[1]}, s {s}m')
    json.dump(spots, open(SPOTS_2D, 'w'), ensure_ascii=False, indent=1)
    print(f'2D 실패 지점 {len(spots)}곳 → {SPOTS_2D}')


if __name__ == '__main__':
    if sys.argv[1] == '--2d':
        add_2d(sys.argv[2], [int(x) for x in sys.argv[3:]])
    else:
        add(sys.argv[1:])
