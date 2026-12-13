"""미션 1 실패 지점 연습(2026-12-13 사용자): Gazebo에서 같은 자리 실패가 반복되면 그 지점 앞에서 차를 놓고 그 구간만 판단부에 반복 연습시킨다.

실패 지점 목록 = ~/cle53_data/fail_spots.json  [{"layout": "A"|"B", "s": 실패한 곳(트랙 s, 차 앞 끝 m), "from": [시험 폴더...]}]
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
FRONT = CFG['vehicle']['front']
BEFORE, AFTER = (2.0, 4.0), 3.0
_traj = {}                                             # 공식 배치마다 정답 운전사 궤적(일꾼 프로세스 안에서 한 번)


def load():
    return json.load(open(SPOTS)) if os.path.exists(SPOTS) else []


def expert_traj(layout):
    """정답 운전사로 공식 배치 한 바퀴: [(차 앞 끝 s, x, y, 방향, 속도)]"""
    if layout not in _traj:
        from mission1.env import Mission1Env
        from mission1.expert import expert
        from mission1.decide import expert_stop
        env = Mission1Env()
        env.reset(0, official_track(layout), noise=False)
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
    sp = spots[rng.integers(len(spots))]
    tr = official_track(sp['layout'])
    L = tr.length
    ahead = lambda s: (sp['s'] - s) % L                 # 지점까지 남은 거리
    cand = [t for t in expert_traj(sp['layout']) if BEFORE[0] <= ahead(t[0]) <= BEFORE[1] and t[4] > 0.2]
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


if __name__ == '__main__':
    add(sys.argv[1:])
