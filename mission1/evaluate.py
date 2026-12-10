"""정답 운전사 시험. 사용(저장소 루트): python3 -m mission1.evaluate [맵 수=100] [첫 시드=1000] [slip]"""
import collections
import sys
from multiprocessing import Pool

import numpy as np

from mission1.expert import expert
from mission1.env import Mission1Env


def run(seed, track=None, noise=True, slip='slip' in sys.argv):
    env = Mission1Env()
    env.reset(seed, track, noise, slip)
    while not env.judge.result:
        env.step(expert(env.vehicle.state, env.track, env.judge.next_stop()))
    return env


def summary(seed):
    e = run(seed)
    ev = e.judge.events
    return dict(seed=seed, name=e.track.name, result=e.judge.result, t=e.judge.t, clear=e.judge.min_clear,
                stop=[v for _, n, v in ev if n in ('stop_ok', 'stop_short')], short=sum(n == 'stop_short' for _, n, _ in ev),
                depart=[v for _, n, v in ev if n == 'depart'], at=e.judge.progress, length=e.track.length)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    with Pool() as pool:
        r = pool.map(summary, range(first, first + n), chunksize=2)
    print('결과', dict(collections.Counter(x['result'] for x in r)))
    for x in r:
        if x['result'] != 'finish':
            print('  실패', x['name'], x['result'], f"{x['at']:.1f}/{x['length']:.1f}m 간격 {x['clear']:.2f}")
    ok = [x for x in r if x['result'] == 'finish']
    stop, dep = sum((x['stop'] for x in r), []), sum((x['depart'] for x in r), [])
    print(f"장애물 최소 간격 {min(x['clear'] for x in ok):.2f}m (5% {np.percentile([x['clear'] for x in ok], 5):.2f})")
    print(f"정지 {len(stop)}회: 정지선까지 {min(stop):.2f}~{max(stop):.2f}m, 구역 밖 {sum(x['short'] for x in r)}회")
    print(f"초록 뒤 출발 최대 {max(dep):.2f}초")
    print(f"평균 완주 시간 {np.mean([x['t'] for x in ok]):.1f}초")


if __name__ == '__main__':
    main()
