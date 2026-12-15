"""2D 주행 한 걸음 시간(지금 그물, 일꾼과 같은 1스레드). 그물 몫을 빼면 '그물 말고 드는 시간'"""
import sys, time, os
sys.path.insert(0, '/home/lee/automobile_project')
import torch, numpy as np
import mission1.decide as D
sd = torch.load(os.path.expanduser('~/cle53_data/m1_decide_bev/model.pt'), map_location='cpu')
calls = []
orig = D.decide_step
def timed(net, g, v):
    t = time.perf_counter(); r = orig(net, g, v); calls.append(time.perf_counter() - t); return r
D.decide_step = timed
for hard in (False, True):
    D.HARD = hard; calls.clear(); t = time.perf_counter(); n = 0
    for seed in (9000, 9001):
        r = D.rollout((seed, 0.0, sd, 0)); n += len(r[2])
    dt = time.perf_counter() - t
    print(f'어려운 맵={hard}: {n}걸음, 걸음당 {dt / n * 1e3:.2f}ms, 그중 판단(격자 그리기+그물) {np.sum(calls) / n * 1e3:.2f}ms, 결과 {r[3]}')
