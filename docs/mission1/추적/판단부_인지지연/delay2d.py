# 2D에서 인지 지연만 넣어 보기(2026-12-14 사용자): 공식 배치 A, 빨강→초록, 판단 그물 혼자 운전
#   지연 0 / 지연 + 정확한 위치로 옮김(기억 완벽) / 지연 + 안 옮김(고치기 전 방식)
# 결과: 장애물별 최소 간격. '옮김'도 실패하면 기억이 아니라 판단 그물이 지연된 정보에 약한 것
import sys, numpy as np, torch
sys.path.insert(0, '/home/lee/automobile_project')
from multiprocessing import Pool
from maps.track import StopLine
from maps.trackgen import official_track
from mission1.env import Mission1Env
from mission1.decide import features, decide_step, Net, FEAT
from mission1.judge import clearance
from mission1.bev import cells, BEV_X, BEV_Y, BEV_CELL
NET = sys.argv[1]


def move(src, old, new):
    # 옛 위치 기준 칸 → 월드 → 지금 위치 기준 칸
    return {k: cells(new.to_body(old.to_world((c.astype(float) + .5) * BEV_CELL + [BEV_X[0], BEV_Y[0]]))) for k, c in src.items()}


def run(args):
    seed, lag, fix = args
    torch.set_num_threads(1)
    sd = torch.load(NET, map_location='cpu'); net = Net(sd['mlp.0.weight'].shape[1] - FEAT); net.load_state_dict(sd); net.eval()
    tr = official_track('A')
    tr.stops = [StopLine(t.s, t.kind, t.zone_len, t.crosswalk_len, ('red', 'green'), 5.0) if t.kind == 'light' else t for t in tr.stops]
    env = Mission1Env(); obs, _ = env.reset(seed, tr); hist = []; done = trunc = False
    clear = [9.0] * len(tr.obstacles)
    while not (done or trunc):
        st = env.vehicle.state
        hist.append((st, obs)); hist = hist[-(lag + 1):]
        old_st, old = hist[0]                               # lag 걸음(0.1초씩) 전 관측
        src = move(old['bev'], old_st, st) if (fix and lag) else old['bev']
        o = dict(old, bev=src, last=obs['last'], v_cmd=obs['v_cmd'], steer=obs['steer'])   # 속도·조향·직전 판단은 지금 값(차 안 정보)
        g, v = features(o)
        obs, _, done, trunc, _ = env.step(decide_step(net, g, v))
        clear = [min(c, clearance(env.vehicle.state, ob.poly)) for c, ob in zip(clear, tr.obstacles)]
    return seed, lag, fix, env.judge.result, [round(100 * c, 1) for c in clear]


if __name__ == '__main__':
    jobs = [(s, lag, fix) for lag, fix in ((0, 0), (2, 1), (2, 0)) for s in range(6)]
    name = {(0, 0): '지연 없음', (2, 1): '0.2초 지연 + 위치 옮김', (2, 0): '0.2초 지연 + 안 옮김'}
    with Pool(3) as p:
        for seed, lag, fix, res, c in p.imap(run, jobs):
            print(f'{name[(lag, fix)]:16s} seed {seed}: {res:10s} 장애물 1/2/3 간격(cm) {c}', flush=True)
