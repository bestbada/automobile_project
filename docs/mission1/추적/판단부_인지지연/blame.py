# 장애물 앞 실패 원인 나누기(2026-12-14 사용자): 인지(격자 치우침) / 판단(같은 입력에서 경로) / 차(경로 따라가기)
# 사용: python3 blame.py <Gazebo 결과 폴더> <판단 .pt> <s 시작> <s 끝>   (s는 트랙 거리, 끝<시작이면 한 바퀴 넘김)
import sys, os, json, pickle, numpy as np, torch
sys.path.insert(0, '/home/lee/automobile_project'); os.environ.update(OBST='A', LIGHT='red', RED_THEN_GREEN='5')
import mission1.judge as J
from mission1.gz_judge import gazebo_track
from mission1.fake_perception import FakePerception
from mission1.bev import CHANNELS, BEV_X, BEV_Y, BEV_CELL
from mission1.decide import FEAT, Net, decide_step
from mission1.expert import expert
from common.interfaces import VehicleState, PATH_X
D, NET, S0, S1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
sd = torch.load(NET, map_location='cpu'); net = Net(sd['mlp.0.weight'].shape[1] - FEAT); net.load_state_dict(sd); net.eval()
rec = pickle.load(open(f'{D}/decision_grid.pkl', 'rb')); a = np.genfromtxt(f'{D}/nets.csv', delimiter=',', names=True)
r = json.loads(open(f'{D}/result.txt').read().split('\n')[0])
off = json.load(open(f'{D}/light_switch.json'))['t'] - [e[0] for e in r['events'] if e[1] == 'green'][0]
inside = (lambda s: S0 < s < S1) if S0 < S1 else (lambda s: s > S0 or s < S1)
i1, i2 = int(np.argmin(abs(PATH_X - 1.0))), int(np.argmin(abs(PATH_X - 2.0)))
xy = np.c_[a['x'], a['y']]
pts = lambda c: (c.astype(float) + .5) * BEV_CELL + [BEV_X[0], BEV_Y[0]]       # 칸 번호 → 차 기준 m


def bias(real, gt, xmax=3.0):
    # 실제 칸마다 같은 앞뒤 거리(±2.5cm)의 가장 가까운 정답 칸까지 옆 차이(+왼쪽), 중앙값 cm. 차 앞 0~xmax m만
    p, g = pts(real), pts(gt)
    p = p[(p[:, 0] > 0) & (p[:, 0] < xmax)]
    if not len(p) or not len(g): return np.nan
    d = []
    for x, y in p:
        gy = g[np.abs(g[:, 0] - x) < BEV_CELL, 1]
        if len(gy): d.append(y - gy[np.argmin(np.abs(gy - y))])
    return 100 * np.median(d) if d else np.nan


tr = gazebo_track(); fp = None
print('  s     d   ψ | 인지 치우침(cm, +왼쪽): 왼실선 점선 오른실선 장애물 | 판단 2m 경로(cm): 실제입력 정답입력 정답운전사 | 차: 실제-경로 @1m')
for t, src, vec in rec:
    tt = t - off; i = np.searchsorted(a['t'], tt)
    if i <= 0 or i >= len(a) - 1: continue
    st = VehicleState(a['x'][i], a['y'][i], a['yaw'][i], a['v'][i])
    if fp is None:
        tr.start_s = float(tr.project(st.to_world([[J.SPEC['front'], 0.0]]))[0][0]); tr.end_s = tr.start_s + 10 * tr.length
        fp = FakePerception(tr, np.random.default_rng(0), noise=False)
    fp.observe(st, None, tt); gt = fp.src
    (s,), (d,) = tr.project([[st.x, st.y]]); _, h = tr.xy(s); psi = np.degrees((st.yaw - h + np.pi) % (2 * np.pi) - np.pi)
    if not inside(s): continue
    b = [bias(src[k], gt[k]) for k in ('left', 'dash', 'right', 'obs')]
    pr, pg = decide_step(net, src, vec).path_y, decide_step(net, gt, vec).path_y
    ex = expert(st, tr, None).path_y
    fut = st.to_body(xy[i:]); fut = fut[fut[:, 0] > 0]
    k = np.argmin(np.abs(fut[:, 0] - PATH_X[i1])) if len(fut) else None
    follow = f'{100 * (fut[k, 1] - pr[i1]):+4.0f}' if k is not None and abs(fut[k, 0] - PATH_X[i1]) < .05 else '  - '
    print(f'{s:5.1f} {d:+.2f} {psi:+3.0f} | ' + ' '.join(f'{v:+6.1f}' for v in b) + f' | {100*pr[i2]:+5.0f} {100*pg[i2]:+5.0f} {100*ex[i2]:+5.0f} | {follow}')
