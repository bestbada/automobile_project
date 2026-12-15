"""sensor_grid 빠른 판(넘파이, 상수 미리 계산) 검증 + 제안 묶음 전체 시간 + 판단 대기 시간(기록) + ROS 보내기·받기 시간."""
import array, glob, json, os, pickle, sys, time
import cv2, numpy as np, torch
from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y
from mission1.bev import CHANNELS, net_cells, BEV_CELL, BEV_SHAPE
from mission1 import model as M
from mission1.model import prep, to_output, IMG_W, IMG_H, MEAN, STD, LI, P
from mission1.view_perception import load_net
D = '/home/lee/cle53_data/review_rear_R2/noon_A/'
dev, sync, pc = 'cuda', torch.cuda.synchronize, time.perf_counter
stat = lambda v: f'med {np.median(v):7.3f}  p90 {np.percentile(v, 90):7.3f} ms'
rows = [json.loads(l) for l in open(D + 'shots/samples.jsonl')]
N = len(rows); print('사진', N, '장')
imgs = [cv2.imread(D + 'shots/' + r['img']) for r in rows[:60]]
scans = [np.float32(r['scan']) for r in rows]; uss = [np.float32(r['us']) for r in rows]
f = lambda v: torch.tensor(v[None], dtype=torch.float32, device=dev)
net = load_net('/home/lee/cle53_data/m1_perc_P5b32.pt', dev)
orig = M.sensor_grid

# 빠른 판: 묶음 1장 전용, float32 넘파이, 각도·초음파 방향의 cos/sin을 미리 계산
A = np.deg2rad(np.arange(-180., 180., dtype=np.float32)); CA, SA = np.cos(A), np.sin(A); FOV = np.abs(A) < LI['fov']
CPI, SPI = np.float32(np.cos(LI['pitch'])), np.float32(np.sin(LI['pitch']))
US = [(k, sx, sy, np.float32(np.cos(h + da)), np.float32(np.sin(h + da))) for k, (sx, sy, h) in enumerate(P['ultrasonic']) for da in np.linspace(-1, 1, 5) * P['ultrasonic_cone']]
UK = np.array([u[0] for u in US]); UX, UY, UC, USn = (np.float32([u[i] for u in US]) for i in (1, 2, 3, 4))
def fast_np(scan, us, size=CELL, shape=GRID_SHAPE):
    g = np.zeros((1, 3, *shape), np.float32)
    fwd = scan * CA
    x, y, z = np.float32(LI['x']) + fwd * CPI, scan * SA, np.float32(LI['z']) - fwd * SPI
    i, j = np.floor((x - np.float32(GRID_X[0])) / np.float32(size)).astype(int), np.floor((y - np.float32(GRID_Y[0])) / np.float32(size)).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (scan > LI['range'][0]) & FOV
    g[0, 0, i[ok], j[ok]] = 1.0
    g[0, 1, i[ok], j[ok]] = np.clip(z[ok] * 4, -1, 2)
    d = us[UK]
    i, j = np.floor((UX + d * UC - np.float32(GRID_X[0])) / np.float32(size)).astype(int), np.floor((UY + d * USn - np.float32(GRID_Y[0])) / np.float32(size)).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (d > 0)
    g[0, 2, i[ok], j[ok]] = 1.0
    return g
def fast(scan, us, size=CELL, shape=GRID_SHAPE):      # Model.forward가 부르는 자리(텐서 받고 텐서 돌려줌)
    return torch.from_numpy(fast_np(scan[0].cpu().numpy(), us[0].cpu().numpy(), size, shape)).to(scan.device)
# 값 비교(전체 사진의 센서값)
for size, shape, nm in ((CELL, GRID_SHAPE, '5cm'), (BEV_CELL, BEV_SHAPE, '2.5cm')):
    dc = dz = on = 0
    for i in range(N):
        a, b = orig(f(scans[i]), f(uss[i]), size, shape).cpu().numpy(), fast_np(scans[i], uss[i], size, shape)
        dc += ((a[:, [0, 2]] > 0) != (b[:, [0, 2]] > 0)).sum(); on += (a[:, [0, 2]] > 0).sum(); dz = max(dz, np.abs(a[:, 1] - b[:, 1])[(a[:, 0] > 0) & (b[:, 0] > 0)].max(initial=0))
        c = orig(torch.tensor(scans[i][None]), torch.tensor(uss[i][None]), size, shape).numpy()
    print(f'sensor_grid {nm}: 빠른 판 vs 원래(GPU) 켜진 칸 다름 {dc}/{on}, 높이 값 차 최대 {dz:.2e}')
print('  초음파 값이 0이 아닌 장 수', sum((u > 0).any() for u in uss), '/', N)
t = []
for i in range(300):
    a = pc(); fast(f(scans[i % N]), f(uss[i % N])); fast(f(scans[i % N]), f(uss[i % N]), BEV_CELL, BEV_SHAPE); sync(); t.append((pc() - a) * 1e3)
print('sensor_grid 빠른 판 두 장(올리기 포함)', stat(t[10:]))

# 출력 차이: 원래 vs 빠른 sensor_grid (전체 사진)
def outs(i, x=None):
    x = prep(cv2.imread(D + 'shots/' + rows[i]['img']))[None].to(dev) if x is None else x
    with torch.no_grad(): return net(x, f(scans[i]), f(uss[i])), x
dl, gi, bi, ci, tot, li, se, ds = [], 0, 0, 0, 0, 0, 0, []
for i in range(N):
    M.sensor_grid = orig; a, x = outs(i); M.sensor_grid = fast; b, _ = outs(i, x)
    oa, ob = to_output(a), to_output(b)
    both = (oa.lane_vis > 0) & (ob.lane_vis > 0); dl += list(np.abs(oa.lane_y - ob.lane_y)[both])
    li += oa.light_state != ob.light_state; se += oa.stopline_exists != ob.stopline_exists
    if oa.stopline_exists and ob.stopline_exists: ds.append(abs(oa.stopline_dist - ob.stopline_dist))
    gi += ((oa.occ_grid > .5) != (ob.occ_grid > .5)).sum()
    pa, pb = (r['bev'][0].sigmoid().cpu().numpy() for r in (a, b)); bi += ((pa > .5) != (pb > .5)).sum()
    sa, sb = net_cells(pa), net_cells(pb); tot += sum(len(v) for v in sa.values())
    ci += sum(len(set(map(tuple, sa[k])) ^ set(map(tuple, sb[k]))) for k in CHANNELS)
print(f'빠른 sensor_grid 출력 차이({N}장): 차선 y 최대 {max(dl)*100:.4f}cm, 신호 다름 {li}, 정지선 있음 다름 {se}, 정지선 거리 차 최대 {max(ds, default=0)*100:.4f}cm({len(ds)}장), '
      f'장애물 격자>0.5 다른 칸 {gi}, bev>0.5 다른 칸 {bi}, net_cells 뒤 다른 칸 {ci}/{tot}')

# 전체 cb 시간: 지금 vs 제안(빠른 sensor_grid + cv2 resize 뒤 GPU 정규화 + inference_mode + array 메시지)
from std_msgs.msg import Float32MultiArray
Mg, Sg = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1), torch.tensor(STD, device=dev).view(1, 3, 1, 1)
def prep_g1(img):
    s = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return (torch.from_numpy(s).to(dev).permute(2, 0, 1)[None].flip(1).float() / 255 - Mg) / Sg
def tail(raw, fastmsg):
    out = to_output(raw); src = net_cells(raw['bev'][0].float().sigmoid().cpu().numpy())
    c = np.vstack([[[-1, .1, 0]]] + [np.c_[np.full(len(src[k]), c), src[k]] for c, k in enumerate(CHANNELS)]).astype(np.float32)
    if fastmsg: return Float32MultiArray(data=array.array('f', c.tobytes())), Float32MultiArray(data=array.array('f', out.to_array().tobytes()))
    return Float32MultiArray(data=c.ravel().tolist()), Float32MultiArray(data=out.to_array().tolist())
def now(i):
    with torch.no_grad(): raw = net(prep(imgs[i])[None].to(dev), f(scans[i]), f(uss[i]))
    return tail(raw, False)
def sg_only(i):
    with torch.no_grad(): raw = net(prep(imgs[i])[None].to(dev), f(scans[i]), f(uss[i]))
    return tail(raw, False)
def prop(i):
    with torch.inference_mode(): raw = net(prep_g1(imgs[i]), f(scans[i]), f(uss[i]))
    return tail(raw, True)
def prop16(i):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16): raw = net(prep_g1(imgs[i]), f(scans[i]), f(uss[i]))
    return tail(raw, True)
tm = {k: [] for k in ('지금', '① 빠른 sensor_grid만', '①+② GPU 정규화+inference_mode+array 메시지', '①+②+fp16')}
import warnings; warnings.filterwarnings('ignore')
for i in range(-10, 150):
    for k, fn, sg in zip(tm, (now, sg_only, prop, prop16), (orig, fast, fast, fast)):
        M.sensor_grid = sg; sync(); a = pc(); fn(i % 60); sync()
        if i >= 0: tm[k].append((pc() - a) * 1e3)
print('== 전방 cb 전체(ROS 받기·publish 제외, BRIGHTEN=0), 번갈아 재기 ==')
for k, v in tm.items(): print(f'  {k:44s} {stat(v)}  → 초당 {1000/np.median(v):.0f}장 상한')
t = []
for i in range(100):
    a = pc(); cv2.resize(imgs[i % 60], (IMG_W, IMG_H), interpolation=cv2.INTER_AREA); t.append((pc() - a) * 1e3)
print('  cv2.resize INTER_AREA만', stat(t))

# 판단 대기: 기록에서 (격자 받은 시각 → 다음 tick 시각)
def load_all(path):                                    # 판단 노드가 20개씩 이어 씀(2026-12-15) → 조각을 모두 읽어 이음
    out = []
    with open(path, 'rb') as f:
        while True:
            try:
                out += pickle.load(f)
            except EOFError:
                return out
grid = load_all(D + 'decision_grid.pkl'); frames = load_all(D + 'decision_grid.pkl.frames')
tk = np.array([g[0] for g in grid]); ft = np.array([x[0] for x in frames]); age = np.array([x[2] for x in frames])
ix = np.searchsorted(tk, ft); ok = ix < len(tk); wait = tk[ix[ok]] - ft[ok]
print(f'== 기록(noon_A, Gazebo·시뮬 시계) 인지 격자 도착 → 다음 판단 tick 대기: 중앙 {np.median(wait)*1e3:.0f}ms 평균 {wait.mean()*1e3:.0f}ms p90 {np.percentile(wait,90)*1e3:.0f}ms')
print(f'   사진 찍은 뒤 격자 도착까지(age): 중앙 {np.median(age)*1e3:.0f} p90 {np.percentile(age,90)*1e3:.0f}ms,  판단 때 사진 나이(age+대기): 중앙 {np.median(age[ok]+wait)*1e3:.0f} p90 {np.percentile(age[ok]+wait,90)*1e3:.0f}ms')
print(f'   tick 사이 새 격자 수 분포', np.bincount(np.bincount(ix[ok], minlength=len(tk)))[:4], ' tick 간격 중앙', np.median(np.diff(tk)))
