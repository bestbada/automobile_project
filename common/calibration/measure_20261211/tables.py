"""정리 문서용 표: 직진 제동 시간대별 속도·거리, 커브 시간대별 속도·회전"""
import csv, math, sys, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import drift_fit as F
B = F.B


def imu(n):
    c = np.loadtxt(B + n + '/cmd.csv', delimiter=',', skiprows=1); t0 = c[0, 0]; off = c[c[:, 1] > 0, 0].max() - t0
    I = np.array([[float(x) for x in r] for r in list(csv.reader(open(B + n + '/imu.csv')))[1:] if len(r) == 7]); t = I[:, 0] - t0
    b = I[(t > off + 2.5) & (t < off + 6)].mean(0); return t, I, b, off


g = np.arange(0, 1.6, .005)
S = {}
for k, n in (('20%', 'run_20_s+0_3'), ('40%', 'run_40_s+0_1'), ('60%', 'run_60_s+0_1'), ('80%', 'run_80_s+0_1'), ('100%', 'run_100_s+0_1')):
    t, I, b, off = imu(n); a = np.interp(g, t - off, I[:, 1] - b[1])
    # 멈춘 뒤(속도 0)에서 거꾸로 적분 → 앞부분 오차가 쌓이지 않는다. 멈춘 시각 = 감속이 끝나는 때
    st = g[np.flatnonzero(a < -.5)[-1]] + .02
    m = g <= st; v = np.zeros_like(g); v[m] = np.cumsum((-a[m] * .005)[::-1])[::-1]; v = np.maximum(v, 0)
    S[k] = (st, v, np.cumsum(v) * .005, off)
P = list(S)
print('\n### 직진 제동: 모터를 끈 뒤 시간대별 속도 (m/s)\n\n| 모터 끈 뒤 | ' + ' | '.join(P) + ' |\n|---' * 1 + '|---' * len(P) + '|')
for x in np.arange(0, .91, .1): print(f'| {x:.1f}초 | ' + ' | '.join('0 (정지)' if x >= S[k][0] else f'{np.interp(x, g, S[k][1]):.2f}' for k in P) + ' |')
print('| **멈출 때까지 시간** | ' + ' | '.join(f'**{S[k][0]:.2f}초**' for k in P) + ' |')
print('\n### 직진 제동: 모터를 끈 뒤 시간대별 이동 거리 (m)\n\n| 모터 끈 뒤 | ' + ' | '.join(P) + ' |\n|---' + '|---' * len(P) + '|')
for x in np.arange(.1, .91, .1): print(f'| {x:.1f}초 | ' + ' | '.join(f'{np.interp(x, g, S[k][2]):.2f}' for k in P) + ' |')
print('\n(제동 시작 속도: ' + ', '.join(f'{k} {S[k][1][0]:.2f}' for k in P) + ' m/s)')
C = [('왼쪽 20%', 'run_20_s-100_1'), ('왼쪽 40%', 'run_40_s-100_2'), ('왼쪽 60%', 'run_60_s-100_1'), ('왼쪽 100%', 'run_100_s-100_2'),
     ('오른쪽 20%', 'run_20_s+100_1'), ('오른쪽 40%', 'run_40_s+100_2'), ('오른쪽 60%', 'run_60_s+100_1'), ('오른쪽 100%', 'run_100_s+100_1')]
hd = '| 구간 | ' + ' | '.join(k for k, _ in C) + ' |\n|---' + '|---' * len(C) + '|'
W = {}
for k, n in C: 
    gg, w, off, _, _ = F.D[n]; W[k] = (gg, w, off, F.Rs[n])
avg = lambda k, lo, hi: W[k][1][(W[k][0] >= lo) & (W[k][0] < hi)].mean()
print('\n### 커브: 달리는 동안 시간대별 차 속도 (m/s)\n\n' + hd)
for lo in np.arange(0, 2.4, .25): print(f'| {lo:.2f}~{lo + .25:.2f}초 | ' + ' | '.join(f'{avg(k, lo, lo + .25) * W[k][3]:.2f}' if lo + .25 <= W[k][2] + .02 else '-' for k, _ in C) + ' |')
print('\n### 커브: 달리는 동안 시간대별 회전 속도 (도/초)\n\n' + hd)
for lo in np.arange(0, 2.4, .25): print(f'| {lo:.2f}~{lo + .25:.2f}초 | ' + ' | '.join(f'{math.degrees(avg(k, lo, lo + .25)):.0f}' if lo + .25 <= W[k][2] + .02 else '-' for k, _ in C) + ' |')
print('\n### 커브 제동: 모터를 끈 뒤 회전 속도 (도/초)\n\n' + hd.replace('구간', '모터 끈 뒤'))
for lo in np.arange(0, .9, .1): print(f'| {lo:.1f}~{lo + .1:.1f}초 | ' + ' | '.join(f'{math.degrees(avg(k, W[k][2] + lo, W[k][2] + lo + .1)):.0f}' for k, _ in C) + ' |')
tot = {k: math.degrees(W[k][1][W[k][0] >= W[k][2]].sum() * .005) for k, _ in C}
nod = {k: math.degrees((np.maximum(0, W[k][1][np.searchsorted(W[k][0], W[k][2]) - 20:np.searchsorted(W[k][0], W[k][2])].mean() * W[k][3] - 1.75 * np.maximum(0, W[k][0][W[k][0] >= W[k][2]] - W[k][2] - .08)) / W[k][3]).sum() * .005) for k, _ in C}
print('| **제동 중 돈 각도** | ' + ' | '.join(f'**{tot[k]:.0f}°**' for k, _ in C) + ' |\n| 드리프트가 없었다면 | ' + ' | '.join(f'{nod[k]:.0f}°' for k, _ in C) + ' |')
print('\n### 커브 반지름 (제동 중 드리프트를 뺀 값)\n\n' + hd.replace('구간', '항목') + '\n| 반지름(m) | ' + ' | '.join(f'{W[k][3]:.2f}' for k, _ in C) + ' |\n| 달리는 끝 속도(m/s) | ' + ' | '.join(f'{avg(k, W[k][2] - .2, W[k][2]) * W[k][3]:.2f}' for k, _ in C) + ' |')
