"""커브 제동 드리프트 맞춤: 바퀴가 잠기면 회전속도 r = min(k * v*tan(δ)/L, c * 잠기기 직전 r)
앞바퀴는 구르므로 앞축은 조향 방향으로만 움직이고, 뒤축이 바깥으로 밀린다. 바깥 뒷바퀴 직선거리(줄자)에 맞춰 반지름도 다시 구한다"""
import csv, math
import numpy as np
from scipy.optimize import least_squares
import os
B, L, TR, DLY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/20261211/'), .59, .44, .08
RUN = {'run_20_s-100_1': 1.03, 'run_60_s-100_1': 2.12, 'run_40_s-100_2': 2.26, 'run_100_s-100_2': 2.29,
       'run_20_s+100_1': 1.09, 'run_40_s+100_2': 1.82, 'run_60_s+100_1': 2.07, 'run_100_s+100_1': 2.27}
D = {}
for n, ch in RUN.items():
    c = np.loadtxt(B + n + '/cmd.csv', delimiter=',', skiprows=1); t0 = c[0, 0]; off = c[c[:, 1] > 0, 0].max() - t0
    I = np.array([[float(x) for x in r] for r in list(csv.reader(open(B + n + '/imu.csv')))[1:] if len(r) == 7]); t = I[:, 0] - t0
    b = I[(t > off + 3) & (t < off + 7)].mean(0); w = np.abs(np.radians((I[:, 4:] - b[4:]) @ (b[1:4] / np.linalg.norm(b[1:4]))))
    g = np.arange(0, off + 1.3, .005); D[n] = (g, np.interp(g, t, w), off, ch, abs(int(c[:, 1].max())))
KS = list(D)


def path(n, R, brake):
    """잰 회전속도 w(t) + 반지름 R → 바깥 뒷바퀴가 출발점에서 떨어진 거리. 구동 중 v=wR, 제동 중 v는 일정 감속, 뒤축은 바깥으로 밀림"""
    g, w, off, ch, _ = D[n]; ts = off + DLY; i0 = np.searchsorted(g, ts); r0 = w[i0 - 40:i0].mean(); v0 = r0 * R
    v = np.where(g < ts, w * R, np.maximum(0, v0 - brake * (g - ts)))
    lat = np.where(g < ts, 0, v / R * L - w * L)       # 뒤축 횡속도(안쪽 +): 앞축 v*tanδ, tanδ=L/R
    yaw = np.cumsum(w) * .005; o = -TR / 2             # 안쪽이 +y 인 좌표. 바깥 바퀴는 y=-TR/2
    x = np.cumsum(v * np.cos(yaw) - lat * np.sin(yaw)) * .005; y = np.cumsum(v * np.sin(yaw) + lat * np.cos(yaw)) * .005
    return math.hypot(x[-1] - o * math.sin(yaw[-1]), y[-1] + o * math.cos(yaw[-1]) - o), v, r0, i0


BR = 1.75
print('제동을 뺀 실제 반지름(줄자에 맞춤)')
Rs = {}
for n in KS:
    Rs[n] = min(np.arange(1.2, 3, .005), key=lambda R: abs(path(n, R, BR)[0] - D[n][3]))
    print(f'  {n:18s} R {Rs[n]:.2f}  구동 끝 속도 {path(n, Rs[n], BR)[2] * Rs[n]:.2f}m/s')
for s, sg in (('왼쪽', '-100'), ('오른쪽', '+100')):
    q = [Rs[n] for n in KS if sg in n]; print(s, '평균 %.2f (%.2f~%.2f) 앞바퀴 %.1f도 %.3frad' % (np.mean(q), min(q), max(q), math.degrees(math.atan(L / np.mean(q))), math.atan(L / np.mean(q))))


def resid(q):
    k, c = q; r = []
    for n in KS:
        _, v, r0, i0 = path(n, Rs[n], BR); g, w = D[n][:2]
        r.append((np.minimum(k * v[i0:] / Rs[n], c * r0) - w[i0:]) / r0)
    return np.concatenate(r)


f = least_squares(resid, [1.6, 1.15]); print('k %.2f c %.2f 잔차 %.2f (드리프트 없음 k=c=1: %.2f)' % (*f.x, np.sqrt(np.mean(f.fun ** 2)), np.sqrt(np.mean(resid([1, 1]) ** 2))))
for n in KS:
    _, v, r0, i0 = path(n, Rs[n], BR); g, w = D[n][:2]; m = np.minimum(f.x[0] * v[i0:] / Rs[n], f.x[1] * r0)
    print(f'  {n:18s} 제동 중 회전: 실측 {math.degrees(w[i0:].sum() * .005):.1f} 모델 {math.degrees(m.sum() * .005):.1f} 드리프트 없으면 {math.degrees((v[i0:] / Rs[n]).sum() * .005):.1f}')
