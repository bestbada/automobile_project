"""스텝 조향 분석: python3 step.py 폴더 꺾은시각(초)"""
import csv, sys
import numpy as np
d, ts = sys.argv[1], float(sys.argv[2])
c = np.loadtxt(d + '/cmd.csv', delimiter=',', skiprows=1); t0 = c[0, 0]; off = c[c[:, 1] > 0, 0].max() - t0
a = [l.strip().split(',') for l in open(d + '/arduino.csv')]
a = np.array([(float(x[0]) - t0, int(x[7])) for x in a if len(x) == 8 and x[1] == 'S'])
I = np.array([[float(x) for x in r] for r in list(csv.reader(open(d + '/imu.csv')))[1:] if len(r) == 7]); t = I[:, 0] - t0
b = I[(t > off + 2.5) & (t < off + 7)].mean(0); w = (I[:, 4:] - b[4:]) @ (b[1:4] / np.linalg.norm(b[1:4]))
s0 = a[(a[:, 0] > 0) & (a[:, 0] < ts), 1].mean(); k = (a[:, 0] > ts) & (a[:, 0] < off)
s1 = np.median(a[k][-20:, 1]); f = (a[k, 1] - s0) / (s1 - s0); tt = a[k, 0] - ts
g = lambda q: tt[np.argmax(f >= q)]
print(f'모터 {off:.2f}s  조향 {s0:.0f} → {s1:.0f}  움직이기 시작(5%) {g(.05):.2f}s, 10→90% {g(.9) - g(.1):.2f}s, 초당 {abs(s1 - s0) * .8 / (g(.9) - g(.1)):.0f}')
print('꺾은 뒤 시간별 조향값', [(round(x, 1), int(np.interp(x, tt, a[k, 1]))) for x in np.arange(0, off - ts, .2)])
print('꺾은 뒤 시간별 회전 도/s', [(round(x, 1), round(float(w[(t >= ts + x - .05) & (t < ts + x + .05)].mean()), 1)) for x in np.arange(0, off - ts, .2)])
m = (t > 0) & (t < ts); q = (t > 0) & (t < off + 1.5)
print(f'직진 구간 회전 {np.trapz(w[m], t[m]):+.1f}도, 전체 {np.trapz(w[q], t[q]):+.1f}도')
