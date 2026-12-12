"""커브 분석: python3 curve.py 폴더 바깥뒷바퀴_직선거리(m)
돌아간 각도(IMU, 중력축 기준)와 바깥 뒷바퀴의 직선거리로 회전 반지름과 앞바퀴 각도를 구한다"""
import csv, math, sys
import numpy as np

L, TRACK = 0.59, 0.44        # 축간거리, 좌우 뒷바퀴 간격(m)
d, ch = sys.argv[1].rstrip('/'), float(sys.argv[2])
c = np.loadtxt(d + '/cmd.csv', delimiter=',', skiprows=1)
t0 = c[0, 0]
off = c[c[:, 1] > 0, 0].max() - t0
a = [l.strip().split(',') for l in open(d + '/arduino.csv')]
a = np.array([(float(x[0]) - t0, int(x[7])) for x in a if len(x) == 8 and x[1] == 'S'])
I = np.array([[float(x) for x in r] for r in list(csv.reader(open(d + '/imu.csv')))[1:] if len(r) == 7])
t = I[:, 0] - t0
b = I[(t > off + 2) & (t < off + 7)].mean(0)            # 멈춘 뒤를 0점으로
w = (I[:, 4:] - b[4:]) @ (b[1:4] / np.linalg.norm(b[1:4]))   # IMU가 기울어져 있어 중력축 둘레 회전만 쓴다
k = (t > 0) & (t < off + 1.5)
yaw = np.trapz(w[k], t[k])
th = math.radians(abs(yaw))
Ro = ch / (2 * math.sin(th / 2))
R = Ro - TRACK / 2
m = (a[:, 0] > 0) & (a[:, 0] < off)
e = (t > off - .5) & (t < off)
wz = math.radians(abs(w[e].mean()))
print(f'모터 {off:.2f}s  PWM {int(c[:, 1].max())}  ADC {a[m, 1].min()}~{a[m, 1].max()}  회전 {yaw:+.1f}도(+왼쪽)')
print(f'바깥 뒷바퀴 반지름 {Ro:.2f}m → 차 중심 {R:.2f}m, 앞바퀴 각도 {math.degrees(math.atan(L / R)):.1f}도, 중심 이동 {R * th:.2f}m')
print(f'끝 0.5초: 회전 {math.degrees(wz):.1f}도/s → 차 속도 약 {wz * R:.2f}m/s, 옆 가속도 {wz * wz * R:.2f}m/s²')
print('0.25초별 회전속도', [round(float(w[(t >= x) & (t < x + .25)].mean()), 1) for x in np.arange(0, off + .5, .25)])
