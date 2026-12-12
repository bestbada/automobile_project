"""drive_run.py 기록 분석: 카메라의 초록 선(50cm 간격)과 IMU로 이동거리·속도를 구한다.
  python3 analyze_run.py data/날짜/run_20_1"""
import csv, os, sys
import cv2
import numpy as np

K, H = 391.97, 132.62       # 화면높이 y → 앞쪽 거리 = K/(y-H). 정지 상태 선 5개로 보정(오차 1.1cm 이내)
GAP = 0.5                   # 선 간격(m)
d = sys.argv[1].rstrip('/')
cmd = np.loadtxt(d + '/cmd.csv', delimiter=',', skiprows=1)
t0 = cmd[0, 0]
off = cmd[cmd[:, 1] != 0, 0].max() - t0           # 모터를 끈 시각
T = np.array([float(r[1]) for r in csv.reader(open(d + '/frames.csv')) if len(r) == 2 and r[0] != 'i']) - t0
cap, cur, g0, out, i = cv2.VideoCapture(d + '/cam.avi' if os.path.exists(d + '/cam.avi') else d + '/cam.mp4'), 0.0, None, [], 0
while True:
    ok, g = cap.read()
    if not ok or i >= len(T):
        break
    t, i = T[i], i + 1
    if t < -1 or t > off + 4:
        continue
    # 초록 선의 화면 높이를 찾는다
    m = cv2.inRange(cv2.cvtColor(g, cv2.COLOR_BGR2HSV), (38, 45, 60), (80, 255, 255))
    m[:205] = 0; m[:, :200] = 0; m[:, 460:] = 0
    n, _, s, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8)))
    ys = [ce[k][1] for k in range(1, n) if s[k, 2] >= 26 and s[k, 2] > 1.3 * s[k, 3] and 255 < ce[k][1] < 463]
    rel = [K / (y - H) for y in ys]
    if t < -0.1:
        # 출발 전: 가장 가까운 선의 위치를 기준(g0)으로 잡는다
        if ys:
            g0 = min(rel) if g0 is None else 0.9 * g0 + 0.1 * min(rel)
        continue
    # 선은 g0 + 0.5*k 에 있으므로, 각 선이 어느 k인지 정해 이동거리를 구한다
    est = []
    for y, r in zip(ys, rel):
        k = round((r + cur - g0) / GAP)
        e = g0 + GAP * k - r
        if abs(e - cur) < 0.15:
            est.append((y, e))
    if est:
        est.sort(reverse=True)
        cur = float(np.median([e for _, e in est[:3]]))   # 가까운(정확한) 선 3개
        out.append((t, cur, (max(e for _, e in est[:3]) - min(e for _, e in est[:3])) * 100, len(est)))
out = np.array(out)

# IMU: 출발 전 평균을 빼서 앞뒤 가속도를 적분한다
I = np.array([[float(x) for x in r] for r in list(csv.reader(open(d + '/imu.csv')))[1:] if len(r) == 7])
ti = I[:, 0] - t0
ax = I[:, 1] - I[(ti > -3) & (ti < -0.2), 1].mean()
k = (ti >= 0) & (ti < off + 3)
ti, ax, gz = ti[k], ax[k], I[k, 6]
vi = np.r_[0, np.cumsum((ax[1:] + ax[:-1]) / 2 * np.diff(ti))]
if __name__ == '__main__':
    stop = out[out[:, 0] > off + 2]
    print(f'모터 켠 시간 {off:.2f}s  PWM {sorted(set(cmd[:, 1]))}  프레임 {len(out)}  최대 프레임 간격 {np.diff(out[:, 0]).max():.2f}s')
    print(f'최종 거리 {np.median(stop[:, 1]):.3f}m  선끼리 차이 중앙 {np.median(out[:, 2]):.1f}cm 최대 {out[:, 2].max():.1f}cm')
    # 속도: 0.3초 폭의 직선 맞춤
    print('  t    거리   카메라속도  IMU속도')
    for t in np.arange(0.1, off + 1.2, 0.1):
        w = np.abs(out[:, 0] - t) <= 0.15
        v = np.polyfit(out[w, 0], out[w, 1], 1)[0] if w.sum() >= 4 else np.nan
        print(f'{t:5.1f} {np.interp(t, out[:, 0], out[:, 1]):7.3f} {v:8.2f} {np.interp(t, ti, vi):8.2f}')
    print(f'IMU 끝 속도(0이어야 함) {vi[-1]:.2f}m/s  회전 {np.trapz(gz - 0, ti):.1f}도(편향 포함)')
    print('PWM 0 이후 ax:', [(round(x, 1), round(float(ax[(ti >= off + x) & (ti < off + x + .1)].mean()), 2)) for x in np.arange(0, 1, .1)])
