"""카메라 영상 지연 측정: 노트북 화면을 흑백으로 번갈아 바꾸고, 카메라 영상에 나타날 때까지의 시간을 잰다.
정면 카메라에 노트북 화면이 보이게 들고 있으면 된다. ESC = 그만두기"""
import os, threading, time, tkinter
import cv2
import numpy as np

DEV = os.environ.get('CAM_FRONT', '/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.4.1:1.0-video-index0')
NEED, LIMIT = 50, 150            # 모을 전환 수, 최대 시간(초)
frames, run = [], True           # (읽은 시각, 카메라가 찍은 시각, 축소 화면)


def grab():
    c = cv2.VideoCapture(os.path.realpath(DEV), cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); c.set(3, 1024); c.set(4, 576); c.set(5, 30)
    while run:
        ok, g = c.read()
        t = time.monotonic()
        if ok:
            frames.append((t, c.get(cv2.CAP_PROP_POS_MSEC) / 1e3, cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)))
    c.release()


# 전환 시각 목록으로 지연을 구한다. 화면이 잘 안 보이면 (0개) 빈 배열
def analyze(fr, tog):
    t = np.array([f[0] for f in fr]); A = np.stack([f[2] for f in fr]).astype(np.float32)
    st = np.array([tog[max(np.searchsorted([x[0] for x in tog], q) - 1, 0)][1] for q in t])
    m = np.array([[x[0]] for x in tog]).ravel()
    late = np.array([q - m[max(np.searchsorted(m, q) - 1, 0)] for q in t]) > .35       # 전환이 끝난 뒤 프레임만
    if (late & (st == 1)).sum() < 5 or (late & (st == 0)).sum() < 5:
        return np.array([]), np.array([]), 0
    d = A[late & (st == 1)].mean(0) - A[late & (st == 0)].mean(0)                      # 흰 화면 - 검은 화면
    roi = d > max(.5 * d.max(), 25)
    if roi.sum() < 20:
        return np.array([]), np.array([]), float(d.max())
    y = A[:, roi].mean(1)
    lat, cap = [], []
    for (ts, s), nx in zip(tog[:-1], tog[1:]):
        k = np.flatnonzero((t > ts) & (t < nx[0]))
        b = np.flatnonzero((t <= ts))[-2:]
        if len(k) < 6 or len(b) < 2:
            continue
        a0, a1 = y[b].mean(), y[k[-4:]].mean()
        if abs(a1 - a0) < 20 or (a1 > a0) != bool(s):
            continue
        f = k[np.argmax(np.abs(y[k] - a0) > .5 * abs(a1 - a0))]                        # 절반 이상 바뀐 첫 프레임
        lat.append((t[f] - ts) * 1e3)
        cap.append((t[f] - fr[f][1]) * 1e3)
    return np.array(lat), np.array(cap), float(d.max())


def main():
    global run
    th = threading.Thread(target=grab); th.start()
    root = tkinter.Tk(); root.attributes('-fullscreen', True); root.configure(bg='black'); root.update()
    q = []; root.bind('<Escape>', lambda e: q.append(1)); root.focus_force()
    tog, rng, end, lat, cap, con = [], np.random.default_rng(), time.time() + LIMIT, [], [], 0
    time.sleep(1.5)
    frames.clear()
    s = 0
    print('시작', flush=True)
    while not q and time.time() < end and len(lat) < NEED:
        s ^= 1
        root.configure(bg='white' if s else 'black'); root.update()
        tog.append((time.monotonic(), s))
        w = time.monotonic() + rng.uniform(.6, .9)                                     # 프레임 주기와 겹치지 않게 간격을 흔든다
        while time.monotonic() < w:
            root.update(); time.sleep(.01)
        if len(tog) % 10 == 0:
            lat, cap, con = analyze(frames, tog)
            print(f'전환 {len(tog)}  인식 {len(lat)}  밝기차 {con:.0f}', flush=True)
    run = False; th.join(); root.destroy()
    if len(lat) >= 10:
        print(f'결과 {len(lat)}회  지연 중앙 {np.median(lat):.0f}ms  평균 {lat.mean():.0f}  10~90% {np.percentile(lat, 10):.0f}~{np.percentile(lat, 90):.0f}  최대 {lat.max():.0f}')
        if 0 < np.median(cap) < 1000:
            print(f'이 중 카메라 도장 시각→프로그램 {np.median(cap):.0f}ms')
    else:
        print('인식 부족: 화면이 카메라에 잘 안 보였습니다')


def selftest():
    r, tog, t = np.random.default_rng(0), [], 0.0
    for i in range(40):
        t += r.uniform(.6, .9); tog.append((t, (i + 1) % 2))
    fr = []
    for x in np.arange(.2, t, 1 / 30):
        # 70ms 전에 화면이 어땠는지가 찍힌다
        past = [s for ts, s in tog if ts <= x - .07]
        im = np.full((36, 64), 60, np.float32); im[8:28, 10:50] = 200 if past and past[-1] else 30
        fr.append((x, x - .02, im + r.normal(0, 2, im.shape)))
    lat, cap, _ = analyze(fr, tog)
    assert len(lat) > 25 and 70 <= np.median(lat) <= 105, (len(lat), np.median(lat))
    print('점검 통과', len(lat), np.median(lat).round())


if __name__ == '__main__':
    import sys
    selftest() if '--selftest' in sys.argv else main()
