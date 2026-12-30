"""노트북 화면의 체크무늬로 카메라 화각·렌즈 왜곡 측정:  python3 calib_cam.py front|rear
카메라 앞에서 노트북 화면을 여러 위치·각도로 보여 주면 자동으로 찍는다. ESC = 그만두고 지금까지로 계산"""
import os, sys, time
import cv2
import numpy as np

COLS, ROWS, NEED = 9, 6, 25          # 안쪽 모서리 수, 모을 사진 수
W, H = 1024, 576
name = sys.argv[1] if len(sys.argv) > 1 else 'front'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'photos', f'calib_{name}')


def board(sw, sh):
    """화면 크기에 맞춘 체크무늬. 둘레는 흰 여백"""
    s = min(sw // (COLS + 3), sh // (ROWS + 3))
    img = np.full((sh, sw), 255, np.uint8)
    x0, y0 = (sw - s * (COLS + 1)) // 2, (sh - s * (ROWS + 1)) // 2
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                img[y0 + r * s:y0 + (r + 1) * s, x0 + c * s:x0 + (c + 1) * s] = 0
    return img


def find(gray):
    ok, p = cv2.findChessboardCornersSB(gray, (COLS, ROWS), cv2.CALIB_CB_NORMALIZE_IMAGE)
    return p.reshape(-1, 2).astype(np.float32) if ok else None


def feature(p):
    """찍은 자세가 서로 다른지 비교할 값: 중심 위치, 크기, 기울기(좌우·상하 변의 길이 비)"""
    q = p.reshape(ROWS, COLS, 2)
    e = lambda a, b: np.linalg.norm(a - b)
    l, r = e(q[0, 0], q[-1, 0]), e(q[0, -1], q[-1, -1])
    t, b = e(q[0, 0], q[0, -1]), e(q[-1, 0], q[-1, -1])
    c = p.mean(0)
    return np.array([c[0] / W * 2, c[1] / H * 2, np.sqrt(l * t) / W * 4, np.log(l / r) * 2, np.log(t / b) * 2])


def solve(pts):
    obj = np.zeros((COLS * ROWS, 3), np.float32)
    obj[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2)
    pts = list(pts)
    for _ in range(3):
        # k3는 이 장수로는 불안정해 0으로 고정
        rms, K, D, rv, tv = cv2.calibrateCamera([obj] * len(pts), [p.reshape(-1, 1, 2) for p in pts], (W, H), None, None, flags=cv2.CALIB_FIX_K3)
        err = [np.sqrt(((cv2.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2) - p) ** 2).sum(1).mean()) for p, r, t in zip(pts, rv, tv)]
        keep = [p for p, e in zip(pts, err) if e < max(3 * np.median(err), .5)]
        if len(keep) == len(pts) or len(keep) < 10:
            break
        pts = keep                                # 흔들린 사진은 빼고 다시
    return rms, K, D.ravel(), len(pts)


def main():
    dev = {'front': os.environ.get('CAM_FRONT', '/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.4.1:1.0-video-index0'),
           'rear': os.environ.get('CAM_REAR', '/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0')}[name]
    cap = cv2.VideoCapture(os.path.realpath(dev), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); cap.set(3, W); cap.set(4, H); cap.set(5, 30)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0); cap.set(cv2.CAP_PROP_FOCUS, 20)     # 초점이 바뀌면 화각도 변하므로 고정
    if not cap.read()[0]:
        sys.exit('카메라를 열 수 없습니다')
    os.makedirs(OUT, exist_ok=True)
    # OpenCV에 창 기능이 없어 tkinter로 체크무늬를 그린다
    import tkinter
    root = tkinter.Tk()
    root.attributes('-fullscreen', True)
    root.update()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    cv = tkinter.Canvas(root, width=sw, height=sh, bg='white', highlightthickness=0)
    cv.pack()
    s = min(sw // (COLS + 3), sh // (ROWS + 3))
    x0, y0 = (sw - s * (COLS + 1)) // 2, (sh - s * (ROWS + 1)) // 2
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                cv.create_rectangle(x0 + c * s, y0 + r * s, x0 + (c + 1) * s, y0 + (r + 1) * s, fill='black', width=0)
    text = cv.create_text(sw // 2, sh - s // 2, font=('Sans', 40, 'bold'))
    quit_ = []
    root.bind('<Escape>', lambda e: quit_.append(1))
    root.focus_force()
    pts, feats, prev, msg, flash = [], [], None, '화면을 카메라에 보여 주세요', 0.0
    end = time.time() + 600
    print('시작', sw, sh, flush=True)
    try:
        while len(pts) < NEED and time.time() < end and not quit_:
            ok, g = cap.read()
            if not ok:
                continue
            p = find(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY))
            if p is None:
                msg, prev = '체크무늬가 안 보임', None
            else:
                still = prev is not None and np.abs(p - prev).max() < 2.0      # 멈춰 있을 때만
                prev, f = p, feature(p)
                if not still:
                    msg = '잠깐 멈추세요'
                elif feats and min(np.linalg.norm(f - q) for q in feats) < 0.25:
                    msg = '위치나 각도를 바꾸세요'
                else:
                    pts.append(p); feats.append(f); flash = time.time() + .5
                    cv2.imwrite(f'{OUT}/{len(pts):02d}.png', g)
                    print('찍음', len(pts), flush=True)
            cv.config(bg='#aaaaaa' if time.time() < flash else 'white')          # 찍히면 잠깐 회색
            cv.itemconfig(text, text=f'{len(pts)}/{NEED}   {msg}')
            root.update()
    finally:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        cap.release()
        root.destroy()
    if len(pts) < 10:
        sys.exit(f'사진이 부족합니다({len(pts)}장)')
    rms, K, D, n = solve(pts)
    np.savez(f'{OUT}/result.npz', K=K, D=D, rms=rms)
    allp = np.concatenate(pts)
    print(f'결과 사진 {n}장 오차 {rms:.2f}px  fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} 중심 ({K[0, 2]:.1f}, {K[1, 2]:.1f})')
    print(f'가로 화각 {np.degrees(np.arctan(K[0, 2] / K[0, 0]) + np.arctan((W - K[0, 2]) / K[0, 0])):.1f}도 (시뮬 70.4)  왜곡 {D.round(4)}')
    print(f'모서리가 덮은 범위 x {allp[:, 0].min():.0f}~{allp[:, 0].max():.0f}/{W}, y {allp[:, 1].min():.0f}~{allp[:, 1].max():.0f}/{H}')


if __name__ == '__main__':
    main()
