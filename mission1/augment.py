"""학습용 사진·센서값 변형: 깨끗한 원본에 노이즈·역광·색조를 매번 다르게 입힌다. 원본 파일은 바꾸지 않는다.
주행용 카메라 코드(camera_sim_node.py)의 역광 계산을 그대로 가져다 쓰고, 세기만 무작위로 바꾼다.
그림 확인(ROS 환경): python3 -m mission1.augment <촬영 폴더> <그림 파일.png> [장수=5]"""
import json
# ↑ 촬영 기록 파일을 읽는 데 쓴다.
import os
# ↑ 파일 경로를 이어 붙이는 데 쓴다.
import sys
# ↑ 실행할 때 함께 적은 값(폴더 이름 등)을 읽는다.

import cv2
# ↑ OpenCV: 사진 읽기·흐리기·저장에 쓴다.
import numpy as np
# ↑ 수학 도구. 사진은 숫자 표이므로 사진 계산도 이것으로 한다.

from common.config import ROOT
# ↑ 프로젝트 맨 위 폴더의 경로.
from common.interfaces import LANE_X, VehicleState
# ↑ 차 상태(x, y, 방향각)를 담는 양식.
from mission1.fake_perception import P
# ↑ 센서 설정표(초음파 방향·최대 거리 등).
from mission1.labels import W, H, brighten, label, pixel
# ↑ 사진 크기, 밝게 만들기, 정답 계산, '3D 위치 → 사진 속 위치' 계산 함수.
from mission1.scene import LAMP, cached_track, lamp_y
# ↑ 신호등 불 색과 불의 좌우 위치.

sys.path.insert(0, os.path.join(ROOT, 'src/simulation_pkg'))
# ↑ 주행용 카메라 코드를 찾을 수 있게 폴더를 알려 준다.
from simulation_pkg.camera_sim_node import METER_W, glare, sun_in_camera  # noqa: E402
# ↑ 주행용 코드에서 가져온다: 화면 중앙 밝기 재기, 역광 만들기, 해가 카메라 어느 쪽인지 계산.

RENDER_K = 0.35
# ↑ 시뮬 사진은 실제 밝기의 0.35배로 어둡게 찍힌다. 주행용 코드의 k와 같은 값.
US_PERIOD = 0.06
# ↑ 초음파 한 묶음을 재는 시간(초).
US_GROUP = np.array([0, 1, 2, 0, 2, 1])
# ↑ 센서마다 몇 번째 묶음인지. 순서는 앞·왼·오·뒤·뒤왼·뒤오 → (앞+뒤), (왼+뒤오), (오+뒤왼).
# 주름은 바닥에만: 10m 앞 바닥이 찍히는 줄부터 아래쪽(벽·하늘에 그으면 금 간 벽처럼 보임). 위로 30줄은 서서히 약하게
HORIZON = pixel(np.array([[10.0, 0, 0]]))[0][0, 1]                       # 10m 앞 바닥의 화면 높이(지평선 근처)
FLOOR_MASK = np.clip((np.arange(H)[:, None] - pixel(np.array([[10.0, 0, 0]]))[0][0, 1] + 30) / 30, 0, 1).astype(np.float32)


# ■ 역할: 켜진 신호등 주변이 같은 색으로 번지는 효과를 더한다(대회장 사진에서 본 현상).
def lamp_bloom(img, scene, pose, rng):
    # ↑ img=사진, scene=장면 표, pose=차 위치, rng=난수 생성기.
    if label(scene, pose, cached_track(scene)).light_state == 0:          # 트랙은 장면별로 한 번만 만든다
        # ↑ 정답이 '신호등 없음'이면 아래를 실행한다. 안 보이는 불의 색이 새어 나가면 AI가 엉뚱하게 배운다.
        return
        # ↑ 아무것도 하지 않고 끝낸다.
    st, spots = VehicleState(*pose), []
    # ↑ 차 상태를 만들고, 불 후보를 담을 빈 목록을 만든다.
    for t in scene['stops']:
        # ↑ 정지선(신호등)을 하나씩 꺼낸다.
        if t['state'] == 'none' or np.cos(st.yaw - t['yaw']) < 0.5:
            # ↑ 신호등이 없거나 등이 우리 쪽을 보지 않으면 아래를 실행한다.
            continue
            # ↑ 건너뛴다.
        y = lamp_y(t['state'], t)
        # ↑ 켜진 불이 신호등 가운데에서 좌우로 얼마나 떨어졌는지(m).
        xy = st.to_body([[t['x'] - y * np.sin(t['yaw']), t['y'] + y * np.cos(t['yaw'])]])[0]
        # ↑ 불의 위치를 차 기준(앞으로 몇 m, 왼쪽으로 몇 m)으로 바꾼다.
        uv, ok = pixel(np.r_[xy, t['z']][None])
        # ↑ 그 불이 사진의 어느 점에 찍히는지 구한다.
        if ok[0]:
            # ↑ 사진 안에 들어오면 아래를 실행한다.
            rpx = abs(float(pixel(np.r_[xy, t['z'] + .052 * t.get('size', 1.0)][None])[0][0, 1]) - float(uv[0, 1]))
            # ↑ 등 반지름이 사진에서 몇 픽셀인지(등 윗가장자리를 찍어 본 높이 차이).
            spots.append((float(np.hypot(*xy)), uv[0], t['state'], rpx))
            # ↑ (거리, 사진 속 위치, 색, 등 반지름 픽셀)을 후보에 넣는다.
    if not spots:
        # ↑ 후보가 하나도 없으면 아래를 실행한다.
        return
        # ↑ 끝낸다.
    dist, (u, v), state, rpx = min(spots, key=lambda a: a[0])
    # ↑ 가장 가까운 불을 고른다.
    yy, xx = np.mgrid[0:H, 0:W]
    # ↑ 사진의 모든 점에 대해 세로 번호(yy)와 가로 번호(xx) 표를 만든다.
    r = rng.uniform(60, 250) / max(dist, 1.0)
    # ↑ 번지는 크기(픽셀). 매번 다르고, 멀리 있는 불일수록 작다.
    glow = rng.uniform(0, 250) * np.exp(-np.sqrt((xx - u)**2 + (yy - v)**2) / r) + rng.uniform(0, 60) / max(dist, 1.5)
    # [수정 2026-12-13 사용자: 적정 수준으로] 화면 물듦을 거리 제곱 → 거리에 반비례로. 주최측 사진 바닥의 G-R이 신호 없음 대비
    #   빨강 약 -22, 초록 약 +24인데 예전 식은 1.5m에서 평균 약 -12, 3m에서 거의 0이었다. 지금 1.5m 약 -18, 3m 약 -9
    # ↑ 불 가운데가 가장 밝고 멀어질수록 어두워지는 빛 + 화면 전체를 살짝 물들이는 빛.
    # [수정 2026-12-10] 이유: 불이 멀어도 화면 전체가 똑같이 물들어, AI가 불을 안 보고 화면 색만 외울 위험이 있었다
    #   → 불이 멀수록 물드는 정도가 급격히 약해지게 바꿈
    img += glow[..., None] * np.array(LAMP[state][::-1])
    # ↑ 그 빛에 신호등 색을 곱해 사진에 더한다([::-1]은 사진의 색 순서인 파·초·빨에 맞춰 뒤집기).
    if rng.random() < .5:
        # ↑ [추가 2026-12-13 사용자] 절반은 켜진 등 가운데가 하얗게 날아간다(주최측 사진: 하얀 가운데 + 색 테두리·번짐).
        #   Gazebo 옛 신호등의 하얗게 날아간 초록을 빨강으로 읽었다(docs/mission1/추적/인지_신호_gazebo)
        rc, cs = max(rpx, 1.0) * rng.uniform(.7, 1.1), rng.uniform(120, 255)
        # ↑ 하얀 가운데 반지름(등 반지름의 0.7~1.1배, 픽셀)과 세기.
        img += (cs * np.exp(-(np.sqrt((xx - u)**2 + (yy - v)**2) / rc)**4))[..., None]
        # ↑ 가장자리가 빠르게 떨어지는 하얀 원을 세 색 모두에 더한다(나중에 255에서 잘려 하얗게 날아감).


# ■ 역할: 주최측 대회장 사진에서 본 모습을 흉내 낸다(2026-12-12 사용자 결정).
#   1) 조명 아래 검붉은 도로: 실제 사진 도로의 빨강/파랑 비는 0.75~1.41(시뮬은 1.00~1.06) → 어두운 곳일수록 붉게
#   2) 들뜬 바닥 천 주름: 굽은 줄을 볼록하게 새긴 밝음·그늘 무늬를 곱한다(밝기 ±6~30%, 30%는 크게 접힌 주름 추가).
#      그중 40%는 주름 따라 바닥을 최대 4~20화소(가까운 곳 기준 약 1~4cm) 밀어 차선이 휘어 보이게 한다. 휘는 곳과 평평한 곳이 섞인다
#   3) 매끈한 면에 비친 조명: 길쭉하고 흐린 밝은 얼룩
def venue_look(img, rng, floor=None):
    h, w = img.shape[:2]
    floor = FLOOR_MASK if floor is None else floor           # 주름을 그릴 바닥(장애물 자리는 뺀 것)
    if rng.random() < .25:                                   # 1) 검붉은 색조(2026-12-12 사용자: 50%→25%. 우리 차 영상은 오히려 푸른빛)
        k = rng.uniform(.1, .35)
        dark = np.clip(1 - img.mean(2, keepdims=True) / 200, 0, 1)
        img *= 1 + dark * np.array([-k / 2, -k / 4, k], np.float32)          # BGR
    if rng.random() < .7:                                    # 2) 주름
        c = np.zeros((h // 4, w // 4), np.float32)
        for _ in range(rng.integers(2, 9)):
            p = rng.uniform([0, 0], [w // 4, h // 4], (rng.integers(3, 6), 2)).astype(np.int32)
            cv2.polylines(c, [p], False, 1.0, int(rng.integers(1, 4)))
        if rng.random() < .3:                                # 크게 접혀 들뜬 굵은 주름 하나(실제 사진에 있음)
            p = rng.uniform([0, 0], [w // 4, h // 4], (3, 2)).astype(np.int32)
            cv2.polylines(c, [p], False, 2.5, int(rng.integers(5, 10)))
        c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1.5, 4))
        a = rng.uniform(0, 2 * np.pi)                        # 빛이 오는 방향: 그쪽 면은 밝고 반대쪽은 그늘
        e = np.cos(a) * cv2.Sobel(c, cv2.CV_32F, 1, 0) + np.sin(a) * cv2.Sobel(c, cv2.CV_32F, 0, 1)
        e = cv2.resize(e / (np.abs(e).max() + 1e-6), (w, h))
        img *= (1 + rng.uniform(.06, .30) * e * floor)[..., None]       # 2026-12-12 사용자: 더 세게(원래 .04~.18)
        if rng.random() < .4:                                # 주름이 들떠 차선이 휘어 보임(2026-12-12 사용자: 차선 어려운 장면)
            # 주름 높낮이(c)의 기울기 방향으로 바닥 화소를 최대 4~14화소 민다. 정답은 그대로(먼 곳 몇 cm 수준)
            gx, gy = (cv2.resize(cv2.Sobel(c, cv2.CV_32F, *d), (w, h)) for d in ((1, 0), (0, 1)))
            near = np.clip((np.arange(h) - HORIZON) / (h - HORIZON), 0, 1).astype(np.float32)[:, None]   # 먼 곳(지평선 쪽)일수록 덜 민다
            # 곳에 따라 많이 휘고 평평하게(2026-12-12 사용자): 거친 무작위 판(4×3)을 부드럽게 키워 제곱 → 일부만 강하게
            zone = cv2.resize(rng.uniform(0, 1, (3, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1) ** 2
            m = rng.uniform(4, 20) / (np.abs(np.stack([gx, gy])).max() + 1e-6) * near * zone / (zone.max() + 1e-6) * (floor > 0)
            yy, xx = np.mgrid[:h, :w].astype(np.float32)
            img[:] = cv2.remap(img, xx + gx * m, yy + gy * m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < .4:                                    # 3) 반사광
        s = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(1, 4)):
            cv2.ellipse(s, (int(rng.uniform(0, w)), int(rng.uniform(h * .3, h))),
                        (int(rng.uniform(20, 120)), int(rng.uniform(4, 25))), rng.uniform(-40, 40), 0, 360, 1.0, -1)
        s = cv2.GaussianBlur(s, (0, 0), rng.uniform(6, 20))
        img += (rng.uniform(20, 90) * s)[..., None] * np.array([.95, 1.0, 1.0], np.float32)


# ■ 역할: 사진에서 장애물(차·가구·사람 다리)이 차지하는 곳(1)을 구한다. 바닥 천 주름이 장애물 위에 그려지지 않게.
#   [추가 2026-12-12 사용자] 바닥 영역을 화면 높이로만 정해서 장애물 차·상자에도 주름 무늬가 비쳤다.
#   장애물마다 바닥 외곽과 윗면 꼭짓점을 사진에 찍어 감싸는 다각형을 칠한다(카메라 뒤 점은 뺌).
def obstacle_mask(scene, pose):
    from mission1.labels import CAM, scene_obstacles
    m = np.zeros((H, W), np.uint8)
    polys, heights = scene_obstacles(scene, VehicleState(*pose), cached_track(scene))
    for poly, top in zip(polys, heights):
        pts = np.r_[np.c_[poly, np.zeros(len(poly))], np.c_[poly, np.full(len(poly), top)]]
        pts = pts[pts[:, 0] > CAM['x'] + .1]                 # 카메라보다 10cm 넘게 앞인 점만
        if len(pts) >= 3:
            uv, _ = pixel(pts)
            cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -5000, 5000).astype(np.int32)), 1)
    return cv2.dilate(m, np.ones((15, 15), np.uint8)).astype(np.float32)


# ■ 역할: 원본 사진 한 장에 역광·밝기·색조·흐림·노이즈를 무작위 세기로 입혀 돌려준다.
def augment_image(raw, scene, pose, rng):
    # ↑ raw=원본 사진, scene=장면 표(햇빛 방향 포함), pose=차 위치, rng=난수 생성기.
    img = raw.astype(np.float32)
    # ↑ 소수 계산이 되도록 숫자 형식을 바꾼다. 복사본이라 원본은 그대로다.
    q = (0.0, 0.0, np.sin(pose[2] / 2), np.cos(pose[2] / 2))
    # ↑ 차가 보는 방향을 주행용 코드가 쓰는 형식(쿼터니언)으로 바꾼다.
    sun = rng.uniform(0, 1.5) * max(scene['sun']['diffuse']) / RENDER_K
    # ↑ 역광 세기: 그 장면 햇빛 세기의 0~1.5배. 실제 세기를 몰라서 범위를 넓게 잡았다.
    g = glare(sun_in_camera(scene['sun']['direction'], q), sun)
    # ↑ 해의 방향과 차의 방향으로 역광 그림을 만든다(주행용 코드 그대로).
    if g is not None:
        # ↑ 역광이 있으면 아래를 실행한다.
        img += (g * RENDER_K)[..., None]
        # ↑ 사진에 역광 빛을 더한다.
    meter = (cv2.cvtColor(np.clip(img, 0, 255), cv2.COLOR_BGR2GRAY) * METER_W).sum()
    # ↑ 화면 가운데 위주로 밝기를 잰다. 진짜 카메라의 자동 밝기 조절과 같은 방식.
    img *= np.clip(rng.uniform(95, 190) / max(meter, 1.0), 0.5, 15)
    # ↑ 목표 밝기(95~190 중 무작위, 대회장 사진 밝기에 맞춘 범위)가 되도록 사진 전체를 밝게 또는 어둡게 한다.
    blue = rng.uniform(-.06, .24)
    # ↑ 푸른 정도. 대회장 사진의 도로가 푸른 쪽이어서 푸른 쪽으로 더 넓게 잡았다.
    img *= np.array([1 + blue, 1 + rng.uniform(-.1, .1), 1 - blue * .4], np.float32)
    # ↑ 파랑·초록·빨강을 각각 조금씩 세게 또는 약하게 해서 색조를 바꾼다.
    # ↑ 신호등이 없어도 초록빛·붉은빛이 돌 수 있게 해서, 화면 색만 보고 신호를 맞히지 못하게 한다.
    venue_look(img, rng, FLOOR_MASK * (1 - obstacle_mask(scene, pose)))
    # ↑ 대회장 사진에서 본 검붉은 도로·바닥 천 주름·반사광을 무작위로 입힌다.
    lamp_bloom(img, scene, pose, rng)
    # ↑ 켜진 신호등 주변에 빛 번짐을 더한다.
    hot = cv2.resize(np.maximum(img - 230, 0), (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    # ↑ 아주 밝은 곳(창문 등)만 뽑는다. 계산이 빠르도록 1/8 크기로 줄인다.
    img += rng.uniform(0, .6) * cv2.resize(cv2.GaussianBlur(hot, (0, 0), 3), (W, H))
    # ↑ 그 밝은 빛을 주변으로 퍼뜨려 더한다.
    if rng.random() < .3:
        # ↑ 30% 확률로 아래를 실행한다.
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.6, 1.8))
        # ↑ 초점이 안 맞거나 흔들린 것처럼 살짝 흐리게 한다.
    img += rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(0, 6)
    # ↑ 점마다 밝기를 조금씩 흔들어 노이즈를 넣는다. 세기는 0~6.
    return np.clip(img, 0, 255).astype(np.uint8)
    # ↑ 값을 사진 범위(0~255)로 맞춰 돌려준다.


# ■ 역할: 차선 위에 센 반사광(하얗게 날아감)을 얹고, 하얗게 지워진 차선 점은 '안 보임'으로 정답을 바꾼다.
#   [추가 2026-12-12 사용자] 통유리 대회장에서 햇빛이 차선을 하얗게 덮을 수 있다. 지워진 곳의 정답은 '차선 안 보임'(사용자 결정).
#   판정: 점 둘레 9×9 화소의 70% 넘게 세 색 모두 245 이상이면 지워진 것으로 본다. lab(정답)을 그 자리에서 고친다.
def lane_washout(img, lab, rng, p=.25, src=None):
    if rng.random() > p or not lab.lane_vis.any():
        return img
    k = rng.choice(np.flatnonzero(lab.lane_vis.ravel()))
    uv, _ = pixel(np.c_[np.tile(LANE_X, 3), lab.lane_y.ravel(), np.zeros(30)])
    s = np.zeros(img.shape[:2], np.float32)
    # 모양은 실차 측정 사진(복도, 2026-12-11)을 참고: 반들한 바닥의 조명·창 반사는 카메라 쪽으로 길게 늘어난 세로 줄,
    #   천 위는 넓고 부드러운 번들거림. 세기는 실제를 몰라(측정 날은 볕이 약했음) 넓게 잡는다(사용자 2026-12-12)
    for _ in range(rng.integers(1, 3)):                     # 얼룩 1~2개, 첫 점 둘레에
        c = uv[k] + rng.normal(0, 25, 2)
        if rng.random() < .6:                               # 세로 줄: 폭 8~80, 길이 60~400화소, 세로에서 ±15°
            ax, ang = (int(rng.uniform(4, 40)), int(rng.uniform(30, 200))), rng.uniform(-15, 15)
        else:                                               # 넓은 번들거림(2026-12-12 사용자: 더 크게 비칠 수 있음)
            ax, ang = (int(rng.uniform(40, 300)), int(rng.uniform(20, 120))), rng.uniform(-30, 30)
        cv2.ellipse(s, (int(c[0]), int(c[1])), ax, ang, 0, 360, 1.0, -1)
    s = cv2.GaussianBlur(s, (0, 0), rng.uniform(3, 12))
    out = np.clip(img.astype(np.float32) + (rng.uniform(150, 320) * s)[..., None], 0, 255).astype(np.uint8)
    white = (out.min(2) >= 245).astype(np.float32)
    frac = cv2.blur(white, (9, 9))
    for i in np.flatnonzero(lab.lane_vis.ravel()):
        u, v = int(round(uv[i][0])), int(round(uv[i][1]))
        if 0 <= v < frac.shape[0] and 0 <= u < frac.shape[1] and frac[v, u] > .7:
            lab.lane_vis.flat[i], lab.lane_y.flat[i] = 0, 0.0
    if src is not None:
        # ↑ [추가 2026-12-12 밤] 격자 형식 정답(칸 번호 묶음)도 하얗게 지워진 선·정지선 칸을 뺀다
        from mission1.bev import BEV_X, BEV_Y, BEV_CELL
        for name in ('left', 'dash', 'right', 'stop'):
            ij = src[name]
            if not len(ij):
                continue
            uv, ok = pixel(np.c_[BEV_X[0] + (ij[:, 0] + .5) * BEV_CELL, BEV_Y[0] + (ij[:, 1] + .5) * BEV_CELL, np.zeros(len(ij))])
            u, v = np.clip(uv[:, 0].round().astype(int), 0, frac.shape[1] - 1), np.clip(uv[:, 1].round().astype(int), 0, frac.shape[0] - 1)
            src[name] = ij[~(ok & (frac[v, u] > .7))]
    return out


# ■ 역할: 라이다·초음파 값도 실물처럼 조금 틀리거나 빠지게 만든다. 0은 '감지 없음'.
def augment_sensors(scan, us, rng):
    # ↑ scan=라이다 거리 360개, us=초음파 거리 6개(앞·왼·오·뒤·뒤왼·뒤오).
    scan, us = np.array(scan, np.float32), np.array(us, np.float32)
    # ↑ 계산할 수 있는 숫자 표로 복사한다.
    scan = np.where(scan > 0, np.maximum(scan + rng.normal(0, .015, scan.shape), 0), 0)
    # ↑ 감지된 라이다 값만 평균 1.5cm 정도 흔든다.
    scan[rng.random(scan.shape) < rng.uniform(0, .05)] = 0
    # ↑ 라이다 값 중 0~5%를 '감지 없음'으로 지운다.
    age = (2 - US_GROUP + rng.random()) * US_PERIOD
    # ↑ 센서마다 값이 얼마나 오래됐는지(초). 먼저 잰 묶음일수록 오래됐다(최대 0.18초).
    late = rng.uniform(0, 1.0) * age * np.cos([h for _, _, h in P['ultrasonic']])
    # ↑ 그동안 차가 움직인 만큼의 거리 차이. 속도는 0~1m/s 무작위이고, 앞을 보는 센서는 값이 크게, 뒤는 작게 나온다.
    us = np.where(us > 0, us + late + rng.normal(0, .02, 6), 0)
    # ↑ 감지된 초음파 값에 늦은 만큼과 2cm 정도의 오차를 더한다.
    us[rng.random(6) < .1] = 0
    # ↑ 10%는 '감지 없음'으로 지운다. 비스듬한 면에서 소리가 튕겨 나가 놓치는 상황.
    lo, hi = P['ultrasonic_range']
    # ↑ 초음파가 잴 수 있는 가장 가까운 거리와 먼 거리.
    us[(us < lo) | (us > hi)] = 0
    # ↑ 그 범위를 벗어나면 '감지 없음'으로 한다.
    return scan.astype(np.float32), us.astype(np.float32)
    # ↑ 바뀐 라이다·초음파 값을 돌려준다.


# ■ 역할: 확인용. 사진마다 '원본(밝기만 보정) + 변형 3가지'를 한 줄로 이어 그림 한 장으로 저장한다.
def main():
    src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5
    # ↑ 실행할 때 적은 촬영 폴더, 저장할 그림 이름, 장수(안 적으면 5).
    scenes = {s['seed']: s for s in map(json.loads, open(os.path.join(src, 'scenes.jsonl')))}
    # ↑ 장면 기록을 '번호 → 장면' 표로 읽는다.
    rows = [json.loads(l) for l in open(os.path.join(src, 'samples.jsonl'))]
    # ↑ 사진 기록을 모두 읽는다.
    rng, lines = np.random.default_rng(0), []
    # ↑ 난수 생성기와, 그림 줄을 모을 빈 목록.
    for r in rows[::max(len(rows) // n, 1)][:n]:
        # ↑ 전체에서 고르게 n장을 골라 하나씩 처리한다.
        raw, sc = cv2.imread(os.path.join(src, r['img'])), scenes[r['scene']]
        # ↑ 사진과 그 장면 정보를 읽는다.
        four = [brighten(raw)] + [augment_image(raw, sc, r['pose'], rng) for _ in range(3)]
        # ↑ 원본 1장과 서로 다르게 변형한 3장을 만든다.
        lines.append(np.hstack([cv2.resize(x, (480, 270)) for x in four]))
        # ↑ 4장을 작게 줄여 가로로 이어 붙인다.
    cv2.imwrite(dst, np.vstack(lines))
    # ↑ 줄들을 세로로 쌓아 그림 파일로 저장한다.


if __name__ == '__main__':
    # ↑ 이 파일을 직접 실행했을 때만 아래를 실행한다.
    main()
    # ↑ main()을 실행한다.
