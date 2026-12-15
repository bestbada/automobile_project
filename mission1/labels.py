"""인지부 정답: 장면 + 차 위치 → PerceptionOutput(사진 한 장에서 보이는 것만).
사진과 따로 계산하므로 정답 규칙을 고쳐도 다시 찍을 필요가 없다.
그림 확인: python3 -m mission1.labels <촬영 폴더> <출력 폴더> [장수]"""
import json
# ↑ JSON 글자를 읽어 파이썬 값으로 바꾸는 데 쓴다(장면·촬영 기록 파일 읽기).
import os
# ↑ 폴더 만들기·파일 경로 이어 붙이기에 쓴다.
import sys
# ↑ 터미널에서 프로그램 실행 때 함께 준 값(명령줄 인자)을 읽는 데 쓴다.

import cv2
# ↑ OpenCV: 사진 읽기·저장·크기 바꾸기·점과 글자 그리기에 쓴다.
import numpy as np
# ↑ 수학 도구 numpy를 np라는 짧은 이름으로 가져온다. 배열 계산과 난수에 쓴다.

from mission1.bev import cells, filter_hits
from common.interfaces import CELL, GREEN, GRID_SHAPE, GRID_X, GRID_Y, LANE_X, NONE, RED, PerceptionOutput, VehicleState
# ↑ 공용 상수(격자 칸 크기 CELL, 신호 값 NONE/RED/GREEN, 격자 범위, 차선 점의 x 위치)와
# ↑ 인지 결과 양식(PerceptionOutput), 차 상태 양식(VehicleState)을 가져온다.
from mission1.fake_perception import FRONT, ORG, DIR, SENSOR, FakePerception, P, raycast, visible
# ↑ 차 앞끝 거리(FRONT), 센서 광선의 시작점(ORG)과 방향(DIR), 가짜 인지부, 센서 설정표(P),
# ↑ 광선이 장애물에 닿는 거리 계산(raycast), 그 센서가 실제로 볼 수 있는지 판정(visible)을 가져온다.
from mission1.scene import lamp_y, post_poly, scene_track
# ↑ 신호등 안 등의 좌우 위치 계산 함수와, 장면 표 → 트랙 지도 변환 함수를 가져온다.

W, H = 1024, 576
# ↑ 사진 크기: 가로 1024, 세로 576 픽셀.
CAM = P['camera']
# ↑ 카메라 설정표(앞쪽 위치 x, 높이 z, 아래로 기울어진 각 pitch, 가로 시야각 hfov, 바닥이 보이는 범위 floor).
F = W / 2 / np.tan(CAM['hfov'] / 2)
# ↑ 초점거리(픽셀 단위): 가로 시야각이 사진 가로 절반(512)에 딱 맞도록 계산한 값. 3D 점을 사진 위 위치로 옮길 때 쓴다.
LIGHT_NEAR, LIGHT_FAR = 6.5, 10.0       # 이 거리(카메라 → 등)까지는 정답, 사이는 채점 안 함, 더 멀면 '없음'
# ↑ 카메라에서 신호등까지 6.5m 안=채점, 6.5~10m=채점 안 함, 10m 초과=신호등 없음으로 본다(정한 이유는 코드에서 알 수 없음).


# ■ 역할: 차 기준 3D 점(앞 x, 왼쪽 y, 위 z, m)이 사진의 몇 번째 픽셀(가로 u, 세로 v)에 찍히는지 계산한다.
#   카메라가 아래로 기울어진 것을 반영한 '원근' 계산이며, 그 점이 사진 안에 쓸 만하게 들어오는지도 함께 알려 준다.
def pixel(p):
    # ↑ p=차 기준 3D 점 한 개 또는 여러 개(N개 × [x, y, z]).
    """차량 좌표 점 (N, 3) → 사진 좌표 (N, 2), 화면 안에 있는지"""
    p = np.atleast_2d(p) - [CAM['x'], 0.0, CAM['z']]
    # ↑ 점이 한 개여도 목록 형태로 맞추고, 카메라 위치(앞쪽 x, 높이 z)를 원점으로 삼아 카메라 기준 상대 위치로 바꾼다.
    # 카메라가 왼쪽으로 돌아간 각(yaw)만큼 좌표를 먼저 돌린다
    cy, sy = np.cos(CAM['yaw']), np.sin(CAM['yaw'])
    p = np.c_[cy * p[:, 0] + sy * p[:, 1], cy * p[:, 1] - sy * p[:, 0], p[:, 2]]
    c, s = np.cos(CAM['pitch']), np.sin(CAM['pitch'])
    # ↑ 카메라가 아래로 기울어진 각(pitch, 0.17453라디안=10°)의 코사인·사인 값. 아래 회전 계산용.
    fwd, up = p[:, 0] * c - p[:, 2] * s, p[:, 0] * s + p[:, 2] * c
    # ↑ 카메라가 바라보는 방향으로 떨어진 거리 fwd와 카메라 기준 '위' 방향 높이 up을 구한다(기울어진 만큼 점을 돌리는 계산).
    f = np.maximum(fwd, 1e-6)
    # ↑ 0으로 나누는 사고를 막으려고 fwd가 너무 작으면 아주 작은 값(0.000001)으로 대신한다.
    uv = np.c_[W / 2 - F * p[:, 1] / f, H / 2 - F * up / f]
    # ↑ 원근 계산: 사진 가운데에서 옆으로(왼쪽 y가 +라 부호 -)·위로(위쪽이 -) 몇 픽셀 떨어졌는지. 멀수록(f가 클수록) 가운데로 모인다.
    return uv, (fwd > 0.1) & (uv >= 0).all(1) & (uv < [W, H]).all(1)
    # ↑ 사진 좌표 uv와, 쓸 만한 점인지 참/거짓 목록을 돌려준다: 카메라 앞 10cm 넘게 있고 사진 범위(0~W, 0~H) 안일 때 참.


# ■ 역할: 점이 장애물에 가려 카메라에서 안 보이는지 판정한다.
#   카메라에서 점까지 시선을 긋고, 그 시선이 장애물 외곽 변을 장애물 높이보다 낮게 지나면 '가려짐'으로 본다.
def hidden(p, polys, heights):
    # ↑ p=차 기준 3D 점들, polys=장애물 외곽 목록(차 기준 2D), heights=장애물 높이 목록.
    """카메라에서 점 (N, 3)을 볼 때 장애물에 가리는지"""
    p = np.atleast_2d(p)
    # ↑ 점이 한 개여도 목록 형태로 맞춘다.
    cam = np.array([CAM['x'], 0.0])
    # ↑ 위에서 본(2D) 카메라 위치.
    out = np.zeros(len(p), bool)
    # ↑ 점마다 '가려짐' 결과를 담을 판. 처음에는 모두 False(안 가려짐)로 둔다.
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    # ↑ 두 2D 화살표 u, v의 '외적'(엇갈림 정도)을 구하는 함수. 선분과 시선이 만나는 위치를 구할 때 쓴다. lambda=이름 없는 한 줄 함수.
    ray = p[:, None, :2] - cam
    # ↑ 카메라에서 각 점으로 향하는 시선 화살표(점 개수 × 장애물 변 개수 계산을 위해 차원을 맞춰 둔다).
    for poly, h in zip(polys, heights):
        # ↑ 장애물을 하나씩 꺼낸다(외곽 다각형 poly, 높이 h).
        e, w = np.roll(poly, -1, 0) - poly, poly - cam
        # ↑ e=다각형 각 변의 화살표, w=카메라에서 각 꼭짓점으로 가는 화살표.
        with np.errstate(divide='ignore', invalid='ignore'):
            # ↑ 0으로 나눈다는 경고를 잠시 끈다(시선과 변이 평행하면 생기는 정상적인 상황).
            den = cross(ray, e[None])
            # ↑ 시선과 변의 외적(아래 두 계산의 공통 분모). 0이면 두 선이 평행이라 만나지 않는다.
            t, u = cross(w[None], e[None]) / den, cross(w[None], ray) / den
            # ↑ t=시선 위에서 만나는 위치(0~1이면 카메라와 점 사이), u=변 위에서 만나는 위치(0~1이면 변 위).
        z = CAM['z'] + (p[:, None, 2] - CAM['z']) * t
        # ↑ 만나는 지점에서 시선의 높이. 카메라 높이에서 점의 높이까지 직선으로 변한다고 보고 계산한다.
        out |= ((t > 0) & (t < 1) & (u >= 0) & (u <= 1) & (z < h)).any(1)
        # ↑ 카메라와 점 사이(0<t<1)에서 변 위(0≤u≤1)를 지나고 그때 시선 높이가 장애물 높이 h보다 낮으면 가려진 것이다.
        # ↑ 변 중 하나라도 해당하면(any) out을 True로 만든다('또는' 합치기).
    return out
    # ↑ 점마다 가려졌는지 여부를 돌려준다.


# ■ 역할: 장애물 정답. 라이다·카메라·초음파 중 하나라도 볼 수 있는 장애물 겉면을 격자 칸에 표시한다.
# [수정 2026-12-11] 이유: 전에 쓰던 가짜 인지부는 ① 장애물 높이를 모두 0.35m로 보고
#   ② 초음파가 본 물체를 센서 정면에 있는 것으로 뭉뚱그려, 실제 위치와 다른 칸을 정답으로 만들었다
def obstacle_grid(polys, heights, keep=None):
    # ↑ keep=쓸 광선 표시(없으면 전방 사진에 해당하는 센서 전부: 라이다·카메라·초음파).
    # ↑ polys=장애물 외곽 목록(차 기준), heights=장애물 높이 목록.
    g = np.zeros(GRID_SHAPE, np.float32)
    # ↑ 모든 칸이 0(비어 있음)인 격자를 만든다.
    if not polys:
        # ↑ 장애물이 하나도 없으면 아래를 실행한다.
        return np.zeros((0, 2)) if isinstance(keep, str) else g
        # ↑ 빈 격자를 그대로 돌려준다.
    dist, edge = raycast(polys, True)
    # ↑ 센서 광선마다 '처음 닿는 장애물까지 거리'와 '닿은 변의 번호'를 구한다.
    h = np.repeat(heights, [len(p) for p in polys])[edge]
    # ↑ 닿은 변이 어느 장애물 것인지 찾아, 그 장애물의 진짜 높이를 광선마다 붙인다.
    hit = np.isfinite(dist)
    # ↑ 무언가에 닿은 광선만 참.
    dist = np.where(hit, dist, 99.0)
    # ↑ 안 닿은 광선은 거리를 99m로 둔다(계산 오류 방지).
    p = (ORG + dist[:, None] * DIR)[hit & visible(dist, h) & (SENSOR >= 0 if keep is None or isinstance(keep, str) else keep)]      # 신경망은 전방 사진만 받으므로 후방 카메라 몫은 뺀다
    # ↑ 닿았고 센서가 실제로 볼 수 있는 광선만 남겨, 닿은 지점의 위치를 구한다.
    if isinstance(keep, str):
        return p
        # ↑ [추가 2026-12-12 밤] 격자 형식(bev_label)은 닿은 점 위치 자체가 필요하다
    i = np.floor((p - [GRID_X[0], GRID_Y[0]]) / CELL).astype(int)
    # ↑ 그 위치가 격자의 몇 번째 칸인지 계산한다.
    i = i[((i >= 0) & (i < GRID_SHAPE)).all(1)]
    # ↑ 격자 밖은 버린다.
    g[i[:, 0], i[:, 1]] = 1.0
    # ↑ 해당 칸을 1(장애물 있음)로 표시한다.
    return g
    # ↑ 완성된 격자를 돌려준다.


# ■ 역할: 사진 한 장의 '정답'을 계산한다: 차 위치(pose)에서 카메라로 보이는 차선·정지선·신호등·장애물을 구한다.
#   지도와 장면 표만 쓰고 사진은 보지 않으므로 정답 규칙을 고쳐도 다시 찍을 필요가 없다.
def label(scene, pose, track=None):
    # ↑ scene=장면 표, pose=차 위치 [x, y, yaw], track=이미 만든 지도(없으면 None).
    """conf는 '이 항목을 채점할지' 표시로 쓴다(1 채점, 0 건너뜀)"""
    tr = track or scene_track(scene)
    # ↑ 미리 만든 지도를 받았으면 그것을, 없으면 장면 표로 새로 만든다.
    st = VehicleState(*pose)
    # ↑ 차 위치 [x, y, yaw]를 차 상태 객체로 만든다(*는 목록을 낱개 값으로 풀어 넣는 문법).
    out = PerceptionOutput()
    # ↑ 정답을 담을 빈 인지 결과 양식(모든 칸 0)을 만든다.
    out.conf[:] = 1.0
    # ↑ conf(4칸: 차선·정지선·신호등·장애물)를 모두 1(채점함)로 시작한다.
    polys, heights = scene_obstacles(scene, st, tr)
    # ↑ 장애물 외곽(차 기준 좌표, 앞 +x 왼쪽 +y)과 높이. 장면의 장애물 차 + 월드의 충돌 물체(로비 가구·기둥 등).
    # ↑ 장면 표에서 장애물 높이만 뽑아 목록으로 만든다.
    see = lambda q: pixel(q)[1] & ~hidden(q, polys, heights)
    # ↑ 점 q가 사진에 보이는지 판정하는 함수: 사진 안에 있고(pixel) 장애물에 안 가려져야(~는 반대) 참이다.
    fp = FakePerception(tr, np.random.default_rng(0), noise=False)
    # ↑ 가짜 인지부를 만든다. 정답이므로 센서 오차(noise)를 끈다. 난수 0은 형식상 넘기는 값이다.

    # 차선: 지도의 선 위치 중 화면 안에 있고 가리지 않은 점만
    fp.lanes(out, st)
    # ↑ 지도에서 차선 점 위치(좌·중·우 3개 선 × 10점)를 구해 out에 채운다. 이 단계에서는 가림이 반영되지 않았다.
    q = np.stack([np.tile(LANE_X, 3), out.lane_y.ravel(), np.zeros(30)], 1)
    # ↑ 차선 점 30개를 차 기준 3D 좌표 (x, y, 0)로 모은다: x는 LANE_X를 3번 반복, y는 위에서 구한 값, 높이 0은 바닥.
    vis = (out.lane_vis.ravel() > 0) & see(q)
    # ↑ 가짜 인지부가 보인다고 한 점 중 실제로 사진에 보이고 안 가려진 점만 참으로 남긴다.
    out.lane_vis[:] = vis.reshape(3, 10)
    # ↑ 결과를 3선 × 10점 모양으로 되돌려 '보임' 표시를 덮어쓴다.
    out.lane_y[out.lane_vis == 0] = 0.0
    # ↑ 안 보이는 점의 y 값은 0으로 지운다(규칙: 안 보이면 0).

    # 정지선: 앞쪽에서 가장 가까운 것
    s0 = tr.project(st.to_world([[FRONT, 0.0]]))[0][0]
    # ↑ 차 앞끝 중앙을 월드 좌표로 바꾸고 트랙 위 거리 s로 바꾼다([0][0]은 결과 중 첫 점의 s).
    for t in sorted(scene['stops'], key=lambda t: (t['s'] - s0) % tr.length):
        # ↑ 정지선을 '차 앞에서 가까운 순'으로 정렬해 하나씩 본다. %는 한 바퀴를 돌아 이어지는 트랙을 다루는 계산이다.
        d = (t['s'] - s0) % tr.length
        # ↑ 차 앞끝에서 그 정지선까지 트랙을 따라 잰 거리(m).
        if d > CAM['floor'][1] - FRONT:
            # ↑ 카메라가 바닥을 볼 수 있는 가장 먼 거리(floor의 먼 쪽, 뒷축 기준)를 차 앞끝 기준으로 바꾼 값보다 멀면 아래를 실행한다.
            break
            # ↑ 정렬해 놓았으니 나머지도 모두 더 멀어서 안 보이므로 검사를 끝낸다.
        pts = st.to_body(tr.xy(np.full(9, t['s']), np.linspace(-.8, .8, 9) * tr.lane_pitch)[0])
        # ↑ 정지선 위 9개 점(선 가로 방향으로 차로 폭 간격의 -0.8~+0.8배)의 월드 좌표를 구해 차 기준으로 바꾼다.
        seen = see(np.c_[pts, np.zeros(9)]).mean()
        # ↑ 9점(높이 0) 중 사진에 보이는 비율을 구한다.
        if 0.1 < seen < 0.5:
            # ↑ 10~50%만 보이면(화면 끝에 걸쳤거나 장애물에 가려짐) 아래를 실행한다.
            out.conf[1] = 0.0
            # ↑ 이 사진의 정지선은 채점하지 않는다.
            # [수정 2026-12-11] 이유: 애매하게 걸친 사진을 '있다/없다'로 억지로 가르치면 AI가 헷갈린다
        if seen >= 0.5:
            # ↑ 절반 이상 보이면 '정지선이 보인다'고 본다.
            out.stopline_exists, out.stopline_dist = 1, float(d)
            # ↑ 정지선 있음(1)과 거리 d(m)를 정답으로 기록한다.
        if seen > 0.1:
            # ↑ 조금이라도 보인 정지선이 있으면 아래를 실행한다.
            break
            # ↑ 가장 가까운 정지선 하나만 다루므로 반복을 끝낸다.

    # 신호등: 켜진 등이 화면에 보이는 것 중 가장 가까운 것
    best = LIGHT_FAR
    # ↑ 지금까지 찾은 가장 가까운 불까지의 거리. 처음에는 한계 10m로 두어 그보다 가까운 것만 인정한다.
    for t in scene['stops']:
        # ↑ 정지선(신호등)을 하나씩 꺼낸다.
        face = np.cos(st.yaw - t['yaw'])                     # 등이 차를 보고 있는지
        # ↑ 차 진행 방향이 신호등 방향과 얼마나 같은지(1이면 같은 방향 = 등의 앞면이 차를 향함, 0 이하면 어긋남).
        if t['state'] == 'none' or face < 0.5:
            # ↑ 신호등이 없거나(none) 방향 차이가 60° 넘으면(코사인 0.5) 이 신호등은 건너뛴다.
            continue
            # ↑ 다음 정지선으로 넘어간다.
        c, s = np.cos(t['yaw']), np.sin(t['yaw'])
        # ↑ 신호등 방향의 코사인·사인 값(회전 계산용).
        y = lamp_y(t['state'], t)
        # ↑ 켜져 있는 등의 신호등 중심 기준 좌우 위치(m).
        lx, ly = t['x'] - .051 * c - y * s, t['y'] - .051 * s + y * c
        # ↑ 켜진 등의 월드 좌표: 신호등 중심에서 앞쪽 5.1cm, 옆으로 y만큼 떨어진 곳을 신호등 방향에 맞춰 돌려 더한다.
        # [수정 2026-12-14 사용자: 화면에 안 보이면 '없음'] 전에는 등 중심 한 점만 봐서, 등이 화면 끝에 반쯤 걸치면
        #   중심이 밖이라 '없음'인데 사진에는 등이 또렷이 보였다(Gazebo 검토에서 이런 정답 틀림이 그물마다 2~5장).
        #   → 등 원판 위 9점(중심 + 반지름 80% 둘레 8점)이 얼마나 보이는지로 정한다
        R = .052 * t.get('size', 1.0)
        # ↑ 등 원판 반지름(m): scene.py의 Gazebo 모델과 같은 값(5.2cm × 크기 배율).
        a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        # ↑ 둘레 8점의 각도(0°, 45°, …, 315°).
        oy, oz = np.r_[0, .8 * R * np.cos(a)], np.r_[0, .8 * R * np.sin(a)]
        # ↑ 9점의 원판 위 위치: 옆(신호등 기준 좌우) oy, 위아래 oz. 첫 점은 중심(0, 0).
        q = np.c_[st.to_body(np.c_[lx - oy * s, ly + oy * c]), t['z'] + oz]
        # ↑ 9점을 월드 좌표(옆 방향은 신호등 방향에 맞춰 돌림) → 차 기준으로 바꾸고 높이를 붙여 3D 점 9개로 만든다.
        seen = see(q).mean()
        # ↑ 9점 중 사진에 보이는(화면 안, 장애물에 안 가림) 비율.
        dist = float(np.hypot(q[0, 0] - CAM['x'], q[0, 1]))
        # ↑ 카메라에서 등 중심까지 위에서 본 수평 거리(m).
        if dist < best and seen > 0:
            # ↑ 지금까지의 최단 거리보다 가깝고 등이 조금이라도 보이면 아래를 실행한다.
            best = dist
            # ↑ 가장 가까운 불 거리를 갱신한다.
            out.light_state = GREEN if t['state'] == 'green' else RED
            # ↑ 초록불일 때만 정답을 '초록'으로, 빨간불·노란불이면 '빨강(정지)'으로 기록한다.
            # [수정 2026-12-10] 이유: 노란불은 정지로 판단하기로 함(사용자 결정). 전에는 빨강이 아니면 모두 초록이었다
            out.conf[2] = float(dist < LIGHT_NEAR and seen >= .5)
            # ↑ 6.5m 안이고 등의 절반 이상 보이면 채점함(1). 6.5~10m이거나 절반 미만만 걸치면 채점 안 함(0, 아래에서 '없음'으로).
            #   절반 미만은 정지선과 같은 이유(애매하게 걸친 사진을 억지로 가르치면 헷갈림)로 채점에서 뺀다
    if out.conf[2] == 0:
        # ↑ 채점 안 하는 상태면 아래를 실행한다.
        out.light_state = NONE
        # ↑ 신호 값은 '없음'으로 둔다(채점에서 빠지므로 값 자체는 의미 없다).

    out.occ_grid = obstacle_grid(polys, heights)
    # ↑ 장애물이 있는 칸을 표시한 격자(차 뒤 1m~앞 3m, 좌우 1.5m, 5cm 칸, 80×60)를 구한다.
    return out
    # ↑ 완성된 정답을 돌려준다.


# ■ 역할: [추가 2026-12-12 밤, 격자 형식] 사진 한 장의 격자 정답(칸 번호 묶음, mission1/bev.py의 5채널).
#   장애물 = 전방 센서(라이다·전방 카메라·초음파) 광선이 닿은 점. 차선 = 전방 사진 화면 안의 바닥 점(장애물에 가려도, 2026-12-14), 정지선 = 화면 안이고 장애물에 안 가린 점.
#   왼쪽·오른쪽 실선은 도로 진행 방향 기준. 점선은 끊긴 곳도 이어서 칠한다(선이 지나는 자리를 배우게)
def bev_label(scene, pose, track=None):
    tr = track or scene_track(scene)
    # ↑ 트랙 지도(미리 만든 것이 있으면 그것).
    st = VehicleState(*pose)
    # ↑ 촬영한 차 위치.
    polys, heights = scene_obstacles(scene, st, tr)
    # ↑ 장애물 외곽(차 기준)과 높이.
    see = lambda q: pixel(q)[1] & ~hidden(q, polys, heights)
    # ↑ 바닥 점이 전방 사진에 보이고 장애물에 안 가렸는지.
    src = dict(obs=cells(filter_hits(obstacle_grid(polys, heights, 'points'), polys)))
    # ↑ 점 1개만 닿은 물체, 차체에서 2m 넘게 떨어진 작은 물체는 뺀다(bev.filter_hits, 판단부 2D 가짜 인지와 같은 규칙)
    # ↑ 장애물 채널: 센서 광선이 닿은 점들을 2.5cm 칸으로.
    s0 = tr.project([[st.x, st.y]])[0][0]
    # ↑ 차(뒷축)가 트랙을 따라 몇 m 지점에 있는지.
    idx = (int(s0 / tr.ds) + np.arange(-int(1.5 / tr.ds), int(5.0 / tr.ds))) % len(tr.center)
    c, nr = tr.center[idx], tr.nor[idx]
    c, nr = np.vstack([c, (c[:-1] + c[1:]) / 2]), np.vstack([nr, (nr[:-1] + nr[1:]) / 2])
    # ↑ 차 뒤 1.5m ~ 앞 5m의 도로 중심선, 2.5cm 간격(칸 크기와 같게)
    for name, d in (('left', tr.lane_pitch), ('dash', 0.0), ('right', -tr.lane_pitch)):
        b = st.to_body(c + d * nr)
        # ↑ 중심선에서 옆으로 d만큼 옮긴 선(왼쪽 실선 +, 점선 0, 오른쪽 실선 -)을 차 기준 좌표로.
        src[name] = cells(b[pixel(np.c_[b, np.zeros(len(b))])[1]])
        # ↑ [바꿈 2026-12-14 사용자] 사진 화면 안의 점은 장애물에 가려도 칸으로 남긴다(보이는 두 선으로 가려진 선을 예측하게). 정지선은 그대로 가림
    stop = []
    for t in scene['stops']:
        if abs((t['s'] - s0 + tr.length / 2) % tr.length - tr.length / 2) < 5.0:
            # ↑ 트랙을 따라 앞뒤 5m 안의 정지선만(한 바퀴 이어짐을 고려).
            dd = np.arange(-tr.lane_pitch, tr.lane_pitch, 0.02)
            # ↑ 도로 폭 전체(왼쪽 실선~오른쪽 실선)를 2cm 간격으로.
            b = st.to_body(tr.xy(np.full(len(dd), t['s']), dd)[0])
            # ↑ 정지선 위 점들을 차 기준 좌표로.
            stop.append(b[see(np.c_[b, np.zeros(len(b))])])
            # ↑ 보이는 점만 모은다.
    src['stop'] = cells(np.vstack(stop) if stop else np.zeros((0, 2)))
    # ↑ 정지선 채널.
    return src
    # ↑ 채널 이름 → 칸 번호 묶음. 그림은 bev.render로 그린다.


# ■ 역할: 어두운 사진을 평균 밝기가 비슷해지도록 밝게 만든다(확인용 그림에만 쓴다).
def brighten(img):
    # ↑ img=사진(픽셀 값 0~255 배열).
    """월드는 어둡게 렌더링돼 있음(EXPOSURE_K 0.35). 확인용으로 평균 밝기만 맞춘다"""
    return np.clip(img.astype(np.float32) * min(110 / max(img.mean(), 1), 6), 0, 255).astype(np.uint8)
    # ↑ 평균 밝기가 110 근처가 되도록 곱한다(최대 6배, 평균이 0이어도 나눌 수 있게 최소 1). 0~255로 자르고 사진 형식으로 바꾼다.
    # ↑ 110과 6은 임의로 정한 값이다.


# ■ 역할: 정답을 사진 위에 점·글자로 그려 사람이 눈으로 확인할 수 있게 한다.
#   차선(빨강·노랑·파랑 점), 정지선(분홍 점), 장애물 칸(초록 점), 신호등 정답과 정지선 거리(글자)를 그린다.
def draw(img, lab, scene, pose):
    # ↑ img=사진, lab=정답, scene=장면 표, pose=차 위치.
    """정답을 사진 위에 그림. 차선 왼 빨강·가운데 노랑·오른 파랑, 정지선 분홍, 장애물 초록 점"""
    img = brighten(img)
    # ↑ 원본이 어두우므로 먼저 밝게 만든다.
    # [수정 2026-12-10] 이유: 전에는 차 정면에 가로선을 그려서, 차가 비스듬하면 실제 정지선과 어긋나 보였다 → 지도의 정지선 방향대로 그림
    if lab.stopline_exists:
        # ↑ 정지선이 있다는 정답일 때만 아래를 실행한다.
        tr, st = scene_track(scene), VehicleState(*pose)
        # ↑ 장면 표로 지도를 만들고 차 위치로 차 상태를 만든다.
        s = tr.project(st.to_world([[FRONT, 0.0]]))[0][0] + lab.stopline_dist
        # ↑ 차 앞끝의 트랙 위 위치 s에 정답 거리를 더해 정지선의 s를 구한다.
        q = st.to_body(tr.xy(np.full(60, s), np.linspace(-1, 1, 60) * tr.lane_pitch)[0])
        # ↑ 정지선을 따라 60개 점(선 가로 방향 -1~+1배 차로 폭 간격)을 잡아 차 기준 좌표로 바꾼다.
        # ↑ 지도의 정지선 방향대로라 차가 비스듬해도 실제 선과 맞는다.
        uv, ok = pixel(np.c_[q, np.zeros(60)])
        # ↑ 높이 0(바닥) 점들을 사진 좌표로 바꾸고, 사진 안에 들어오는지 표시(ok)를 받는다.
        for u, v in uv[ok]:
            # ↑ 사진 안에 들어오는 점만 하나씩 꺼낸다.
            cv2.circle(img, (int(u), int(v)), 3, (255, 0, 255), -1)
            # ↑ 그 자리에 반지름 3픽셀의 속이 찬(-1) 분홍색 점을 찍는다. (255, 0, 255)는 파랑·초록·빨강 순서의 색이다.
    for k, col in enumerate(((0, 0, 255), (0, 255, 255), (255, 80, 0))):
        # ↑ 차선 3개(왼쪽·가운데·오른쪽)를 빨강·노랑·파랑 색(파랑·초록·빨강 순서로 적음)과 함께 하나씩 꺼낸다. k는 선 번호.
        uv, _ = pixel(np.c_[LANE_X, lab.lane_y[k], np.zeros(10)])
        # ↑ 그 차선의 점 10개(x는 LANE_X, y는 정답, 높이 0)를 사진 좌표로 바꾼다. _는 쓰지 않는 값이다.
        for (u, v), ok in zip(uv, lab.lane_vis[k]):
            # ↑ 점마다 사진 좌표 (u, v)와 '보임' 표시를 짝지어 꺼낸다.
            if ok:
                # ↑ 보이는 점이면 아래를 실행한다.
                cv2.circle(img, (int(u), int(v)), 7, col, -1)
                # ↑ 반지름 7픽셀의 속이 찬 점을 차선 색으로 찍는다.
    i, j = np.nonzero(lab.occ_grid)
    # ↑ 점유 격자에서 장애물이 있다고 표시된 칸의 번호를 구한다(i=앞뒤 방향, j=좌우 방향).
    g = np.c_[GRID_X[0] + (i + .5) * CELL, GRID_Y[0] + (j + .5) * CELL, np.zeros(len(i))]
    # ↑ 각 칸 중심의 차 기준 좌표: 격자 시작점 + (번호 + 0.5) × 칸 크기(5cm). 높이는 0(바닥).
    if len(g):
        # ↑ 표시된 칸이 하나라도 있으면 아래를 실행한다.
        uv, ok = pixel(g)
        # ↑ 칸 중심들을 사진 좌표로 바꾸고 사진 안에 들어오는지 표시를 받는다.
        for u, v in uv[ok]:
            # ↑ 사진 안에 들어오는 칸만 하나씩 꺼낸다.
            cv2.circle(img, (int(u), int(v)), 3, (0, 255, 0), -1)
            # ↑ 반지름 3픽셀의 속이 찬 초록색 점을 찍는다.
    name = 'ignore' if lab.conf[2] == 0 else {NONE: '-', RED: 'RED', GREEN: 'GREEN'}[lab.light_state]
    # ↑ 화면에 쓸 신호 이름: 채점 안 하면 'ignore', 아니면 없음 '-', 'RED', 'GREEN' 중 하나.
    txt = f'light {name}  stop {lab.stopline_dist:.2f}m' if lab.stopline_exists else f'light {name}  stop -'
    # ↑ 화면에 쓸 글자: 신호 이름과 정지선 거리(m, 소수 둘째 자리). 정지선이 없으면 거리 자리에 '-'.
    cv2.putText(img, txt, (10, 30), 0, 0.9, (255, 255, 255), 2)
    # ↑ 사진 왼쪽 위 (10, 30) 위치에 흰색 글자를 쓴다(글꼴 0=기본 글꼴, 크기 0.9, 굵기 2).
    return img
    # ↑ 정답이 그려진 사진을 돌려준다.


# ■ 역할: 명령줄에서 실행되는 확인용 프로그램의 본체. 촬영 폴더의 사진 앞부분 n장에 정답을 그려
#   3×3 묶음(9장)의 확인 그림 파일로 저장하고, 정지선·신호 등 항목별 개수를 출력한다.
def main():
    src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100
    # ↑ 명령줄 인자: 촬영 폴더, 그림 출력 폴더, 처리할 장수(안 주면 100). 장수 부분은 '값 if 조건 else 기본값' 문법이다.
    os.makedirs(dst, exist_ok=True)
    # ↑ 출력 폴더를 만든다(이미 있어도 오류를 내지 않는다).
    scenes = {s['seed']: s for s in map(json.loads, open(os.path.join(src, 'scenes.jsonl')))}
    # ↑ scenes.jsonl을 한 줄씩 읽어 '시드 번호 → 장면 표' 사전(dict, 이름표로 찾는 표)을 만든다.
    rows = [json.loads(l) for l in open(os.path.join(src, 'samples.jsonl'))][:n]
    # ↑ samples.jsonl(사진 한 장당 한 줄)을 읽어 앞에서 n개만 쓴다.
    tiles, count = [], np.zeros(5, int)
    # ↑ 확인 그림 조각을 모을 빈 목록과, 통계 칸 5개(정지선·빨강·초록·장애물·신호등 채점 제외)를 0으로 만든다.
    for r in rows:
        # ↑ 촬영 기록을 한 줄(사진 한 장)씩 꺼낸다.
        lab = label(scenes[r['scene']], r['pose'])
        # ↑ 그 사진이 속한 장면과 찍은 위치로 정답을 계산한다.
        count += [lab.stopline_exists, lab.light_state == RED, lab.light_state == GREEN, lab.occ_grid.any(), lab.conf[2] == 0]
        # ↑ 통계에 더한다: 정지선 있음, 빨간불, 초록불, 장애물 있음, 신호등 채점 제외(참이면 각각 +1).
        tiles.append(cv2.resize(draw(cv2.imread(os.path.join(src, r['img'])), lab, scenes[r['scene']], r['pose']), (640, 360)))
        # ↑ 사진 파일을 읽어 정답을 그리고 640×360으로 줄인 뒤 조각 목록에 추가한다.
    for k in range(0, len(tiles), 9):
        # ↑ 조각을 9장씩 묶어 확인 그림 한 장(3×3)으로 만든다. k는 묶음의 시작 번호.
        t = tiles[k:k + 9] + [np.zeros_like(tiles[0])] * (9 - len(tiles[k:k + 9]))
        # ↑ 이번 묶음 9장을 꺼내고, 모자라면 까만 빈 칸으로 채워 항상 9장으로 맞춘다.
        cv2.imwrite(os.path.join(dst, f'check_{k // 9:02d}.png'), np.vstack([np.hstack(t[i:i + 3]) for i in (0, 3, 6)]))
        # ↑ 3장씩 가로로 붙이고(hstack) 그 3줄을 세로로 붙여(vstack) check_00.png 같은 이름으로 저장한다.
    print(f'{len(rows)}장: 정지선 {count[0]}, 빨간불 {count[1]}, 초록불 {count[2]}, 장애물 {count[3]}, 신호등 채점 안 함 {count[4]}')
    # ↑ 처리한 장수와 항목별 통계를 화면에 출력한다.


if __name__ == '__main__':
    # ↑ 이 파일을 직접 실행했을 때만 아래를 실행한다(다른 파일이 가져다 쓸 때는 실행 안 함).
    main()
    # ↑ main()을 실행한다.


# ■ 역할: 장애물 채점을 둘로 나누려고 정답을 따로 만든다(2026-12-12 사용자 결정).
#   ① 앞 격자: 라이다·카메라가 보는 칸만(위치를 알 수 있는 칸). ② 초음파 6개별 '부채꼴 안 가장 가까운 장애물 거리'(없으면 0).
#   초음파는 거리만 알고 방향은 모르므로, 차 옆·뒤 칸은 칸 위치 대신 거리로 채점한다.
def obstacle_parts(scene, pose, track):
    polys, heights = scene_obstacles(scene, VehicleState(*pose), track)
    us = np.zeros(6, np.float32)
    if not polys:
        return np.zeros(GRID_SHAPE, np.float32), us
    front = obstacle_grid(polys, heights, (SENSOR == 0) | (SENSOR == 1))
    dist, edge = raycast(polys, True)
    hit = np.isfinite(dist)
    d = np.where(hit, dist, 99.0)
    ok = hit & visible(d, np.repeat(heights, [len(p) for p in polys])[edge])
    q = ORG + d[:, None] * DIR
    ok &= (q[:, 0] >= GRID_X[0]) & (q[:, 0] < GRID_X[1]) & (q[:, 1] >= GRID_Y[0]) & (q[:, 1] < GRID_Y[1])   # 격자 안만
    for k in range(6):
        m = ok & (SENSOR == 2 + k)
        if m.any():
            us[k] = d[m].min()
    return front, us


# ■ 역할: 월드 파일의 충돌 물체(라이다가 실제로 맞는 것) → (월드 기준 바닥 외곽, 윗면 높이) 목록.
#   [추가 2026-12-12] 공식 장면은 로비 가구를 안 지우고 찍어서 트랙 옆 오토만 등이 라이다에 잡혔는데 정답 격자에는 없었다
#   (정답에 없는 '높게 맞은' 라이다 점 1379개 중 1294개가 오토만 0.6m 안). 사용자 결정: 트랙 밖 물체도 장애물로 표시.
#   바닥이 40cm보다 높은 것(탁자 상판·의자 좌판)은 라이다·카메라 높이에 안 걸리므로 뺀다. 보이기만 하는 물체(유리벽)도 뺀다.
WORLD_DIR = os.path.join(os.path.dirname(__file__), '..', 'src/simulation_pkg/worlds')
_VENUE = {}


def venue_objects(world, skip=()):
    key = (world, tuple(skip))
    if key in _VENUE:
        return _VENUE[key]
    import re
    xml, out = open(os.path.join(WORLD_DIR, world + '.world')).read(), []
    for name, body in re.findall(r'<model name="([^"]+)">(.*?)</model>', xml, re.S):
        if name in skip:
            continue
        mp = re.search(r'<pose>([^<]*)</pose>', body)
        mx, my, mz, *_, myaw = map(float, mp.group(1).split()) if mp else (0,) * 6
        for col in re.findall(r'<collision[^>]*>(.*?)</collision>', body, re.S):
            cp = re.search(r'<pose>([^<]*)</pose>', col)
            cx, cy, cz, *_, cyaw = map(float, cp.group(1).split()) if cp else (0,) * 6
            box = re.search(r'<box>\s*<size>([^<]*)</size>', col)
            cyl = re.search(r'<cylinder>\s*<radius>([^<]*)</radius>\s*<length>([^<]*)</length>', col)
            if box:
                a, b, h = map(float, box.group(1).split())
                foot = np.array([[a, b], [-a, b], [-a, -b], [a, -b]]) / 2
            elif cyl:
                r, h = float(cyl.group(1)), float(cyl.group(2))
                foot = r * np.c_[np.cos(np.arange(12) * np.pi / 6), np.sin(np.arange(12) * np.pi / 6)]
            else:
                continue
            bottom, top = mz + cz - h / 2, mz + cz + h / 2
            if bottom > 0.4 or top < 0.03:                     # 공중에 뜬 것, 바닥 판
                continue
            rot = lambda q, y: q @ np.array([[np.cos(y), np.sin(y)], [-np.sin(y), np.cos(y)]])
            c = np.array([mx, my]) + rot(np.array([[cx, cy]]), myaw)[0]
            out.append((c + rot(foot, myaw + cyaw), top))
    _VENUE[key] = out
    return out


# ■ 역할: 정답 계산에 쓸 장애물 = 장면의 장애물 차 + 월드 충돌 물체(차에서 6m 안). 차 기준 외곽과 높이.
def scene_obstacles(scene, st, tr):
    from mission1.hard_scene import LOBBY_INSIDE
    polys = [st.to_body(o.poly) for o in tr.obstacles]
    heights = [o['height'] for o in scene['obstacles']]
    for p in scene.get('people', []):                        # 사람: 라이다·카메라 높이에 걸리는 다리 두 개(몸통은 바닥에서 떠 있음)
        if np.hypot(p['x'] - st.x, p['y'] - st.y) < 6.0:
            from mission1.scene import person_parts
            d = person_parts(p)
            c, s_ = np.cos(p['yaw']), np.sin(p['yaw'])
            for y in (-d['leg_y'], d['leg_y']):
                cx, cy = p['x'] - s_ * y, p['y'] + c * y
                ring = d['leg_r'] * np.c_[np.cos(np.arange(12) * np.pi / 6), np.sin(np.arange(12) * np.pi / 6)]
                polys.append(st.to_body(ring + [cx, cy]))
                heights.append(d['leg_len'])
    for q in scene.get('posts', []):                          # 실선 밖 기둥(2026-12-13): 바닥 모양 그대로
        if np.hypot(q['x'] - st.x, q['y'] - st.y) < 6.0:
            polys.append(st.to_body(post_poly(q)))
            heights.append(q['h'])
    if scene.get('world'):
        for poly, top in venue_objects(scene['world'], LOBBY_INSIDE if 'hard' in scene else ()):
            if np.hypot(poly[:, 0].mean() - st.x, poly[:, 1].mean() - st.y) < 6.0:
                polys.append(st.to_body(poly))
                heights.append(top)
    return polys, heights
