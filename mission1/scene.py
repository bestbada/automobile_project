"""인지부 학습용 Gazebo 장면: 공식 트랙 위에 장애물·신호등·정지선을 무작위로 놓는다(시드 하나 = 장면 하나).
장면은 JSON으로 저장할 수 있는 dict. 정답(labels.py)은 이 dict만 보고 계산한다."""
import hashlib
import json
import os
import pickle

import numpy as np
# ↑ 수학 도구 numpy를 np라는 짧은 이름으로 가져온다. 난수 생성과 배열(숫자 묶음) 계산에 쓴다.

from maps.trackgen import TRIES, Reject, add_stops, build_official, official_center, random_obstacles
# ↑ 맵 생성 파일에서 도구를 가져온다: 재시도 횟수(TRIES), '이 맵은 안 됨' 신호(Reject), 정지선 추가,
# ↑ 공식 트랙 만들기, 공식 중앙선, 무작위 장애물 배치.
from maps.track import Obstacle, StopLine
# ↑ 장애물·정지선을 담는 양식(자료형)을 가져온다. scene_track에서 저장된 표를 이 양식으로 되살린다.

# [수정 2026-12-10] 이유: 초록불을 (0.2, 1.0, 0.4)로 했더니 사진에서 하늘색으로 보였다 → 더 진한 초록으로 바꿈
LAMP = {'red': (1.0, 0.1, 0.1), 'yellow': (1.0, 0.8, 0.1), 'green': (0.02, 0.8, 0.15)}
# ↑ 신호등 불 색깔표: 빨강·노랑·초록의 (R, G, B) 값(각 0~1). 켜졌을 때의 색이다.


# 차 종류별 겉모습. 점은 (앞뒤 위치, 높이) 비율이다. 앞뒤는 뒤끝 -0.5 ~ 앞끝 0.5, 높이는 바닥 0 ~ 지붕 1.
#   base=아래 몸통 높이, glass=유리창(검은색) 옆모습, body=위쪽 몸통·짐칸(차 색) 옆모습들
# [수정 2026-12-10] 이유: 차가 8종이어도 사진에는 두 가지 모양으로만 보였다 → 종류마다 생김새를 다르게 함(사용자 결정)
CARS = {
    'hatchback': dict(base=.55, glass=[(-.48, .55), (-.40, 1), (.08, 1), (.28, .55)]),
    # ↑ 해치백: 뒤끝까지 지붕이 이어진 작은 차.
    'sedan': dict(base=.58, glass=[(-.32, .58), (-.18, 1), (.10, 1), (.28, .58)]),
    # ↑ 승용차: 가운데만 지붕이 솟고, 앞뒤로 트렁크와 보닛이 있다.
    'sports': dict(base=.65, glass=[(-.45, .65), (-.12, 1), (.02, 1), (.28, .65)]),
    # ↑ 스포츠카: 지붕이 뒤로 길게 미끄러지듯 내려간다.
    'suv': dict(base=.60, glass=[(-.49, .60), (-.47, 1), (.16, 1), (.27, .60)]),
    # ↑ SUV: 뒤가 거의 수직으로 서 있는 큰 차.
    'pickup': dict(base=.45, glass=[(-.02, .45), (0, 1), (.16, 1), (.28, .45)], body=[[(-.5, .45), (-.5, .62), (-.04, .62), (-.04, .45)]]),
    # ↑ 픽업트럭: 앞쪽에만 운전석이 있고 뒤는 낮은 짐칸.
    'van': dict(base=.5, glass=[(.10, .6), (.10, .9), (.345, .9), (.445, .6)], body=[[(-.49, .5), (-.49, 1), (.30, 1), (.46, .5)]]),
    # ↑ 승합차: 상자처럼 높고, 앞쪽에만 유리창.
    'truck': dict(base=.3, glass=[(.26, .5), (.26, .75), (.425, .75), (.475, .5)],
                  body=[[(-.5, .3), (-.5, 1), (.12, 1), (.12, .3)], [(.18, .3), (.18, .8), (.40, .8), (.49, .3)]]),
    # ↑ 트럭: 큰 짐칸과, 그보다 낮은 운전석이 떨어져 있다.
    'microcar': dict(base=.5, glass=[(-.42, .5), (-.35, 1), (.18, 1), (.42, .5)]),
    # ↑ 경차: 짧고 둥근 차. 거의 전체가 지붕이다.
}


# ■ 역할: 장면 하나를 통째로 만든다. 시드(난수 시작 번호)가 같으면 항상 같은 장면이 나온다.
#   공식 트랙 위에 정지선·신호등 상태·장애물을 무작위로 정해 JSON으로 저장 가능한 표(dict)로 돌려준다.
def make_scene(seed):
    # ↑ 시드 번호 하나를 받아 장면을 만든다.
    rng = np.random.default_rng([seed, 7])
    # ↑ 난수 생성기(주사위 굴리는 기계)를 만든다. [seed, 7]이 시작 설정이라 같은 시드면 같은 장면이 나온다.
    # ↑ 7은 다른 용도의 난수와 구분하려고 붙인 값으로 보이며 임의로 정한 값이다.
    for _ in range(TRIES):
        # ↑ 조건에 맞는 장면이 나올 때까지 최대 TRIES(5000)번 다시 시도한다. _는 번호를 쓰지 않는다는 표시.
        try:
            # ↑ 아래 과정에서 '이 장면은 안 된다(Reject)'가 나올 수 있으므로 일단 시도해 본다.
            tr, _ = build_official(f'scene_{seed}', official_center(), rng)
            # ↑ 공식 대회 트랙 지도 tr을 만든다. 함께 나오는 두 번째 결과는 쓰지 않아서 _로 받는다.
            # ↑ 이 트랙에는 신호등 정지선 1개, 신호등 없는 정지선 1개, 출발선이 이미 들어 있다.
            # 텍스처에 그려진 정지선 2곳(횡단보도 앞, T1 출발선) + 절반은 선을 하나 더 그림
            if rng.random() < 0.5:
                # ↑ 0~1 사이 난수가 0.5보다 작으면, 즉 50% 확률로 아래를 실행한다.
                add_stops(rng, tr, ['plain'])
                # ↑ 직선 구간에 신호등 없는 정지선을 하나 더 추가한다. 이 선은 바닥 그림에 없어서 나중에 흰 선으로 새로 그린다.
            n_paint = 2                                        # 앞의 2개는 이미 바닥에 그려져 있음
            # ↑ 바닥 그림에 이미 그려진 정지선 개수. tr.stops 목록의 앞 2개가 그것이고 나머지는 새로 그려야 한다.
            # [수정 2026-12-10] 이유: 실제 대회에서 규정집(A·B 배치)과 다른 곳에 장애물이 놓일 수 있다(사용자 요청)
            #   → 30%는 규정집 자리에 놓던 것을 없애고, 항상 무작위 위치에 놓도록 바꿈
            random_obstacles(rng, tr)
            # ↑ 트랙 아무 데나 장애물을 무작위로 놓는다(개수·위치·차로·방향 무작위). 차가 지나갈 폭이 있는지도 자동으로 검사한다.
            break
            # ↑ 장면 만들기에 성공했으므로 재시도 반복을 끝낸다.
        except Reject:
            # ↑ 위에서 Reject(조건 불만족)가 났으면 이 줄 아래를 실행한다.
            pass
            # ↑ 아무것도 하지 않고 반복의 처음으로 돌아가 처음부터 다시 뽑는다.
    else:
        # ↑ for문의 else: 반복이 break 없이 끝까지 돈 경우(5000번 모두 실패)에만 실행된다.
        raise RuntimeError(f'시드 {seed}: 장면을 만들지 못함')
        # ↑ 장면을 못 만들었다는 오류 메시지를 내고 프로그램을 멈춘다.

    stops = []
    # ↑ 정지선별 정보를 담을 빈 목록을 만든다.
    for i, st in enumerate(tr.stops):
        # ↑ 트랙의 정지선을 하나씩 꺼낸다. i는 몇 번째인지(0부터), st는 그 정지선 정보다.
        state = str(rng.choice(['red', 'green', 'yellow', 'none'], p=[.35, .35, .1, .2] if i == 0 else [.25, .25, .1, .4]))
        # ↑ 신호등 상태를 무작위로 고른다: 빨강·초록·노랑·신호등 없음. 확률은 첫 정지선 35/35/10/20%, 나머지 25/25/10/40%.
        # [수정 2026-12-10] 이유: 규정집에는 노란불 이야기가 없지만, 혹시 켜지면 정지하도록(사용자 결정) 노란불 10%를 넣음
        # ↑ 이 확률들은 임의로 정한 값이다. str()는 숫자 배열 원소를 일반 글자로 바꾼다.
        # 신호등 높이·거리·불 순서는 실물을 모르므로 섞는다(사진 추정 75~98cm, 정지선 뒤 1.4m)
        z, back, flip = rng.uniform(.70, 1.05), rng.uniform(1.2, 2.0), bool(rng.random() < .5)
        # ↑ z=신호등 높이 0.70~1.05m, back=정지선에서 더 간 거리 1.2~2.0m, flip=불 순서를 좌우로 뒤집을지(50%)를
        # ↑ 각각 무작위로 정한다.
        p, h = tr.xy(st.s + back, 0.0)
        # ↑ 정지선에서 back만큼 더 진행한 중앙선 위 지점의 월드 좌표 p와 도로 방향 h(라디안)를 구한다. 0.0은 좌우 치우침 없음.
        stops.append(dict(s=float(st.s), painted=i < n_paint, state=state, zone_len=st.zone_len,
        # ↑ 정지선 하나의 정보를 목록에 추가한다: 위치 s, 바닥에 그려져 있는지(painted), 신호 상태, 정차구역 길이.
                          crosswalk_len=st.crosswalk_len, x=float(p[0]), y=float(p[1]), z=float(z), yaw=float(h), flip=flip,
                          size=lamp_size(seed, i)))
                          # ↑ 횡단보도 길이, 신호등의 월드 위치 x·y, 높이 z, 방향 yaw, 좌우 뒤집힘을 이어서 담는다.
                          # ↑ float()는 JSON 저장이 되도록 일반 숫자로 바꾸는 것이다.
    obstacles = [dict(s=o.s, lane=o.lane, kind=o.kind, poly=o.poly.tolist(), height=float(rng.uniform(.30, .50)),
    # ↑ 장애물마다 정보 표를 만든다: 위치 s, 차로, 종류, 외곽 꼭짓점(배열을 목록으로 변환), 높이 0.30~0.50m 무작위.
                      color=rng.uniform(.03, .9, 3).tolist(), mesh=bool(rng.random() < .3)) for o in tr.obstacles]
                      # ↑ 색(R·G·B 각각 0.03~0.9 무작위), 우리 차 모양을 쓸지(30%)를 담고 트랙의 모든 장애물에 대해 반복한다.
    return dict(seed=seed, stops=stops, obstacles=obstacles)


# ■ 역할: 차선 밖에 사람(관객·감독관)을 세운다(2026-12-12 사용자 결정: 대회 때 감독관이 차 오른쪽을 따라 걷고 관객이 주변에서 봄).
#   인지부는 사람도 장애물로 격자에 표시하고, 판단부는 차선 밖이면 무시한다. 키 1.6~1.85m, 바깥 실선에서 0.3~2m.
#   다른 도로 구간과 겹치지 않게 모든 도로에서 실선+0.25m 넘게 떨어진 자리만 쓴다. near=(x, y, r): 이 원 안에만(어려운 장면)
def add_people(scene, tr, rng, near=None):
    people = []

    def ok(p, gap=.7):
        # ↑ 어려운 장면 원 안인지, 다른 사람과 gap(m) 넘게 떨어졌는지
        return not (near and np.hypot(p[0] - near[0], p[1] - near[1]) > near[2]) and \
            all(np.hypot(p[0] - q['x'], p[1] - q['y']) >= gap for q in people)

    def person(p, yaw):
        return dict(x=float(p[0]), y=float(p[1]), yaw=float(yaw), h=float(rng.uniform(1.6, 1.85)),
                    shirt=rng.uniform(.05, .95, 3).tolist(), pants=rng.uniform(.05, .6, 3).tolist(),
                    skin=(np.array([.95, .78, .65]) * rng.uniform(.55, 1.0)).tolist())

    def hugging(s, side, edge):
        # ↑ [추가 2026-12-13 사용자] 실선 바로 밖에 길 방향으로 선 사람(다리 두 개가 좌우로 나란히). edge = 실선 바깥 가장자리 → 안쪽 다리 가장자리(m)
        #   다리가 하나라도 실선에 걸리거나 다른 도로에 가까우면 None
        h = tr.xy(s, 0.0)[1]
        yaw = h + rng.choice([0.0, np.pi]) + rng.uniform(-.3, .3)
        p, _ = tr.xy(s, side * (tr.lane_pitch + LINE_HALF + edge + LEG_R + LEG_Y))
        legs = p + LEG_Y * np.array([[-np.sin(yaw), np.cos(yaw)], [np.sin(yaw), -np.cos(yaw)]])
        if (np.abs(tr.project(legs)[1]) - LEG_R < tr.lane_pitch + LINE_HALF).any():
            return None
        return p, yaw

    for _ in range(200):
        if len(people) >= rng.integers(6, 13):
            break
        side = rng.choice([-1, 1])
        if rng.random() < .5:
            # [추가 2026-12-13 사용자] 절반은 실선 바로 밖(다리 가장자리 1~10cm). 실선 옆 사람을 인지부가 격자에 칠하고 실선과 헷갈리지 않게
            r = hugging(rng.uniform(0, tr.length), side, rng.uniform(.01, .10))
            if r and ok(r[0]):
                people.append(person(*r))
            continue
        p, h = tr.xy(rng.uniform(0, tr.length), side * (tr.lane_pitch + rng.uniform(.3, 2.0)))
        if abs(tr.project(p[None])[1][0]) < tr.lane_pitch + .25:
            continue
        if not ok(p):
            continue
        people.append(person(p, rng.uniform(-np.pi, np.pi)))
    # [추가 2026-12-13 사용자] 감독관 2~4명: 오른쪽 실선 밖(절반 1~10cm, 절반 10~90cm), 촬영 위치가 몰리는 정지선·장애물 앞 0~4m.
    #   대회 때 감독관이 차 오른쪽을 따라 걷는다. 붙은 경우·떨어진 경우 둘 다(사용자: 실제 거리 모름)
    marks = [t.s for t in tr.stops] + [o.s for o in tr.obstacles]
    for _ in range(int(rng.integers(2, 5)) if marks else 0):
        for _ in range(20):
            r = hugging(marks[rng.integers(len(marks))] - rng.uniform(0, 4), -1,
                        rng.uniform(.01, .10) if rng.random() < .5 else rng.uniform(.10, .90))
            if r and ok(r[0], .5):
                people.append(person(*r))
                break
    scene['people'] = people
    # [추가 2026-12-13 사용자] 실선 밖 기둥·말뚝 2~5개(좌우 모두, 절반은 실선 바로 밖 1~10cm). 대회장 기둥·가구처럼 실선 옆에 붙은
    #   물체도 인지부는 격자에 칠하고 판단부는 무시하게. 절반은 촬영 위치가 몰리는 정지선·장애물 앞 0~4m
    posts = []
    for _ in range(int(rng.integers(2, 6))):
        for _ in range(20):
            s = marks[rng.integers(len(marks))] - rng.uniform(0, 4) if marks and rng.random() < .5 else rng.uniform(0, tr.length)
            side, edge = rng.choice([-1, 1]), (rng.uniform(.01, .10) if rng.random() < .5 else rng.uniform(.10, 1.0))
            round_, r = bool(rng.random() < .5), float(rng.uniform(.04, .30))
            p, h = tr.xy(s, side * (tr.lane_pitch + LINE_HALF + edge + r * (1 if round_ else 1.42)))
            q = dict(x=float(p[0]), y=float(p[1]), yaw=float(h + rng.uniform(-.3, .3)), r=r, round=round_,
                     h=float(rng.uniform(.4, 2.5)), color=rng.uniform(.05, .95, 3).tolist())
            if (np.abs(tr.project(post_poly(q))[1]) > tr.lane_pitch + LINE_HALF).all() and ok(p, .4) and \
                    all(np.hypot(p[0] - o['x'], p[1] - o['y']) > .3 + o['r'] + r for o in posts):
                posts.append(q)
                break
    scene['posts'] = posts
    return scene


# ■ 역할: 기둥 하나의 바닥 모양(월드 다각형). 둥근 기둥은 12각형, 네모 기둥은 한 변 2r인 사각형. 정답(labels.py)과 배치 검사가 같이 쓴다.
def post_poly(q):
    if q['round']:
        a = np.arange(12) * np.pi / 6
        return np.c_[q['x'] + q['r'] * np.cos(a), q['y'] + q['r'] * np.sin(a)]
    c, s = np.cos(q['yaw']), np.sin(q['yaw'])
    loc = q['r'] * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    return np.c_[q['x'] + loc[:, 0] * c - loc[:, 1] * s, q['y'] + loc[:, 0] * s + loc[:, 1] * c]


LEG_R, LEG_Y, LINE_HALF = .065, .10, .025
# ↑ 사람 다리 반지름·몸 중심에서 다리까지(person_parts와 같은 값), 실선 반폭(m)


# ■ 역할: 사람 한 명의 치수(몸 기준): 다리 2개(원기둥)·몸통·팔·머리. 정답(labels.py)과 Gazebo 모델이 같은 값을 쓴다.
def person_parts(p):
    h = p['h']
    leg = .47 * h
    return dict(leg_r=.065, leg_len=leg, leg_y=.10, torso=(.22, .38, .30 * h), torso_z=leg + .15 * h,
                arm_r=.045, arm_len=.30 * h, arm_y=.24, head_r=.11, head_z=h - .11)
    # ↑ 시드·정지선 목록·장애물 목록을 묶어 장면으로 돌려준다.


# ■ 역할: 장면 번호별 트랙을 한 번만 만들어 두고 다시 쓴다(학습 때 사진마다 새로 만들면 한 장에 1초씩 걸렸다, 2026-12-12).
TRACKS = {}


TRACK_DIR = os.path.expanduser('~/.cache/cle53_tracks')
# ↑ [추가 2026-12-13] 어려운 맵 장면 트랙 저장 폴더(장면 하나 약 7초, 학습 시작 때 728장면이 25분 걸렸다)


def cached_track(scene):
    if scene['seed'] not in TRACKS:
        if 'hard' not in scene:
            TRACKS[scene['seed']] = scene_track(scene)
            # ↑ 공식 트랙 장면은 바로 만들어진다(저장 안 함)
        else:
            key = hashlib.sha1(json.dumps(scene, sort_keys=True).encode()).hexdigest()
            # ↑ 장면 내용 전체가 열쇠: 장면이나 생성 설정이 바뀌면 다른 파일이 되어 다시 만든다
            path = os.path.join(TRACK_DIR, f"{scene['seed']}_{key[:16]}.pkl")
            try:
                with open(path, 'rb') as f:
                    TRACKS[scene['seed']] = pickle.load(f)
            except (OSError, EOFError, pickle.UnpicklingError):
                TRACKS[scene['seed']] = tr = scene_track(scene)
                os.makedirs(TRACK_DIR, exist_ok=True)
                tmp = f'{path}.{os.getpid()}'
                with open(tmp, 'wb') as f:
                    pickle.dump(tr, f)
                os.replace(tmp, path)
                # ↑ 다 쓴 뒤 이름을 바꿔, 동시에 읽는 쪽이 반쯤 쓴 파일을 보지 않게
    return TRACKS[scene['seed']]


# ■ 역할: make_scene이 만든 장면 표를 다시 '트랙 지도' 객체로 되살린다.
#   정답 계산(labels.py)과 사진 위치 뽑기(capture.py)가 이 지도를 쓴다.
def scene_track(scene):
    # ↑ 장면 표 하나를 받는다.
    """장면 dict → Track"""
    if 'hard' in scene:                                                      # 어려운 맵 장면(mission1/hard_scene.py)
        from mission1.hard_scene import hard_track
        tr = hard_track(scene)
    else:
        tr, _ = build_official(f"scene_{scene['seed']}", official_center(), np.random.default_rng(0))
    # ↑ 장면을 만들 때와 같은 공식 트랙 지도를 다시 만든다. 난수 0은 정지선 세부값에만 쓰이고 아래서 덮어쓴다.
    # ↑ _는 쓰지 않는 반환값(at 함수)이다.
    tr.stops = [StopLine(t['s'], 'plain' if t['state'] == 'none' else 'light', t['zone_len'], t['crosswalk_len'])
    # ↑ 트랙의 정지선 목록을 장면에 저장된 정보로 갈아끼운다. 신호등 없음이면 'plain', 있으면 'light'.
                for t in scene['stops']]
                # ↑ 저장된 정지선마다 위치 s, 정차구역 길이, 횡단보도 길이를 넣어 정지선 객체를 만든다.
    tr.obstacles = [Obstacle(o['s'], o['lane'], np.array(o['poly']), o['kind']) for o in scene['obstacles']]
    # ↑ 저장된 장애물 정보(위치, 차로, 외곽 점, 종류)로 장애물 객체를 다시 만든다. np.array는 점 목록을 계산 가능한 배열로 되돌린다.
    return tr
    # ↑ 장애물과 정지선이 반영된 지도를 돌려준다.


# ---------- SDF ----------

# ■ 역할: Gazebo 모델 설명서(SDF, XML 글자)에 들어갈 '눈에 보이는 도형' 하나를 글자로 만든다.
#   도형 모양·색·위치·그림자 여부·스스로 빛나는지(glow)를 정한다.
def _visual(name, geom, color, pose='0 0 0 0 0 0', glow=False, shadow=True):
    # ↑ name=이름, geom=모양 XML, color=(R,G,B), pose='x y z 가로기울기 앞뒤기울기 방향', glow=발광 여부, shadow=그림자 여부.
    c = ' '.join(f'{v:.3f}' for v in color) + ' 1'
    # ↑ 색 숫자 3개를 소수 셋째 자리 글자로 이어 붙이고 끝에 1(완전 불투명)을 붙인다.
    emis = f'<emissive>{c}</emissive>' if glow else ''
    # ↑ glow가 True(불이 켜짐)면 스스로 빛나는 색(emissive) 설정 글자를 만들고, 아니면 빈 글자로 둔다.
    return (f'<visual name="{name}"><cast_shadows>{str(shadow).lower()}</cast_shadows><pose>{pose}</pose><geometry>{geom}</geometry>'
    # ↑ 도형 이름·그림자 여부·위치·모양을 담은 XML 글자의 앞부분을 만든다(문장은 다음 줄로 이어진다).
            f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>.3 .3 .3 1</specular>{emis}</material></visual>')
            # ↑ 재질: 주변광·확산광에 같은 색, 반사광 0.3(약한 광택, 임의로 정한 값), 발광색을 넣고 태그를 닫아 완성 글자를 돌려준다.


# ■ 역할: x·y·z 크기(m)의 상자 모양을 나타내는 XML 글자를 만든다.
def _box(x, y, z):
    # ↑ x, y, z는 상자의 가로·세로·높이(m).
    return f'<box><size>{x:.4f} {y:.4f} {z:.4f}</size></box>'
    # ↑ 소수 넷째 자리까지 쓴 크기로 상자 모양 XML 글자를 돌려준다.


# ■ 역할: 바닥 모양 점들(x, y)을 이어 높이 h(m)만큼 쌓아 올린 기둥 모양 XML 글자를 만든다.
def _poly(pts, h):
    # ↑ pts=(x, y) 점 목록, h=기둥 높이(m).
    return '<polyline>' + ''.join(f'<point>{x:.4f} {y:.4f}</point>' for x, y in pts) + f'<height>{h:.3f}</height></polyline>'
    # ↑ 점마다 point 태그를 이어 붙이고 끝에 높이를 넣어 polyline 글자를 돌려준다.


# ■ 역할: 도형들을 묶는 '링크'(부품 묶음) XML을 만든다. 링크에는 놓을 위치·방향(pose)이 붙는다.
def _link(name, pose, body):
    # ↑ name=링크 이름, pose=놓을 위치·방향 글자, body=안에 들어갈 도형 XML.
    return f'<link name="{name}"><pose>{pose}</pose>{body}</link>'
    # ↑ 위치 정보와 도형들을 link 태그로 감싼 글자를 돌려준다.


# ■ 역할: 옆에서 본 윤곽을 차 폭만큼 두껍게 세운 도형을 만든다. 과자 틀로 찍어 낸 옆모습을 세워 놓은 것과 같다.
def _side(name, pts, w, color):
    # ↑ name=이름, pts=(앞뒤 위치, 높이) 점들(m), w=두께(m), color=색.
    return _visual(name, _poly(pts, w), color, f'0 {w / 2:.3f} 0 1.5708 0 0')
    # ↑ 바닥에 눕혀 쌓은 기둥을 90°(1.5708) 세우고, 두께의 절반만큼 옆으로 밀어 가운데에 맞춘다.


# ■ 역할: 종류에 맞는 차 겉모습을 만든다(아래 몸통 + 위쪽 몸통·짐칸 + 유리창 + 지붕 + 앞뒤 등).
def _car(kind, loc, size, h, col):
    # ↑ kind=차 종류, loc=바닥 윤곽 점들, size=[길이, 폭], h=높이, col=차 색.
    c, dark = CARS[kind], (.06, .07, .09)
    # ↑ 위의 CARS 표에서 그 종류의 모양을 꺼내고, 유리창 색(거의 검정)을 정한다.
    real = lambda pts: np.array(pts) * [size[0], h]
    # ↑ 비율로 적힌 점들을 실제 크기(m)로 바꾸는 함수.
    vis = _visual('v', _poly(loc, h * c['base'] - .03), col, '0 0 0.03 0 0 0')
    # ↑ 아래 몸통: 바닥 윤곽 그대로, 바닥에서 3cm 띄워 base 높이까지 쌓는다.
    for k, pts in enumerate(c.get('body', [])):
        # ↑ 위쪽 몸통이나 짐칸이 있는 종류면 하나씩 꺼낸다(없으면 건너뜀).
        vis += _side(f'body{k}', real(pts), size[1] * .84, np.array(col) * (.8 + .2 * k))
        # ↑ 차 폭의 84% 두께로 세운다. 첫 번째 것(짐칸 등)은 색을 조금 어둡게 해서 구분한다.
    vis += _side('glass', real(c['glass']), size[1] * .86, dark)
    # ↑ 유리창을 차 폭의 86% 두께로 세운다. 위쪽 몸통(84%)보다 살짝 넓어 옆 창문으로 보인다.
    if 'body' not in c or kind == 'pickup':
        # ↑ 유리창 위에 지붕이 필요한 종류면 아래를 실행한다.
        (_, _), (x0, _), (x1, _), (_, _) = c['glass']
        # ↑ 유리창 윤곽의 점 4개 중 위쪽 두 점의 앞뒤 위치를 꺼낸다.
        vis += _side('roof', real([(x0, .95), (x0, 1.02), (x1, 1.02), (x1, .95)]), size[1] * .88, col)
        # ↑ 차 색의 얇은 지붕을 덮는다. 유리창과 같은 높이면 겹쳐서 얼룩져 보이므로 2% 더 높게 한다.
    for x, light, name in ((.5, (.95, .95, .85), 'head'), (-.5, (.6, .02, .02), 'tail')):
        # ↑ 앞등(흰색)과 뒷등(빨간색)을 차례로 처리한다.
        for side in (-1, 1):
            # ↑ 오른쪽(-1)과 왼쪽(+1).
            vis += _visual(f'{name}{side}', _box(.02, size[1] * .14, h * .08), light,
            # ↑ 작은 상자 모양의 등을 만든다. 빛나지는 않는다(켜진 신호등과 헷갈리지 않게).
                           f'{x * size[0]:.3f} {side * size[1] * .2:.3f} {h * c["base"] * .75:.3f} 0 0 0')
                           # ↑ 위치: 차 앞끝(또는 뒤끝), 가운데에서 좌우로 폭의 20%, 아래 몸통의 위쪽.
    return vis
    # ↑ 완성된 겉모습을 돌려준다.


# ■ 역할: 장애물 하나를 Gazebo 부품(충돌 모양 + 보이는 모양)으로 만든다.
#   상자·콘·드럼통은 단순 기둥, 자동차 종류는 우리 차 모형 또는 종류별 겉모습(_car)에 바퀴 4개를 단다.
#   외곽 점들을 '자기 몸 기준' 좌표로 돌려 놓고 중심 위치·방향만 링크에 준다.
def _obstacle(k, o):
    # ↑ k=장애물 번호(이름용), o=장애물 정보 표.
    poly, h, col = np.array(o['poly']), o['height'], o['color']
    # ↑ 표에서 외곽 점(계산 가능한 배열로), 높이(m), 색을 꺼낸다.
    n = len(poly) // 2
    # ↑ 꼭짓점 개수의 절반(// 는 소수 버리는 나눗셈). 외곽이 오른쪽 변·왼쪽 변 두 묶음이라 그 경계를 찾는 데 쓴다.
    rear, front = (poly[0] + poly[-1]) / 2, (poly[n - 1] + poly[n]) / 2      # 외곽은 오른쪽 뒤 → 앞, 왼쪽 앞 → 뒤 순서
    # ↑ 차 뒤끝 중앙(오른쪽 뒤·왼쪽 뒤 점의 가운데)과 앞끝 중앙(오른쪽 앞·왼쪽 앞 점의 가운데)을 구한다.
    mid, ax = (rear + front) / 2, front - rear
    # ↑ 차 중심 mid(앞뒤끝의 가운데)와 뒤에서 앞을 가리키는 화살표 ax(차의 방향)를 구한다.
    yaw = np.arctan2(ax[1], ax[0])
    # ↑ 화살표 ax가 향하는 방향각(라디안, 동쪽이 0이고 반시계가 +)을 구한다.
    c, s = np.cos(yaw), np.sin(yaw)
    # ↑ 그 각도의 코사인·사인 값. 아래 회전 계산에 쓴다.
    loc = (poly - mid) @ np.array([[c, -s], [s, c]])
    # ↑ 외곽 점들을 중심 기준으로 옮기고 -yaw만큼 돌려, 차가 정면(+x)을 보는 '자기 몸 기준' 좌표로 바꾼다.
    # ↑ (점들 × 2x2 회전표 = 모든 점을 한꺼번에 회전)
    size = np.ptp(loc, axis=0)
    # ↑ x방향·y방향 각각 (최댓값 - 최솟값)을 구해 장애물의 [길이, 폭](m)을 얻는다.
    hit = f'<collision name="c"><geometry>{_poly(loc, h)}</geometry></collision>'
    # ↑ 충돌 판정용 모양: 외곽을 높이 h 기둥으로 만든 충돌 설정(collision) 글자. 이름은 'c'.
    if o['kind'] in ('box', 'cone', 'barrel'):
        # ↑ 종류가 상자·콘·드럼통이면(자동차가 아닌 단순 물체) 아래를 실행한다.
        col = (1.0, .35, .05) if o['kind'] == 'cone' else col
        # ↑ 콘이면 주황색 (1.0, 0.35, 0.05)로 바꾸고, 아니면 장면에 저장된 색을 그대로 쓴다.
        vis = _visual('v', _poly(loc, h), col)
        # ↑ 외곽 모양 그대로 높이 h의 기둥을 눈에 보이는 도형으로 만든다.
        if o['kind'] == 'cone':                                              # 흰 띠
            # ↑ 콘이면 흰 띠를 추가한다.
            vis += _visual('w', _poly(loc * 1.02, h * .2), (.9, .9, .9), f'0 0 {h * .5:.3f} 0 0 0')
            # ↑ 흰색 얇은 기둥(외곽을 1.02배로 키움, 높이는 h의 20%)을 높이 h/2 지점에 얹어 흰 띠를 만든다. 1.02는 임의로 정한 값.
    elif o['mesh']:
        # ↑ 상자류가 아니고 mesh 옵션이 켜졌으면(자동차 종류의 절반) 아래를 실행한다.
        # 우리 차 껍데기(원본 x -0.18~0.81, 폭 0.50, 높이 0.29)를 장애물 크기에 맞춤
        sc = [size[0] / .99, size[1] / .50, h / .292]
        # ↑ 3D 차체 모형을 장애물 크기에 맞출 배율 [길이, 폭, 높이] = 목표 크기 ÷ 원본 크기(0.99, 0.50, 0.292m).
        vis = _visual('v', f'<mesh><uri>model://cle53/cle53_body.stl</uri><scale>{sc[0]:.3f} {sc[1]:.3f} {sc[2]:.3f}</scale></mesh>',
        # ↑ 차체 3D 파일(cle53_body.stl)을 위 배율로 늘린 도형을 만든다. 이 줄은 모양 부분이다.
                      col, f'{-.315 * sc[0]:.3f} 0 0 0 0 0')
                      # ↑ 색을 입히고, 모형 중심이 장애물 중심에 오도록 x로 -0.315×배율만큼 옮긴다(원본 x범위 -0.18~0.81의 가운데가 0.315).
    else:
        # ↑ 그 밖의 경우(나머지 70%)는 종류에 맞는 생김새로 만든다.
        vis = _car(o['kind'], loc, size, h, col)
        # ↑ 위에 있는 _car 함수에 맡긴다.
    if o['kind'] not in ('box', 'cone', 'barrel'):
        # ↑ 자동차 종류(상자·콘·드럼통이 아님)라면 바퀴를 달기 위해 아래를 실행한다.
        for i, (fx, fy) in enumerate([(a, b) for a in (-.32, .32) for b in (-1, 1)]):
            # ↑ 바퀴 위치 4곳: 앞뒤(길이의 -0.32배, +0.32배)와 좌우(-1, +1) 조합을 하나씩 꺼낸다.
            vis += _visual(f'wheel{i}', '<cylinder><radius>.07</radius><length>.04</length></cylinder>', (.03, .03, .03),
            # ↑ 바퀴 도형: 반지름 7cm, 두께 4cm의 원통, 거의 검은색. 이름은 wheel0~3.
                           f'{fx * size[0]:.3f} {fy * (size[1] / 2 - .01):.3f} .07 1.5708 0 0')
                           # ↑ 위치: 길이의 ±32% 지점, 좌우는 폭 절반보다 1cm 안쪽, 높이 7cm. 1.5708(=90°)은 원통을 눕혀 바퀴처럼 세운다.
    return _link(f'obs{k}', f'{mid[0]:.4f} {mid[1]:.4f} 0 0 0 {yaw:.4f}', hit + vis)
    # ↑ 장애물 중심 위치와 방향(yaw)을 가진 링크에 충돌 설정과 보이는 모양을 담아 돌려준다.


# ■ 역할: 신호등 구조물 하나를 Gazebo 부품으로 만든다(기둥 2개, 가로대, 등 상자, 빨강·노랑·초록 등).
#   장면의 신호 상태와 같은 색의 등만 밝게 켠다.
def _gantry(n, t):
    """신호등: 트러스 기둥 2개 + 트러스 가로대 + 상자 + 등 3개(원통 챙). 등은 다가오는 차 쪽(-x)을 본다
    [바꿈 2026-12-13 사용자: 실 대회 신호등과 비슷하게] 주최측 사진(~/cle53_data/real_light): 기둥·가로대는 은색 알루미늄 트러스
    (가는 관 두 줄 + 지그재그 대각선), 가로대는 상자 높이로 상자 뒤를 지남, 등마다 앞으로 튀어나온 원통 챙.
    전에는 회색 각진 상자 기둥·가로대와 판 챙이었다. 모양만(시각), 위치·크기·등 자리(정답 labels)는 그대로"""
    z, k = t['z'], t.get('size', 1.0)
    silver, R, W = (.80, .80, .83), .012, .10                 # 트러스 관 색·반지름(m), 트러스 폭(두 관 사이, m). 사진 눈대중(실측 아님)
    b, ytop = '', z + .06 * k

    def tube(name, p0, p1, x=.08):
        """y-z 평면의 관 하나((y, z) 두 점 사이, 차에서 볼 때 보이는 면). x = 상자 뒤 거리"""
        dy, dz = p1[0] - p0[0], p1[1] - p0[1]
        L = float(np.hypot(dy, dz))
        return _visual(name, f'<cylinder><radius>{R}</radius><length>{L:.4f}</length></cylinder>', silver,
                       f'{x} {(p0[0] + p1[0]) / 2:.4f} {(p0[1] + p1[1]) / 2:.4f} {np.arctan2(-dy, dz):.4f} 0 0')

    for i, yc in enumerate((-1.15, 1.15)):                    # 기둥: 세로 관 두 줄(차에서 볼 때 폭 W) + 지그재그
        ya, yb = yc - W / 2, yc + W / 2
        b += tube(f'post{i}a', (ya, 0), (ya, ytop)) + tube(f'post{i}b', (yb, 0), (yb, ytop))
        zs = np.linspace(0, ytop, max(2, int(ytop / W) + 1))
        for j in range(len(zs) - 1):
            b += tube(f'post{i}d{j}', (ya, zs[j]) if j % 2 == 0 else (yb, zs[j]), (yb, zs[j + 1]) if j % 2 == 0 else (ya, zs[j + 1]))
    za, zb = z - W / 2, z + W / 2                              # 가로대: 상자 높이 위아래 관 두 줄 + 지그재그
    b += tube('bar_a', (-1.15, za), (1.15, za)) + tube('bar_b', (-1.15, zb), (1.15, zb))
    ys = np.linspace(-1.15, 1.15, int(2.3 / W) + 1)
    for j in range(len(ys) - 1):
        b += tube(f'bar_d{j}', (ys[j], za if j % 2 == 0 else zb), (ys[j + 1], zb if j % 2 == 0 else za))
    b += _visual('housing', _box(.1, .36 * k, .12 * k), (.05, .05, .05), f'0 0 {z:.3f} 0 0 0')
    for i, name in enumerate(('red', 'yellow', 'green')):
        on = name == t['state']
        y = lamp_y(name, t)
        b += _visual(f'lamp_{name}', f'<cylinder><radius>{.052 * k:.4f}</radius><length>.005</length></cylinder>',
                     np.array(LAMP[name]) * (1 if on else .15), f'-.051 {y} {z:.3f} 0 1.5708 0', glow=on)
        # [수정 2026-12-13] 주최측 사진에서 등이 상자 높이를 거의 꽉 채운다 → 반지름 4 → 5.2cm(상자 높이의 87%)
        rh, n_seg = .056 * k, 10                               # 원통 챙: 얇은 판 10조각을 등 둘레에 둥글게(Gazebo 기본 도형에 관이 없어서)
        for q in range(n_seg):
            th = 2 * np.pi * q / n_seg
            b += _visual(f'hood_{name}{q}', _box(.04 * k, 2 * np.pi * rh / n_seg * 1.1, .004), (.03, .03, .03),
                         f'{-.051 - .02 * k:.4f} {y + rh * np.cos(th):.4f} {z + rh * np.sin(th):.4f} {th + np.pi / 2:.4f} 0 0')
    return _link(f'light{n}', f"{t['x']:.4f} {t['y']:.4f} 0 0 0 {t['yaw']:.4f}", b)
    # ↑ 신호등의 월드 위치·방향에 위 부품들을 담은 링크를 돌려준다.


# ■ 역할: 신호등 안에서 각 색 등의 좌우 위치(m)를 돌려준다. 정답 계산(labels.py)도 이 함수를 같이 쓴다.
def lamp_size(seed, i):
    """신호등 크기 배율 1.0~2.15. 주최측 사진 역산(2026-12-13): 실물 등 간격 약 0.235m = 시뮬(0.11m)의 약 2.14배.
    따로 뽑는 난수라 같은 시드의 다른 장면 값(장애물·신호 상태 등)은 바뀌지 않는다"""
    return float(np.random.default_rng([seed, 31, i]).uniform(1.0, 2.15))


def lamp_y(name, t):
    # ↑ name=등 색 이름, t=신호등 정보 표(flip=좌우 뒤집기, size=크기 배율).
    """등의 좌우 위치(차에서 볼 때 왼쪽 +). flip=False면 왼쪽부터 빨·노·초"""
    y = {'red': .11, 'yellow': 0.0, 'green': -.11}[name] * t.get('size', 1.0)
    # ↑ 색 이름으로 기본 좌우 위치(m)를 찾는다: 빨강 +0.11(왼쪽), 노랑 0, 초록 -0.11(오른쪽). 이름→값 표(dict)에서 찾는다.
    return -y if t['flip'] else y
    # ↑ flip이 True면 부호를 바꿔 좌우를 뒤집어 돌려주고, 아니면 그대로 돌려준다.


# ■ 역할: 장면 표 전체를 Gazebo에 한 번에 올릴 수 있는 SDF 글자로 만든다.
#   장애물, 신호등, 바닥에 그려져 있지 않은 정지선(흰 선)을 모두 한 모델로 묶는다.
def scene_sdf(scene, name='scene'):
    # ↑ scene=장면 표, name=모델 이름.
    tr = scene_track(scene)
    # ↑ 장면 표로 트랙 지도를 만든다(정지선의 월드 위치 계산용).
    body = ''.join(_obstacle(k, o) for k, o in enumerate(scene['obstacles']))
    # ↑ 모든 장애물을 부품 XML로 만들어 하나의 글자로 이어 붙인다. k는 장애물 번호.
    for k, t in enumerate(scene['stops']):
        # ↑ 정지선(신호등)을 번호 k와 함께 하나씩 꺼낸다.
        if t['state'] != 'none':
            # ↑ 신호등이 있는 정지선이면(상태가 'none'이 아니면) 아래를 실행한다.
            body += _gantry(k, t)
            # ↑ 신호등 구조물을 추가한다.
        if not t['painted']:                                                 # 바닥에 흰 선을 새로 그림
            # ↑ 바닥 그림에 없는 정지선이면 아래를 실행한다.
            p, h = tr.xy(t['s'])
            # ↑ 그 정지선의 중앙선 위 월드 좌표 p와 도로 방향 h를 구한다.
            body += _link(f'line{k}', f'{p[0]:.4f} {p[1]:.4f} 0.002 0 0 {h:.4f}',
            # ↑ 흰 선 링크를 추가한다: 위치는 p, 높이 2mm(바닥에 묻히지 않게), 방향은 도로 방향 h.
                          _visual('v', _box(.06, 2 * tr.lane_pitch, .002), (.95, .95, .95), shadow=False))
                          # ↑ 선 모양: 진행 방향 6cm × 두 차로 폭(2×차로 간격) × 두께 2mm, 거의 흰색, 그림자 없음.
    for k, p in enumerate(scene.get('people', [])):
        body += _person(k, p)
    for k, q in enumerate(scene.get('posts', [])):                           # 실선 밖 기둥(2026-12-13)
        g = f"<cylinder><radius>{q['r']:.3f}</radius><length>{q['h']:.3f}</length></cylinder>" if q['round'] else _box(2 * q['r'], 2 * q['r'], q['h'])
        pose = f"0 0 {q['h'] / 2:.3f} 0 0 0"
        body += _link(f'post{k}', f"{q['x']:.4f} {q['y']:.4f} 0 0 0 {q['yaw']:.4f}",
                      f'<collision name="c"><pose>{pose}</pose><geometry>{g}</geometry></collision>' + _visual('v', g, q['color'], pose))
    return f'<sdf version="1.6"><model name="{name}"><static>true</static>{body}</model></sdf>'


# ■ 역할: 사람 한 명(라이다가 맞도록 다리·몸통에 충돌 모양).
def _person(k, p):
    d = person_parts(p)
    cyl = lambda r, l: f'<cylinder><radius>{r:.3f}</radius><length>{l:.3f}</length></cylinder>'
    b = ''
    for i, y in enumerate((-d['leg_y'], d['leg_y'])):
        pose = f"0 {y:.3f} {d['leg_len'] / 2:.3f} 0 0 0"
        b += f'<collision name="leg{i}"><pose>{pose}</pose><geometry>{cyl(d["leg_r"], d["leg_len"])}</geometry></collision>'
        b += _visual(f'leg{i}', cyl(d['leg_r'], d['leg_len']), p['pants'], pose)
        b += _visual(f'arm{i}', cyl(d['arm_r'], d['arm_len']), p['shirt'],
                     f"0 {np.sign(y) * d['arm_y']:.3f} {d['torso_z'] + d['torso'][2] / 2 - d['arm_len'] / 2:.3f} 0 0 0")
    tpose = f"0 0 {d['torso_z']:.3f} 0 0 0"
    b += f'<collision name="torso"><pose>{tpose}</pose><geometry>{_box(*d["torso"])}</geometry></collision>'
    b += _visual('torso', _box(*d['torso']), p['shirt'], tpose)
    b += _visual('head', f"<sphere><radius>{d['head_r']:.3f}</radius></sphere>", p['skin'], f"0 0 {d['head_z']:.3f} 0 0 0")
    return _link(f'person{k}', f"{p['x']:.4f} {p['y']:.4f} 0 0 0 {p['yaw']:.4f}", b)
    # ↑ 모든 부품을 고정물(static)인 model 태그로 감싼 SDF 글자를 돌려준다. SDF는 Gazebo가 읽는 설명서 형식이다.


# ■ 역할: [추가 2026-12-13] Gazebo 합친 시험용 월드: 월드의 옛 신호등(tl_*: 작음·챙 없음, 그물이 본 적 없는 모양)을 지우고
#   학습 사진과 같은 신호등(_gantry)을 같은 자리에 놓는다. 크기는 주최측 사진 역산값(2.14배), 상태는 고정(심판 gz_judge도 신호 없음으로 봄).
#   옛 신호등으로는 초록을 빨강으로 읽었다(docs/mission1/추적/인지_신호_gazebo)
def test_world(xml, state='green', size=2.14):
    import re
    xml = re.sub(r'<model name="tl_.*?</model>', '', xml, flags=re.S)
    t = dict(x=-1.85, y=6.07, z=0.85, yaw=np.pi, flip=False, state=state, size=size)   # 월드 tl_housing 자리, 차에서 볼 때 빨강이 왼쪽(주최측 사진과 같음)
    return xml.replace('</world>', f'<model name="test_light"><static>true</static>{_gantry(0, t)}</model></world>')
