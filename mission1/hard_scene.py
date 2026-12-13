"""인지부 학습용 어려운 맵 장면: 어려운 맵(maps.trackgen.make_track(seed, hard=True))에서 90도 꺾임·연속 S자가 있는
구간을 골라 월드 원점으로 옮기고, 그 모양대로 바닥 그림(차선 텍스처)을 그려 Gazebo에 깐다.
- 장면 dict는 make_scene과 같은 모양에 hard(맵 시드), shift(원점으로 옮긴 양)가 더 붙는다. scene_track이 이것을 보고 모양을 되살린다.
- 바닥 그림의 색은 실제 바닥(race_track_real)에서 재고, 얼룩 세기도 실제 안쪽 매트에서 잰 범위로 맞춘다.
- 촬영은 가운데 ±POSE_BOX m 안에서만 한다(바닥 그림 FLOOR m 정사각형, 장애물 격자가 앞 3.5m까지 보므로 여유)."""
import os

import cv2
import numpy as np

from maps.track import Track
from maps.trackgen import CFG as TRACK_CFG, make_track
from mission1.scene import lamp_size

FLOOR = 20.0           # 바닥 그림 한 변(m). 원점 중심
PPM = 160              # 1m당 픽셀(실제 그림은 230. 카메라가 보는 1~4m 거리에서는 160이면 충분하고 그리는 시간이 절반)
POSE_BOX = 6.0         # 촬영 위치 |x|, |y| 한계
KEEP = 9.0            # 이 거리 밖의 장애물·신호등은 장면에서 뺀다(바닥 그림 ±10m 안, 벽에 걸리지 않게)
REAL = os.path.join(os.path.dirname(__file__), '..', 'src/simulation_pkg/models/race_track_real/materials/textures/track_real.jpg')
# 실제 바닥 그림에서 잰 색(BGR). 아래 real_colors()로 잰 값을 고정해 둠(매번 큰 그림을 읽지 않으려고)
COLOR = None
DASH, GAP = 0.60, 0.43                 # 가운데 점선 칠한 길이·빈 길이(m) [실제 바닥 그림을 눈으로 잰 근사값]


# ■ 역할: 실제 바닥 그림에서 도로·안쪽 매트·풀밭·흰 선 색과, 안쪽 매트의 주름 그림자(밝기 비율)를 잰다.
def real_colors():
    global COLOR
    if COLOR is None:
        im = cv2.imread(REAL).astype(np.float32)
        h, w = im.shape[:2]
        pick = lambda x, y, r=40: np.median(im[int(y * h) - r:int(y * h) + r, int(x * w) - r:int(x * w) + r].reshape(-1, 3), 0)
        # 위치는 실제 그림(가로 3543 × 세로 2655)에서 고름: 왼쪽 도로, 가운데 위쪽 안쪽 매트, 왼쪽 위 풀밭 귀퉁이
        road, infield, grass = pick(.10, .55), pick(.45, .28), pick(.03, .06)
        white = np.percentile(im.reshape(-1, 3), 99.7, 0)
        # 주름 세기 범위만 쓴다: 안쪽 매트 가운데(선이 없는 곳)의 밝기 / 크게 흐린 밝기
        crop = cv2.cvtColor(im[int(.32 * h):int(.48 * h), int(.20 * w):int(.42 * w)], cv2.COLOR_BGR2GRAY)
        crop = cv2.medianBlur(crop.astype(np.uint8), 21).astype(np.float32)
        shade = cv2.GaussianBlur(crop, (0, 0), 2) / np.maximum(cv2.GaussianBlur(crop, (0, 0), 60), 1)
        COLOR = dict(road=road, infield=infield, grass=grass, white=white, shade=np.clip(shade, .85, 1.15))
    return COLOR


# ■ 역할: 어려운 맵에서 장면 구간의 중심(s)을 고른다. 연속 S자(가까이에 왼쪽·오른쪽 꺾임이 다 있는 곳)나 90도 꺾임을 우선.
def pick_center(tr, rng):
    k = tr.curv
    n = int(6.0 / tr.ds)                                    # 앞뒤 6m 안
    left = np.convolve(k > .2, np.ones(2 * n + 1), 'same') > 0
    right = np.convolve(k < -.2, np.ones(2 * n + 1), 'same') > 0
    s_curve, corner = np.flatnonzero(left & right), np.flatnonzero(np.abs(k) > .3)
    pool = s_curve if len(s_curve) and rng.random() < .7 else (corner if len(corner) else np.arange(len(k)))
    return float(pool[rng.integers(len(pool))] * tr.ds)


# ■ 역할: 어려운 맵 장면 하나를 만든다(시드 하나 = 장면 하나). make_scene과 같은 모양의 dict.
def make_hard_scene(seed):
    rng = np.random.default_rng([seed, 17])
    tr0 = make_track(seed, hard=True)
    # 촬영 위치를 뽑으려면 정지선·장애물이 하나씩은 촬영 범위 근처에 있어야 한다 → 그런 중심을 고른다
    for _ in range(200):
        shift = tr0.xy(pick_center(tr0, rng))[0]
        # 아래에서 남기는 기준과 같게: 신호등은 정지선보다 최대 2m 뒤라 정지선이 KEEP-2 안, 장애물은 모든 꼭짓점이 KEEP 안
        #   (기준이 달라 정지선이 하나도 안 남은 장면이 생겼다: 시드 1002)
        if (any(np.abs(tr0.xy(t.s)[0] - shift).max() < KEEP - 2 for t in tr0.stops)
                and any(np.abs(o.poly - shift).max() < KEEP for o in tr0.obstacles)):
            break
    else:
        raise RuntimeError(f'시드 {seed}: 정지선·장애물이 함께 있는 구간이 없음')
    tr = shifted(tr0, shift)
    stops = []
    for i, st in enumerate(tr0.stops):
        p, h = tr.xy(st.s + rng.uniform(1.2, 2.0), 0.0)
        if np.abs(p).max() > KEEP:
            continue
        state = str(rng.choice(['red', 'green', 'yellow', 'none'], p=[.3, .3, .1, .3]))
        stops.append(dict(s=float(st.s), painted=False, state=state, zone_len=st.zone_len, crosswalk_len=st.crosswalk_len,
                          x=float(p[0]), y=float(p[1]), z=float(rng.uniform(.70, 1.05)), yaw=float(h), flip=bool(rng.random() < .5),
                          size=lamp_size(seed, i)))
    obstacles = [dict(s=o.s, lane=o.lane, kind=o.kind, poly=(o.poly - shift).tolist(), height=float(rng.uniform(.30, .50)),
                      color=rng.uniform(.03, .9, 3).tolist(), mesh=bool(rng.random() < .3))
                 for o in tr0.obstacles if np.abs(o.poly - shift).max() < KEEP]
    return dict(seed=seed, hard=seed, shift=[float(shift[0]), float(shift[1])], stops=stops, obstacles=obstacles)


# ■ 역할: 트랙 모양을 그대로 평행이동한다(shift 지점이 원점으로).
def shifted(tr0, shift):
    return Track(f'hard_{tr0.name}', tr0.center - shift, tr0.length, tr0.lane_pitch, tr0.start_s, tr0.end_s, tr0.home_lane)


# ■ 역할: 장면 dict의 어려운 맵 모양을 되살린다(scene_track이 부른다).
def hard_track(scene):
    return shifted(make_track(scene['hard'], variant=scene.get('variant', 'hard')), np.array(scene['shift']))   # variant: [추가 2026-12-14] gz_hard 구간(redwait·bigobs 맵도)


# ■ 역할: 장면 바닥 그림을 그린다(FLOOR m 정사각형, 원점 중심, 위가 +y). BGR uint8.
def render_floor(scene):
    c = real_colors()
    tr = hard_track(scene)
    rng = np.random.default_rng([scene['seed'], 23])
    n = int(FLOOR * PPM)
    lw, pitch = TRACK_CFG['road']['line_width'], tr.lane_pitch
    # 중앙선 촘촘한 점 → 픽셀마다 가장 가까운 점으로 (s, d) 계산
    from scipy.spatial import cKDTree
    tree = cKDTree(tr.center)
    img = np.empty((n, n, 3), np.float32)
    xs = (np.arange(n) + .5) / PPM - FLOOR / 2
    for r0 in range(0, n, 256):                              # 메모리를 아끼려고 줄 묶음씩
        ys = FLOOR / 2 - (np.arange(r0, min(r0 + 256, n)) + .5) / PPM
        X, Y = np.meshgrid(xs, ys)
        p = np.c_[X.ravel(), Y.ravel()]
        _, i = tree.query(p)
        q = p - tr.center[i]
        d = (q * tr.nor[i]).sum(1)
        s = i * tr.ds + (q * tr.tan[i]).sum(1)
        col = np.where((d > pitch)[:, None], c['infield'], c['grass'])
        col = np.where((np.abs(d) <= pitch)[:, None], c['road'], col)
        line = (np.abs(np.abs(d) - pitch) < lw / 2) | ((np.abs(d) < lw / 2) & (s % (DASH + GAP) < DASH))
        # 신호등 정지선 뒤 횡단보도(진행 방향과 나란한 흰 막대)
        for t in scene['stops']:
            if t['state'] == 'none':
                continue
            ds_ = (s - t['s'] + tr.length / 2) % tr.length - tr.length / 2
            zebra = (ds_ > .15) & (ds_ < t['crosswalk_len'] - .1) & (np.abs(d) < pitch - .08) & ((d + pitch) % .24 < .12)
            line |= zebra
        col = np.where(line[:, None], c['white'], col)
        img[r0:r0 + len(ys)] = col.reshape(len(ys), n, 3)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)                 # 선 가장자리를 실제 그림처럼 살짝 부드럽게
    # 매트 얼룩·주름 그림자: 흐린 무작위 밝기(큰 얼룩 + 가는 결). 실제 주름 조각을 이어 붙이면 같은 무늬가 반복돼서 씀
    #   세기는 실제 매트에서 잰 범위(c['shade'] 0.93~1.07)와 맞춤
    m = n // 8
    big = cv2.GaussianBlur(rng.normal(0, 1, (m, m)).astype(np.float32), (0, 0), m / 40)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (m, m)).astype(np.float32), (0, 0), 1.5)
    sh = big / (big.std() + 1e-6) * .025 + fine / (fine.std() + 1e-6) * .008
    sh = cv2.resize(sh, (n, n), interpolation=cv2.INTER_CUBIC)
    img *= np.clip(1 + sh, c['shade'].min(), c['shade'].max())[..., None]
    img += rng.normal(0, 1.5, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


# ■ 역할: 바닥 그림을 파일로 쓰고, 그 그림을 입힌 Gazebo 바닥 모델(SDF 글자)을 돌려준다.
#   재질 이름·파일 이름을 장면마다 다르게 해서 Gazebo가 앞 장면 그림을 다시 쓰지 않게 한다.
def floor_sdf(scene, folder):
    d = os.path.abspath(os.path.join(folder, f'floor_{scene["seed"]}'))
    os.makedirs(os.path.join(d, 'scripts'), exist_ok=True)
    os.makedirs(os.path.join(d, 'textures'), exist_ok=True)
    tex, mat = f'hard_floor_{scene["seed"]}.jpg', f'HardFloor{scene["seed"]}'
    if not os.path.exists(os.path.join(d, 'textures', tex)):
        cv2.imwrite(os.path.join(d, 'textures', tex), render_floor(scene), [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(d, 'scripts', f'{mat}.material'), 'w') as f:
        # 재질 값은 race_track_real.material과 같게
        f.write(f'material {mat}\n{{\n  receive_shadows on\n  technique\n  {{\n    pass\n    {{\n'
                f'      ambient 0.666 0.666 0.666 1.0\n      diffuse 1.11 1.11 1.11 1.0\n      specular 0.15 0.15 0.15 1.0 10\n'
                f'      texture_unit\n      {{\n        texture {tex}\n        filtering anisotropic\n        max_anisotropy 16\n      }}\n'
                f'    }}\n  }}\n}}\n')
    plane = f'<plane><normal>0 0 1</normal><size>{FLOOR} {FLOOR}</size></plane>'
    # 높이 1.2mm: 공식 바닥(0) 위, 장면이 그리는 정지선 상자(윗면 3mm) 아래. 3mm로 두었더니 정지선을 덮었다
    return (f'<sdf version="1.6"><model name="floor_{scene["seed"]}"><static>true</static><pose>0 0 0.0012 0 0 0</pose>'
            f'<link name="link"><collision name="c"><geometry>{plane}</geometry></collision>'
            f'<visual name="v"><cast_shadows>false</cast_shadows><geometry>{plane}</geometry>'
            f'<material><script><uri>file://{d}/scripts</uri><uri>file://{d}/textures</uri><name>{mat}</name></script></material>'
            f'</visual></link></model></sdf>')


# 로비 월드에서 바닥 그림(±10m) 위에 놓인 가구·월드 신호등. 라이다에 잡히는데 정답(장면)에는 없으니 어려운 장면 촬영 전에 지운다
LOBBY_INSIDE = ([f'ottoman_{i}' for i in range(23)] + [f'stool_{i}_{p}' for i in range(6) for p in ('seat', 'post')]
                + ['high_table_top', 'high_table_leg0', 'high_table_leg1', 'high_table_leg2']
                + ['tl_post_l', 'tl_post_r', 'tl_bar', 'tl_housing', 'tl_lamp_red', 'tl_lamp_yellow', 'tl_lamp_green'])


# ■ 역할: 촬영 위치가 바닥 그림 가운데(±POSE_BOX m) 안인지.
def in_box(st):
    return abs(st.x) < POSE_BOX and abs(st.y) < POSE_BOX
