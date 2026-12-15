"""인지부 학습 사진 촬영: Gazebo에서 차를 순간이동시키며 카메라·라이다·초음파를 저장한다(주행하지 않으므로 슬립과 무관).
사용(저장소 루트, ROS 환경): timeout 600 python3 -m mission1.capture <저장 폴더> [장면 수=10] [장면당 장수=10] [첫 시드=0] [월드=track_real_noon] [--hard] [--people] [--focus=curve|occl|light] [--spots=<gz_failures 폴더>(장면 수는 무시, 월드가 같은 실패 장면마다)]
저장: img/*.png(밝기 보정 전 원본), samples.jsonl(한 줄 = 사진 한 장), scenes.jsonl(장면). 정답은 labels.py가 나중에 계산"""
import json
# ↑ 촬영 기록을 JSON(글자로 된 표) 형식으로 저장하는 데 쓴다.
import os
# ↑ 폴더·파일 경로를 다루고 파일이 있는지 확인하는 데 쓴다.
import random
# ↑ 파이썬 기본 난수 도구. 햇빛 설정 함수(random_sun)가 이 방식을 요구해서 쓴다.
import signal
# ↑ 프로그램 종료 신호를 다룬다(종료 요청 처리, Gazebo 강제 종료).
import struct
# ↑ 컴퓨터가 쓰는 0과 1 덩어리에서 숫자를 꺼낸다. 초음파 값을 직접 읽을 때 쓴다.
import subprocess
# ↑ 다른 프로그램(Gazebo, gz 명령)을 실행한다.
import sys
# ↑ 실행할 때 함께 적은 값(명령줄 인자) 읽기와 프로그램 종료에 쓴다.
import tempfile
# ↑ 임시 파일(고친 월드 파일)을 만든다.
import time
# ↑ 시간을 잰다.

import cv2
# ↑ OpenCV: 사진을 PNG 파일로 저장한다.
import numpy as np
# ↑ 수학 도구 numpy를 np라는 짧은 이름으로 가져온다.
import rclpy
# ↑ ROS 2(로봇 프로그램끼리 메시지를 주고받는 체계)의 파이썬 도구.
from gazebo_msgs.srv import DeleteEntity, SetEntityState, SpawnEntity
# ↑ Gazebo에 부탁하는 요청서 3가지: 물체 지우기, 물체 옮기기(순간이동), 물체 만들기.
from nav_msgs.msg import Odometry
# ↑ 차의 위치·방향을 담는 메시지 양식.
from rclpy.node import Node
# ↑ ROS 프로그램의 기본 단위인 노드. 아래 Capture가 이것을 물려받는다.
from rclpy.qos import qos_profile_sensor_data
# ↑ 센서 데이터를 받을 때 쓰는 수신 설정.
from sensor_msgs.msg import Image, LaserScan, Range
# ↑ 메시지 양식: 카메라 사진(Image), 라이다 거리표(LaserScan), 초음파 거리(Range).

from common.config import ROOT
# ↑ 프로젝트 맨 위 폴더의 경로.
from common.interfaces import VehicleState
# ↑ 차 상태(x, y, 방향각)를 담는 양식.
from mission1.judge import clearance
# ↑ 차와 장애물 사이 거리를 재는 함수. 겹치면 0이 나온다.
from mission1.hard_scene import LOBBY_INSIDE, floor_sdf, in_box, make_hard_scene
from mission1.labels import label
from mission1.scene import add_people, make_scene, scene_sdf, scene_track
# ↑ 장면 만들기, 장면을 Gazebo 설명서(SDF)로 바꾸기, 장면에서 지도 만들기 함수.

sys.path.insert(0, os.path.join(ROOT, 'scripts/cle53_expert'))
# ↑ 파이썬이 파일을 찾는 폴더 목록에 scripts/cle53_expert를 더한다. 바로 아래 set_light를 가져오기 위해서다.
import set_light  # noqa: E402
from set_light import light_msg, random_sun, set_patch, sun  # noqa: E402
FOCUS = None                                                                 # 촬영 위치 몰기(main에서 --focus=로 정함)
import socket  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
# ↑ socket: Gazebo 포트가 이미 쓰이는지 확인. ProcessPoolExecutor: 바닥 그림을 여러 코어에서 미리 그리기(2026-12-13 추가)


# ■ 역할: 시드 하나의 어려운 맵 바닥 그림을 미리 그려 out/floor_<시드>/textures에 저장한다(다른 프로세스에서 실행).
#   floor_sdf는 그림 파일이 이미 있으면 다시 그리지 않으므로, 촬영 본체가 나중에 부를 때 바로 끝난다.
#   사람(add_people)은 그림에 안 들어가므로 사람 없이 만든 장면으로 그려도 같은 그림이다.
def prerender_floor(seed, out):
    floor_sdf(make_hard_scene(seed), out)


# ■ 역할: 촬영 위치의 차가 사람·기둥과 5cm 넘게 떨어졌는지. sample_pose는 장애물만 피한다.
#   [추가 2026-12-13] 사람·기둥이 실선 바로 옆에 놓이면서(4daa167) 차가 사람과 겹친 자리로 순간이동하면 물리가 차를 밀어내
#   '이동 확인 대기 20초 초과'로 묶음이 끊겼다(시드 8547, 차 중심~사람 0.37m). 사람은 팔까지 반경 0.3m(scene._person: 팔 0.24+0.045)
def clear_of_people(st, scene):
    objs = [(p['x'], p['y'], .3) for p in scene.get('people', [])] + [(q['x'], q['y'], q['r']) for q in scene.get('posts', [])]
    return all(clearance(st, np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]])) > .05 for x, y, r in objs)
# ↑ 햇빛 메시지 만들기, 햇빛 무작위로 뽑기, 바닥 햇빛 조각 놓기 함수.

PKG = os.path.join(ROOT, 'src/simulation_pkg')
# ↑ 시뮬레이션 패키지 폴더 경로(월드·모델 파일이 있다).
US = ('front_center', 'left', 'right', 'rear_center', 'rear_left', 'rear_right')   # common 설정의 초음파 순서와 같음
# ↑ 초음파 센서 6개의 이름(앞, 왼쪽, 오른쪽, 뒤, 뒤 왼쪽, 뒤 오른쪽).
US_FLOOR = '<min_angle>-0.1309</min_angle><max_angle>0.1309</max_angle></vertical>'
# ↑ 차 모델 파일에서 '초음파를 위아래 7.5°로 쏜다'고 적힌 부분. 아래 us_no_floor에서 찾아 바꾼다.
REAR = os.environ.get('REAR') == '1'   # [추가 2026-12-14 사용자] 전방과 같은 순간의 후방 사진도 img_rear/에 저장
SETTLE = 0.15          # 순간이동 뒤 이만큼(시뮬 시간, 초) 지나 찍힌 센서값만 쓴다
# ↑ 순간이동 뒤 센서값이 안정되도록 0.15초(시뮬레이션 시계 기준)를 더 기다린다. 0.15는 임의로 정한 값이다.

# ■ 역할: 촬영할 차 위치 하나를 무작위로 뽑는다. 1/3은 정지선 앞, 1/3은 장애물 뒤(다가가는 위치), 1/3은 아무 데나.
#   차로 중앙에서 좌우로 조금, 방향도 조금 흔들고, 장애물과 겹치면 다시 뽑는다.
def sample_pose(rng, tr, focus=None):
    # ↑ rng=난수 생성기, tr=트랙 지도.
    """촬영 위치: 1/3 정지선 앞, 1/3 장애물 뒤, 1/3 아무 데나. 장애물과 겹치면 다시"""
    while True:
        # ↑ 조건에 맞는 위치가 나올 때까지 계속 뽑는다.
        k = rng.integers(3)
        # ↑ 0, 1, 2 중 하나를 무작위로 골라 촬영 유형을 정한다.
        s = rng.uniform(0, tr.length)
        # ↑ 일단 트랙 위 아무 곳(0 ~ 한 바퀴 길이)을 무작위 위치 s로 정한다.
        # [추가 2026-12-12 사용자: 차선 어려운 장면] focus='curve': 급커브(곡률 상위 15%) 바로 앞·안,
        #   'occl': 장애물 차 바로 뒤·옆(0.3~1.8m)에서 그 차가 차선을 가리게
        if focus == 'curve':
            sharp = np.flatnonzero(np.abs(tr.curv) >= np.quantile(np.abs(tr.curv), .85))
            s = (sharp[rng.integers(len(sharp))] * tr.ds - rng.uniform(0, 1.2)) % tr.length
            k = -1
        elif focus == 'light' and any(t.kind == 'light' for t in tr.stops):
            # [추가 2026-12-13 사용자: 신호등 크기 무작위 사진] 신호등 있는 정지선 0.9~5m 앞에서만
            lit = [t for t in tr.stops if t.kind == 'light']
            s, k = lit[rng.integers(len(lit))].s - rng.uniform(.9, 5.0), -1
        elif focus == 'occl' and len(tr.obstacles):
            s, k = tr.obstacles[rng.integers(len(tr.obstacles))].s - rng.uniform(.3, 1.8), -1
        if k == 0:
            # ↑ 유형 0이면 아래를 실행한다.
            s = tr.stops[rng.integers(len(tr.stops))].s - rng.uniform(.9, 5.0)
            # ↑ 정지선 하나를 무작위로 골라 그보다 0.9~5.0m 앞 지점(정지선에 다가가는 위치)으로 정한다.
        elif k == 1:
            # ↑ 유형 1이면 아래를 실행한다.
            s = tr.obstacles[rng.integers(len(tr.obstacles))].s - rng.uniform(.8, 4.5)
            # ↑ 장애물 하나를 무작위로 골라 그보다 0.8~4.5m 앞 지점(장애물에 다가가는 위치)으로 정한다.
        d = np.clip(tr.lane_d(rng.integers(2)) + rng.normal(0, .15), -.75, .75)
        # ↑ 차로 중앙(1·2차로 중 무작위)에서 좌우로 평균 0, 표준편차 15cm만큼 흔들고 ±0.75m 안으로 자른 옆 위치 d.
        # ↑ 15cm와 0.75m는 임의로 정한 값이다.
        p, h = tr.xy(s, d)
        # ↑ (s, d) 위치의 월드 좌표 p와 그곳의 도로 방향 h(라디안)를 구한다.
        yaw = h + np.clip(rng.normal(0, np.radians(8)), -.35, .35)
        # ↑ 차 방향 = 도로 방향 + 표준편차 8° 정도의 흔들림(±0.35라디안, 약 20° 안으로 자름).
        st = VehicleState(float(p[0]), float(p[1]), float(yaw))
        # ↑ 후보 위치를 차 상태로 만든다(float는 일반 숫자로 바꾸는 것).
        if all(clearance(st, o.poly) > .05 for o in tr.obstacles):
            # ↑ 모든 장애물과 5cm 넘게 떨어져 있으면(안 겹치면) 아래를 실행한다.
            return st
            # ↑ 이 위치를 촬영 위치로 확정해 돌려준다.


# ■ 역할: [추가 2026-12-13 사용자] Gazebo 시험에서 인지가 틀린 장면 주변 촬영(--spots=<gz_failures 폴더>).
#   gz_failures가 남긴 장면(공식 배치·신호 상태·장애물·사람·해)과 틀린 사진의 차 위치를 그대로 쓰고,
#   위치를 앞뒤 ±1.0m·좌우 ±10cm·방향 ±5° 흔들어 찍는다. 같은 월드(인자)의 장면만. 해는 기록한 방향, 세기 ×0.8~1.2
def load_spots(path, world):
    """path: gz_failures 폴더 또는 그것을 묶은 목록 파일(.jsonl, 줄마다 scene·pose·img, mission1/spots_export.py)"""
    if os.path.isfile(path):
        rows = [json.loads(l) for l in open(path)]
        return [(r['scene'], r['pose'], r['img']) for r in rows if r['scene'].get('world') == world]
    sc = {json.loads(l)['seed']: json.loads(l) for l in open(os.path.join(path, 'scenes.jsonl'))}
    rows = [json.loads(l) for l in open(os.path.join(path, 'samples.jsonl'))]
    return [(sc[r['scene']], r['pose'], r['img']) for r in rows if sc[r['scene']].get('world') == world]


def jitter_pose(rng, pose, tr, scene):
    for _ in range(200):
        a, b = rng.uniform(-1.0, 1.0), rng.uniform(-.1, .1)
        x = pose[0] + a * np.cos(pose[2]) - b * np.sin(pose[2]); y = pose[1] + a * np.sin(pose[2]) + b * np.cos(pose[2])
        st = VehicleState(float(x), float(y), float(pose[2] + rng.uniform(-1, 1) * np.radians(5)))
        if all(clearance(st, o.poly) > .05 for o in tr.obstacles) and clear_of_people(st, scene):
            return st
    return VehicleState(*map(float, pose))                                   # 다 막히면 원래 위치(그 사진은 실제로 거기서 찍힘)


def set_sun_fixed(rng, rec):
    kw = dict(direction=tuple(rec['direction']), diffuse=tuple(c * rng.uniform(.8, 1.2) for c in rec['diffuse']))
    subprocess.run(['gz', 'topic', '-p', '/gazebo/default/light/modify', '-m', light_msg('sun_light', **kw)], check=True, timeout=10)
    for k in range(set_light.N_PATCH):
        set_patch(k, None)                                                   # 바닥 햇빛 조각 숨김(시험 월드에 없음)
    return dict(kw, direction=list(kw['direction']), diffuse=list(kw['diffuse']))


# ■ 역할: 촬영용 차의 초음파가 바닥을 장애물로 착각하지 않게 한다(위쪽 절반만 쏘게 함).
# [수정 2026-12-10] 이유: 아래로 향한 광선이 1.2m 앞 바닥에 먼저 닿아, 더 먼 물체를 못 봤다.
#   공용 모델 파일을 고치면 주행용 코드가 멈출 수 있어(초음파가 '감지 없음'을 보내면 파이썬이 못 읽음) 여기서만 바꾼다.
def us_no_floor(sdf):
    # ↑ sdf=차 모델 파일의 글자 전체.
    assert sdf.count(US_FLOOR) == 6, '차 모델의 초음파 설정이 바뀜: US_FLOOR 확인'
    # ↑ 초음파가 6개이므로 6번 나와야 한다. 아니면 모델이 바뀐 것이니 멈추고 알린다.
    return sdf.replace(US_FLOOR, '<min_angle>0</min_angle><max_angle>0.1309</max_angle></vertical>')
    # ↑ 아래쪽 각도 -0.1309를 0(수평)으로 바꿔 돌려준다.


# ■ 역할: 촬영 담당 ROS 노드. Gazebo에 물체를 올리고 지우고 차를 순간이동시키며
#   카메라·라이다·초음파 최신 값을 받아 둔다.
class Capture(Node):
    # ↑ ROS의 Node를 물려받아 만든 촬영 담당 클래스.
    # ■ 역할: 노드를 만들 때 한 번 실행: 받을 센서 목록(구독)과 Gazebo에 부탁할 창구(서비스 클라이언트)를 준비한다.
    def __init__(self):
        super().__init__('mission1_capture')
        # ↑ 부모 클래스(Node)를 초기화해 'mission1_capture'라는 이름의 ROS 노드로 등록한다.
        self.last = {}
        # ↑ 센서별 가장 최근 메시지를 '이름표 → 메시지'로 보관하는 사전(dict)을 만든다.
        q = qos_profile_sensor_data
        # ↑ 센서 데이터용 수신 설정을 q라는 짧은 이름으로 둔다.
        keep = lambda name: lambda m: self.last.__setitem__(name, m)
        # ↑ '수신 함수 공장': 이름을 받으면, 메시지가 올 때마다 last[이름]에 저장하는 함수를 만들어 준다.
        # ↑ __setitem__은 사전에 값을 넣는 동작이다.
        self.create_subscription(Image, os.environ.get('CAM_SIM', '/camera/image_sim'), keep('img'), q)
        # ↑ [추가 2026-12-14 사용자: 후방 사진 4,000장] CAM_SIM=/rear_camera/image_sim 이면 후방 원본(자동노출 전)을 'img'로 찍는다
        # ↑ 카메라 사진 토픽(/camera/image_sim, 메시지가 흐르는 길)을 받겠다고 신청하고 'img' 이름으로 저장한다.
        if REAR:
            self.create_subscription(Image, '/rear_camera/image_sim', keep('rear'), q)
            # ↑ [추가 2026-12-14 사용자: 전·후방 같은 순간 촬영] REAR=1이면 후방 원본(자동노출 전)도 받는다
        self.create_subscription(LaserScan, '/scan', keep('scan'), q)
        # ↑ 라이다 거리표 토픽(/scan)을 받아 'scan' 이름으로 저장한다.
        self.create_subscription(Odometry, '/ego_pose', keep('pose'), 10)
        # ↑ 차의 실제 위치 토픽(/ego_pose)을 받아 'pose' 이름으로 저장한다(대기열 크기 10).
        for u in US:
            # ↑ 초음파 센서 6개를 하나씩 꺼낸다.
            self.create_subscription(Range, f'/ultrasonic/{u}', keep(u), q, raw=True)
            # ↑ 그 초음파의 거리를 받아 센서 이름으로 저장한다.
            # ↑ [수정 2026-12-10] 이유: 앞에 아무것도 없으면 너무 큰 수(3.4e38)가 와서 프로그램이 멈췄다
            # ↑   → raw=True로 바꿔, 해석하지 않은 원본 그대로 받고 숫자는 아래에서 직접 꺼낸다.
        self.spawn = self.create_client(SpawnEntity, '/spawn_entity')
        # ↑ 물체를 Gazebo에 만들어 달라는 요청 창구를 연다.
        self.delete = self.create_client(DeleteEntity, '/delete_entity')
        # ↑ 물체를 Gazebo에서 지워 달라는 요청 창구를 연다.
        self.move = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        # ↑ 물체의 상태(위치)를 바꿔 달라는 요청 창구를 연다. 차 순간이동에 쓴다.

    # ■ 역할: 조건 함수 ok()가 참이 될 때까지 기다린다. 기다리는 동안 들어온 메시지를 계속 처리하고,
    #   제한 시간(기본 20초)을 넘기면 오류를 낸다.
    def wait(self, ok, what, limit=20.0):
        # ↑ ok=참/거짓을 돌려주는 확인 함수, what=기다리는 대상 이름(오류 문구용), limit=제한 시간(초).
        end = time.time() + limit
        # ↑ 기다림을 포기할 시각 = 지금 시각 + 제한 시간.
        while not ok():
            # ↑ ok()가 참이 될 때까지 반복한다.
            if time.time() > end:
                # ↑ 포기 시각을 넘겼으면 아래를 실행한다.
                raise TimeoutError(f'{what} 대기 {limit:.0f}초 초과')
                # ↑ 무엇을 몇 초 기다리다 초과했는지 담은 오류를 낸다.
            rclpy.spin_once(self, timeout_sec=0.05)
            # ↑ 최대 0.05초 동안 들어온 메시지를 처리한다. 이렇게 해야 self.last가 새 값으로 갱신된다.

    # ■ 역할: Gazebo 서비스(부탁 창구)에 요청을 보내고 답을 기다린다. 서비스가 없거나 실패 답이 오면 오류를 낸다.
    def call(self, client, req, what):
        # ↑ client=요청 창구, req=요청서, what=이름(오류 문구용).
        if not client.wait_for_service(30.0):
            # ↑ 해당 서비스가 30초 안에 열리지 않으면 아래를 실행한다.
            raise TimeoutError(f'{what}: 서비스 없음')
            # ↑ 서비스가 없다는 오류를 낸다.
        f = client.call_async(req)
        # ↑ 요청을 보내되 답을 기다리지 않고, 나중에 답이 도착했는지 볼 수 있는 표(future)를 받는다.
        self.wait(f.done, what)
        # ↑ 답이 도착할 때까지 기다린다(f.done은 도착했는지 알려 주는 함수).
        if not f.result().success:
            # ↑ Gazebo가 '실패'라고 답했으면 아래를 실행한다.
            raise RuntimeError(f'{what} 실패: {getattr(f.result(), "status_message", "")}')
            # ↑ 실패 이유(status_message, 없으면 빈 글자)를 담아 오류를 낸다.

    # ■ 역할: Gazebo에 새 물체(이름 + SDF 설명서)를 만들어 달라고 요청한다.
    def add(self, name, xml):
        # ↑ name=물체 이름, xml=물체 설명서(SDF 글자).
        self.call(self.spawn, SpawnEntity.Request(name=name, xml=xml), f'{name} 생성')
        # ↑ 이름과 설명서를 넣은 생성 요청서를 만들어 보내 Gazebo에 물체를 만든다.

    # ■ 역할: 저장된 최신 메시지에 찍힌 시각을 초 단위 숫자로 돌려준다(아직 못 받았으면 -1).
    def stamp(self, name):
        # ↑ name=센서 이름표('img', 'scan', 'pose' 또는 초음파 이름).
        m = self.last.get(name)
        # ↑ 저장된 최신 메시지를 꺼낸다. 아직 없으면 None(없음)이다.
        if isinstance(m, bytes):
            # ↑ 초음파처럼 원본 그대로(bytes) 받은 메시지면 아래를 실행한다.
            sec, nano = struct.unpack_from('<iI', m, 4)
            # ↑ 앞에서 4번째 자리부터 적힌 시각(초, 나노초)을 꺼낸다.
            return sec + nano * 1e-9
            # ↑ 두 값을 합쳐 초 단위로 돌려준다.
        return -1.0 if m is None else m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        # ↑ 없으면 -1, 있으면 메시지에 찍힌 시각을 초 + 나노초×1e-9(= 소수 초)로 바꿔 돌려준다.

    # ■ 역할: 저장된 최신 위치 메시지에서 차의 [x, y, 방향각 yaw]를 꺼내 돌려준다.
    def pose(self):
        p, o = self.last['pose'].pose.pose.position, self.last['pose'].pose.pose.orientation
        # ↑ 저장된 위치 메시지에서 위치(p)와 방향(o, 회전을 숫자 4개로 나타낸 쿼터니언)을 꺼낸다.
        return [p.x, p.y, float(np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2)))]
        # ↑ x, y, 그리고 쿼터니언을 평면 방향각 yaw(라디안)로 바꾼 값(공식 변환식)을 목록으로 돌려준다.

    # ■ 역할: 차를 st 위치로 순간이동시키고, 센서값이 새로 들어올 때까지 기다린 뒤 한 장면을 찍는다.
    #   돌려주는 값: 사진, 실제 위치, 라이다 거리표, 초음파 6개 거리.
    def shoot(self, st):
        # ↑ st=목표 차 상태(x, y, yaw).
        """st로 순간이동 → (사진, 실제 위치, 라이다 거리, 초음파 거리). 못 맞은 광선은 0"""
        req = SetEntityState.Request()
        # ↑ 위치 지정 요청서의 빈 양식을 만든다.
        req.state.name = 'ego_vehicle'
        # ↑ 순간이동시킬 대상 이름을 우리 차(ego_vehicle)로 정한다.
        req.state.pose.position.x, req.state.pose.position.y, req.state.pose.position.z = st.x, st.y, 0.01
        # ↑ 목표 위치 x, y와 높이 0.01m를 넣는다(높이를 1cm로 한 이유는 코드에서 알 수 없다).
        req.state.pose.orientation.z, req.state.pose.orientation.w = float(np.sin(st.yaw / 2)), float(np.cos(st.yaw / 2))
        # ↑ 목표 방향을 쿼터니언으로 넣는다. 수직축을 도는 회전만 있으므로 z=sin(yaw/2), w=cos(yaw/2)이다.
        self.call(self.move, req, '순간이동')
        # ↑ 요청을 보내 차를 순간이동시킨다.
        self.last.pop('pose', None)
        # ↑ 이동 전의 옛 위치 메시지를 버린다(없어도 오류 없음). 이동 후의 새 메시지만 보려는 것이다.
        self.wait(lambda: 'pose' in self.last and np.hypot(*np.subtract(self.pose()[:2], [st.x, st.y])) < .05, '이동 확인')
        # ↑ 새 위치 메시지가 오고 그 위치가 목표와 5cm 안으로 가까워질 때까지 기다린다(이동이 반영됐는지 확인).
        t0 = self.stamp('pose') + SETTLE
        # ↑ 이동이 확인된 시각 + 0.15초. 이 시각 이후에 찍힌 센서값만 쓰기 위한 기준이다.
        self.wait(lambda: all(self.stamp(n) > t0 for n in ('img', 'scan', 'pose', *US)), '센서')
        # ↑ 사진·라이다·위치·초음파 6개 모두 기준 시각 이후의 새 값이 올 때까지 기다린다.
        m = self.last['img']
        if REAR:                                                             # 전방 사진과 같거나 늦은 시각의 후방 사진(둘 다 초당 30장)
            ti = self.stamp('img') - 1e-6
            self.wait(lambda: self.stamp('rear') >= ti, '후방 사진')
            r = self.last['rear']
            a = np.frombuffer(r.data, np.uint8).reshape(r.height, r.step)[:, :r.width * 3].reshape(r.height, r.width, 3)
            self.rear_img, self.rear_dt = (a[..., ::-1] if r.encoding == 'rgb8' else a.copy()), self.stamp('rear') - self.stamp('img')
        # ↑ 가장 최근 사진 메시지를 꺼낸다.
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        # ↑ 사진 바이트를 (세로, 한 줄 바이트 수) 판으로 읽고, 줄 끝 여백을 버린 뒤(가로×3색만 남김)
        # ↑ (세로, 가로, 색 3개) 모양으로 바꾼다.
        img = img[..., ::-1] if m.encoding == 'rgb8' else img
        # ↑ 사진 색 순서가 RGB이면 OpenCV가 쓰는 BGR 순서로 뒤집는다(::-1은 거꾸로 읽기).
        num = lambda a: np.round(np.nan_to_num(np.asarray(a, float), posinf=0.0), 3).tolist()
        # ↑ 숫자 목록 정리 함수: 무한대(못 맞은 광선)는 0으로, 소수 셋째 자리까지 반올림, JSON 저장용 일반 목록으로 바꾼다.
        us = [struct.unpack('<f', self.last[u][-4:])[0] for u in US]
        # ↑ 초음파 원본 메시지의 맨 끝 4칸이 거리 값이다. 6개 센서에서 하나씩 꺼낸다.
        return img, self.pose(), num(self.last['scan'].ranges[::len(self.last['scan'].ranges) // 360]), num([r if r <= 4.0 else 0.0 for r in us])
        # ↑ 사진, 실제 위치, 라이다 거리, 초음파 6개 거리를 돌려준다. 초음파가 4m(최대 거리)를 넘으면 '감지 없음'이므로 0.


# ■ 역할: 햇빛의 방향·세기와 바닥 햇빛 조각(그늘 사이 밝은 얼룩)을 무작위로 바꾸고 그 내용을 기록용으로 돌려준다.
def set_sun(rng):
    # ↑ rng=numpy 난수 생성기.
    """햇빛 방향·세기와 바닥 햇빛 조각을 무작위로"""
    info, kw, patches = random_sun(random.Random(int(rng.integers(1 << 30))))
    if os.environ.get('SUN_AZ'):
        r2 = random.Random(int(rng.integers(1 << 30)))
        e, az = r2.uniform(*map(float, os.environ['SUN_EL'].split())), r2.uniform(*map(float, os.environ['SUN_AZ'].split()))
        kw['direction'] = sun(e, az, 1.0)['direction']; info.update(elev=round(e, 1), azim=round(az, 1))
        # ↑ [추가 2026-12-13 사용자] SUN_AZ="155 205" SUN_EL="5 25"면 해 방위·고도를 그 범위에서 무작위(역광 신호 장면). 세기·색은 원래 무작위 그대로
    # ↑ 햇빛 설정을 뽑는다. numpy 난수에서 정수 시드를 하나 뽑아(1<<30 = 약 10억 미만) 파이썬 난수기를 만들어 건넨다.
    # ↑ 결과: 요약 표, 햇빛 인자, 바닥 햇빛 조각 목록.
    subprocess.run(['gz', 'topic', '-p', '/gazebo/default/light/modify', '-m', light_msg('sun_light', **kw)], check=True, timeout=10)
    # ↑ gz 명령(Gazebo 조종 도구)으로 태양 조명(sun_light) 수정 메시지를 보낸다. 실패하면 오류(check=True), 10초 넘으면 중단.
    for k, p in enumerate(patches):
        # ↑ 바닥 햇빛 조각을 번호 k와 설정 p로 하나씩 꺼낸다.
        set_patch(k, p)
        # ↑ 그 조각을 바닥에 배치한다(p가 None이면 숨긴다).
    return dict(info, direction=kw['direction'], diffuse=kw['diffuse'])
    # ↑ 기록용 요약에 햇빛 방향과 색을 더해 돌려준다. 장면 기록(scenes.jsonl)에 함께 저장된다.


# ■ 역할: Gazebo 서버(화면 없는 시뮬레이터 본체)를 띄운다. 기존 월드에서 원래 신호등을 지우고
#   차를 순간이동시킬 수 있는 기능(플러그인)을 끼운 임시 월드 파일로 실행한다.
def start_gazebo(world, log):
    # ↑ world=월드 이름, log=Gazebo 출력을 적을 파일.
    """원본 월드에서 기존 신호등을 빼고 순간이동 기능을 더한 사본으로 화면 없이 실행"""
    import re
    # ↑ 정규식(글자 패턴으로 찾고 바꾸는 도구)을 이 함수 안에서만 가져온다.
    xml = open(os.path.join(PKG, 'worlds', world + '.world')).read()
    # ↑ 월드 파일(.world, 길·조명·물체를 적은 XML 글자)을 읽는다.
    xml = re.sub(r'<model name="tl_.*?</model>', '', xml, flags=re.S)
    # ↑ 이름이 tl_로 시작하는 기존 신호등 모델 블록을 통째로 지운다(우리 장면의 신호등과 겹치지 않게).
    # ↑ re.S는 줄바꿈도 글자로 취급하라는 뜻이다.
    plug = '<plugin name="state" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>1</update_rate></plugin>'
    # ↑ ROS 상태 플러그인(Gazebo 기능 추가 부품)을 월드에 끼울 글자. /gazebo 이름 아래에 서비스를 열고 갱신 주기는 1(회/초)이다.
    f = tempfile.NamedTemporaryFile('w', suffix='.world', delete=False)
    # ↑ 수정한 월드를 저장할 임시 파일(.world)을 만든다. 닫아도 지워지지 않도록 delete=False로 둔다.
    f.write(xml.replace('</world>', plug + '</world>'))
    # ↑ 월드 끝 태그(</world>) 바로 앞에 플러그인을 끼워 넣은 글자를 임시 파일에 쓴다.
    f.close()
    # ↑ 파일을 닫아 내용을 확정한다.
    return subprocess.Popen(['gzserver', f.name, '-s', 'libgazebo_ros_init.so', '-s', 'libgazebo_ros_factory.so', '--ros-args',
    # ↑ gzserver(화면 없는 Gazebo 본체)를 임시 월드로 실행한다. -s는 ROS 연결 플러그인(init, factory=물체 생성)을 불러오는 옵션이다.
                             '--params-file', os.path.join(PKG, 'config/gazebo_params.yaml')],
                             # ↑ ROS 설정 파일(gazebo_params.yaml)을 지정한다.
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True), f.name
                            # ↑ 출력과 오류를 로그 파일에 모으고, 별도 프로세스 그룹으로 시작해 나중에 한꺼번에 끌 수 있게 한다.
                            # ↑ 실행 객체와 임시 파일 이름을 함께 돌려준다.


# ■ 역할: 프로그램 본체. 장면을 하나씩 만들어 Gazebo에 올리고, 장면마다 여러 위치에서 사진·센서값을 찍어 저장한 뒤
#   장면을 지운다. 끝나거나 오류가 나면 Gazebo를 반드시 끈다.
def save_rear(node, out, name):
    """REAR=1이면 후방 사진을 img_rear/<같은 이름>으로 저장하고 기록에 넣을 값(rear, rear_dt)을 돌려준다"""
    if not REAR:
        return {}
    rname = name.replace('img/', 'img_rear/', 1)
    cv2.imwrite(os.path.join(out, rname), node.rear_img)
    return dict(rear=rname, rear_dt=round(node.rear_dt, 4))


def main():
    # ↑ 명령줄에서 실행되는 시작점이다.
    global FOCUS
    FOCUS = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--focus=')), None)   # curve, occl: 차선 어려운 장면, light: 신호등 앞
    set_light.ELEV = (10, 75)                                                # 2026-12-12 사용자: 대회장 조건 모르니 해 고도를 넓게(원래 10~60)
    SPOTS = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--spots=')), None)   # 시험 실패 장면 주변 촬영
    hard = '--hard' in sys.argv                                              # 어려운 맵 장면(90도 꺾임·연속 S자 바닥 그림)
    a = [x for x in sys.argv[1:] if not x.startswith('--')]        # --hard, --people 은 옵션
    # ↑ 프로그램 이름을 뺀 명령줄 인자 목록을 a에 담는다.
    out, n_scene, n_shot, seed0 = a[0], *(int(a[i]) if len(a) > i else v for i, v in ((1, 10), (2, 10), (3, 0)))
    # ↑ 저장 폴더는 첫 인자. 장면 수·장면당 장수·첫 시드는 인자가 있으면 정수로, 없으면 기본값(10, 10, 0).
    # ↑ *는 목록을 낱개로 풀어 이어 붙이는 문법이다.
    world = a[4] if len(a) > 4 else 'track_real_noon'
    # ↑ 월드 이름은 5번째 인자, 없으면 기본값 track_real_noon.
    port = int(os.environ.get('GAZEBO_MASTER_URI', 'http://localhost:11345').rsplit(':', 1)[1])
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', port)) == 0:
            # ↑ [수정 2026-12-13] 원래는 gzserver가 하나라도 떠 있으면 멈췄다. 같은 포트(GAZEBO_MASTER_URI)를 쓰는 Gazebo끼리만
            #   서로를 끄므로, 포트가 다르고 ROS_DOMAIN_ID도 다르면 여러 개를 동시에 돌려도 된다(shoot_more.sh 병렬 촬영)
            sys.exit(f'Gazebo 포트 {port}가 이미 쓰임: 먼저 끄거나 GAZEBO_MASTER_URI·ROS_DOMAIN_ID를 다르게')
    if os.path.exists(os.path.join(out, 'samples.jsonl')):
        # ↑ 그 폴더에 이미 촬영 결과(samples.jsonl)가 있으면 아래를 실행한다.
        sys.exit(f'{out} 에 이미 사진이 있음: 다른 폴더를 쓰세요')
        # ↑ 기존 사진을 덮어쓰지 않도록 안내 문구를 내고 종료한다.
    os.makedirs(os.path.join(out, 'img'), exist_ok=True)
    if REAR:
        os.makedirs(os.path.join(out, 'img_rear'), exist_ok=True)
    # ↑ 사진 저장 폴더(저장폴더/img)를 만든다. 이미 있어도 오류를 내지 않는다.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('중단됨'))      # timeout으로 꺼져도 아래 finally에서 Gazebo를 끈다
    # ↑ 종료 요청(SIGTERM)이 오면 정상 종료 절차(sys.exit)로 바꿔, 아래 finally가 실행되어 Gazebo가 꺼지게 한다.
    pool = ProcessPoolExecutor(int(os.environ.get('FLOOR_WORKERS', 3))) if hard else None
    floors = {sd: pool.submit(prerender_floor, sd, out) for sd in range(seed0, seed0 + n_scene)} if hard and not SPOTS else {}
    # ↑ [고침 2026-12-15 코드 검토] 실패 장면 촬영(--spots)은 장면이 make_hard_scene(seed)와 달라 미리 그리지 않음(틀린 바닥 그림이 남거나 KeyError)
    # ↑ [추가 2026-12-13] 어려운 맵 바닥 그림(render_floor)이 장면마다 11초, 장면 준비의 절반이었다. 시드만으로 정해지므로
    #   여러 코어에서 미리 그려 둔다. rclpy.init 전에 만들어야 fork한 자식에 ROS 통신 스레드가 섞이지 않는다
    gz, tmp = start_gazebo(world, open(os.path.join(out, 'gazebo.log'), 'w'))
    # ↑ Gazebo를 실행한다(출력은 gazebo.log에 기록). 실행 객체 gz와 임시 월드 파일 이름 tmp를 받는다.
    try:
        # ↑ 아래 작업 중 무슨 일이 생겨도 맨 끝 finally에서 반드시 정리하도록 감싼다.
        rclpy.init()
        # ↑ ROS 통신을 시작한다.
        node = Capture()
        # ↑ 촬영 담당 노드를 만든다.
        for name in LOBBY_INSIDE if hard else []:                            # 바닥 그림 위 로비 가구: 정답에 없으니 지운다
            try:
                node.call(node.delete, DeleteEntity.Request(name=name), f'{name} 삭제')
            except RuntimeError:                                             # 월드마다 가구가 달라 없는 것은 건너뜀
                pass
        node.add('ego_vehicle', us_no_floor(open(os.path.join(PKG, 'models/cle53/model.sdf')).read()))
        # ↑ 우리 차 모델 파일(model.sdf)을 읽어 Gazebo에 'ego_vehicle'이라는 이름으로 만든다.
        fs, fm = (open(os.path.join(out, n), 'w', buffering=1) for n in ('scenes.jsonl', 'samples.jsonl'))
        # ↑ scenes.jsonl과 samples.jsonl 두 파일을 쓰기로 연다. buffering=1은 한 줄 쓸 때마다 바로 저장한다는 뜻이다.
        t0 = time.time()
        # ↑ 시작 시각(경과 시간 출력용).
        spots = load_spots(SPOTS, world) if SPOTS else None
        if spots is not None:
            n_scene = len(spots); print(f'실패 장면 {n_scene}개({world}) 주변 촬영', flush=True)
        for seed in range(seed0, seed0 + n_scene):
            # ↑ 첫 시드부터 장면 수만큼 시드를 하나씩 꺼낸다(시드 1개 = 장면 1개).
            scene, rng = (make_hard_scene if hard else make_scene)(seed) if spots is None else dict(spots[seed - seed0][0], seed=seed), np.random.default_rng([seed, 11])
            scene['lamp_v'] = 3
            # ↑ [추가 2026-12-13] 신호등 모양 판(2 = 크기 무작위 + 실물 모양, 3 = + 트러스 기둥·가로대, 원통 챙(scene._gantry)).
            #   학습 데이터를 합칠 때 이 표시가 없는 장면의 신호등 사진은 뺀다(사용자 결정: 옛 신호등 사진은 학습에서 제외)
            if FOCUS == 'light' and all(t['state'] == 'none' for t in scene['stops']):
                scene['stops'][0]['state'] = str(np.random.default_rng([seed, 37]).choice(['red', 'green', 'yellow'], p=[.4, .4, .2]))
                # ↑ [추가 2026-12-13] 신호등 전용 촬영인데 신호등이 모두 '없음'인 장면은 첫 정지선에 불을 켠다(아니면 아무 데나 찍힘)
            if '--people' in sys.argv and spots is None:                                       # 차선 밖 사람(관객·감독관). 어려운 장면은 바닥 그림 안에만
                add_people(scene, scene_track(scene), np.random.default_rng([seed, 13]), (0.0, 0.0, 9.0) if hard else None)
            if 'hard' in scene:                                              # 어려운 맵 바닥 그림을 공식 바닥 위에 깐다
                if seed in floors:
                    floors.pop(seed).result()                                # 미리 그리기가 끝날 때까지 기다림(반쯤 쓴 그림을 올리지 않게)
                node.add(f'floor_{seed}', floor_sdf(scene, out))             # 그림 파일이 있으니 다시 그리지 않음
            # ↑ 장면을 만들고, 촬영용 난수 생성기를 만든다. 11은 장면용 7과 구분하려고 붙인 값으로 보이며 임의로 정한 값이다.
            node.add(f'scene_{seed}', scene_sdf(scene, f'scene_{seed}'))
            # ↑ 장면(장애물·신호등·흰 선)을 SDF 설명서로 바꿔 Gazebo에 올린다.
            scene.update(world=world, sun=set_sun(rng) if spots is None else set_sun_fixed(rng, spots[seed - seed0][0]['sun']))
            if spots is not None:
                scene['from_img'] = spots[seed - seed0][2]                    # 어느 실패 사진 주변인지
            # ↑ 햇빛을 무작위로 바꾸고, 월드 이름과 햇빛 정보를 장면 표에 덧붙인다.
            fs.write(json.dumps(scene) + '\n')
            # ↑ 장면 표를 JSON 한 줄로 scenes.jsonl에 저장한다.
            tr = scene_track(scene)
            # ↑ 촬영 위치를 뽑을 트랙 지도를 장면 표로 만든다.
            for k in range(n_shot):
                # ↑ 장면당 정해진 장수만큼 반복한다(k는 몇 번째 사진인지).
                if gz.poll() is not None:
                    # ↑ Gazebo 프로세스가 끝났는지 확인한다(poll()이 None이 아니면 이미 꺼진 것).
                    raise RuntimeError('Gazebo가 꺼짐: gazebo.log 확인')
                    # ↑ Gazebo가 꺼졌다는 오류를 내고 중단한다. 원인은 gazebo.log에서 본다.
                if spots is not None:
                    st = jitter_pose(rng, spots[seed - seed0][1], tr, scene)
                    img, pose, scan, us = node.shoot(st)
                    name = f'img/{seed:05d}_{k:03d}.png'
                    cv2.imwrite(os.path.join(out, name), img)
                    fm.write(json.dumps(dict(img=name, pose=pose, scan=scan, us=us, scene=seed, **save_rear(node, out, name))) + '\n')
                    continue
                st, focus = sample_pose(rng, tr, FOCUS), FOCUS
                for tries in range(1000):                                    # 어려운 장면은 바닥 그림 가운데에서만 찍는다
                    if (not hard or in_box(st)) and clear_of_people(st, scene) and \
                            (focus != 'light' or label(scene, [st.x, st.y, st.yaw], tr).light_state):
                        break
                    # ↑ [추가 2026-12-13] 신호등 전용(--focus=light)은 정답에 신호등이 잡히는 위치만(커브 뒤 등이 화면 밖, 너무 가까워 위로 벗어남 제외)
                    if tries == 300:
                        focus = None
                    # ↑ [수정 2026-12-12 밤] 급커브(--focus=curve)가 모두 바닥 그림 밖인 맵에서 끝없이 다시 뽑아 촬영이 멈췄다(장면 3058).
                    #   300번 안에 못 찾으면 위치 조건 없이 뽑는다
                    st = sample_pose(rng, tr, focus)
                else:
                    raise RuntimeError(f'장면 {seed}: 바닥 그림 안에서 찍을 위치를 못 찾음')
                img, pose, scan, us = node.shoot(st)
                # ↑ 촬영 위치를 뽑아 순간이동하고 사진·실제 위치·라이다·초음파 값을 받는다.
                name = f'img/{seed:05d}_{k:03d}.png'
                # ↑ 사진 파일 이름: img/시드 5자리_번호 3자리.png.
                cv2.imwrite(os.path.join(out, name), img)
                # ↑ 사진을 PNG 파일로 저장한다.
                fm.write(json.dumps(dict(img=name, scene=seed, pose=pose, scan=scan, us=us, **save_rear(node, out, name))) + '\n')
                # ↑ 사진 이름, 장면 시드, 위치, 라이다, 초음파 값을 JSON 한 줄로 samples.jsonl에 기록한다.
            node.call(node.delete, DeleteEntity.Request(name=f'scene_{seed}'), '장면 삭제')
            if hard:
                node.call(node.delete, DeleteEntity.Request(name=f'floor_{seed}'), '바닥 삭제')
            # ↑ 다음 장면을 위해 이번 장면의 물체를 Gazebo에서 지운다.
            print(f'장면 {seed} 완료, {time.time() - t0:.0f}초', flush=True)
            # ↑ 진행 상황(장면 번호와 경과 초)을 바로(flush) 화면에 출력한다.
    finally:
        # ↑ 성공하든 오류가 나든 항상 아래를 실행한다.
        os.killpg(gz.pid, signal.SIGKILL)
        # ↑ Gazebo가 속한 프로세스 그룹 전체를 강제로 끈다(자식 프로세스가 남지 않게).
        os.unlink(tmp)
        # ↑ 임시 월드 파일을 지운다.
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)
            # ↑ 중간에 멈췄으면 남은 바닥 그리기를 취소한다(그리던 것은 끝나고 자식이 저절로 끝남).


if __name__ == '__main__':
    # ↑ 이 파일을 직접 실행했을 때만 아래를 실행한다.
    main()
    # ↑ main()을 실행한다.
