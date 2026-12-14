"""미션 1 인지부 그물 학습.
실행(저장소 루트): timeout 3600 python3 -m mission1.train <촬영 폴더> <저장할 .pt> [에폭=200] [--clean] [--all] [--init=<pt>] [--real=<목록>]
  --clean: 변형(노이즈·역광·색조)을 끄고 밝기만 맞춘 사진으로 학습한다(ROS 환경이 없어도 된다).
  --all  : 검증용을 떼지 않고 전부 학습하고, 같은 사진으로 평가한다(외울 수 있는지 보는 '과적합 시험').
기본은 장면 번호순 5개마다 하나(20%)를 검증용으로 떼어 놓고, 학습에는 쓰지 않는다."""
import json
# ↑ 촬영 기록 파일을 읽는 데 쓴다.
import os
# ↑ 파일 경로를 이어 붙이는 데 쓴다.
import sys
import time
# ↑ 실행할 때 함께 적은 값(폴더 이름 등)을 읽는다.

import cv2
cv2.setNumThreads(1)
# ↑ [추가 2026-12-13] 본 프로세스의 OpenCV를 한 줄로. gpu_aug를 불러올 때 camera_sim_node가 cv2.resize를 한 번 돌려
#   OpenCV 일꾼 묶음이 생기고, 그 상태로 사진 일꾼이 복제되면 일꾼의 setNumThreads가 잠금에 걸려 모두 멈췄다
# ↑ 사진 파일을 읽는다.
import numpy as np
# ↑ 수학 도구.
import torch
# ↑ 신경망 도구.
import torch.nn.functional as F
# ↑ 평가에서 '주변 한 칸까지 넓히기'에 쓴다.
from torch.utils.data import ConcatDataset, DataLoader, Dataset, get_worker_info
# ↑ 사진을 여러 일꾼(워커)이 나눠 읽어 묶음으로 건네주는 도구.

from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y
from mission1.fake_perception import P as SIM
from mission1.bev import BEV_SHAPE, CHANNELS
from mission1.gpu_aug import blank, finish
from mission1.labels import H, W, bev_label, brighten, label, obstacle_parts
# ↑ 사진 밝기 맞추기, 정답 계산.
from mission1.model import Model, loss_fn
# ↑ 그물, 손실 계산, 사진 → 그물 입력 변환.
from mission1.scene import cached_track
# ↑ 장면 표 → 트랙 지도.

BATCH, WORKERS, LR = int(os.environ.get('PERC_BATCH', 16)), int(os.environ.get('PERC_WORKERS', 10)), 5e-4   # PERC_WORKERS: 판단부와 같이 돌 때 줄임(2026-12-14)
# ↑ PERC_BATCH: 배치 크기 비교 실험용(2026-12-14 사용자: 16 vs 32, 검토 주행 뒤 짧은 이어 학습에서). 기본 16 그대로
# ↑ 한 번에 넣는 사진 수, 사진 읽는 일꾼 수, 배우는 보폭(가장 클 때).


# ■ 역할: 촬영 폴더의 사진 한 장을 (그물 입력, 정답) 묶음으로 만들어 준다.
class Shots(Dataset):
    def __init__(self, src, rows, aug):
        # ↑ src=촬영 폴더, rows=쓸 사진 기록들, aug=변형을 입힐지.
        self.src, self.rows, self.aug = src, rows, aug
        # ↑ 받은 값을 적어 둔다.
        self.scenes = {s['seed']: s for s in map(json.loads, open(os.path.join(src, 'scenes.jsonl')))}
        # ↑ '장면 번호 → 장면 표'.
        self.tracks = {}
        for sc in {r['scene']: self.scenes[r['scene']] for r in rows}.values():   # 트랙을 미리 만들어 일꾼이 물려받게 한다
            self.tracks[sc['seed']] = cached_track(sc)                          #   (일꾼마다 다시 만들면 에폭당 수 분)
        # ↑ 한 번 만든 트랙 지도를 넣어 두는 곳(같은 장면은 다시 만들지 않는다).
        self.rng = np.random.default_rng(0)
        # ↑ 변형에 쓰는 난수 생성기. 일꾼마다·에폭마다 seed_worker가 새것으로 바꾼다.

    def __len__(self):
        return len(self.rows)
        # ↑ 사진 장수.

    def __getitem__(self, k):
        r = self.rows[k]
        # ↑ k번째 사진 기록.
        sc = self.scenes[r['scene']]
        # ↑ 그 사진의 장면 표.
        if r['scene'] not in self.tracks:
            # ↑ 이 장면의 지도를 아직 안 만들었으면 아래를 실행한다.
            self.tracks[r['scene']] = cached_track(sc)
            # ↑ 만들어서 넣어 둔다.
        img, scan, us = cv2.imread(os.path.join(self.src, r['img'])), np.float32(r['scan']), np.float32(r['us'])
        # ↑ 사진 원본, 라이다 360개, 초음파 6개.
        lab = label(sc, r['pose'], self.tracks[r['scene']])
        # ↑ 정답. 차 위치(pose)는 정답 계산에만 쓰고 그물에는 넣지 않는다.
        src = bev_label(sc, r['pose'], self.tracks[r['scene']])
        # ↑ [추가 2026-12-12 밤] 격자 형식 정답(칸 번호 묶음 5채널)
        if self.aug:
            # ↑ [바꿈 2026-12-13 사용자: GPU로 할 수 있는 것은 GPU로] 여기서는 무작위 값·작은 그림만 만들고,
            #   화소 계산(사진 변형·반사광·그물 입력·격자 그리기)은 학습 반복에서 gpu_aug.finish가 GPU로 한다.
            #   난수 순서는 예전(augment_image → augment_sensors → lane_washout)과 같다
            from mission1.augment import augment_sensors
            from mission1.gpu_aug import plan_image, plan_washout
            plan = plan_image(img, sc, r['pose'], self.rng, lab)
            scan, us = augment_sensors(scan, us, self.rng)
            # ↑ 센서값도 조금 틀리거나 빠지게 한다.
            plan = plan_washout(plan, lab, self.rng, .125 if 'night' in sc.get('world', '') else .25)   # 밤 월드는 해가 없어 절반(실내 조명 반사만)
            # ↑ 4장 중 1장꼴로 차선 위에 센 반사광. 하얗게 지워진 차선 점은 정답도 '안 보임'으로 바뀐다(2026-12-12 사용자 결정).
        else:
            img, plan = brighten(img), blank()
            # ↑ 변형을 껐으면 어두운 원본의 밝기만 맞춘다.
        hard = np.zeros((len(CHANNELS), *BEV_SHAPE), np.uint8)
        for k, name in enumerate(CHANNELS):
            hard[k, src[name][:, 0], src[name][:, 1]] = 1
        # ↑ 격자 정답은 칸 그림(0/1)으로 넘기고, 부드러운 띠는 GPU가 그린다(반사광으로 지워진 칸을 뺀 뒤)
        t = torch.from_numpy
        # ↑ numpy 배열 → 텐서 변환 함수의 짧은 이름.
        return dict(img=t(img), scan=t(scan), us=t(us), lane_y=t(lab.lane_y), lane_vis=t(lab.lane_vis),
                    stop_exists=torch.tensor(float(lab.stopline_exists)), stop_dist=torch.tensor(float(lab.stopline_dist)),
                    light=torch.tensor(int(lab.light_state)), grid=t(lab.occ_grid), conf=t(lab.conf), bev=t(hard),
                    **{k: t(v) for k, v in plan.items()},
                    **dict(zip(('grid_front', 'us_true'), map(t, obstacle_parts(sc, r['pose'], self.tracks[r['scene']])))))
        # ↑ 채점 전용 정답 2개(학습 손실에는 안 씀): 라이다·카메라가 보는 격자 칸, 초음파 6개별 가장 가까운 장애물 거리
        # ↑ 그물 입력 3가지 + 정답 7가지를 이름표와 함께 돌려준다. conf는 '채점 여부'다.


# ■ 역할: 주최측 실차 사진(카메라 각도가 우리와 다름). 사진은 통째로 넣고 신호등만 채점한다(conf = [0, 0, 1, 0]).
#   목록 파일: 한 줄에 {"img": 절대 경로, "light": 0 없음 / 1 빨강(노랑 포함) / 2 초록}. 2026-12-12 사용자 결정
class Real(Dataset):
    def __init__(self, path, like):
        self.rows = [json.loads(l) for l in open(path)]
        self.like_ds, self.like = like, None                 # 시뮬 사진 한 장의 정답(빈 칸 모양을 맞추려고)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        if self.like is None:                                # 일꾼 안에서 처음 쓸 때 계산. 본 프로세스에서 미리 읽으면
            self.like = self.like_ds[0]                      #   OpenCV 잠금이 잡힌 채 일꾼이 복제돼 모두 멈췄다(2026-12-12)
        r, z = self.rows[k], {key: torch.zeros_like(v) for key, v in self.like.items() if key != 'img'}
        img = cv2.imread(r['img'])
        img = img[:img.shape[1] * 9 // 16]                   # 4:3 → 16:9. 위쪽을 남긴다(신호등이 화면 위쪽에 있음)
        z.update(img=torch.from_numpy(cv2.resize(brighten(img), (W, H))), light=torch.tensor(int(r['light'])), conf=torch.tensor([0., 0., 1., 0.]))
        # ↑ [바꿈 2026-12-13] 그물 입력은 GPU(gpu_aug.finish)가 만들므로 시뮬 사진과 같은 1024×576 원본으로 맞춰 넘긴다
        return z


# ■ 역할: 사진 읽는 일꾼이 시작할 때 한 번 불린다. OpenCV가 혼자 여러 코어를 쓰지 않게 하고, 난수를 새로 정한다.
def seed_worker(_):
    cv2.setNumThreads(1)
    # ↑ 일꾼 10명이 각자 코어 하나만 쓰게 한다(서로 밀치면 오히려 느려진다).
    info = get_worker_info()
    # ↑ 이 일꾼의 정보.
    for ds in getattr(info.dataset, 'datasets', [info.dataset]):     # 섞은 묶음이면 시뮬 사진 쪽에 난수를 준다
        ds.rng = np.random.default_rng(info.seed)
    # ↑ 일꾼마다·에폭마다 다른 씨앗(seed)으로 난수 생성기를 만든다 → 같은 변형이 되풀이되지 않는다.


# ■ 역할: 사진 묶음을 일꾼 10명으로 읽어 오는 장치를 만든다.
def loader(ds, shuffle):
    return DataLoader(ds, BATCH, shuffle=shuffle, num_workers=WORKERS, worker_init_fn=seed_worker, persistent_workers=shuffle)
    # ↑ [수정 2026-12-13] 평가용(shuffle=False)은 평가 때만 일꾼을 띄운다. 계속 살려 두면 일꾼 10개가 약 2GB를 쥐고 있었다(사용자 승인)
    # ↑ shuffle=True면 매 에폭 순서를 섞는다. 일꾼은 에폭마다 새로 뜬다.


# ■ 역할: 초음파 6개마다 '부채꼴 안 격자 칸'과 그 칸까지 거리를 미리 계산한다(평가에서 그물 격자 → 초음파별 거리).
#   칸 중심이 부채꼴 가장자리에서 한 칸 너비만큼 벗어나도 넣는다(정답 점이 칸 끝에 걸릴 수 있어서).
def us_cells():
    cx = GRID_X[0] + (np.arange(GRID_SHAPE[0]) + .5) * CELL
    cy = GRID_Y[0] + (np.arange(GRID_SHAPE[1]) + .5) * CELL
    X, Y = np.meshgrid(cx, cy, indexing='ij')
    R, M = [], []
    for sx, sy, h in SIM['ultrasonic']:
        r = np.hypot(X - sx, Y - sy)
        a = np.abs((np.arctan2(Y - sy, X - sx) - h + np.pi) % (2 * np.pi) - np.pi)
        M.append((a <= SIM['ultrasonic_cone'] + CELL / np.maximum(r, CELL)) & (r > SIM['ultrasonic_range'][0]) & (r < SIM['ultrasonic_range'][1]))
        R.append(r)
    return torch.tensor(np.array(M)), torch.tensor(np.array(R), dtype=torch.float32)


US_MASK, US_R = us_cells()
US_TOL = 0.10            # 초음파 거리 채점: 10cm 안이면 맞음


# ■ 역할: 그물의 실력을 항목별로 잰다. 정답의 conf가 0인 항목은 세지 않는다.
@torch.no_grad()
def evaluate(model, batches, dev):
    # ↑ batches=사진 묶음들, dev=계산 장치('cuda' 또는 'cpu').
    model.eval()
    # ↑ 평가 상태로 바꾼다.
    s = dict.fromkeys(('in3', 'se', 'n', 'vis', 'vis_n', 'ex', 'ex_n', 'd', 'd_n', 'li', 'li_n', 'hit', 'g', 'good', 'p', 'fh', 'fg', 'us', 'us_n'), 0.0)
    # ↑ 합계를 모을 칸들.
    near = lambda a: F.max_pool2d(a[:, None], 3, 1, 1)[:, 0]
    bs = torch.zeros(4, len(CHANNELS))
    # ↑ [추가 2026-12-12 밤] 격자 형식 채널별 (재현 맞은 칸, 정답 칸, 정밀 맞은 칸, 예측 칸). ±1칸(2.5cm) 어긋남은 맞음 = 약 3cm 기준
    # ↑ 격자에서 표시된 칸을 주변 한 칸씩 넓히는 함수(±1칸 어긋남은 맞은 것으로 치려고).
    for b in batches:
        # ↑ 묶음을 하나씩.
        b = finish({k: v.to(dev, non_blocking=True) for k, v in b.items()})
        # ↑ [바꿈 2026-12-13] 사진 변형·그물 입력·격자 그림은 GPU에서(gpu_aug.finish)
        # ↑ 계산 장치로 옮긴다.
        with torch.autocast(dev, enabled=dev == 'cuda'):
            # ↑ GPU에서는 반정밀도 숫자를 섞어 빠르게 계산한다(AMP).
            o = model(b['img'], b['scan'], b['us'])
            # ↑ 그물의 답.
        c = b['conf']
        # ↑ 채점 여부.
        m = b['lane_vis'] * c[:, 0, None, None]
        # ↑ 위치를 채점할 차선 점.
        s['se'] += float(((o['lane_y'] - b['lane_y'])**2 * m).sum())
        # ↑ 차선 y 오차의 제곱 합.
        s['n'] += float(m.sum())
        s['in3'] += float((((o['lane_y'] - b['lane_y']).abs() < .03) * m).sum())   # 차선 오차 3cm 안
        # ↑ 채점한 차선 점 수.
        s['vis'] += float((((o['lane_vis'] > 0) == (b['lane_vis'] > 0)) * c[:, 0, None, None]).sum())
        # ↑ '보이는가'를 맞힌 점 수.
        s['vis_n'] += float(c[:, 0].sum()) * 30
        # ↑ 채점한 점 수(사진당 30점).
        s['ex'] += float((((o['stop'][:, 0] > 0) == (b['stop_exists'] > 0)) * c[:, 1]).sum())
        # ↑ 정지선 있음/없음을 맞힌 사진 수.
        s['ex_n'] += float(c[:, 1].sum())
        # ↑ 정지선을 채점한 사진 수.
        s['d'] += float(((o['stop'][:, 1] - b['stop_dist']).abs() * c[:, 1] * b['stop_exists']).sum())
        # ↑ 정지선 거리 오차 합(정지선이 있는 사진만).
        s['d_n'] += float((c[:, 1] * b['stop_exists']).sum())
        # ↑ 정지선이 있는 사진 수.
        s['li'] += float(((o['light'].argmax(1) == b['light']) * c[:, 2]).sum())
        # ↑ 신호를 맞힌 사진 수.
        s['li_n'] += float(c[:, 2].sum())
        # ↑ 신호를 채점한 사진 수.
        p, g = (o['grid'] > 0).float() * c[:, 3, None, None], b['grid'] * c[:, 3, None, None]
        # ↑ 예측 격자(점수 0 초과 = 장애물)와 정답 격자.
        s['hit'] += float((g * near(p)).sum())
        # ↑ 정답 칸 중 예측이 ±1칸 안에 있는 칸 수.
        s['g'] += float(g.sum())
        # ↑ 정답 칸 수.
        s['good'] += float((p * near(g)).sum())
        # ↑ 예측 칸 중 정답이 ±1칸 안에 있는 칸 수.
        s['p'] += float(p.sum())
        # ↑ 예측 칸 수.
        f = b['grid_front'] * c[:, 3, None, None]
        s['fh'] += float((f * near(p)).sum())
        s['fg'] += float(f.sum())
        # ↑ 라이다·카메라가 보는 칸만 따로 센 재현(위치를 알 수 있는 칸).
        cm = c[:, [3, 0, 0, 0, 1], None, None]
        pb, gb = (o['bev'] > 0).float() * cm, (b['bev'] > .5).float() * cm
        # ↑ 정답도 예측도 50% 넘는 칸(±1칸 허용).
        #   [수정 2026-12-13 사용자] 전에는 정답을 띠 가운데(값 1, 한 칸)만 봐서, 정답 띠(약 3칸)를 그대로 칠해도 정밀도가 20~40%로 나왔다.
        #   e20 그물을 이 기준으로 다시 재면 선 채널 정밀 95~98%. 장애물 채널은 정답이 0/1이라 그대로
        nb = lambda a: F.max_pool2d(a, 3, 1, 1)
        bs += torch.stack([(gb * nb(pb)).sum((0, 2, 3)), gb.sum((0, 2, 3)), (pb * nb(gb)).sum((0, 2, 3)), pb.sum((0, 2, 3))]).cpu()
        mk, rk = US_MASK.to(dev), US_R.to(dev)
        rr = torch.where((p[:, None] > 0) & mk[None], rk[None], torch.full_like(rk[None], 99.)).amin((2, 3))
        pd = torch.where(rr < 99., rr, torch.zeros_like(rr))
        t = b['us_true']
        right = ((t == 0) & (pd == 0)) | ((t > 0) & (pd > 0) & ((pd - t).abs() < US_TOL))
        s['us'] += float((right.float() * c[:, 3, None]).sum())
        s['us_n'] += float(c[:, 3].sum()) * 6
        # ↑ 초음파 6개별: 그물 격자에서 부채꼴 안 가장 가까운 칸 거리가 정답 거리와 10cm 안인지(둘 다 '없음'도 맞음).
        # ↑ 예측 칸 수.
    div = lambda a, n: s[a] / max(s[n], 1)
    # ↑ 나누기(0으로 나누지 않게).
    return {'차선RMSE(cm)': 100 * div('se', 'n')**.5, '차선3cm(%)': 100 * div('in3', 'n'), '차선vis(%)': 100 * div('vis', 'vis_n'), '정지선있음(%)': 100 * div('ex', 'ex_n'),
            '정지선거리오차(cm)': 100 * div('d', 'd_n'), '신호(%)': 100 * div('li', 'li_n'),
            '격자재현(%)': 100 * div('hit', 'g'), '격자정밀(%)': 100 * div('good', 'p'),
            '격자재현앞(%)': 100 * div('fh', 'fg'), '초음파거리(%)': 100 * div('us', 'us_n'),
            **{f'{n}재현(%)': float(100 * bs[0, k] / bs[1, k].clamp(min=1)) for k, n in enumerate(CHANNELS)},
            **{f'{n}정밀(%)': float(100 * bs[2, k] / bs[3, k].clamp(min=1)) for k, n in enumerate(CHANNELS)}}
    # ↑ 항목별 지표. 재현=정답 칸을 얼마나 찾았나, 정밀=예측한 칸이 얼마나 맞았나.


# ■ 역할: 98% 기준(2026-12-12 사용자): 차선 3cm 안·차선 vis·정지선 있음·신호·격자 재현·격자 정밀 모두 98% 이상
def pass98(m):
    # [수정 2026-12-12] 격자 재현을 둘로 나눔(사용자 결정): 라이다·카메라 칸은 위치(±1칸), 초음파는 거리(10cm)로
    return all(m[k] >= 98 for k in ('차선3cm(%)', '차선vis(%)', '정지선있음(%)', '신호(%)', '격자재현앞(%)', '초음파거리(%)', '격자정밀(%)'))


# ■ 역할: 지표 표를 한 줄 글자로 만든다.
def show(m):
    return '  '.join(f'{k} {v:.2f}' for k, v in m.items())
    # ↑ '이름 값' 을 이어 붙인다.


# ■ 역할: 학습 본체.
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    # ↑ '--'로 시작하지 않는 값들: 촬영 폴더, 저장 파일, 에폭 수.
    src, dst, epochs = args[0], args[1], int(args[2]) if len(args) > 2 else 200
    # ↑ 에폭(전체 사진을 한 바퀴 보는 횟수)은 안 적으면 200.
    rows = [json.loads(l) for l in open(os.path.join(src, 'samples.jsonl'))]
    # ↑ 사진 기록을 모두 읽는다.
    seeds = sorted({r['scene'] for r in rows})
    # ↑ 장면 번호 목록.
    # [수정 2026-12-12] 이유: 공식 트랙 장면과 어려운 맵 장면(번호가 더 큼)을 섞으면 '뒤쪽 20%'가 전부 어려운 장면이 된다
    #   → 번호순 5개마다 하나씩 떼서 두 종류가 고루 들어가게 함
    # [수정 2026-12-14] 번호순 5개마다 → 장면 번호 % 5 == 4. 이유: 일부 묶음(pairA)으로 학습한 그물을 전체 묶음(pairAll)에서 이어 학습할 때
    #   묶음마다 평가 장면이 달라져 이미 배운 장면이 평가에 섞였다. 번호 자체로 나누면 어느 묶음에서든 같은 장면이 평가(장면 번호는 묶음마다 연속)
    val = set() if '--all' in sys.argv else set([s for s in seeds if s % 5 == 4] or seeds[-1:])
    # ↑ 검증용 장면: 5개마다 하나(20%). 장면 단위로 떼어야 같은 장면의 비슷한 사진이 양쪽에 섞이지 않는다.
    train_rows = [r for r in rows if r['scene'] not in val]
    # ↑ 학습용 사진.
    test_rows = [r for r in rows if r['scene'] in val] or train_rows
    # ↑ 평가용 사진: 검증용. --all이면 학습 사진 그대로.
    # [추가 2026-12-13] --val=<파일>: 평가 사진 목록을 따로(경로는 src 기준). 이때 samples.jsonl은 전부 학습. 어려운 사진 위주 묶음(m1_shots_hard1)을 평소 검증과 같은 사진으로 비교하려고
    vf = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--val=')), None)
    if vf:
        val, train_rows, test_rows = {'따로'}, rows, [json.loads(l) for l in open(os.path.join(src, vf))]
    where = '학습과 같은 사진' if not val else (f'목록 {vf}' if vf else f'검증 장면 {sorted(val)}')
    print(f'학습 {len(train_rows)}장, 평가 {len(test_rows)}장({where})')
    # ↑ 장수를 알린다.
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # ↑ GPU가 있으면 GPU로.
    torch.manual_seed(0)
    # ↑ 난수를 고정해 다시 돌려도 같은 결과가 나오게 한다.
    model = Model().to(dev)
    # ↑ 그물을 만든다(몸통은 ImageNet으로 미리 배운 값).
    opt_val = lambda name: next((a.split('=', 1)[1] for a in sys.argv if a.startswith(f'--{name}=')), None)
    if opt_val('init'):                                      # --init=<pt>: 저장된 그물에서 이어서 학습
        sd = torch.load(opt_val('init'), map_location=dev)
        reset = tuple(opt_val('reset').split(',')) if opt_val('reset') else ()
        # --reset=<부품,...>: 그 부품만 처음 값으로 둔다. 2026-12-12 격자 정답이 틀렸던(로비 가구 누락) 그물에서
        #   차선·정지선·신호는 이어 쓰고 격자 출력부만 새로 배우게 하려고
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(reset)}, strict=not reset)
        print(f'이어서 학습: {opt_val("init")}' + (f', 새로 배움: {", ".join(reset)}' if reset else ''))
    ds = Shots(src, train_rows, '--clean' not in sys.argv)
    if opt_val('real'):                                      # --real=<목록>: 주최측 사진을 묶음의 약 15%로 섞음(신호등만 채점)
        real = Real(opt_val('real'), Shots(src, train_rows[:1], False))
        k = max(1, round(.15 / .85 * len(ds) / len(real)))
        ds = ConcatDataset([ds] + [real] * k)
        print(f'주최측 사진 {len(real)}장 × {k}번 섞음')
    train = loader(ds, True)
    # ↑ 학습용: 변형을 입히고(--clean이면 끔) 순서를 섞는다.
    test = loader(Shots(src, test_rows, False), False)
    # ↑ 평가용: 변형 없이 밝기만 맞춘 사진.
    cont = float(opt_val('cont')) if opt_val('cont') else None
    # ↑ [추가 2026-12-13 사용자: 학습 중인 그물에 새 사진을 더해 이어 학습] --cont=<보폭>: 키우는 구간 없이 그 보폭에서 시작해 줄인다
    #   (처음부터 키우면 이미 배운 값이 흔들림)
    opt = torch.optim.AdamW(model.parameters(), cont or LR, weight_decay=1e-4)
    # ↑ 그물의 값을 조금씩 고치는 도구.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cont or LR, total_steps=epochs * len(train),
                                                **(dict(pct_start=1e-4, div_factor=1.0) if cont else dict(pct_start=0.1)))
    # ↑ 보폭을 처음 10% 동안 키웠다가 끝까지 천천히 줄인다. --cont면 바로 줄이기 시작
    scaler = torch.amp.GradScaler(dev, enabled=dev == 'cuda')
    # ↑ 반정밀도 계산(AMP)에서 숫자가 너무 작아지지 않게 돕는 도구.
    for ep in range(1, epochs + 1):
        # ↑ 에폭을 하나씩.
        model.train()
        # ↑ 학습 상태로 바꾼다.
        total = {}
        # ↑ 항목별 손실 합계.
        for b in train:
            # ↑ 사진 묶음을 하나씩.
            with torch.no_grad():
                b = finish({k: v.to(dev, non_blocking=True) for k, v in b.items()})
            # ↑ [바꿈 2026-12-13] 사진 변형·그물 입력·격자 그림은 GPU에서(gpu_aug.finish)
            # ↑ 계산 장치로 옮긴다.
            with torch.autocast(dev, enabled=dev == 'cuda'):
                # ↑ AMP.
                out = model(b['img'], b['scan'], b['us'])
                # ↑ 그물의 답.
            loss, parts = loss_fn(out, b)
            # ↑ 손실(전체, 항목별).
            opt.zero_grad()
            # ↑ 지난번 기울기를 지운다.
            scaler.scale(loss).backward()
            # ↑ 손실을 줄이려면 각 값을 어느 쪽으로 고쳐야 하는지 계산한다.
            scaler.step(opt)
            # ↑ 값을 고친다.
            scaler.update()
            # ↑ AMP 배율을 조정한다.
            sched.step()
            # ↑ 보폭을 일정표대로 바꾼다.
            for k, v in parts.items():
                total[k] = total.get(k, 0.0) + v.detach() / len(train)
                # ↑ 항목별 손실 평균을 모은다. [수정 2026-12-14] GPU에 모아 둔다(.item()은 걸음마다 GPU를 기다리게 해서 GPU가 70%만 일했다)
        print(f'  에폭 {ep}/{epochs} {time.strftime("%H:%M:%S")}', flush=True)   # [추가 2026-12-13 사용자] 진행 보기 창(~/cle53_data/progress.py)이 읽음
        if ep % 20 == 0 or ep == epochs:
            # ↑ 20에폭마다, 그리고 마지막에 아래를 실행한다.
            print(f'[{ep}/{epochs}] 손실 ' + ' '.join(f'{k} {float(v):.3f}' for k, v in total.items()), flush=True)
            # ↑ 항목별 손실.
            m = evaluate(model, test, dev)
            print('   평가: ' + show(m), flush=True)
            # ↑ 항목별 지표.
            torch.save(model.state_dict(), dst)
            if pass98(m) and not os.path.exists(dst[:-3] + '_pass98.pt'):   # 98% 기준을 처음 통과한 그물을 따로 백업
                torch.save(model.state_dict(), dst[:-3] + '_pass98.pt')
                print(f'   [98% 기준 통과] 백업 {dst[:-3]}_pass98.pt', flush=True)
            # ↑ 그물의 값을 파일로 저장한다.


if __name__ == '__main__':
    # ↑ 이 파일을 직접 실행했을 때만 아래를 실행한다.
    main()
    # ↑ main()을 실행한다.
