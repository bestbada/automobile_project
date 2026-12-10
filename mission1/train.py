"""미션 1 인지부 그물 학습.
실행(저장소 루트): timeout 3600 python3 -m mission1.train <촬영 폴더> <저장할 .pt> [에폭=200] [--clean] [--all]
  --clean: 변형(노이즈·역광·색조)을 끄고 밝기만 맞춘 사진으로 학습한다(ROS 환경이 없어도 된다).
  --all  : 검증용을 떼지 않고 전부 학습하고, 같은 사진으로 평가한다(외울 수 있는지 보는 '과적합 시험').
기본은 장면 번호 기준 뒤쪽 20% 장면을 검증용으로 떼어 놓고, 학습에는 쓰지 않는다."""
import json
# ↑ 촬영 기록 파일을 읽는 데 쓴다.
import os
# ↑ 파일 경로를 이어 붙이는 데 쓴다.
import sys
# ↑ 실행할 때 함께 적은 값(폴더 이름 등)을 읽는다.

import cv2
# ↑ 사진 파일을 읽는다.
import numpy as np
# ↑ 수학 도구.
import torch
# ↑ 신경망 도구.
import torch.nn.functional as F
# ↑ 평가에서 '주변 한 칸까지 넓히기'에 쓴다.
from torch.utils.data import DataLoader, Dataset, get_worker_info
# ↑ 사진을 여러 일꾼(워커)이 나눠 읽어 묶음으로 건네주는 도구.

from mission1.labels import brighten, label
# ↑ 사진 밝기 맞추기, 정답 계산.
from mission1.model import Model, loss_fn, prep
# ↑ 그물, 손실 계산, 사진 → 그물 입력 변환.
from mission1.scene import scene_track
# ↑ 장면 표 → 트랙 지도.

BATCH, WORKERS, LR = 16, 10, 5e-4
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
            self.tracks[r['scene']] = scene_track(sc)
            # ↑ 만들어서 넣어 둔다.
        img, scan, us = cv2.imread(os.path.join(self.src, r['img'])), np.float32(r['scan']), np.float32(r['us'])
        # ↑ 사진 원본, 라이다 360개, 초음파 6개.
        if self.aug:
            # ↑ 변형을 켰으면 아래를 실행한다.
            from mission1.augment import augment_image, augment_sensors
            # ↑ 변형 함수(ROS 환경이 필요해서 쓸 때만 불러온다).
            img = augment_image(img, sc, r['pose'], self.rng)
            # ↑ 사진에 역광·밝기·색조·흐림·노이즈를 무작위로 입힌다.
            scan, us = augment_sensors(scan, us, self.rng)
            # ↑ 센서값도 조금 틀리거나 빠지게 한다.
        else:
            img = brighten(img)
            # ↑ 변형을 껐으면 어두운 원본의 밝기만 맞춘다.
        lab = label(sc, r['pose'], self.tracks[r['scene']])
        # ↑ 정답. 차 위치(pose)는 정답 계산에만 쓰고 그물에는 넣지 않는다.
        t = torch.from_numpy
        # ↑ numpy 배열 → 텐서 변환 함수의 짧은 이름.
        return dict(img=prep(img), scan=t(scan), us=t(us), lane_y=t(lab.lane_y), lane_vis=t(lab.lane_vis),
                    stop_exists=torch.tensor(float(lab.stopline_exists)), stop_dist=torch.tensor(float(lab.stopline_dist)),
                    light=torch.tensor(int(lab.light_state)), grid=t(lab.occ_grid), conf=t(lab.conf))
        # ↑ 그물 입력 3가지 + 정답 7가지를 이름표와 함께 돌려준다. conf는 '채점 여부'다.


# ■ 역할: 사진 읽는 일꾼이 시작할 때 한 번 불린다. OpenCV가 혼자 여러 코어를 쓰지 않게 하고, 난수를 새로 정한다.
def seed_worker(_):
    cv2.setNumThreads(1)
    # ↑ 일꾼 10명이 각자 코어 하나만 쓰게 한다(서로 밀치면 오히려 느려진다).
    info = get_worker_info()
    # ↑ 이 일꾼의 정보.
    info.dataset.rng = np.random.default_rng(info.seed)
    # ↑ 일꾼마다·에폭마다 다른 씨앗(seed)으로 난수 생성기를 만든다 → 같은 변형이 되풀이되지 않는다.


# ■ 역할: 사진 묶음을 일꾼 10명으로 읽어 오는 장치를 만든다.
def loader(ds, shuffle):
    return DataLoader(ds, BATCH, shuffle=shuffle, num_workers=WORKERS, worker_init_fn=seed_worker)
    # ↑ shuffle=True면 매 에폭 순서를 섞는다. 일꾼은 에폭마다 새로 뜬다.


# ■ 역할: 그물의 실력을 항목별로 잰다. 정답의 conf가 0인 항목은 세지 않는다.
@torch.no_grad()
def evaluate(model, batches, dev):
    # ↑ batches=사진 묶음들, dev=계산 장치('cuda' 또는 'cpu').
    model.eval()
    # ↑ 평가 상태로 바꾼다.
    s = dict.fromkeys(('se', 'n', 'vis', 'vis_n', 'ex', 'ex_n', 'd', 'd_n', 'li', 'li_n', 'hit', 'g', 'good', 'p'), 0.0)
    # ↑ 합계를 모을 칸들.
    near = lambda a: F.max_pool2d(a[:, None], 3, 1, 1)[:, 0]
    # ↑ 격자에서 표시된 칸을 주변 한 칸씩 넓히는 함수(±1칸 어긋남은 맞은 것으로 치려고).
    for b in batches:
        # ↑ 묶음을 하나씩.
        b = {k: v.to(dev) for k, v in b.items()}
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
    div = lambda a, n: s[a] / max(s[n], 1)
    # ↑ 나누기(0으로 나누지 않게).
    return {'차선RMSE(cm)': 100 * div('se', 'n')**.5, '차선vis(%)': 100 * div('vis', 'vis_n'), '정지선있음(%)': 100 * div('ex', 'ex_n'),
            '정지선거리오차(cm)': 100 * div('d', 'd_n'), '신호(%)': 100 * div('li', 'li_n'),
            '격자재현(%)': 100 * div('hit', 'g'), '격자정밀(%)': 100 * div('good', 'p')}
    # ↑ 항목별 지표. 재현=정답 칸을 얼마나 찾았나, 정밀=예측한 칸이 얼마나 맞았나.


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
    val = set() if '--all' in sys.argv else set(seeds[-max(len(seeds) // 5, 1):])
    # ↑ 검증용 장면: 뒤쪽 20%. 장면 단위로 떼어야 같은 장면의 비슷한 사진이 양쪽에 섞이지 않는다.
    train_rows = [r for r in rows if r['scene'] not in val]
    # ↑ 학습용 사진.
    test_rows = [r for r in rows if r['scene'] in val] or train_rows
    # ↑ 평가용 사진: 검증용. --all이면 학습 사진 그대로.
    print(f'학습 {len(train_rows)}장, 평가 {len(test_rows)}장({"학습과 같은 사진" if not val else "검증 장면 " + str(sorted(val))})')
    # ↑ 장수를 알린다.
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # ↑ GPU가 있으면 GPU로.
    torch.manual_seed(0)
    # ↑ 난수를 고정해 다시 돌려도 같은 결과가 나오게 한다.
    model = Model().to(dev)
    # ↑ 그물을 만든다(몸통은 ImageNet으로 미리 배운 값).
    train = loader(Shots(src, train_rows, '--clean' not in sys.argv), True)
    # ↑ 학습용: 변형을 입히고(--clean이면 끔) 순서를 섞는다.
    test = loader(Shots(src, test_rows, False), False)
    # ↑ 평가용: 변형 없이 밝기만 맞춘 사진.
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    # ↑ 그물의 값을 조금씩 고치는 도구.
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * len(train), pct_start=0.1)
    # ↑ 보폭을 처음 10% 동안 키웠다가 끝까지 천천히 줄인다.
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
            b = {k: v.to(dev) for k, v in b.items()}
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
                total[k] = total.get(k, 0.0) + v.item() / len(train)
                # ↑ 항목별 손실 평균을 모은다.
        if ep % 20 == 0 or ep == epochs:
            # ↑ 20에폭마다, 그리고 마지막에 아래를 실행한다.
            print(f'[{ep}/{epochs}] 손실 ' + ' '.join(f'{k} {v:.3f}' for k, v in total.items()), flush=True)
            # ↑ 항목별 손실.
            print('   평가: ' + show(evaluate(model, test, dev)), flush=True)
            # ↑ 항목별 지표.
            torch.save(model.state_dict(), dst)
            # ↑ 그물의 값을 파일로 저장한다.


if __name__ == '__main__':
    # ↑ 이 파일을 직접 실행했을 때만 아래를 실행한다.
    main()
    # ↑ main()을 실행한다.
