"""미션1 후방 그물: 후방 카메라 사진 한 장 → 후방 차선 3칸 [보임 점수, 좌우 위치(m), 방향(rad)].
(2026-12-14 사용자: 후방도 인지 그물이 맡는다. 출력은 영상처리 rear_lane.py와 같은 3칸이라 판단부 입력 모양 그대로)

전방 그물과 따로인 작은 그물이다. 그래서 전방 사진과 같은 위치에서 찍을 필요가 없다(후방 사진만 따로, docs/mission1/다른노트북_후방촬영.md).
정답은 촬영한 차 위치와 트랙 모양에서 계산한다(판단부 2D 가짜 인지 FakePerception.rear_lane과 같은 정의, 잡음 없음).

학습(저장소 루트, ROS 환경):
  timeout 36000 python3 -m mission1.rear_net train <저장 .pt> <에폭> <촬영 폴더 글롭>...   예: ~/cle53_data/m1_shots_rear_60000_*
평가만: python3 -m mission1.rear_net eval <.pt> <촬영 폴더 글롭>...
검증 장면 = 장면 번호순 5개마다 하나(전방 train.py와 같은 나누기), 학습에 안 씀."""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.interfaces import VehicleState
from mission1.augment import RENDER_K, venue_look
from mission1.fake_perception import P, rear_seen
from mission1.scene import cached_track

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'simulation_pkg'))
from simulation_pkg.camera_sim_node import METER_W, glare, sun_in_camera  # noqa: E402

IN_W, IN_H = 256, 144                  # 그물 입력 크기(원본 1024×576의 1/4). 후방 차선은 굵고 가까워 이 정도면 충분(추정)
BACK = 0.75                            # 차 뒤 0.75m 지점의 차로 기준(FakePerception.rear_lane과 같음)
CAM = P['rear_camera']                 # 후방 카메라 위치·각도(sim2d.yaml)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ■ 역할: 정답. 차 뒤 0.75m의 가장 가까운 차로 중심과 차의 좌우 차이·방향 차이. 양옆 선이 화면에 안 들어오면 '안 보임'
def rear_truth(tr, pose):
    st = VehicleState(*pose)
    (s,), (d,) = tr.project(st.to_world([[-BACK, 0.0]]))
    # ↑ 차 뒤 0.75m 지점이 트랙을 따라 몇 m(s), 중심에서 옆으로 몇 m(d)인지
    _, h = tr.xy(s)
    off = min((d - tr.lane_d(k) for k in (0, 1)), key=abs)
    # ↑ 두 차로 중심 중 가까운 쪽과의 차이
    if not rear_seen(1.15 + CAM['x'], tr.lane_pitch / 2 - abs(off)):
        return np.float32([0, 0, 0])
    head = (st.yaw - h + np.pi) % (2 * np.pi) - np.pi
    return np.float32([1, off, head])


# ■ 역할: 학습용 사진 변형. 실차 후방 웹캠(자동노출)과 시뮬 camera_sim_node를 흉내: 역광 → 자동노출 → 색조 → 대회장 모습 → 흐림·잡음
def augment(raw, scene, pose, rng):
    img = raw.astype(np.float32)
    q = (0.0, 0.0, np.sin(pose[2] / 2), np.cos(pose[2] / 2))
    sun = rng.uniform(0, 1.5) * max(scene['sun']['diffuse']) / RENDER_K
    g = glare(sun_in_camera(scene['sun']['direction'], q, np.pi, CAM['pitch']), sun)
    # ↑ 후방 카메라 방향(yaw π, 아래로 37°)으로 본 해의 역광(전방 augment_image와 같은 함수)
    if g is not None:
        img += (g * RENDER_K)[..., None]
    meter = (cv2.cvtColor(np.clip(img, 0, 255), cv2.COLOR_BGR2GRAY) * METER_W).sum()
    img *= np.clip(rng.uniform(95, 190) / max(meter, 1.0), 0.5, 15)
    # ↑ 자동노출: 가운데 위주 밝기를 95~190 중 무작위 목표로(전방과 같은 범위)
    blue = rng.uniform(-.06, .24)
    img *= np.array([1 + blue, 1 + rng.uniform(-.1, .1), 1 - blue * .4], np.float32)
    venue_look(img, rng, np.ones(img.shape[:2], np.float32))
    # ↑ 대회장 바닥(검붉은 색조·천 주름·반사광). 후방 사진은 거의 바닥이라 화면 전체에 입힘
    if rng.random() < .3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.6, 1.8))
    img += rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(0, 6)
    return np.clip(img, 0, 255).astype(np.uint8)


# ■ 역할: [추가 2026-12-14 사용자: 후방 변형도 GPU로] GPU 변형 계획(일꾼). augment와 같은 순서로 난수를 뽑고 무작위 값·작은 그림만 만든다.
#   원본 크기 화소 계산은 finish_gpu가 묶음째로(전방 gpu_aug와 같은 _one). 다른 점(의도): 화소 노이즈는 GPU 난수(값만 다르고 분포 같음)
def plan(raw, scene, pose, rng):
    from mission1.gpu_aug import I, QH, QW, blank, glare_low
    h, w = raw.shape[:2]
    p = blank()
    v = p['pv']
    v[I['aug']] = 1
    q = (0.0, 0.0, np.sin(pose[2] / 2), np.cos(pose[2] / 2))
    sun = rng.uniform(0, 1.5) * max(scene['sun']['diffuse']) / RENDER_K
    if sun > 0:                                       # glare()는 세기 0 이하면 None
        v[I['glare']] = 1
        p['glow'] = glare_low(sun_in_camera(scene['sun']['direction'], q, np.pi, CAM['pitch']), sun)
    v[I['gain_u']] = rng.uniform(95, 190)
    v[I['blue']] = rng.uniform(-.06, .24)
    v[I['green']] = rng.uniform(-.1, .1)
    # --- venue_look(바닥 = 화면 전체, 같은 순서) ---
    if rng.random() < .25:
        v[I['red_on']], v[I['red_k']] = 1, rng.uniform(.1, .35)
    if rng.random() < .7:
        c = np.zeros((QH, QW), np.float32)
        for _ in range(rng.integers(2, 9)):
            pts = rng.uniform([0, 0], [w // 4, h // 4], (rng.integers(3, 6), 2)).astype(np.int32)
            cv2.polylines(c, [pts], False, 1.0, int(rng.integers(1, 4)))
        if rng.random() < .3:
            pts = rng.uniform([0, 0], [w // 4, h // 4], (3, 2)).astype(np.int32)
            cv2.polylines(c, [pts], False, 2.5, int(rng.integers(5, 10)))
        c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1.5, 4))
        a = rng.uniform(0, 2 * np.pi)
        e = np.cos(a) * cv2.Sobel(c, cv2.CV_32F, 1, 0) + np.sin(a) * cv2.Sobel(c, cv2.CV_32F, 0, 1)
        p['quart'][0] = e / (np.abs(e).max() + 1e-6)
        v[I['wr_on']], v[I['wr_s']] = 1, rng.uniform(.06, .30)
        if rng.random() < .4:
            p['quart'][1], p['quart'][2] = cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1)
            p['zone'] = rng.uniform(0, 1, (3, 4)).astype(np.float32)
            v[I['warp_on']], v[I['warp_amp']] = 1, rng.uniform(4, 20)
    if rng.random() < .4:
        s = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(1, 4)):
            cv2.ellipse(s, (int(rng.uniform(0, w)), int(rng.uniform(h * .3, h))),
                        (int(rng.uniform(20, 120)), int(rng.uniform(4, 25))), rng.uniform(-40, 40), 0, 360, 1.0, -1)
        p['masks'] |= (s > 0).astype(np.uint8) * 2
        v[I['refl_on']], v[I['refl_sig']], v[I['refl_str']] = 1, rng.uniform(6, 20), rng.uniform(20, 90)
    if rng.random() < .3:
        v[I['blur_on']], v[I['blur_sig']] = 1, rng.uniform(.6, 1.8)
    # CPU판은 여기서 standard_normal(사진 크기)을 먼저 뽑는다. GPU판은 노이즈를 GPU 난수로 만들어 뽑지 않음
    v[I['noise']] = rng.uniform(0, 6)
    return p


_RC = {}


# ■ 역할: 묶음 마무리(GPU). b = 일꾼이 낸 dict(raw=(B,H,W,3) uint8 + 계획). augment → to_input과 같은 계산 → (B, 3, 144, 256) 0~1 RGB
def finish_gpu(b, dev, noise=True):
    from mission1.gpu_aug import _area, _consts, _one
    from mission1.labels import H, W
    if dev not in _RC:
        c = dict(_consts(dev))
        c['floor'] = torch.ones_like(c['floor'])                     # 후방은 화면 전체가 바닥(augment의 venue_look(floor=1)과 같음)
        c['ry'], c['rx'] = (torch.as_tensor(_area(s, d), dtype=torch.float32, device=dev) for s, d in ((H, IN_H), (W, IN_W)))
        _RC[dev] = c
    c = _RC[dev]
    imgs = []
    for n in range(len(b['raw'])):
        img = b['raw'][n].to(dev, non_blocking=True).permute(2, 0, 1).float()
        img = _one(img, b['pv'][n].numpy(), b['masks'][n].to(dev), b['quart'][n].to(dev), b['zone'][n].to(dev), b['glow'][n].to(dev), c, noise)
        imgs.append(img)
    img = torch.round(c['ry'] @ torch.stack(imgs) @ c['rx'].T)
    # ↑ to_input의 cv2.resize(INTER_AREA, uint8 반올림)
    return img.flip(1) / 255
    # ↑ BGR → RGB, 0~1


GPU_AUG = os.environ.get('REAR_GPU_AUG', '1') == '1'   # [추가 2026-12-14] 0이면 예전 CPU 변형(비교·확인용)


# ■ 역할: 평가·실행용 밝기 맞춤. 실행 때 후방 사진은 이미 자동노출을 거쳐 오므로(camera_sim_node·실차 웹캠) 그대로 둔다(auto=False)
def expose(raw, target=125.0):
    meter = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32) * METER_W).sum()
    return np.clip(raw.astype(np.float32) * np.clip(target / max(meter, 1.0), 0.5, 15), 0, 255).astype(np.uint8)


def to_input(img):
    """BGR 사진(아무 크기) → 그물 입력 (3, 144, 256) float"""
    x = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


# ■ 역할: 작은 그물. 144×256 → 다섯 번 절반으로(5×8) → 숫자 3개
class RearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(block(3, 24), block(24, 32), block(32, 64), block(64, 96), block(96, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 5 * 8, 128), nn.ReLU(inplace=True), nn.Linear(128, 3))

    def forward(self, x):
        """x = (장수, 3, 144, 256) 0~1. 답 = (장수, 3) [보임 점수(>0이면 보임), 위치 m, 방향 rad]"""
        return self.head(self.body((x - MEAN.to(x.device)) / STD.to(x.device)))


class Shots(Dataset):
    def __init__(self, rows, aug):
        self.rows, self.aug, self.rng = rows, aug, np.random.default_rng(0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows[k]
        raw = cv2.imread(r['path'])
        if self.aug and GPU_AUG:                      # 일꾼은 계획만, 화소 계산은 학습 반복에서 finish_gpu(GPU)
            return dict(raw=torch.from_numpy(raw), **plan(raw, r['sc'], r['pose'], self.rng)), torch.from_numpy(r['y'])
        img = augment(raw, r['sc'], r['pose'], self.rng) if self.aug else expose(raw)
        return to_input(img), torch.from_numpy(r['y'])


def load(globs):
    """촬영 폴더들 → (학습, 검증) 줄 목록. 줄마다 사진 경로·장면·자세·정답"""
    allr = []
    for f in sorted({f for g in globs for f in glob.glob(os.path.join(os.path.expanduser(g), 'samples.jsonl'))}):
        d = os.path.dirname(f)
        sc = {s['seed']: s for s in map(json.loads, open(os.path.join(d, 'scenes.jsonl')))}
        tracks = {}
        for r in map(json.loads, open(f)):
            s = sc[r['scene']]
            tracks.setdefault(r['scene'], cached_track(s))
            if 'rear' not in r and 'shots_pair' in d + r['img']:
                continue                                             # 짝 촬영인데 후방 기록이 없는 줄은 건너뜀
            row = dict(path=os.path.join(d, r.get('rear', r['img'])), sc=s, pose=r['pose'], y=rear_truth(tracks[r['scene']], r['pose']))
            allr.append(dict(row, scene=r['scene']))
    val = {r['scene'] for r in allr if r['scene'] % 5 == 4}
    # ↑ 전방 train.py와 같은 나누기: 장면 번호 % 5 == 4를 평가로(같은 장면이 앞뒤 모두 평가에, 어느 묶음에서 나눠도 같은 장면, 2026-12-14)
    return [r for r in allr if r['scene'] not in val], [r for r in allr if r['scene'] in val]


def loss_fn(out, y):
    vis = F.binary_cross_entropy_with_logits(out[:, 0], y[:, 0])
    m = y[:, 0]
    reg = (F.smooth_l1_loss(out[:, 1] / .02, y[:, 1] / .02, reduction='none') +
           F.smooth_l1_loss(out[:, 2] / .02, y[:, 2] / .02, reduction='none'))
    # ↑ 위치는 2cm, 방향은 0.02rad(약 1.1°)를 1로 보고 오차를 잰다(2D 가짜 인지가 가정한 후방 오차와 같은 크기)
    return vis + (reg * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def evaluate(net, rows, dev):
    net.eval()
    outs, ys = [], []
    for x, y in DataLoader(Shots(rows, False), 64, num_workers=4):
        outs.append(net(x.to(dev)).float().cpu()); ys.append(y)
    net.train()
    o, y = torch.cat(outs).numpy(), torch.cat(ys).numpy()
    seen = y[:, 0] > .5
    both = seen & (o[:, 0] > 0)
    e_off, e_head = np.abs(o[both, 1] - y[both, 1]) * 100, np.degrees(np.abs(o[both, 2] - y[both, 2]))
    p = lambda a, q: float(np.percentile(a, q)) if len(a) else float('nan')
    return {'보임 맞힘(%)': 100 * float(((o[:, 0] > 0) == seen).mean()), '위치 오차 중앙(cm)': p(e_off, 50), '위치 오차 90%(cm)': p(e_off, 90),
            '방향 오차 중앙(°)': p(e_head, 50), '방향 오차 90%(°)': p(e_head, 90), '보임 비율(%)': 100 * float(seen.mean()), '장수': len(y)}


def main():
    cmd, pt = sys.argv[1], os.path.expanduser(sys.argv[2])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = RearNet().to(dev)
    if cmd == 'eval':
        net.load_state_dict(torch.load(pt, map_location=dev))
        _, va = load(sys.argv[3:])
        print('평가:', {k: round(v, 2) for k, v in evaluate(net, va, dev).items()}, flush=True)
        return
    epochs = int(sys.argv[3])
    tr, va = load(sys.argv[4:])
    print(f'학습 {len(tr)}장, 평가 {len(va)}장, {dev}, 변형 {"GPU" if GPU_AUG else "CPU"}', flush=True)
    dl = DataLoader(Shots(tr, True), 32, shuffle=True, num_workers=int(os.environ.get('REAR_WORKERS', 4)), drop_last=True, pin_memory=GPU_AUG,
                    persistent_workers=True, worker_init_fn=lambda i: setattr(dl.dataset, 'rng', np.random.default_rng(int(time.time() * 1e3) % 2**31 + i)))
    if os.environ.get('REAR_INIT'):                          # [추가 2026-12-14] 저장된 그물에서 이어서 학습(전방 train.py --init과 같음)
        net.load_state_dict(torch.load(os.environ['REAR_INIT'], map_location=dev))
        print('이어서 학습:', os.environ['REAR_INIT'], flush=True)
    cont = float(os.environ.get('REAR_CONT', 0)) or None
    # ↑ REAR_CONT=<보폭>: 키우는 구간 없이 그 보폭에서 시작해 줄인다(전방 --cont와 같음, 이미 배운 값이 흔들리지 않게)
    opt = torch.optim.AdamW(net.parameters(), cont or 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cont or 1e-3, total_steps=epochs * len(dl),
                                                **(dict(pct_start=1e-4, div_factor=1.0) if cont else {}))
    for ep in range(1, epochs + 1):
        tot = 0.0
        for x, y in dl:
            x = finish_gpu(x, dev) if GPU_AUG else x.to(dev)
            loss = loss_fn(net(x), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        print(f'[{ep}/{epochs}] {time.strftime("%H:%M:%S")} 손실 {tot / len(dl):.4f}', flush=True)
        if ep % 10 == 0 or ep == epochs:
            torch.save(net.state_dict(), pt)
            print('   평가:', {k: round(v, 2) for k, v in evaluate(net, va, dev).items()}, flush=True)


if __name__ == '__main__':
    main()
