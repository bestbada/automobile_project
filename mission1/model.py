"""미션 1 인지부 신경망: 사진 + 라이다 + 초음파 → 차선·정지선·신호등·장애물 격자.
- 사진은 resnet18(ImageNet으로 미리 배운 그물)로 읽어 1/4 크기의 '특징 지도' P를 만든다.
- 장애물 머리만 라이다·초음파를 함께 쓴다. 차선·정지선·신호등 머리는 사진만 쓴다.
- 차 위치(pose)는 입력으로 쓰지 않는다.
이 파일에 든 것: 입력 준비(prep, sensor_grid), 그물(Model), 손실(loss_fn), 출력 변환(to_output)."""
import cv2
# ↑ 사진 크기를 줄이는 데 쓴다.
import numpy as np
# ↑ 수학 도구.
import torch
# ↑ 신경망 도구 PyTorch.
import torch.nn as nn
# ↑ 신경망 층(conv 등)을 만드는 도구.
import torch.nn.functional as F
# ↑ 손실 계산·표본 뽑기 같은 함수 모음.
from torchvision.models import resnet18
# ↑ 사진을 읽는 몸통 그물.
from torchvision.ops import FrozenBatchNorm2d
# ↑ 몸통 안의 '정규화 층'을 미리 배운 값 그대로 고정해 두는 도구.

from common.interfaces import CELL, GRID_SHAPE, GRID_X, GRID_Y, LANE_X, NONE, PerceptionOutput
# ↑ 격자 칸 크기·범위, 차선 점의 x 위치, '신호 없음' 값, 인지 결과 양식.
from mission1.fake_perception import P
from mission1.bev import BEV_CELL, BEV_SHAPE, CHANNELS
assert BEV_SHAPE == (GRID_SHAPE[0] * 2, GRID_SHAPE[1] * 2) and BEV_CELL * 2 == CELL
# ↑ 격자 형식은 옛 격자와 범위가 같고 칸만 절반(2.5cm)이라는 가정을 확인한다
# ↑ 센서 설정표(라이다 위치·기울기, 초음파 위치·방향).
from mission1.labels import CAM, H, W, F as FOCAL, pixel
# ↑ 카메라 설정, 사진 크기(1024×576), 초점거리(픽셀), '3D 점 → 사진 속 위치' 계산 함수.

IMG_W, IMG_H = 768, 432
# ↑ 그물에 넣는 사진 크기(원본의 3/4).
COLS, ROWS = IMG_W // 4, IMG_H // 4
# ↑ 특징 지도 P의 크기: 가로 192칸, 세로 108칸.
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
# ↑ ImageNet 사진의 색 평균·퍼짐(빨·초·파). 미리 배운 그물이 익숙한 숫자 범위로 맞추는 데 쓴다.
LI = P['lidar']
# ↑ 라이다 설정(x 0.75, z 0.265, pitch 0.15708, fov 1.75라디안≈100°).
# 카메라가 왼쪽으로 돌아가 있어 칸마다 거리가 다르므로, (차선 점 10곳 × 192칸)마다 왼쪽 거리 y(m)를 미리 구해 둔다
CP, SP, CY, SY = np.cos(CAM['pitch']), np.sin(CAM['pitch']), np.cos(CAM['yaw']), np.sin(CAM['yaw'])
DX = (LANE_X - CAM['x'])[:, None]
TAN = (W / 2 - (np.arange(COLS) + .5) / COLS * W) / FOCAL
# ↑ 칸마다 카메라 정면에서 왼쪽으로 벗어난 정도(탄젠트).
Y_AT = (TAN * (CP * CY * DX + CAM['z'] * SP) + SY * DX) / (CY - TAN * CP * SY)
# ↑ labels.pixel의 식을 y에 대해 푼 것.
LANE_Y_AT = torch.tensor(Y_AT, dtype=torch.float32)
DX_T = torch.tensor(DX[:, 0], dtype=torch.float32)


# ■ 역할: 위의 반대. 차선 점의 왼쪽 거리 y(m)가 특징 지도의 몇 번째 칸에 찍히는지 구한다.
def lane_col(y):
    dx = DX_T.to(y.device)
    left, fwd = CY * y - SY * dx, CP * (CY * dx + SY * y) + CAM['z'] * SP
    return COLS / 2 - FOCAL * left / fwd * COLS / W


# ■ 역할: 카메라 사진(파·초·빨 순서, 0~255) 한 장을 그물 입력(3×432×768 숫자 표)으로 바꾼다.
def prep(img):
    # ↑ img=밝기 보정이나 변형을 마친 사진(576×1024×3).
    img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)[..., ::-1]
    # ↑ 768×432로 줄이고 색 순서를 빨·초·파로 뒤집는다.
    return torch.from_numpy(((img / np.float32(255) - MEAN) / STD).transpose(2, 0, 1).copy())
    # ↑ 0~1로 바꾸고 평균을 빼고 퍼짐으로 나눈 뒤, [색, 세로, 가로] 순서의 텐서로 만든다.


# ■ 역할: 차 기준 위치(x, y)가 격자의 몇 번째 칸인지와, 격자 안에 있는지를 구한다.
def cell(x, y, size=CELL, shape=GRID_SHAPE):
    # ↑ [추가 2026-12-12 밤] size·shape: 격자 형식(2.5cm, 180×200)에도 쓰려고. 두 격자는 시작점이 같다
    i, j = ((x - GRID_X[0]) / size).floor().long(), ((y - GRID_Y[0]) / size).floor().long()
    # ↑ i=앞뒤 방향 칸 번호(0~79), j=좌우 방향 칸 번호(0~59).
    return i, j, (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    # ↑ 칸 번호와 '격자 안인지' 참/거짓을 돌려준다.


# ■ 역할: 라이다 360개 값·초음파 6개 값을 90×100 격자 그림 3장(라이다 맞은 칸, 맞은 높이, 초음파 맞은 칸)으로 바꾼다.
def sensor_grid(scan, us, size=CELL, shape=GRID_SHAPE):
    # ↑ scan=(장수, 360) 거리(m). 0번이 -180°(뒤), 180번이 정면, 각도가 커질수록 왼쪽. us=(장수, 6). 0은 '감지 없음'.
    g = scan.new_zeros(len(scan), 3, *shape)
    # ↑ 모두 0인 빈 격자 3장을 사진 장수만큼 만든다.
    b = torch.arange(len(scan), device=scan.device)[:, None]
    # ↑ 몇 번째 사진인지 번호(아래에서 칸에 값을 적을 때 쓴다).
    a = torch.deg2rad(torch.arange(-180., 180., device=scan.device))
    # ↑ 라이다 광선 360개의 각도(라디안).
    fwd = scan * torch.cos(a)
    # ↑ 라이다 원판 위에서 앞쪽으로 나간 거리.
    x, y, z = LI['x'] + fwd * np.cos(LI['pitch']), scan * torch.sin(a), LI['z'] - fwd * np.sin(LI['pitch'])
    # ↑ 맞은 지점의 차 기준 위치. 라이다가 앞으로 11° 숙여져 있어 앞으로 갈수록 빛이 낮아진다(z≈0이면 바닥에 맞은 것).
    i, j, ok = cell(x, y, size, shape)
    # ↑ 맞은 지점의 칸 번호와 격자 안인지.
    ok &= (scan > LI['range'][0]) & (a.abs() < LI['fov'])
    # ↑ 너무 가까운 값·감지 없음(0)과, 차체에 가리는 옆·뒤쪽(±100° 밖)은 버린다.
    g[b.expand_as(i)[ok], 0, i[ok], j[ok]] = 1.0
    # ↑ 1번 그림: 라이다가 맞은 칸을 1로 표시한다.
    g[b.expand_as(i)[ok], 1, i[ok], j[ok]] = (z[ok] * 4).clamp(-1, 2)
    # ↑ 2번 그림: 맞은 높이(0.25m를 1로). 바닥에 맞은 것과 장애물에 맞은 것을 그물이 구별할 수 있게 한다.
    for k, (sx, sy, h) in enumerate(P['ultrasonic']):
        # ↑ 초음파 6개를 하나씩: 센서 위치(sx, sy)와 보는 방향 h.
        for da in np.linspace(-1, 1, 5) * P['ultrasonic_cone']:
            # ↑ 초음파는 방향을 정확히 모르므로 부채꼴(±7.5°) 안 5개 방향에 모두 표시한다.
            i, j, ok = cell(sx + us[:, k] * np.cos(h + da), sy + us[:, k] * np.sin(h + da), size, shape)
            # ↑ 그 방향으로 잰 거리만큼 간 지점의 칸 번호.
            ok &= us[:, k] > 0
            # ↑ '감지 없음'(0)은 버린다.
            g[b[:, 0][ok], 2, i[ok], j[ok]] = 1.0
            # ↑ 3번 그림: 초음파가 맞은 칸을 1로 표시한다.
    return g


# ■ 역할: [추가 2026-12-15 속도] sensor_grid의 실행용 빠른 판(사진 1장, 넘파이, 각도 cos·sin 미리 계산). 학습은 원래 판 그대로.
#   인지 노드가 1장씩 부를 때 작은 GPU 연산 수백 번(약 35ms)이 병목 → 0.6ms. 197장 비교에서 그물 출력(bev·차선·정지선·신호) 차이 0
#   (docs/mission1/추적/인지판단_속도/). 쓰는 곳: mission1/perception_node.py가 M.sensor_grid를 이것으로 바꿈
_A = np.deg2rad(np.arange(-180., 180., dtype=np.float32)); _CA, _SA = np.cos(_A), np.sin(_A); _FOV = np.abs(_A) < LI['fov']
_US = [(k, sx, sy, np.float32(np.cos(h + da)), np.float32(np.sin(h + da)))
       for k, (sx, sy, h) in enumerate(P['ultrasonic']) for da in np.linspace(-1, 1, 5) * P['ultrasonic_cone']]
_UK = np.array([u[0] for u in _US]); _UX, _UY, _UC, _USN = (np.float32([u[i] for u in _US]) for i in (1, 2, 3, 4))


def sensor_grid_np(scan, us, size=CELL, shape=GRID_SHAPE):
    """scan=(360,), us=(6,) 넘파이 → (1, 3, *shape) 넘파이"""
    g = np.zeros((1, 3, *shape), np.float32)
    fwd = scan * _CA
    x, y, z = np.float32(LI['x']) + fwd * np.float32(np.cos(LI['pitch'])), scan * _SA, np.float32(LI['z']) - fwd * np.float32(np.sin(LI['pitch']))
    i = np.floor((x - np.float32(GRID_X[0])) / np.float32(size)).astype(int)
    j = np.floor((y - np.float32(GRID_Y[0])) / np.float32(size)).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (scan > LI['range'][0]) & _FOV
    g[0, 0, i[ok], j[ok]] = 1.0
    g[0, 1, i[ok], j[ok]] = np.clip(z[ok] * 4, -1, 2)
    d = us[_UK]
    i = np.floor((_UX + d * _UC - np.float32(GRID_X[0])) / np.float32(size)).astype(int)
    j = np.floor((_UY + d * _USN - np.float32(GRID_Y[0])) / np.float32(size)).astype(int)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (d > 0)
    g[0, 2, i[ok], j[ok]] = 1.0
    return g


def sensor_grid_fast(scan, us, size=CELL, shape=GRID_SHAPE):
    """sensor_grid와 같은 부르는 법(텐서). 1장이 아니면 원래 판으로"""
    if len(scan) != 1:
        return sensor_grid(scan, us, size, shape)
    return torch.from_numpy(sensor_grid_np(scan[0].cpu().numpy(), us[0].cpu().numpy(), size, shape)).to(scan.device)


_MS = {}


def prep_gpu(img, dev):
    """[추가 2026-12-15 속도] prep과 같은 값, 정규화만 GPU에서(축소는 cv2 그대로: GPU 축소는 값이 달라 차선 최대 13.8cm 차). 18 → 3.9ms. (1, 3, H, W)"""
    if dev not in _MS:
        _MS[dev] = (torch.tensor(MEAN, device=dev).view(1, 3, 1, 1), torch.tensor(STD, device=dev).view(1, 3, 1, 1))
    m, s = _MS[dev]
    x = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return (torch.from_numpy(x).to(dev).permute(2, 0, 1)[None].flip(1).float() / 255 - m) / s
    # ↑ (장수, 3, 80, 60) 격자 그림을 돌려준다.


# ■ 역할: 3×3 conv 한 층 + ReLU를 짧게 만드는 도우미.
def conv(a, b, k=3):
    # ↑ a=들어오는 채널 수, b=나가는 채널 수, k=창 크기(숫자 하나 또는 (세로, 가로)).
    pad = (k[0] // 2, k[1] // 2) if isinstance(k, tuple) else k // 2
    # ↑ 그림 크기가 줄지 않게 가장자리를 채우는 폭.
    return nn.Sequential(nn.Conv2d(a, b, k, padding=pad), nn.ReLU(inplace=True))
    # ↑ conv(주변 칸을 모아 새 값을 만드는 층)와 ReLU(음수를 0으로)를 묶어 돌려준다.


# ■ 역할: 인지부 그물 본체. forward(사진, 라이다, 초음파) → 차선·정지선·신호등·장애물 답(숫자 표 묶음).
class Model(nn.Module):
    def __init__(self, pretrained=True):
        # ↑ pretrained=True면 ImageNet으로 미리 배운 값을 읽는다(시험에서는 False로 인터넷·파일 없이 만든다).
        super().__init__()
        # ↑ PyTorch 그물의 기본 준비.
        r = resnet18(weights='IMAGENET1K_V1' if pretrained else None, norm_layer=FrozenBatchNorm2d)
        # ↑ resnet18을 만든다. 정규화 층은 고정(사진을 몇 장씩 묶어 넣든 결과가 같게).
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        # ↑ 몸통 첫 부분: 사진을 1/4 크기로 줄인다.
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        # ↑ 몸통 1~3단: 각각 1/4(64채널), 1/8(128채널), 1/16(256채널) 크기의 특징 지도를 낸다. 4단은 쓰지 않는다.
        self.lat = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256)])
        # ↑ 세 지도의 채널 수를 64로 맞추는 층.
        self.smooth = conv(64, 64)
        # ↑ 세 지도를 더한 뒤 다듬는 층.
        self.lane_head = nn.Sequential(conv(64, 64, (3, 7)), conv(64, 64, (3, 7)), nn.Conv2d(64, 6, 1))
        # ↑ 차선 머리: 옆으로 넓은 창으로 두 번 보고, 선 3개의 '어느 열인가' 점수 + '보이는가' 점수(합 6장)를 낸다.
        self.stop_head = nn.Sequential(conv(256, 32, 1), nn.AdaptiveAvgPool2d((9, 6)), nn.Flatten(),
                                       nn.Linear(32 * 54, 64), nn.ReLU(inplace=True), nn.Linear(64, 2))
        # ↑ 정지선 머리: 1/16 지도를 세로 9 × 가로 6칸으로 뭉친 뒤 숫자 2개(있음 점수, 거리 m)를 낸다.
        self.light_head = nn.Sequential(conv(128, 64), nn.Conv2d(64, 3, 1))
        # ↑ 신호등 머리: 1/8 지도의 위쪽 부분에서 칸마다 없음/빨강/초록 점수를 낸다.
        self.grid_head = nn.Sequential(conv(68, 64), conv(64, 64), nn.Conv2d(64, 1, 1))
        # ↑ 장애물 머리: 바닥에 펼친 사진 특징 64장 + 센서 그림 4장 → 칸마다 '장애물 있음' 점수.
        self.bev_head = nn.Sequential(conv(68, 64), conv(64, 64), conv(64, 64), nn.Conv2d(64, len(CHANNELS), 1))
        # ↑ [추가 2026-12-12 밤, 사용자: 격자 형식] 2.5cm 격자 5장(장애물·왼쪽 실선·점선·오른쪽 실선·정지선) 점수.
        #   옛 머리(차선 숫자·5cm 격자)는 평가 지표와 ROS 노드가 아직 써서 남겨 둔다

        for tag, size, shape in (('', CELL, GRID_SHAPE), ('2', BEV_CELL, BEV_SHAPE)):
            # ↑ 옛 5cm 격자('')와 격자 형식 2.5cm('2') 두 벌을 만든다
            i, j = np.mgrid[0:shape[0], 0:shape[1]]
            # ↑ 격자 모든 칸의 번호 표.
            c = np.c_[GRID_X[0] + (i.ravel() + .5) * size, GRID_Y[0] + (j.ravel() + .5) * size, np.zeros(i.size)]
            # ↑ 각 칸 가운데의 차 기준 위치(높이 0 = 바닥).
            uv, ok = pixel(c)
            # ↑ 그 바닥 점이 사진의 어디에 찍히는지와 사진 안에 들어오는지(labels.pixel 그대로).
            g = np.where(ok[:, None], uv / [W, H] * 2 - 1, -2.0).reshape(1, *shape, 2)
            # ↑ 사진 속 위치를 -1~1 범위로 바꾼다(grid_sample이 쓰는 표기). 사진 밖은 -2로 두어 0이 뽑히게 한다.
            self.register_buffer('bev_at' + tag, torch.tensor(g, dtype=torch.float32), persistent=False)
            # ↑ 고정 표로 그물에 붙여 둔다(배우는 값이 아님. GPU로 옮길 때 함께 옮겨진다).
            self.register_buffer('cam_ok' + tag, torch.tensor(ok.reshape(1, 1, *shape), dtype=torch.float32), persistent=False)
            # ↑ '카메라에 바닥이 보이는 칸' 그림 1장(보이면 1).
        q = np.c_[np.repeat(LANE_X, COLS), Y_AT.ravel(), np.zeros(Y_AT.size)]
        v = pixel(q)[0][:, 1].reshape(10, COLS) / H * 2 - 1
        # ↑ 차선 점 10곳 × 192칸의 바닥이 사진의 몇 번째 행에 찍히는지(-1~1 표기).
        u = (np.arange(COLS) + .5) / COLS * 2 - 1
        # ↑ 특징 지도 가로 192칸 각각의 가운데(-1~1 표기).
        g = np.stack(np.broadcast_arrays(u[None], v), -1)[None]
        # ↑ '10개 행 × 192개 열' 위치표.
        self.register_buffer('lane_at', torch.tensor(g, dtype=torch.float32), persistent=False)
        # ↑ 고정 표로 붙여 둔다.

    # ■ 역할: 사진 특징 지도를 '위에서 내려다본' 90×100 격자로 옮긴다(칸마다 그 바닥 점이 찍힌 자리의 특징을 가져옴).
    def bev(self, p, tag=''):
        # ↑ p=(장수, 채널, 세로, 가로) 특징 지도. tag='2'면 2.5cm 격자(180×200)로.
        at = getattr(self, 'bev_at' + tag)
        return F.grid_sample(p, at.expand(len(p), -1, -1, -1).to(p.dtype), align_corners=False)
        # ↑ 고정 위치표대로 값을 뽑는다. 사진에 안 보이는 칸은 0이 된다.

    def forward(self, img, scan, us):
        # ↑ img=(장수, 3, 432, 768) prep을 거친 사진, scan=(장수, 360) 라이다, us=(장수, 6) 초음파.
        c1 = self.layer1(self.stem(img))
        # ↑ 1/4 크기 특징 지도.
        c2 = self.layer2(c1)
        # ↑ 1/8 크기 특징 지도.
        c3 = self.layer3(c2)
        # ↑ 1/16 크기 특징 지도(넓은 범위를 본 정보).
        up = lambda t: F.interpolate(t, size=c1.shape[2:], mode='bilinear', align_corners=False)
        # ↑ 작은 지도를 1/4 크기로 키우는 함수.
        p = self.smooth(self.lat[0](c1) + up(self.lat[1](c2)) + up(self.lat[2](c3)))
        # ↑ 세 지도를 채널 64로 맞춰 더하고 다듬는다 = 특징 지도 P(64×108×192).

        rows = F.grid_sample(p, self.lane_at.expand(len(p), -1, -1, -1).to(p.dtype), align_corners=False)
        # ↑ 차선: P에서 차선 점 10곳에 해당하는 행만 뽑는다(64×10×192).
        t = self.lane_head(rows).float()
        # ↑ 차선 머리를 통과시킨다(6×10×192).
        lane_logits = t[:, :3]
        # ↑ 선 3개 × 점 10곳마다 '192개 열 중 어디에 선이 있는가' 점수.
        lane_y = (lane_logits.softmax(-1) * LANE_Y_AT.to(t.device)).sum(-1)
        # ↑ 칸마다의 확률로 왼쪽 거리 y(m)를 평균 낸다.
        lane_vis = t[:, 3:].amax(-1)
        # ↑ '보이는가' 점수: 그 행에서 가장 큰 값.

        stop = self.stop_head(c3).float()
        # ↑ 정지선: [있음 점수, 거리(m)].
        light = self.light_head(c2[:, :, :c2.shape[2] * 2 // 5]).amax((2, 3)).float()
        # ↑ 신호등: 사진 위쪽 40%(신호등은 지평선보다 위에만 나온다)에서 칸별 점수를 내고 가장 큰 값을 고른다.
        x = torch.cat([self.bev(p), sensor_grid(scan, us).to(p.dtype), self.cam_ok.expand(len(p), -1, -1, -1).to(p.dtype)], 1)
        # ↑ 장애물: 바닥에 펼친 사진 특징 + 라이다 2장 + 초음파 1장 + 카메라 유효영역 1장을 겹친다(68장).
        grid = self.grid_head(x)[:, 0].float()
        # ↑ 칸마다 '장애물 있음' 점수(90×100).
        x = torch.cat([self.bev(p, '2'), sensor_grid(scan, us, BEV_CELL, BEV_SHAPE).to(p.dtype),
                       self.cam_ok2.expand(len(p), -1, -1, -1).to(p.dtype)], 1)
        bev = self.bev_head(x).float()
        # ↑ [추가 2026-12-12 밤] 격자 형식 5장 점수(180×200). 같은 재료를 2.5cm로 펼쳐 쓴다
        return dict(lane_logits=lane_logits, lane_y=lane_y, lane_vis=lane_vis, stop=stop, light=light, grid=grid, bev=bev)
        # ↑ 답 묶음을 돌려준다. '점수'(로짓)는 0보다 크면 '그렇다' 쪽이다.


# ■ 역할: 손실(답이 정답과 얼마나 다른지 나타내는 숫자)을 계산한다. 정답의 conf가 0인 항목은 계산에서 뺀다.
def loss_fn(out, tgt):
    # ↑ out=Model의 답 묶음, tgt=정답 묶음(lane_y, lane_vis, stop_exists, stop_dist, light, grid, conf).
    conf = tgt['conf']
    # ↑ (장수, 4) 채점 여부: 차선, 정지선, 신호등, 장애물.
    mean = lambda v, m: (v * m).sum() / m.sum().clamp(min=1)
    # ↑ m이 1인 곳만 골라 평균을 내는 함수(고를 것이 없으면 0).
    m = tgt['lane_vis'] * conf[:, 0, None, None]
    # ↑ 차선 위치를 채점할 점: 정답에서 보이는 점이면서 채점 대상인 것.
    c = (lane_col(tgt['lane_y']) - .5).clamp(0, COLS - 1.001)
    # ↑ 정답 y가 특징 지도의 몇 번째 열(가운데 기준, 소수)인지.
    c0, w = c.floor().long(), c - c.floor()
    # ↑ 왼쪽 열 번호와, 오른쪽 열에 얼마나 가까운지(0~1).
    logp = out['lane_logits'].log_softmax(-1)
    # ↑ 열 점수를 로그 확률로 바꾼다.
    ce = -(logp.gather(-1, c0[..., None])[..., 0] * (1 - w) + logp.gather(-1, c0[..., None] + 1)[..., 0] * w)
    # ↑ 열 분류 손실: 정답 위치 양옆 두 열에 가까운 만큼 확률을 나눠 주라고 가르친다(soft-argmax와 어긋나지 않게).
    lane = mean(ce, m) + 5 * mean(F.smooth_l1_loss(out['lane_y'], tgt['lane_y'], beta=.05, reduction='none'), m)
    # ↑ 차선 = 열 분류 손실 + 5 × y 거리 오차 손실.
    vis = F.binary_cross_entropy_with_logits(out['lane_vis'], tgt['lane_vis'], reduction='none')
    # ↑ '보이는가'를 맞혔는지의 손실.
    lane = lane + mean(vis, conf[:, 0, None, None].expand_as(vis))
    # ↑ 차선 손실에 더한다.

    ex = F.binary_cross_entropy_with_logits(out['stop'][:, 0], tgt['stop_exists'], reduction='none')
    # ↑ 정지선 '있음'을 맞혔는지의 손실.
    d = F.smooth_l1_loss(out['stop'][:, 1], tgt['stop_dist'], beta=.1, reduction='none')
    # ↑ 정지선 거리 오차 손실.
    stop = mean(ex, conf[:, 1]) + 5 * mean(d, conf[:, 1] * tgt['stop_exists'])
    # ↑ 정지선 = 있음 손실 + 5 × 거리 손실(정지선이 있는 사진만).
    wl = torch.tensor([.3, 1., 1.], device=conf.device)
    # ↑ 신호 종류별 무게: '없음'이 훨씬 많으므로 0.3으로 낮춘다.
    light = mean(F.cross_entropy(out['light'], tgt['light'], weight=wl, reduction='none'), conf[:, 2])
    # ↑ 신호등 = 없음/빨강/초록 분류 손실.
    g, p = tgt['grid'], out['grid'].sigmoid()
    # ↑ 정답 격자와, 점수를 0~1 확률로 바꾼 예측 격자.
    bce = F.binary_cross_entropy_with_logits(out['grid'], g, pos_weight=torch.tensor(30., device=conf.device), reduction='none')
    # ↑ 칸마다의 손실. 장애물 칸은 드물어서 놓치면 30배로 크게 벌한다.
    dice = 1 - (2 * (p * g).sum((1, 2)) + 1) / (p.sum((1, 2)) + g.sum((1, 2)) + 1)
    # ↑ Dice: 예측한 칸들과 정답 칸들이 겹치는 정도(완전히 겹치면 0).
    grid = mean(bce.mean((1, 2)) + dice, conf[:, 3])
    # ↑ 장애물 = 칸 손실 + Dice.
    # [추가 2026-12-12 밤] 격자 형식 5장: 채널마다 칸 손실 + Dice. 선·정지선 정답은 부드러운 띠(0~1)
    #   채점 여부: 장애물=conf[3], 선 3장=conf[0], 정지선=conf[1](반쯤 걸친 정지선은 빼는 기존 규칙 그대로)
    gb, pb = tgt['bev'], out['bev'].sigmoid()
    pw = torch.tensor([15., 3., 3., 3., 3.], device=conf.device)[None, :, None, None]
    # ↑ [자동 조정 2026-12-13 11시] e200(무게 10) 장애물 굵기 1.16배로 1.2배까지 여유, 재현 90.2(−1.8%p) → 재현 우선(사용자 규칙)으로 10 → 15
    # ↑ [자동 조정 2026-12-13 06시] e100(무게 7)에서 장애물 재현 -2.05%p·작은 물체 -2.2%p(굵기 1.18배) → 7 → 10(규칙 상한)
    # ↑ [자동 조정 2026-12-13 05시, 사용자 규칙] e80에서 장애물 재현 -1.48%p·작은 물체 -1.6%p(굵기 1.23배) → 장애물 5 → 7
    # ↑ [수정 2026-12-13 사용자: 장애물 인지 자체는 정확해야 한다, 피할지는 판단부 몫] 장애물 30 → 5. 30이면 장애물 확률 3%만 넘어도 칠해 1.42배 굵었다.
    #   미리 보기에서 3은 굵기 1.25배·작은 물체 재현 -0.8%p라, 놓치는 쪽을 덜 줄이려고 5(사용자). 선 재현이 평가마다 떨어지면 선 무게도 올린다(사용자)
    # ↑ [수정 2026-12-13 사용자: 선이 정답보다 한 칸 굵게 칠해짐] 선 채널 무게 10 → 3. 부드러운 띠(정답 t)에서 무게 w일 때
    #   최적 확률 = w·t / (w·t + 1 − t). 가운데에서 두 칸 옆(t = 0.135)이 w=10이면 0.61로 50%를 넘어 한 칸 더 칠했다.
    #   w < 6.4면 50% 아래(w=3이면 0.32) → 정답 띠(50% 넘는 칸 약 3칸)와 같은 굵기. 장애물은 정답이 0/1이라 30 그대로
    # ↑ 칠한 칸이 드물어 놓치면 크게 벌한다(장애물은 옛 격자와 같은 30, 선은 띠가 넓어 10)
    bce = F.binary_cross_entropy_with_logits(out['bev'], gb, pos_weight=pw, reduction='none').mean((2, 3))
    dice = 1 - (2 * (pb * gb).sum((2, 3)) + 1) / (pb.sum((2, 3)) + gb.sum((2, 3)) + 1)
    bev = mean(bce + dice, conf[:, [3, 0, 0, 0, 1]])
    parts = dict(lane=lane, stop=stop, light=light, grid=2 * grid, bev=2 * bev)
    # ↑ 항목별 손실(장애물은 2배).
    return sum(parts.values()), parts
    # ↑ (전체 손실, 항목별 손실)을 돌려준다.


# ■ 역할: 그물의 답 묶음에서 k번째 사진의 답을 PerceptionOutput 양식으로 바꾼다(memory.Memory.update에 바로 넣을 수 있다).
def to_output(out, k=0):
    o = {n: v[k].detach().float().cpu().numpy() for n, v in out.items()}
    # ↑ k번째 사진의 값만 꺼내 numpy 배열로 바꾼다.
    vis = o['lane_vis'] > 0
    # ↑ 차선 점이 보이는지(점수 0 초과 = 확률 50% 초과).
    exists = bool(o['stop'][0] > 0)
    # ↑ 정지선이 있는지.
    r = PerceptionOutput(lane_y=np.where(vis, o['lane_y'], 0).astype(np.float32), lane_vis=vis.astype(np.float32),
                         lane_type=np.float32([0, 1, 0]), stopline_exists=int(exists),
                         stopline_dist=max(float(o['stop'][1]), 0.0) if exists else 0.0, light_state=int(o['light'].argmax()),
                         occ_grid=(1 / (1 + np.exp(-o['grid']))).astype(np.float32))
    # ↑ 양식에 채운다: 안 보이는 차선 점의 y는 0, 차선 종류는 상수(가운데만 점선), 격자는 0~1 확률.
    r.conf[:] = [r.lane_vis.mean(), r.stopline_exists, r.light_state != NONE, 1.0]
    # ↑ conf는 fake_perception.observe와 같은 공식(보이는 차선 점 비율, 정지선 있음, 신호 있음, 1).
    return r
    # ↑ 인지 결과를 돌려준다.
