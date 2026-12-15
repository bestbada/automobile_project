"""미션 1 격자(BEV) 형식: 인지부가 판단부에 넘기는 '위에서 내려다본 격자 5장'.
2026-12-12 밤 사용자 결정: 장애물(격자)과 차선(숫자 60개)을 따로 주니 판단부가 '이 칸이 실선 밖인가'를 스스로 계산해야 했고,
차선 밖 물체를 넣자 98% → 2%로 무너졌다. 규칙 거르개도 커브·잡음·차 옆에서 예외가 계속 나왔다
(docs/mission1/추적/판단부_차선밖물체.md). 그래서 장애물·실선·점선·정지선을 같은 격자에 칠해 넘긴다.
칸 2.5cm(사용자: 차선도 부드럽게. 장애물 5cm는 판단부에서 최대 10cm 부풀어 심판 7cm보다 컸음), 차 기준 앞 3.5m·뒤 1m·좌우 2.5m.

저장은 '칠할 칸 번호'(칸당 2바이트)로 하고 그림은 쓸 때 그린다(그림 한 장 288KB × 걸음 100만 개는 못 담아서).
"""
import cv2
import numpy as np

from common.config import CFG

BEV_X, BEV_Y, BEV_CELL = (-1.0, 3.5), (-2.5, 2.5), 0.025
BEV_SHAPE = (round((BEV_X[1] - BEV_X[0]) / BEV_CELL), round((BEV_Y[1] - BEV_Y[0]) / BEV_CELL))
# ↑ 180 × 200칸. [앞뒤 줄 번호, 좌우 칸 번호], 줄 0 = 차 뒤 1m, 칸 0 = 오른쪽 2.5m
CHANNELS = ('obs', 'left', 'dash', 'right', 'stop')
# ↑ 장애물, 왼쪽 실선, 점선(가운데 선, 끊긴 곳도 이어서 칠함), 오른쪽 실선, 정지선.
#   [바꿈 2026-12-12 밤 사용자 제안] 실선을 왼쪽·오른쪽으로 나눔: 점선이 가려져도 내가 어느 차로인지 알게.
#   왼쪽·오른쪽은 차가 아니라 도로 진행 방향 기준(지도에서 정해짐)
SIGMA = 1.0
# ↑ 선을 부드러운 띠로 그리는 폭(칸 단위, 1칸 = 2.5cm). 칸 경계에 걸린 선도 양쪽 칸 값 비율로 칸보다 정밀하게 읽히게
_PEAK = cv2.GaussianBlur(np.pad(np.ones((1, 41), np.float32), ((20, 20), (0, 0))), (0, 0), SIGMA)[20, 20]
# ↑ 한 칸 굵기 직선을 흐렸을 때 가운데 값. 이것으로 나눠 선 가운데가 1이 되게 한다


# ■ 역할: 차 기준 점들(m) → 격자 칸 번호(uint8 두 개). 격자 밖은 버리고 같은 칸은 하나만 남긴다
def cells(pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    i = np.floor((pts - [BEV_X[0], BEV_Y[0]]) / BEV_CELL).astype(int)
    i = i[((i >= 0) & (i < BEV_SHAPE)).all(1)]
    k = np.unique(i[:, 0] * 256 + i[:, 1])            # [바꿈 2026-12-15 속도] unique(axis=0) 대신 1차원 열쇠(같은 순서·같은 결과, 2.4 → 0.6ms)
    return np.c_[k // 256, k % 256].astype(np.uint8)


# ■ 역할: 칸 번호 묶음(채널별) → 격자 그림 (4, 180, 200) float32, 값 0~1
def render(src):
    out = np.zeros((len(CHANNELS), *BEV_SHAPE), np.float32)
    for c, name in enumerate(CHANNELS):
        ij = src.get(name)
        if ij is None or not len(ij):
            continue
        out[c, ij[:, 0], ij[:, 1]] = 1.0
        if name != 'obs':
            out[c] = np.minimum(cv2.GaussianBlur(out[c], (0, 0), SIGMA) / _PEAK, 1.0)
            # ↑ 선은 부드러운 띠로(장애물은 칸 그대로)
    return out


# ■ 역할: [추가 2026-12-14 사용자: 판단부 학습 격자 흐림을 GPU로] render의 흐리기 전 점 그림(uint8, 묶음 일꾼 몫)과
#   GPU에서 묶음째 흐리기. 측정(22:49): 묶음 256 준비 64ms(일꾼 6) > GPU 학습 한 걸음 38ms 라 GPU가 기다렸다.
#   흐림은 cv2.GaussianBlur(float, sigma 1)와 같은 9칸 커널·가장자리 반사(REFLECT_101 = torch 'reflect')
def render_dots(src):
    out = np.zeros((len(CHANNELS), *BEV_SHAPE), np.uint8)
    for c, name in enumerate(CHANNELS):
        ij = src.get(name)
        if ij is not None and len(ij):
            out[c, ij[:, 0], ij[:, 1]] = 1
    return out


_K = cv2.getGaussianKernel(9, SIGMA).ravel().astype(np.float32)


def blur_gpu(dots):
    import torch
    import torch.nn.functional as F
    x = dots.float()
    k = torch.from_numpy(_K).to(x.device)
    b, c, h, w = x.shape
    ln = x[:, 1:].reshape(-1, 1, h, w)                         # 선 채널(장애물 말고)
    ln = F.conv2d(F.pad(ln, (4, 4, 0, 0), mode='reflect'), k.view(1, 1, 1, 9))
    ln = F.conv2d(F.pad(ln, (0, 0, 4, 4), mode='reflect'), k.view(1, 1, 9, 1))
    return torch.cat([x[:, :1], (ln / float(_PEAK)).clamp(max=1.0).view(b, c - 1, h, w)], 1)


# ■ 역할: [추가 2026-12-13] 인지 그물 격자 확률(5, 180, 200) → 판단부에 줄 칸 번호. 장애물은 0.5 넘는 칸 그대로.
#   선·정지선은 그물이 정답 띠(약 3칸)를 그대로 흉내 내므로, 그대로 주면 render가 한 번 더 흐려 2.0배 굵어진다
#   (2D 판단부 학습은 1칸짜리 점을 받았음). → 띠를 한 칸씩 깎고, 깎다 통째로 사라진 가는 부분은 되살린다.
#   e220 검증 200장: render 뒤 굵기 2.01배 → 1.10배, 정답 띠 재현 99.7 → 99.2%
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def net_cells(prob):
    out = {CHANNELS[0]: np.argwhere(prob[0] > 0.5).astype(np.uint8)}
    for c in range(1, len(CHANNELS)):
        m = (prob[c] > 0.5).astype(np.uint8)
        e = cv2.erode(m, _CROSS)
        keep = e | (m & (cv2.dilate(e, np.ones((5, 5), np.uint8)) == 0))
        out[CHANNELS[c]] = np.argwhere(keep > 0).astype(np.uint8)
    return out


# ■ 역할: 걸음마다 바뀌는 길이의 칸 번호들을 한 배열로 묶어 저장/꺼내기(회차 데이터 파일용)
def pack(srcs):
    n = np.array([[len(s.get(k, ())) for k in CHANNELS] for s in srcs], np.int32)
    flat = np.concatenate([s[k] for s in srcs for k in CHANNELS if len(s.get(k, ()))] or [np.zeros((0, 2), np.uint8)])
    return flat, n


def unpack(flat, n, i, off=None):
    """i번째 걸음의 칸 번호 묶음. off = n.sum(1)의 누적합(미리 계산해 주면 빠름)"""
    off = np.r_[0, np.cumsum(n.sum(1))] if off is None else off
    a, out = off[i], {}
    for k, m in zip(CHANNELS, n[i]):
        out[k], a = flat[a:a + m], a + m
    return out


# ■ 역할: 장애물 점(차 기준 m) 중 격자에 칠할 점만 남긴다. 인지 정답(labels.bev_label)과 판단부 2D 가짜 인지(fake_perception)가 같이 쓴다.
#   점은 가장 가까운 물체 테두리에 붙인 뒤, 물체 단위로 뺀다:
#   1) 점 1개만 닿은 물체 [2026-12-13 사용자: 잡음 수준이고 멀어서 필요 없다]
#   2) 작은 물체(지름 25cm 이하: 사람 다리·가는 기둥)가 차체에서 SMALL_RANGE(2m)보다 멀면
#      [2026-12-13 사용자: 작은 물체 정답은 차 기준 범위를 짧게. e60 그물이 2m 넘게 떨어진 작은 물체를 21% 놓침, 2m 안은 3.5%]
SMALL_R, SMALL_RANGE = 0.125, 2.0
_V = CFG['vehicle']


def filter_hits(pts, polys):
    pts = np.asarray(pts, float).reshape(-1, 2)
    if not len(pts) or not len(polys):
        return pts
    def edge_dist(poly):
        a, e = poly, np.roll(poly, -1, 0) - poly
        u = np.clip(((pts[:, None] - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
        return np.hypot(*(pts[:, None] - a - u[..., None] * e).transpose(2, 0, 1)).min(1)
    polys = [np.asarray(q, float) for q in polys]
    owner = np.argmin(np.stack([edge_dist(q) for q in polys]), 0)
    ins = ((pts >= [BEV_X[0], BEV_Y[0]]) & (pts < [BEV_X[1], BEV_Y[1]])).all(1)
    keep = np.bincount(owner[ins], minlength=len(polys)) >= 2
    for k, q in enumerate(polys):
        c = q.mean(0); r = np.linalg.norm(q - c, axis=1).max()
        if r <= SMALL_R:
            # 차체(뒤 rear ~ 앞 front, 폭 width) 테두리에서 물체 가장자리까지 거리
            dx = max(c[0] - _V['front'], _V['rear'] - c[0], 0.0); dy = max(abs(c[1]) - _V['width'] / 2, 0.0)
            keep[k] &= np.hypot(dx, dy) - r <= SMALL_RANGE
    return pts[keep[owner]]
