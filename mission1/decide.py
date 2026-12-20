"""미션 1 판단부: 그물, 2D 시뮬 데이터 모으기, BC + DAgger 학습.
사용(저장소 루트): timeout 3600 python3 -m mission1.decide <저장 폴더> [DAgger 회차=4] [회차당 맵=60] [프로세스=6] [--resume]
저장: <폴더>/round{n}.npz(회차별 데이터), model.pt(마지막 그물), log.txt. 평가는 학습에 안 쓴 맵(시드 9000~9099)으로 한다.
--resume: 폴더의 model.pt와 round*.npz를 읽어 이어서 회차를 더 돌린다(회차 수만큼 추가, 정답 운전 비율은 회차 번호대로: 3회차부터 0).
--nokick: 학습 주행에서 확 꺾기를 끈다(천천히 밀기는 그대로, 튼튼함 평가는 늘 켬).
--hard: 학습·평가 모두 어려운 맵(maps.trackgen.make_track(seed, hard=True): 90도 꺾임·연속 S자, 길이 약 3배). 판정 시간 제한 900초.
판단부는 가짜 인지 출력을 받으므로 인지부 학습과 동시에 돌려도 된다(GPU 안 씀)."""
import collections
import contextlib
import json
import os
import socket
import sys
import threading
import time
from multiprocessing import Pool
from multiprocessing.connection import Client, Connection, wait

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.config import CFG
from common.interfaces import VehicleState, DRIVE, GREEN, NONE, PATH_X, RED, STOP, DecisionOutput
import mission1.judge as judge
from maps.trackgen import make_track
from mission1.env import Mission1Env
from mission1.expert import expert
from mission1.bev import BEV_CELL, BEV_X, BEV_Y, blur_gpu, cells, pack, render, render_dots, unpack

V_MAX = CFG['vehicle']['v_max']
BETA = [1.0, 0.5, 0.25, 0.0]          # 회차별 정답 운전사가 직접 운전하는 비율(그 뒤 회차는 0)
EVAL_SEEDS = range(9000, 9100)
HARD = False                          # --hard: 어려운 맵. main에서 Pool을 만들기 전에 정해 작업 프로세스가 물려받는다
YAWKICK = os.environ.get('YAWKICK') == '1'
# ↑ [추가 2026-12-13 사용자: 확 꺾기 단계 99% 뒤 멈추지 말고 변수를 더 줘서 개선] 차체 방향 틀기: 학습 주행(확 꺾기 켠 맵)에서
#   평균 10초(판단 0.1초 × 100번)에 한 번 차체 방향을 3~8° 순간적으로 돌린다(바퀴 미끄러짐·턱에 걸림 흉내). 기본 꺼짐(환경 변수 YAWKICK=1로 켬)
SPOT, SPOT_REP = int(os.environ.get('SPOT', '0')), int(os.environ.get('SPOT_REP', '1'))
SPOT2D = int(os.environ.get('SPOT2D', '0'))
# ↑ [추가 2026-12-15 사용자] 회차당 2D 큰 평가 실패 지점 연습 맵 수(fail_spots_2d.json). 평가에는 안 넣음(회차끼리 비교되게)
PREV_DROP = float(os.environ.get('PREV_DROP', '0'))
# [추가 2026-12-15 사용자] EXTREME=<비율>: 학습 주행 맵 중 이 비율을 매우 어려운 맵(maps/track.yaml extreme)으로.
#   정답 운전사가 완주한 씨앗만 쓴다(EXTREME_SEEDS = mission1/extreme_maps.py 출력 json의 finish 목록). 회차마다 목록에서 이어서 뽑음
EXTREME = float(os.environ.get('EXTREME', '0'))
OFFWARP = int(os.environ.get('OFFWARP', '0'))
# ↑ [추가 2026-12-21 사용자] OFFWARP=<맵 수>: 회차마다 이만큼 공식 트랙 변형 맵(maps/track.yaml offwarp). 공식 맵 빨간불 통과가 매우 어려운 맵에 없는 신호등 배치에서만 나서
EXTREME_SEEDS = os.environ.get('EXTREME_SEEDS', os.path.expanduser('~/cle53_data/extreme_train.json'))
# ↑ [추가 2026-12-15 사용자] 학습 때 이 비율의 걸음에서 직전 경로(숫자 13~22번) 10개를 0으로. 직전 경로 베끼기(차로 고집, 큰 평가 ② 근접 10판) 대책.
#   달릴 때(평가·Gazebo·실차)는 지우지 않는다   # [추가 2026-12-13 사용자] 회차당 실패 지점 연습 맵 수(0이면 끔)
spots_now = lambda: __import__('mission1.fail_spot', fromlist=['load']).load()
EVAL_PROCS = int(os.environ.get('EVAL_PROCS', '0'))   # [추가 2026-12-15 속도] 회차 끝 평가 일꾼 수(0 = 주행과 같은 수)
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', '1'))   # [추가 2026-12-14 사용자] 회차 끝 평가를 몇 회차에 한 번 할지(1=매 회차)
KICK = True                          # --nokick: 학습 주행에서 확 꺾기를 끈다(천천히 밀기는 그대로). 튼튼함 평가는 늘 켬


# [바꿈 2026-12-12 밤, 사용자 결정 '격자로 갈아엎자'] 입력 = 격자 5장(장애물·왼쪽 실선·점선·오른쪽 실선·정지선, 2.5cm, mission1/bev.py) + 숫자 25개.
#   전에는 장애물 격자 1장(10cm, 0/1) + 숫자 88개(차선 3줄×10점 등)라, 판단부가 '이 칸이 실선 밖인가'를 스스로 계산해야 했다.
#   차선 숫자는 뺐다(그물이 격자의 선을 쓰게). 옛 그물·데이터: ~/cle53_data/backup_before_grid_20261212/
FEAT = 64 * 4 * 4                                 # CNN이 내는 특징 수


# ■ 역할: 관측 하나를 그물 입력 두 가지(격자 칸 번호 묶음, 숫자 벡터)로 바꾼다. 격자 그림은 render(src)로 그린다
def features(obs):
    p, last = obs['perception'], obs['last']
    vec = np.concatenate([[p.stopline_exists, p.stopline_dist, p.light_state == RED, p.light_state == GREEN],
                          p.conf, p.rear_lane, [obs['v_cmd'] / V_MAX, obs['steer']],
                          last.path_y, [last.v_target / V_MAX, last.mode == STOP]])
    return obs['bev'], vec.astype(np.float32)


# ■ 역할: 판단부 그물. 격자 5장 → CNN, 숫자 벡터와 합쳐 MLP → 경로 10점·목표 속도·정지 점수.
class Net(nn.Module):
    def __init__(self, n_vec):
        super().__init__()
        c = lambda i, o, k=3: [nn.Conv2d(i, o, k, 2, k // 2), nn.ReLU()]
        self.cnn = nn.Sequential(*c(5, 16, 5), *c(16, 32), *c(32, 64), *c(64, 64), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        # ↑ 180×200 → 90×100 → 45×50 → 23×25 → 12×13 → 4×4로 모음
        self.mlp = nn.Sequential(nn.Linear(FEAT + n_vec, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 12))

    def forward(self, bev, vec):
        return self.mlp(torch.cat([self.cnn(bev.float()), vec], 1))


# ■ [추가 2026-12-16 사용자 'G로 가자'] 판단부 큰 그물 G: 잔차 블록 + 23×25 지도(칸 20cm, 지금 그물의 4×4 평균은 칸 약 1.1m라 cm 거리가 뭉개짐 의심).
#   GroupNorm = 나중 PPO에서 주행·갱신 통계가 달라도 같게 동작. 실차(3060 Ti, 전방·후방 인지와 같은 GPU) 판단 한 걸음 p99 약 10ms(기준 20ms)
#   측정: docs/mission1/추적/판단부_구조/. 고르기: DECIDE_ARCH=G(새로 만들 때만), 불러올 때는 load_net이 저장된 그물에서 알아봄
def _cgr(i, o, k=3, s=1):
    return [nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True)]


class _Res(nn.Module):
    def __init__(self, i, o, st):
        super().__init__()
        self.a = nn.Sequential(*_cgr(i, o, 3, st), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.GroupNorm(8, o))
        self.sc = None if (i == o and st == 1) else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.GroupNorm(8, o))

    def forward(self, x):
        return torch.relu(self.a(x) + (x if self.sc is None else self.sc(x)))


class NetG(nn.Module):
    FEAT = 24 * 23 * 25                           # 180×200 → 90×100 → 45×50 → 23×25, 24장

    def __init__(self, n_vec):
        super().__init__()
        self.cnn = nn.Sequential(*_cgr(5, 48, 5, 2), _Res(48, 96, 2), _Res(96, 96, 1), _Res(96, 192, 2), _Res(192, 192, 1),
                                 _Res(192, 256, 1), *_cgr(256, 24, 1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(self.FEAT + n_vec, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 12))

    def forward(self, bev, vec):
        return self.mlp(torch.cat([self.cnn(bev.float()), vec], 1))


ARCH = os.environ.get('DECIDE_ARCH', 'base')


def make_net(n_vec):
    return NetG(n_vec) if ARCH == 'G' else Net(n_vec)


def load_net(sd):
    """저장된 판단부 그물(state_dict)을 구조에 맞게 만들어 불러온다(G는 첫 conv가 48장)"""
    k = NetG if sd['cnn.0.weight'].shape[0] == 48 else Net
    net = k(sd['mlp.0.weight'].shape[1] - (NetG.FEAT if k is NetG else FEAT))
    net.load_state_dict(sd)
    return net.eval()


# ■ [추가 2026-12-16 사용자] 2D 주행의 그물 추론을 GPU에서 묶음으로(DECIDE_INFER=gpu|cpu|auto, auto면 G만 gpu, cpu = 전과 똑같음).
#   큰 그물 G는 CPU 1스레드로 걸음당 약 36ms라 주행이 2.9배 느려진다(docs/mission1/추적/판단부_구조/).
#   구조: 주 프로세스 안의 스레드 하나(창구)가 유닉스 소켓으로 일꾼들의 걸음(칸 번호 + 숫자)을 받아, 그때 와 있는 것을
#   한 묶음으로 GPU에서 그리고(render_dots + blur_gpu = render, tests/test_decide_gpu_blur.py) 추론해 돌려준다.
#   따로 프로세스를 안 만드는 까닭: 주 프로세스와 같이 멈추고(STOP/CONT) 같이 끝나야 해서(메모리 지킴이는 세션째 다룸). 고아가 생길 수 없다.
#   격자 그림(720KB/걸음) 대신 칸 번호(수 KB)를 보낸다. 일꾼에게는 그물 대신 창구 주소(문자열)를 넘긴다(G는 69MB라 맵마다 보내는 것도 아낌)
INFER = os.environ.get('DECIDE_INFER', 'auto')
# ↑ auto(기본): 큰 그물 G일 때만 gpu. 옛 작은 그물은 묶음 추론이 오히려 2배 느렸다(GPU를 학습과 나눠 써 묶음당 6.8ms, 측정 2026-12-16)
_SERVE = {}                                       # 창구 상태: addr(주소), net(지금 달리는 그물, 주행이 끝나면 비움)


class _Remote:
    """일꾼 쪽: 그물 대신 창구에 한 걸음씩 물어본다"""
    def __init__(self, addr):
        self.c = Client(addr, 'AF_UNIX')

    def step(self, src, vec):
        self.c.send((src, vec))
        return self.c.recv()


def _infer(net, asks):
    """창구 쪽: (칸 번호, 숫자) 여러 개 → 그물 출력 (n, 12). 그물이 있는 장치에서 묶음으로"""
    dev = next(net.parameters()).device
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        # ↑ TF32(30·40번대 GPU의 빠른 반올림 곱셈, 기본 켜짐)를 이 계산에서만 끔: 켜면 G 출력이 CPU와 1.5e-4 다르고 끄면 2.4e-7, 속도는 같았다(측정 2026-12-16)
        bev = blur_gpu(torch.from_numpy(np.stack([render_dots(s) for s, _ in asks])).to(dev))
        return net(bev, torch.from_numpy(np.stack([v for _, v in asks])).to(dev)).cpu().numpy()


def _serve_loop(sock):
    conns = []
    while True:
        asks = []
        for c in wait([sock] + conns):            # 새 일꾼이 붙었거나, 일꾼이 걸음을 보냈거나
            if c is sock:
                conns.append(Connection(sock.accept()[0].detach()))
                continue
            try:
                asks.append((c, c.recv()))
            except (EOFError, OSError):           # 일꾼이 맵을 끝내고 닫음
                conns.remove(c)
        if not asks:
            continue
        net = _SERVE['net']
        try:
            out = _infer(net, [a for _, a in asks])
        except RuntimeError as e:
            # GPU 메모리 부족 등(인지 학습과 GPU를 나눠 씀): 일꾼들이 답을 못 받아 영원히 기다리지 않게, 이 주행의 남은 걸음은 CPU로
            print(f'  [경고] GPU 묶음 추론 실패 → 이 주행은 CPU로 이어감: {str(e)[:200]}', flush=True)
            out = _infer(net.cpu(), [a for _, a in asks])
        for (c, _), y in zip(asks, out):
            try:
                c.send(y)
            except OSError:                       # 그 사이 일꾼이 죽음. 다음 바퀴에서 EOF로 정리됨
                pass


@contextlib.contextmanager
def serving(sd):
    """with serving(그물 state_dict) as tok: 일꾼에게 state_dict 대신 tok을 넘긴다(rollout·official_lag이 알아봄).
    DECIDE_INFER=gpu이고 GPU가 있으면 tok = 창구 주소(문자열), 아니면 tok = sd 그대로(전과 같은 CPU 경로)"""
    if sd is None or not torch.cuda.is_available() or not (INFER == 'gpu' or INFER == 'auto' and sd['cnn.0.weight'].shape[0] == 48):
        yield sd
        return
    if 'addr' not in _SERVE:
        _SERVE['addr'] = f'\0cle53-decide-{os.getpid()}'        # \0으로 시작 = 파일 없는 주소(끝나도 지울 것이 없음)
        sock = socket.socket(socket.AF_UNIX)
        sock.bind(_SERVE['addr'])
        sock.listen(64)
        threading.Thread(target=_serve_loop, args=(sock,), daemon=True).start()   # daemon: 주 프로세스가 끝나면 같이 끝남
    _SERVE['net'] = load_net(sd).cuda()
    try:
        yield _SERVE['addr']
    finally:
        _SERVE['net'] = None                      # 주행 뒤 학습이 GPU 메모리를 다 쓰게 비운다
        torch.cuda.empty_cache()


def decide_step(net, src, vec):
    """그물 하나로 한 걸음 판단(격자를 그려 넣는다)"""
    if isinstance(net, _Remote):
        return to_decision(net.step(src, vec))
    with torch.no_grad():
        dev = next(net.parameters()).device             # [2026-12-16] 큰 그물 G는 실차에서 GPU로(CPU면 p99 20ms 넘음)
        return to_decision(net(torch.from_numpy(render(src)[None]).to(dev), torch.tensor(vec[None]).to(dev))[0].cpu().numpy())


# ■ 역할: 그물 출력 한 줄을 판단 출력 양식으로 바꾼다.
def to_decision(y):
    mode, v = (STOP if y[11] > 0 else DRIVE), float(np.clip(y[10], 0, 1) * V_MAX)
    # [추가 2026-12-12] 정지 모드에서 정답 운전사는 0 또는 약 0.14m/s 이상만 낸다(sqrt(2·a_stop·0.02)). 그물이 0 근처의
    #   애매한 값(0.02~0.06)을 내면 정지선 앞에서 조금씩 밀려 빨간불을 넘었다(어려운 맵 9079) → 0.1 미만은 0
    if mode == STOP and v < 0.1:
        v = 0.0
    return DecisionOutput(y[:10].astype(np.float32), v, mode)


# ■ 역할: 정답(판단 출력)을 그물이 배우는 12개 숫자로 바꾼다.
def target(d):
    return np.r_[d.path_y, d.v_target / V_MAX, d.mode == STOP].astype(np.float32)


STOP_V_W = 4.0
# ↑ [추가 2026-12-20 사용자] 정답이 '서라'·속도 0인 걸음의 속도 손실 배수. 반복 44 공식 맵에서 G 10회차가 '서라'는 맞히고 속도를
#   0.1~0.6m/s 내어 정지선 앞에서 밀려 나가 빨간불 통과 91판(4배는 근거 없는 첫 값, 다음 큰 평가로 확인)


def loss_fn(out, y):
    w = 1 + (STOP_V_W - 1) * ((y[:, 11] > .5) & (y[:, 10] == 0)).float()
    return F.smooth_l1_loss(out[:, :10], y[:, :10], beta=0.05) \
        + (w * F.smooth_l1_loss(out[:, 10], y[:, 10], beta=0.05, reduction='none')).mean() \
        + 0.1 * F.binary_cross_entropy_with_logits(out[:, 11], y[:, 11])


# ■ 역할: 맵 하나를 달리며 (입력, 정답 운전사 답)을 모은다. 운전은 정답 운전사·그물을 beta 비율로 섞고,
#   일부 주행은 실행만 흔든다(정답은 깨끗하게). 끝내는 것은 판정기(도로 이탈·충돌 등)에 맡긴다.
#   (설계의 '차로 중앙 35cm 이탈 시 종료'는 차로 변경 중 두 차로 사이를 지날 때도 걸려 뺐다)
TRIM_TAU = 1.0
# ↑ 치우침 보정이 밀림을 따라가는 시정수(초). 밀림 자체가 약 1초 동안 유지되므로 같은 크기로(사용자: 1~2초 안에 사라지게)


# [추가 2026-12-13 사용자] 정답 운전사가 보는 다음 정지선. 진짜 신호가 초록이어도 그물이 받는 인지 신호가 아직 빨강이면 빨강으로 본다.
#   전에는 진짜 신호로 바로 출발해, 그물 입력(인지, 0~0.3초 늦음)은 아직 빨강인데 정답은 '출발'인 걸음이 생겼다(빨간불 기어 나감 원인 하나).
#   인지가 초록을 알린 그 걸음부터 출발하므로 따로 더 기다리지 않는다
def expert_stop(env):
    nxt = env.judge.next_stop()
    if nxt and nxt[1] == GREEN and env.perception.light[0] == RED:
        return nxt[0], RED
    if EXPERT_SEEN and nxt and nxt[1] == RED and env.perception.light[1] != RED:
        return nxt[0], NONE       # 아직 화면에 안 보인 빨간불은 모르는 셈(보이는 순간 세게 선다)
    return nxt


# [추가 2026-12-14 사용자] EXPERT_SEEN=1: 정답 운전사도 '보이는 신호만'으로 운전. 전에는 심판이 아는 실제 신호를 받아 멀리서 부드럽게 섰고,
#   판단부는 '늦게 보면 바로 세게 서기'를 배운 적이 없어 커브 뒤 신호(정지선 1.05~1.35m 앞에서야 보임)에서 Gazebo 빨간불 통과 8/10.
#   perception.light[1] = 인지가 아는 신호(보인 적 있으면 기억, 내보내기 지연 전)
EXPERT_SEEN = os.environ.get('EXPERT_SEEN') == '1'


# [추가 2026-12-14 사용자] PERC_LAG=1: 학습 주행에 인지 지연. 판단 그물이 지연 없는 2D로만 배워, Gazebo(실제 인지 0.09~0.42초 늦음)에서
#   차로 바꾸기가 늦고 약해져 장애물 옆 근접 실패(docs/mission1/추적/판단부_인지지연/). 판단 때 지연 걸음 수(0.1초)는 Gazebo 실측 비율.
#   늦은 관측의 격자는 그때 실제 위치 → 지금 실제 위치로 옮김(판단 노드 기억이 찍은 시각 위치에 놓는 것과 같음). 정답(ys)은 지금 상태로 정답 운전사
PERC_LAG = os.environ.get('PERC_LAG') == '1'
LAG_P = {1: .02, 2: .54, 3: .39, 4: .05}
# [추가 2026-12-14 사용자] ODO_ERR=1: 늦은 격자를 옮길 때 실제 이동량 대신 오차 섞인 추정(Gazebo 판단 노드는 명령으로 이동량을 추정, 실측 ±4cm·도는 중 선 2~5cm 치우침).
#   shortcut: 판마다 거리·회전 배율 0.9~1.1 + 걸음마다 옆 1cm 잡음은 실측에 맞춘 어림값, 판단 노드 기억 오차를 Gazebo에서 더 재면 맞출 것
ODO_ERR = os.environ.get('ODO_ERR') == '1'


def odo_now(old, now, rng, state):
    """old → now 이동을 판단 노드의 추정처럼 오차를 섞어 다시 계산한 '추정한 지금 위치'"""
    if 'kd' not in state:
        state['kd'], state['ky'] = rng.uniform(.9, 1.1), rng.uniform(.9, 1.1)
    c, s = np.cos(old.yaw), np.sin(old.yaw)
    dx, dy = now.x - old.x, now.y - old.y
    fx, fy = c * dx + s * dy, -s * dx + c * dy                    # 옛 차 기준 이동
    dyaw = (now.yaw - old.yaw + np.pi) % (2 * np.pi) - np.pi
    fx, fy, dyaw = fx * state['kd'], fy * state['kd'] + rng.normal(0, .01), dyaw * state['ky']
    return VehicleState(old.x + c * fx - s * fy, old.y + s * fx + c * fy, old.yaw + dyaw)


def lag_obs(hist, obs, rng, state):
    """hist = 최근 관측 [(실제 상태, 관측)…](끝이 지금), state['n'] = 지금까지 쌓은 관측 수, state['i'] = 마지막으로 쓴 관측의 번호(전체 기준).
    지연 걸음 수를 뽑아 그만큼 전 관측을 지금 위치 기준으로 돌려준다. 한 번 쓴 관측보다 옛것으로는 돌아가지 않는다"""
    k = int(rng.choice(list(LAG_P), p=list(LAG_P.values())))
    n, base = state['n'], state['n'] - len(hist)
    i = max(n - 1 - k, state.get('i', 0), base)
    state['i'] = i
    old_st, old = hist[i - base]
    now = hist[-1][0]
    if ODO_ERR and i < n - 1:
        now = odo_now(old_st, now, rng, state)
    moved = {c: cells(now.to_body(old_st.to_world((v.astype(float) + .5) * BEV_CELL + [BEV_X[0], BEV_Y[0]]))) for c, v in old['bev'].items()}
    return dict(old, bev=moved, last=obs['last'], v_cmd=obs['v_cmd'], steer=obs['steer'])   # 속도·조향·직전 판단은 차 안 정보라 지금 값


def expert_ok(seed, variant):
    """[추가 2026-12-17] 실패 지점의 이 시작 상태에서 정답 운전사 혼자 완주하는가. 못 하면 정답이 틀린 것이라 연습에 안 씀"""
    return rollout((seed, 1.0, None, 0, variant))[3] == 'finish'


def rollout(args):
    seed, beta, state_dict, shake, *rest = args
    variant = (rest[0] if rest and rest[0] else ('hard' if HARD else None))   # 맵 변형(maps/track.yaml의 묶음 이름). 어려운 맵 기본은 hard
    if variant in ('spot', 'spot2d') and len(rest) > 2 and rest[2] > 1:
        # [추가 2026-12-13 사용자] SPOT_REP: 실패 지점 연습 맵 하나가 그 구간을 여러 번(시작 상태는 매번 다름). 결과는 처음 실패한 것
        ss = [seed + 100000 * k for k in range(rest[2])]
        if variant == 'spot2d':
            ss = [s for s in ss if expert_ok(s, variant)] or ss[:1]
        parts = [rollout((s, beta, state_dict, shake, variant, rest[1])) for s in ss]
        bad = [x[3] for x in parts if x[3] != 'finish']
        return ((np.concatenate([x[0][0] for x in parts]), np.concatenate([x[0][1] for x in parts])),
                np.concatenate([x[1] for x in parts]), np.concatenate([x[2] for x in parts]), bad[0] if bad else 'finish')
    import mission1.fake_perception as fpm
    fpm.NEAR_OBS = rest[1] if len(rest) > 1 else 0.0           # 장애물 옆 차선 밖 물체(학습 주행 3개 중 1개, 2026-12-12)
    fpm.REAL_ERR = os.environ.get('REAL_ERR') == '1' and len(rest) > 1
    # ↑ [추가 2026-12-13 사용자] 실제 인지 오류 흉내(fake_perception.ERR)는 학습 주행만. 평가(맵 100·튼튼함·실패 지점)는 그대로 두어 이전 회차와 비교되게
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, 5])
    net = None
    if state_dict is not None:
        net = _Remote(state_dict) if isinstance(state_dict, str) else load_net(state_dict)
        # ↑ 구조·입력 크기는 저장된 그물에서 읽는다. 문자열 = GPU 묶음 추론 창구 주소(serving)
    env = Mission1Env()
    if variant in ('spot', 'spot2d'):                  # [추가 2026-12-13 사용자] Gazebo 실패 지점 앞에서 시작해 그 구간만(mission1/fail_spot.py)
        import mission1.fail_spot as fail_spot
        tr, st0, _ = fail_spot.start(np.random.default_rng([seed, 9]), fail_spot.load(fail_spot.SPOTS_2D) if variant == 'spot2d' else None)
        # ↑ [추가 2026-12-15 사용자] spot2d = 2D 큰 평가 실패 지점(fail_spots_2d.json)
        obs, _ = env.reset(seed, tr, start=st0)
    else:
        obs, _ = env.reset(seed, make_track(seed, variant=variant) if variant else None)
    grids, vecs, ys, off, kick, trim = [], [], [], 0.0, 0.0, 0.0
    lag = PERC_LAG and len(rest) > 1                   # 학습 주행만(평가는 이전 회차와 비교되게 그대로, REAL_ERR과 같음)
    hist, lst = [], {}
    done = trunc = False
    while not (done or trunc):
        if lag:
            hist = (hist + [(env.vehicle.state, obs)])[-6:]
            lst['n'] = lst.get('n', 0) + 1
            g, v = features(lag_obs(hist, obs, rng, lst))
        else:
            g, v = features(obs)
        good = expert(env.vehicle.state, env.track, expert_stop(env))
        grids.append(g), vecs.append(v), ys.append(target(good))
        if net is None or rng.random() < beta:
            act = good
        else:
            act = decide_step(net, g, v)
        if shake:
            off = 0.9 * off + rng.normal(0, 0.01)         # 천천히 변하는 옆 밀림
            trim += (off - trim) * 0.1 / TRIM_TAU
            # ↑ [추가 2026-12-13 사용자 결정 (가)] 실행 쪽 치우침 보정(실차 조향 트림처럼 계속 남는 치우침을 서서히 지움).
            #   밀림은 경로 전체에 더해지는 계속된 치우침이라 정답 운전사가 못 고쳐, 여유 7~13cm를 먹고 어려운 맵 30개 중
            #   3개에서 정답 운전사도 실패했다(docs/mission1/추적/정답운전사_흔들기/). 정답(ys)은 그대로 흔들기 전 출력
            # [추가 2026-12-12] 확 꺾기: 평균 8초(판단 0.1초 × 80번)에 한 번 경로를 8~20cm 한쪽으로(15~35cm는 정답 운전사도 10맵 중 3번 이탈) 틀고 1초 안팎에 사라지게.
            #   정답(ys)은 정답 운전사 값이라, 크게 벗어난 자리에서 돌아오는 법을 배운다
            if shake == 2 and rng.random() < 1 / 80:              # shake: 0 없음, 1 천천히 밀기만, 2 밀기 + 확 꺾기
                kick = rng.choice([-1, 1]) * rng.uniform(.08, .20)
            kick *= 0.7
            act = DecisionOutput(act.path_y + (off - trim + kick) * np.minimum(PATH_X, 1.0), act.v_target, act.mode)
        obs, _, done, trunc, _ = env.step(act)
        if YAWKICK and shake == 2 and rng.random() < 1 / 100:
            env.vehicle.pose[2] += rng.choice([-1, 1]) * np.radians(rng.uniform(3, 8))
            # ↑ 차체 방향 틀기(YAWKICK). 이번 걸음의 관측은 틀기 전 것이라, 다음 판단 때 틀어진 격자를 처음 본다(센서 한 박자 늦음)
    return pack(grids), np.array(vecs), np.array(ys), env.judge.result


# ■ 역할: 그물 혼자 운전시켜 결과를 센다(섞기 없음). shake=True면 학습 때와 같은 흔들기·확 꺾기를 넣는다(튼튼함 평가).
PROGRESS = None                       # [추가 2026-12-13 사용자] 맵을 하나 끝낼 때마다 '<무엇> k/n 시각'을 덮어쓰는 파일(<폴더>/progress.txt)


def run_maps(pool, jobs, what):
    """pool.map(rollout, jobs)와 같은 결과(순서 같음). 맵마다 진행을 PROGRESS에 덮어씀"""
    res, sd = [], jobs[0][2]                      # 한 번에 달리는 맵들은 그물이 같다
    with serving(sd) as tok:
        if tok is not sd:
            jobs = [j[:2] + (tok,) + tuple(j[3:]) if j[2] is sd else j for j in jobs]
        for k, x in enumerate(pool.imap(rollout, jobs), 1):
            res.append(x)
            if PROGRESS:
                with open(PROGRESS, 'w') as f:
                    f.write(f'{what} {k}/{len(jobs)} {time.strftime("%H:%M:%S")}\n')
    return res


def evaluate(pool, state_dict, shake=False):
    r = run_maps(pool, [(s, 0.0, state_dict, 2 if shake else 0) for s in EVAL_SEEDS], '튼튼함 평가' if shake else '평가')
    return collections.Counter(x[3] for x in r), [(s, x[3]) for s, x in zip(EVAL_SEEDS, r) if x[3] != 'finish']


# [추가 2026-12-14 사용자] 회차마다 공식 배치 A·B를 인지 지연(학습 주행과 같은 실측 비율)으로 그물 혼자 달린다. 빨강→5초→초록.
#   평가 맵 100개는 이전 회차와 비교되게 지연 없이 두고, 지연에 강해졌는지는 이걸로 본다(Gazebo 장애물 3 근접 실패가 2D에서도 재현됨)
def official_lag(args):
    from maps.track import StopLine
    from maps.trackgen import official_track
    from mission1.judge import clearance
    layout, seed, state_dict = args
    torch.set_num_threads(1)
    net = _Remote(state_dict) if isinstance(state_dict, str) else load_net(state_dict)
    tr = official_track(layout)
    tr.stops = [StopLine(t.s, t.kind, t.zone_len, t.crosswalk_len, ('red', 'green'), 5.0) if t.kind == 'light' else t for t in tr.stops]
    env = Mission1Env(); obs, _ = env.reset(seed, tr)
    rng, hist, lst, clear = np.random.default_rng([seed, 6]), [], {}, [np.inf] * len(tr.obstacles)
    done = trunc = False
    while not (done or trunc):
        hist = (hist + [(env.vehicle.state, obs)])[-6:]
        lst['n'] = lst.get('n', 0) + 1
        obs, _, done, trunc, _ = env.step(decide_step(net, *features(lag_obs(hist, obs, rng, lst))))
        clear = [min(c, clearance(env.vehicle.state, o.poly)) for c, o in zip(clear, tr.obstacles)]
    return layout, env.judge.result, [round(100 * c, 1) for c in clear]


def official_lag_eval(pool, state_dict, n=3):
    with serving(state_dict) as tok:
        res = list(pool.imap(official_lag, [(L, 9700 + k, tok) for L in 'AB' for k in range(n)]))
    cnt = collections.Counter(x[1] for x in res)
    low = {L: [min(x[2][i] for x in res if x[0] == L) for i in range(len(res[0][2]))] for L in 'AB'}
    return cnt, low


# [바꿈 2026-12-12 밤] 차선이 숫자 입력에서 빠져 옛 lane_dropout(차선 숫자 한 줄 지우기)은 없앴다.
#   shortcut: 격자에서 선 한 줄을 지우는 흔들기는 아직 없음, 정지 판단이 선 보임에 끌려가는 일이 다시 보이면 넣는다


# ■ 역할: 회차 데이터들(칸 번호 묶음, 숫자, 정답)에서 한 걸음씩 꺼내 격자를 그려 준다(학습 일꾼이 나눠 그림)
class Steps(torch.utils.data.Dataset):
    def __init__(self, data, dots=False):
        self.data = data
        self.dots = dots                     # True: 흐리기 전 점 그림(uint8)만, 흐림은 학습 쪽 GPU에서(blur_gpu)
        self.offs = np.cumsum([0] + [len(d[3]) for d in data])
        self.cell = [np.r_[0, np.cumsum(d[1].sum(1))] for d in data]

    def __len__(self):
        return int(self.offs[-1])

    def __getitem__(self, i):
        k = np.searchsorted(self.offs, i, 'right') - 1
        flat, n, v, y = self.data[k]
        j = i - self.offs[k]
        src = unpack(flat, n, j, self.cell[k])
        g = render_dots(src) if self.dots else render(src).astype(np.float16)
        return torch.from_numpy(g), torch.from_numpy(np.array(v[j])), torch.from_numpy(np.array(y[j]))
        # ↑ np.array: 디스크 배열(mmap, 읽기 전용)에서 한 줄을 복사해 넘긴다


# ■ 역할: [추가 2026-12-13] 회차 데이터를 디스크에서 직접 읽는 배열(mmap)로 연다. 전에는 모든 회차를 메모리에 들고 있어
#   회차마다 약 210MB씩 늘었다(회차 10~15쯤 16GB 컴퓨터가 바닥날 상황, 사용자 승인). 압축 안 한 .npy가 없으면 npz에서 한 번 만든다
ROUND_KEYS = ('flat', 'n', 'vec', 'y')


def load_round(out, r):
    path = lambda k: os.path.join(out, f'round{r}_{k}.npy')
    if not all(os.path.exists(path(k)) for k in ROUND_KEYS):
        z = np.load(os.path.join(out, f'round{r}.npz'))
        for k in ROUND_KEYS:
            np.save(path(k) + '.tmp.npy', z[k])
            os.replace(path(k) + '.tmp.npy', path(k))                   # 반쯤 쓴 파일이 남지 않게
    return tuple(np.load(path(k), mmap_mode='r') for k in ROUND_KEYS)


# ■ 역할: [추가 2026-12-14 사용자: 상황에 따라 CPU·GPU 골라 학습] 회차마다 학습 직전에 고른다.
#   DECIDE_DEVICE=cpu|cuda는 그대로, auto(기본)는 GPU가 있고 남은 GPU 메모리가 DECIDE_GPU_MIN_MB(기본 1500) 이상이며 Gazebo가 안 돌 때만 cuda
def load_extra(out):
    """[추가 2026-12-17 사용자] G가 틀린 장면만 모은 데이터(mission1/fail_round.py, 전체의 15%). 회차 번호를 안 쓰게 따로 둔 파일
    shortcut: 데이터 목록에 하나 더 끼므로 oversample.txt(회차 번호로 자름)와 함께 쓰면 자리가 밀림, 함께 쓸 때 고칠 것"""
    return [load_round(out, '_fail0')] if os.path.exists(os.path.join(out, 'round_fail0.npz')) else []


def fail_spot_2d():
    """2D 큰 평가 실패 지점 목록이 있으면 True"""
    import mission1.fail_spot as fail_spot
    return bool(fail_spot.load(fail_spot.SPOTS_2D))


def train_device():
    want = os.environ.get('DECIDE_DEVICE', 'auto')
    if want != 'auto' or not torch.cuda.is_available():
        return want if want != 'auto' else 'cpu'
    # [바꿈 2026-12-15 속도] GPU가 잠깐 모자라면(전방 인지 학습과 겹침 등) CPU로 떨어지지 말고 DECIDE_GPU_WAIT초(기본 30분)까지 기다림.
    #   CPU 학습은 회차당 몇 시간이라, 기다리는 편이 거의 늘 빠름
    t_end = time.time() + float(os.environ.get('DECIDE_GPU_WAIT', 1800))
    while True:
        free = torch.cuda.mem_get_info()[0] / 2**20
        gz = os.system('pgrep -x gzserver > /dev/null') == 0
        if free >= float(os.environ.get('DECIDE_GPU_MIN_MB', 1500)) and not gz:
            return 'cuda'
        if time.time() > t_end:
            return 'cpu'
        time.sleep(30)


def load_ck(path, r):
    """회차 r의 학습이 끝나지 않았으면 저장해 둔 상태(dict), 아니면 None"""
    c = torch.load(path, map_location='cpu') if os.path.exists(path) else None
    return c if c and c['r'] == r else None


def train(net, data, epochs, log, dup=None, after_epoch=None, ck=None):
    # ck=(파일, 회차): [추가 2026-12-17] 에폭마다 + CK_SEC초(기본 300)마다 그물·학습 상태를 저장해, 도중에 꺼지면 다음에 켤 때 그 자리부터 이어 배움(전엔 회차 학습이 통째로 사라짐)
    # data = 회차별 (칸 번호 flat, 걸음별 개수 n, 숫자, 정답). GPU가 있으면 GPU로 배운다(격자가 커져 CPU로는 회차당 몇 시간)
    dev = train_device()
    ds = Steps(data, dots=dev == 'cuda')
    n = len(ds)
    offs = ds.offs
    # dup=(회차, 배수): 그 회차부터의 데이터를 에폭마다 배수만큼 뽑는다(2026-12-12 사용자 결정: 차선 밖 물체 실패 기록 3배)
    idx = np.arange(n) if dup is None else np.concatenate([np.arange(offs[min(dup[0], len(data))])] + [np.arange(offs[min(dup[0], len(data))], n)] * dup[1])
    log(f'  학습 장치 {dev} (DECIDE_DEVICE={os.environ.get("DECIDE_DEVICE", "auto")})')
    share = min(max(float(os.environ.get('GPU_SHARE', 1)), 0.1), 1.0)   # [추가 2026-12-18 사용자] GPU를 쓰는 시간 비율(0.8 = 묶음마다 계산 시간의 1/4을 쉼). 배우는 내용은 같음
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    ep0 = i0 = 0
    if ck and (c := load_ck(*ck)):
        net.load_state_dict(c['net']); ep0 = c['ep']
        i0 = c.get('i', 0) if c.get('n') == len(idx) else 0   # 에폭 안에서 배운 묶음 수. 데이터가 바뀌었으면 그 에폭은 처음부터
        if c['opt']:
            opt.load_state_dict(c['opt'])
        del c

    def save(ep, i=0):
        if ck:
            torch.save(dict(r=ck[1], ep=ep, i=i, n=len(idx), net=net.state_dict(), opt=opt.state_dict() if ep or i else None), ck[0] + '.tmp')
            os.replace(ck[0] + '.tmp', ck[0])
    if not ep0 and not i0:
        save(0)                                          # 첫 에폭 도중에 꺼져도 '이 회차는 아직 안 배움'이 남게
    for ep in range(ep0, epochs):
        tot, seen, t_ck = 0.0, 0, time.time()
        order = (np.random.default_rng([ck[1], ep]) if ck else np.random).permutation(idx)   # 이어 배울 때 남은 걸음을 알도록 회차·에폭으로 정한 순서
        # [2026-12-17] LOAD_WORKERS: GPU로 배울 때 일꾼 하나가 CPU 2%만 써서 2개면 충분(개당 메모리 약 0.4GB). 개수가 달라도 배우는 순서는 같음
        dl = torch.utils.data.DataLoader(ds, 256, sampler=order[i0 * 256:].tolist(), num_workers=int(os.environ.get('LOAD_WORKERS', '6')), pin_memory=ds.dots)
        for i, (g, v, y) in enumerate(dl, i0 + 1):
            t_gpu = time.time()

            def rest():   # [바꿈 2026-12-18 사용자: 모니터 순간값도 80%] 앞·뒤 계산·갱신마다 나눠 쉼(한 번에 쉬면 순간값은 100%로 보임)
                nonlocal t_gpu
                if dev == 'cuda' and share < 1:
                    torch.cuda.synchronize()
                    time.sleep((time.time() - t_gpu) * (1 / share - 1))
                    t_gpu = time.time()
            g = blur_gpu(g.to(dev, non_blocking=True)) if ds.dots else g.to(dev)
            v = v.to(dev)
            if PREV_DROP:
                v[torch.rand(len(v), device=dev) < PREV_DROP, 13:23] = 0.0     # 직전 경로 지우기(설명은 위 PREV_DROP)
            loss = loss_fn(net(g, v), y.to(dev))
            rest()
            opt.zero_grad()
            loss.backward()
            rest()
            opt.step()
            tot += loss.item() * len(y); seen += len(y)
            rest()
            if ck and time.time() - t_ck > float(os.environ.get('CK_SEC', 300)):
                save(ep, i); t_ck = time.time()
        i0 = 0
        if True:                                         # [바꿈 2026-12-13 사용자] 5에폭마다 → 매 에폭, 시각과 함께(진행 보기 창 ~/cle53_data/progress.py)
            log(f'  에폭 {ep + 1}/{epochs} {time.strftime("%H:%M:%S")} 손실 {tot / max(seen, 1):.4f} ({n}개{"" if dup is None else f", 회차 {dup[0]}부터 {dup[1]}배"})')
        save(ep + 1)
        if after_epoch:
            after_epoch(ep)
    net.to('cpu')


# ■ 역할: [추가 2026-12-14 사용자] 가장 좋은 판단부 기록 + 나빠지면 되돌아가기(인지부처럼 가장 좋은 그물에서 이어 학습).
#   비교 순서(사용자): 공식 배치 지연 시험 완주 수 우선 → 평가 맵 100 → 실패 지점 성공률 → 튼튼함.
#   평가한 회차 그물은 out/models/r<회차>.pt로 백업. 최신이 가장 좋은 것보다 2번 연속 나쁘면 가장 좋은 그물로 되돌려 이어 감(데이터는 쌓인 그대로)
BACK_AFTER = 2
SCORE_KEYS = ('lag', 'eval', 'spot', 'robust')


# [추가 2026-12-15 사용자] BACK_ROBUST>0이면 새 방식: 되돌리지 않고 최신 그물에서 이어 감(실패 데이터가 쌓여 더 좋아질 수 있게).
#   크게 나빠졌을 때만(튼튼함이 가장 좋은 것보다 BACK_ROBUST판 넘게, 또는 평가 맵이 BACK_EVAL판 넘게 낮음) 되돌림.
#   '가장 좋은 판단부'는 회차 작은 평가가 아니라 4회차마다 큰 평가(공식 새 300 + 매우 어려운 맵 500)로 set_best가 정함.
#   예전 가장 좋은 그물은 지우지 않음: best_r<회차>.pt로 남김(사용자)
BACK_ROBUST = float(os.environ.get('BACK_ROBUST', '0'))
BACK_EVAL = float(os.environ.get('BACK_EVAL', '5'))


def set_best(out, r, big, log=print):
    """큰 평가 결과로 가장 좋은 판단부를 회차 r로 정함. big = {'off': 공식 완주율, 'x': 매우 어려운 맵 완주율}"""
    import shutil
    src = os.path.join(out, 'models', f'r{r}.pt')
    shutil.copy(src, os.path.join(out, 'best.pt'))
    shutil.copy(src, os.path.join(out, f'best_r{r}.pt'))           # 예전 가장 좋은 그물은 지우지 않음
    path = os.path.join(out, 'best.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    sp = os.path.join(out, 'models', f'r{r}.json')
    sc = json.load(open(sp)) if os.path.exists(sp) else old.get('score', {})
    hist = old.get('history', []) + ([dict(round=old['round'], score=old.get('score'), big=old.get('big'))] if 'round' in old else [])
    json.dump(dict(round=r, score=sc, big=big, worse=0, history=hist), open(path, 'w'))
    log(f'  가장 좋은 판단부 = 회차 {r}(큰 평가 {big}, 작은 평가 {sc})')


def keep_best(out, r, net, sc, log):
    os.makedirs(os.path.join(out, 'models'), exist_ok=True)
    torch.save(net.state_dict(), os.path.join(out, 'models', f'r{r}.pt'))
    json.dump(sc, open(os.path.join(out, 'models', f'r{r}.json'), 'w'))
    path = os.path.join(out, 'best.json')
    best = json.load(open(path)) if os.path.exists(path) else None
    if BACK_ROBUST > 0 and best is not None:
        b = best['score']
        bad = sc.get('robust', 0) < b.get('robust', 0) - BACK_ROBUST or sc.get('eval', 0) < b.get('eval', 0) - BACK_EVAL
        if bad:
            net.load_state_dict(torch.load(os.path.join(out, 'best.pt')))
            torch.save(net.state_dict(), os.path.join(out, 'model.pt'))     # 다시 켜져도 가장 좋은 그물에서 이어 가게
            log(f'  크게 나빠짐(가장 좋은 판단부 회차 {best["round"]} {b} 대비 {sc}) → 회차 {best["round"]}로 되돌려 이어 감')
        else:
            log(f'  회차 {r} {sc}: 크게 나빠지지 않음 → 이 그물에서 이어 감(가장 좋은 판단부 회차 {best["round"]} {b})')
        return
    key = lambda d: tuple(d.get(k, 0) for k in SCORE_KEYS)
    if best is None or key(sc) >= key(best['score']):
        best = dict(round=r, score=sc, worse=0)
        torch.save(net.state_dict(), os.path.join(out, 'best.pt'))
        log(f'  가장 좋은 판단부 = 회차 {r} {sc}')
    else:
        best['worse'] += 1
        log(f'  가장 좋은 판단부(회차 {best["round"]} {best["score"]})보다 나쁨 {best["worse"]}번째: {sc}')
        if best['worse'] >= BACK_AFTER:
            net.load_state_dict(torch.load(os.path.join(out, 'best.pt')))
            torch.save(net.state_dict(), os.path.join(out, 'model.pt'))     # 다시 켜져도 가장 좋은 그물에서 이어 가게
            best['worse'] = 0
            log(f'  → 가장 좋은 판단부(회차 {best["round"]})로 되돌려 이어 감')
    json.dump(best, open(path, 'w'))


def main():
    global HARD, KICK, PROGRESS
    resume, HARD, KICK = '--resume' in sys.argv, '--hard' in sys.argv, '--nokick' not in sys.argv
    if HARD:
        judge.C['time_limit'] = 900.0
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    out = a[0]
    rounds, n_map, procs = (int(a[i]) if len(a) > i else v for i, v in ((1, 4), (2, 60), (3, 6)))
    os.makedirs(out, exist_ok=True)
    PROGRESS = os.path.join(out, 'progress.txt')
    torch.set_num_threads(procs)
    f = open(os.path.join(out, 'log.txt'), 'a', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    net, data, start = None, [], 0
    if resume:
        sd = torch.load(os.path.join(out, 'model.pt'))
        net = load_net(sd).train()
        while os.path.exists(os.path.join(out, f'round{start}.npz')):
            data.append(load_round(out, start))
            start += 1
        data += load_extra(out)
        log(f'이어서: 회차 {start}개 데이터 {sum(len(d[2]) for d in data)}개, 그물 {out}/model.pt')
    ckf = os.path.join(out, 'train_ck.pt')
    redo = start - 1 if resume and load_ck(ckf, start - 1) else None   # 주행은 모았는데 학습이 안 끝난 회차 → 주행을 건너뛰고 학습부터
    with Pool(procs) as pool:
        for r in range(start if redo is None else redo, start + rounds if resume else rounds + 1):
            if r == redo:
                log(f'회차 {r}(이어 학습, 주행 데이터는 이미 모음)')
            else:
                beta = float(os.environ.get('BETA', BETA[min(r, len(BETA) - 1)]))
                # ↑ BETA 환경변수로 덮어쓰기(2026-12-12 사용자 제안): 차선 밖 물체를 새로 배울 때 그물 혼자 달리면 금방 이탈해 한 바퀴 데이터가 적다
                #   (회차 23: 30맵 1만 1천 개, 평소 4만 8천 개) → 정답 운전사가 절반을 운전해 물체가 있는 정상 주행을 끝까지 보여 준다
                sd = None if net is None else {k: t.clone() for k, t in net.state_dict().items()}
                seeds = range(r * n_map, (r + 1) * n_map)
                # 앞의 40%는 실행을 흔든다(설계: 30~50%)
                # [추가 2026-12-12] 기본 맵 학습 주행의 1/3은 빨간불 대기 많은 맵(redwait). 빨간불 앞에서 기다리다 출발한 실수 대책.
                #   평가 맵(EVAL_SEEDS)은 그대로 두어 98% 기준이 바뀌지 않게 한다
                jobs = [(s, beta, sd, (2 if KICK else 1) if i < 0.4 * n_map else 0, ('bigobs' if HARD else 'redwait') if i % 3 == 2 else None, .8 if i % 3 == 1 else 0.0) for i, s in enumerate(seeds)]
                # [추가 2026-12-13 사용자] REDWAIT=1: 빨간불 많은 맵으로 모방학습(정답 운전사 정지 유지·신호 지연 고친 뒤). 3개 중 2개를 redwait로
                if os.environ.get('REDWAIT') == '1':
                    jobs = [j[:4] + ('redwait' if i % 3 else j[4],) + j[5:] for i, j in enumerate(jobs)]   # 어려운 맵에서는 3개 중 1개를 큰 차 많은 맵으로
                if EXTREME and os.path.exists(EXTREME_SEEDS):
                    pool_x = json.load(open(EXTREME_SEEDS))['finish']
                    m = int(round(EXTREME * n_map))
                    for j, k in enumerate(np.round(np.arange(m) / EXTREME).astype(int)):
                        jobs[k] = (pool_x[(r * m + j) % len(pool_x)], beta, sd, jobs[k][3], 'extreme', jobs[k][5])
                for j in range(min(OFFWARP, n_map // 2)):       # 홀수 자리(매우 어려운 맵은 짝수 자리). 씨앗은 평가(offrand 30000~·38000~)와 안 겹치게 5억부터
                    k = 2 * j + 1
                    jobs[k] = (500_000_000 + r * n_map + j, beta, sd, jobs[k][3], 'offwarp', jobs[k][5])
                # [추가 2026-12-12 사용자 제안] 직전 회차 학습 주행에서 실패한 맵을 다시 달린다(맵 수의 1/3까지, 새 맵 자리를 대신함).
                #   평가 맵(EVAL_SEEDS)은 학습 주행에 없으니 섞이지 않는다. 회차마다 새로 실행되므로 파일로 넘긴다
                failf = os.path.join(out, 'failed_maps.json')
                # 각 항목 [시드, 맵 변형, 장애물 옆 물체, 연속 실패 수]. 3회차 연속 실패하면 빼서 stuck_maps.json에 남긴다(원인 따로 확인, 사용자 결정)
                saved = [a + [1] * (4 - len(a)) for a in json.load(open(failf))] if os.path.exists(failf) else []
                if os.environ.get('AGAIN') == '0':                        # [추가 2026-12-14 사용자] 효과 재기용 대조군: 다시 달리기 끔(새 맵만)
                    saved = []
                again, later = saved[:n_map // 3], saved[n_map // 3:]     # 못 다 달린 것은 다음 회차로 넘긴다
                for j, (s, var, near, _) in enumerate(again):
                    k = n_map - 1 - j                                     # 뒤쪽(흔들기 안 하는 자리)부터 바꾼다
                    jobs[k] = (s, beta, sd, jobs[k][3], var, near)
                # [추가 2026-12-13 사용자] SPOT=<개수>: Gazebo 실패 지점 연습(fail_spots.json). 흔들기 안 하는 자리 앞쪽부터 바꾼다(시작 상태를 따로 흔듦)
                # [고침 2026-12-15 코드 검토] 자리는 흔들기 자리 뒤 ~ 다시 달리기 자리 앞까지만(넘치면 IndexError·다시 달리기와 겹침) → 넘친 만큼 줄이고 로그
                room = max(0, n_map - int(0.4 * n_map) - len(again))
                n1 = min(SPOT, room) if SPOT and spots_now() else 0
                n2 = min(SPOT2D, room - n1) if SPOT2D and fail_spot_2d() else 0   # [추가 2026-12-15 사용자] 큰 평가 실패 지점 연습
                for i in range(n1 + n2):
                    k = int(0.4 * n_map) + i
                    jobs[k] = (jobs[k][0], beta, sd, 0, 'spot' if i < n1 else 'spot2d', 0.0, SPOT_REP)
                if (SPOT and n1 < SPOT) or (SPOT2D and n2 < SPOT2D):
                    log(f'  실패 지점 연습 자리 모자람: SPOT {n1}/{SPOT}, SPOT2D {n2}/{SPOT2D} (맵 {n_map}, 다시 달리기 {len(again)})')
                res = run_maps(pool, jobs, f'회차 {r} 주행')
                count = {a[0]: a[3] for a in again}
                fails = [[j[0], j[4], j[5], count.get(j[0], 0) + 1] for j, x in zip(jobs, res) if x[3] != 'finish']
                stuck = [f for f in fails if f[3] >= 3]
                if stuck:
                    stf = os.path.join(out, 'stuck_maps.json')
                    old = json.load(open(stf)) if os.path.exists(stf) else []
                    json.dump(old + [f + [r] for f in stuck], open(stf, 'w'))
                    log(f'  3회차 연속 실패해 다시 달리기에서 뺀 맵: {[f[0] for f in stuck]} (stuck_maps.json)')
                json.dump(later + [f for f in fails if f[3] < 3], open(failf, 'w'))
                flat = np.concatenate([x[0][0] for x in res])
                cnt_ = np.concatenate([x[0][1] for x in res])
                v, y = (np.concatenate(k) for k in zip(*[x[1:3] for x in res]))
                tmp = os.path.join(out, f'round{r}.tmp.npz')
                np.savez_compressed(tmp, flat=flat, n=cnt_, vec=v, y=y)
                os.replace(tmp, os.path.join(out, f'round{r}.npz'))
                # ↑ [수정 2026-12-13] 이유: 메모리 지킴이가 쓰는 도중의 round{r}.npz를 '저장 끝'으로 보고 재시작해 반쪽 파일로 --resume이 깨짐 → 다 쓴 뒤 이름 바꿈
                del flat, cnt_                                    # 메모리에서 놓고 디스크 배열로 다시 연다
                data.append(load_round(out, r))                   # 회차별로 하나씩(격자는 칸 번호로, 그림은 학습 때 그림)
                log(f'회차 {r}(정답 운전 비율 {beta}{", 어려운 맵" if HARD else ""}{"" if KICK else ", 확 꺾기 끔"}, 차선 밖 물체 {os.environ.get("CLUTTER", "1")}): 맵 {n_map}개, {len(y)}개 모음, 주행 결과 {dict(collections.Counter(x[3] for x in res))}, 실패 맵 다시 {len(again)}개')
                res = None                                        # 맵별 조각을 놓아 메모리를 비운다
            if net is None:
                net = make_net(v.shape[1])
            net.train()
            # 회차당 에폭 15→10(2026-12-12 사용자: 3배 뽑기로 한 회차가 1시간 넘게 걸림)
            dupf = os.path.join(out, 'oversample.txt')                # 있으면 '회차 배수'(예: 23 3). 자동 스크립트 밖에서 켜고 끈다
            train(net, data, 30 if r == 0 else 10, log, tuple(map(int, open(dupf).read().split())) if os.path.exists(dupf) else None, ck=(ckf, r))
            net.eval()
            torch.save(net.state_dict(), os.path.join(out, 'model.pt'))
            os.remove(ckf)                                    # 이 회차 학습 끝
            if r % EVAL_EVERY:
                # ↑ [추가 2026-12-14 사용자] 평가(맵 100·실패 지점·튼튼함 100·지연 시험)는 EVAL_EVERY 회차에 한 번만(회차당 시간 줄이기)
                log(f'  평가 건너뜀(EVAL_EVERY={EVAL_EVERY}, 회차 번호가 {EVAL_EVERY}의 배수일 때만 평가)')
                continue
            sc = {}
            # [추가 2026-12-15 속도] 평가만 일꾼을 더(EVAL_PROCS, 기본 = procs). 씨앗별로 따로라 결과 같음. 평가 동안 GPU·나머지 코어가 놀던 것
            ep = Pool(EVAL_PROCS) if EVAL_PROCS > procs else None
            pool_main, pool = pool, ep or pool
            cnt, fails = evaluate(pool, net.state_dict())
            sc['eval'] = cnt['finish']
            log(f'  평가(처음 보는 {"어려운 " if HARD else ""}맵 {len(EVAL_SEEDS)}개, 그물 혼자): {dict(cnt)}  실패 {fails}')
            if SPOT and spots_now():                          # 실패 지점 성공률은 따로 센다(평가 맵 100개에는 공식 배치가 없음, 사용자)
                n_sp = 10 * len(spots_now())
                rs = run_maps(pool, [(s, 0.0, net.state_dict(), 0, 'spot') for s in range(9500, 9500 + n_sp)], '실패 지점 평가')
                log(f'  실패 지점(공식 배치 {len(spots_now())}곳, {n_sp}번, 그물 혼자): {dict(collections.Counter(x[3] for x in rs))}')
                sc['spot'] = sum(x[3] == 'finish' for x in rs) / n_sp
            # 튼튼함 평가: 같은 맵에 확 꺾기를 켜고. 자동 스크립트가 읽는 위 줄과 문구가 겹치지 않게 한다
            cnt, fails = evaluate(pool, net.state_dict(), shake=True)
            sc['robust'] = cnt['finish']
            log(f'  튼튼함(확 꺾기 켬, 같은 맵 {len(EVAL_SEEDS)}개): {dict(cnt)}  실패 {fails}')
            cnt, low = official_lag_eval(pool, net.state_dict())
            log(f'  공식 배치 지연 시험(인지 0.1~0.4초 늦음, A·B 각 3번, 그물 혼자): {dict(cnt)}  장애물별 가장 좁은 간격(cm) {low}')
            sc['lag'] = cnt['finish']
            if ep:
                ep.close(); ep.join()
            pool = pool_main
            keep_best(out, r, net, sc, log)


def fresh(out, epochs):
    """[추가 2026-12-16 사용자] 새 구조(DECIDE_ARCH)를 지금까지 모은 회차 데이터 전부로 처음부터 학습. 에폭마다 model.pt에 저장(언제 멈춰도 이어 쓸 수 있게).
    옛 model.pt는 미리 따로 보관할 것(이 함수는 덮어씀)"""
    f = open(os.path.join(out, 'log.txt'), 'a', buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + '\n')

    data, r = [], 0
    while os.path.exists(os.path.join(out, f'round{r}.npz')):
        data.append(load_round(out, r))
        r += 1
    data += load_extra(out)
    net = make_net(data[0][2].shape[1]).train()
    log(f'처음부터 학습(구조 {ARCH}, 파라미터 {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M): 회차 {r}개 데이터 {sum(len(d[2]) for d in data)}개, {epochs}에폭')

    def save(ep):
        torch.save(net.state_dict(), os.path.join(out, 'model.pt.tmp'))
        os.replace(os.path.join(out, 'model.pt.tmp'), os.path.join(out, 'model.pt'))
        torch.save(net.state_dict(), os.path.join(out, 'models', f'fresh{ARCH}_e{ep + 1}.pt'))
    train(net, data, epochs, log, after_epoch=save)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--fresh']:            # DECIDE_ARCH=G python3 -m mission1.decide --fresh <out> <에폭>
        fresh(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    if sys.argv[1:2] == ['--set-best']:       # python3 -m mission1.decide --set-best <out> <회차> '{"off": 91.3, "x": 31.2}'
        set_best(sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4]))
    else:
        main()
