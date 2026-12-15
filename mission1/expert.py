"""미션 1 정답 운전사: 안쪽 차로 우선(한 바퀴가 짧아 2D에서 평균 2.2초 빠름. 실차 최소 회전 반지름 1.85m보다 급한 안쪽 커브는
차체가 쓸고 가는 폭만큼 바깥으로 비켜 중앙 점선을 조금 밟고 돈다. 점선은 밟아도 됨), 장애물 회피, 빨간불 정지, 커브 감속.

기억이 없다(같은 입력 → 같은 출력). 그래서 DAgger에서 어느 상태든 정답을 물어볼 수 있다.
장애물·신호등은 센서로 보이는 것만 안다. 지도(차선)는 정확히 안다."""
import numpy as np

from common.interfaces import DRIVE, GRID_X, GRID_Y, PATH_X, RED, STOP, DecisionOutput
from common.config import CFG, load, swing
from mission1.fake_perception import P, raycast_owner
from maps.trackgen import CFG as TRACK_CFG

E, SPEC = load('mission1/expert.yaml'), CFG['vehicle']
HALF, FRONT, REAR = SPEC['width'] / 2, SPEC['front'], SPEC['rear']
PANEL = SPEC['panel']
A = np.linspace(0, 4.0, 81)              # 앞으로 볼 거리


def known_obstacles(state, track):
    """지금 센서에 잡히는 장애물 + 바로 옆·뒤의 장애물(인지부가 기억하는 범위)"""
    obs = [(o, state.to_body(o.poly)) for o in track.obstacles]
    obs = [(o, p) for o, p in obs if np.hypot(*p.mean(0)) < 6.0]
    if not obs:
        return []
    hit = raycast_owner([p for _, p in obs])
    out = []
    for k, (o, p) in enumerate(obs):
        box = (p[:, 0] > GRID_X[0]) & (p[:, 0] < GRID_X[1]) & (np.abs(p[:, 1]) < GRID_Y[1])
        if box.any() and (k in hit or p[:, 0].min() < 1.0):
            out.append(o)
    return out


def relative(track, s0, poly):
    """장애물의 [시작, 끝] 거리(뒷축 기준, 앞이 +)와 [최소, 최대] d"""
    s, d = track.project(poly)
    r = (s - s0 + track.length / 2) % track.length - track.length / 2
    return r.min(), r.max(), d.min(), d.max()


def lane_target(track, s, lane, obstacles):
    """차로 안에서 달릴 d: 커브에서는 차체가 쓸고 가는 폭을 가운데로, 옆에 장애물이 있으면 비켜서"""
    k = track.curv[int(s % track.length / track.ds) % len(track.curv)]
    k /= 1 - k * track.lane_d(lane)
    sw = swing(k)
    d = track.lane_d(lane) + np.sign(k) * sw / 2
    out_l, out_r = (sw, 0.0) if k < 0 else (0.0, sw)     # 왼쪽·오른쪽으로 더 튀어나오는 길이
    # 장애물 쪽으로 필요한 반폭: 앞 모서리·아크릴판 중 가장 튀어나오는 쪽
    #   [바꿈 2026-12-13 사용자: 실차에 사이드미러 없음] 미러(양쪽 1.9cm)를 뺐다
    need_l, need_r = (HALF + o for o in (out_l, out_r))
    # 오른쪽은 아크릴판이 더 튀어나옴
    need_r = max(need_r, PANEL['y'] + (swing(k, PANEL['x'][1], PANEL['y']) if out_r else 0.0))
    # 장애물 옆을 지날 때는 장애물까지와 실선(안쪽 가장자리)까지 남는 거리를 똑같이 맞춘다
    #   (2026-12-12 사용자: 큰 차 옆을 정답 운전사도 10cm 안으로 지나 근접 실패 4%. 실차 오차가 있으니 한쪽에 몰지 말고 양쪽 여유를 같게)
    line = track.lane_pitch - TRACK_CFG['road']['line_width'] / 2           # 실선 안쪽 가장자리의 d
    right = [hi for _, _, lo, hi in obstacles if lane == 0 and lo + hi < 0]
    left = [lo for _, _, lo, hi in obstacles if lane == 1 and lo + hi > 0]
    # 돌려주는 값: (목표 d, 양쪽에 남는 여유). 장애물 옆이 아니면 여유는 무한대
    # 단, 같게 맞춘 여유가 side_gap(15cm)보다 작으면 장애물 쪽 15cm를 먼저 지키고 실선 쪽은 선 위까지 쓴다(선 바깥 가장자리 2cm 앞까지).
    #   같게만 맞추면 큰 차 맵 15개 중 3개를 정답 운전사도 근접 실패했다(계획 11~13cm여도 차로 바꾸며 기울어 2~3cm 더 붙음, 2026-12-12)
    lw, keep = TRACK_CFG['road']['line_width'], E['side_gap']
    if right:                                                                # 장애물이 오른쪽: 차 오른쪽 끝-장애물 = 실선-차 왼쪽 끝
        m = (line - need_l - max(right) - need_r) / 2
        d = (max(right) + need_r + line - need_l) / 2
        if m < keep:
            d = min(max(right) + need_r + keep, line + lw - .02 - need_l)
        return float(d), float(m)
    if left:
        m = (min(left) - need_l + line - need_r) / 2
        d = (min(left) - need_l - line + need_r) / 2
        if m < keep:
            d = max(min(left) - need_l - keep, -(line + lw - .02 - need_r))
        return float(d), float(m)
    edge = line - HALF - E['line_gap']
    return float(np.clip(d, -edge + out_r, edge - out_l)), np.inf


def expert(state, track, nxt):
    """nxt = (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None"""
    (s0,), (d0,) = track.project([[state.x, state.y]])
    _, h = track.xy(s0)
    psi = (state.yaw - h + np.pi) % (2 * np.pi) - np.pi
    slope = np.tan(np.clip(psi, -0.9, 0.9)) * (1 - track.curv[int(s0 / track.ds) % len(track.curv)] * d0)

    # 차로 고르기: 아직 다 지나치지 않은 장애물이 막는 거리(안 막히면 무한대)가 먼 쪽, 같으면 안쪽
    obs = [relative(track, s0, o.poly) for o in known_obstacles(state, track)]
    obs = [o for o in obs if o[1] > REAR - E['pass_gap']]
    block = [min((o[0] for o in obs if (o[2] + o[3] > 0) == (lane == 0)), default=np.inf) for lane in (0, 1)]
    lane = 0 if block[0] >= block[1] else 1

    # 목표 d까지 3차 곡선. 지금 위치·방향에서 출발하므로 매번 다시 계산해도 같은 길로 이어진다
    near = [o for o in obs if o[0] < FRONT + 1.0]
    target, margin = lane_target(track, s0 + 0.5, lane, near)
    gap = d0 - target
    # 차로 변경에 쓸 수 있는 곡률 = 차의 한계 - 앞쪽 커브가 이미 쓰는 곡률(커브 안에서는 길게 바꾼다)
    bend = np.abs(track.curv[((s0 + A[A < E['bend_ahead']]) / track.ds).astype(int) % len(track.curv)]).max()
    add = np.clip(E['kappa_max'] - bend, E['kappa_min'], E['kappa_add'])
    length = max(E['merge_min'], np.sqrt(6 * abs(gap) / add))
    ahead = block[1 - lane] - FRONT - 0.1        # 피하려는 장애물까지 차 앞 끝이 남은 거리
    if 0 < ahead < length:
        length = max(E['merge_min'], ahead)
    u = np.minimum(A / length, 1.0)
    d = target + gap * (1 - 3 * u**2 + 2 * u**3) + slope * length * u * (1 - u)**2
    p = state.to_body(track.xy(s0 + A, d)[0])
    n = int(np.argmax(np.r_[np.diff(p[:, 0]) <= 0, True])) + 1       # x가 늘어나는 구간까지만
    path = np.interp(PATH_X, p[:n, 0], p[:n, 1]).astype(np.float32)

    # 속도: 앞쪽 커브와 차로 변경의 곡률에 맞춰 미리 감속
    k = track.curv[((s0 + A) / track.ds).astype(int) % len(track.curv)]
    # 차로 변경 곡률: 커브 바깥쪽으로 바꿀 때(gap과 커브 방향 부호가 같음)는 온전히, 아니면 절반 반영.
    # 절반만 쓰면 안쪽 우선에서 커브 중 바깥 차로로 피할 때 조향이 최대에 걸려 밀려났다(2D 맵 100개 중 3개)
    w = np.where(k * gap > 0, 1.0, 0.5)
    k = np.abs(k / (1 - k * d)) + np.where(A < length, abs(6 * gap / length**2) * w, 0.0)
    v = np.sqrt(E['a_lat'] / np.maximum(k, 1e-3))
    see = A <= PATH_X[-1]
    v = float(np.clip(np.sqrt(v[see]**2 + 2 * E['a_dec'] * A[see]).min(), E['v_min'], SPEC['v_max']))
    # 양쪽 여유가 좁으면(narrow_gap 미만) 천천히 지나간다(2026-12-12 사용자: 차선을 더 밟지 말고 속도를 줄임)
    if margin < E['narrow_gap']:
        v = min(v, E['v_narrow'])
    # 두 차로가 다 막혔으면 그 앞에 정지
    if abs(block[0] - block[1]) < 1.0 and np.isfinite(block).all():
        v = min(v, np.sqrt(2 * E['a_dec'] * max(0.0, min(block) - FRONT - 0.4)))
    mode = DRIVE
    if nxt and nxt[1] == RED and nxt[0] < P['light_range']:
        mode = STOP
        left = nxt[0] - E['stop_dist']
        v = min(v, float(np.sqrt(2 * E['a_stop'] * left))) if left > 0.02 else 0.0
        # [추가 2026-12-13 사용자] 정차구역 안(stop_hold 이내)에 이미 섰으면 초록까지 다시 다가가지 않는다.
        #   전에는 목표(35cm)보다 2cm만 멀어도 다가가, 인지 거리만 보는 그물이 '빨간불에 서 있다 가끔 출발'을 배웠다
        if abs(state.v) < E['hold_speed'] and nxt[0] <= E['stop_hold']:
            v = 0.0
    return DecisionOutput(path, v, mode)
