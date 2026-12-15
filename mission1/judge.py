"""심판: 신호등 상태를 바꾸고 이탈·충돌·빨간불 통과·정지 위치·완주를 판정한다."""
import numpy as np

from common.interfaces import GREEN, NONE, RED
from common.config import CFG, load

SPEC, C = CFG['vehicle'], load('mission1/sim2d.yaml')['judge']


def body_outline(step=0.1):
    x0, x1, y = SPEC['rear'], SPEC['front'], SPEC['width'] / 2
    xs, ys = np.arange(x0, x1 + 1e-6, step), np.arange(-y, y + 1e-6, step)
    return np.vstack([np.c_[xs, 0 * xs + y], np.c_[xs, 0 * xs - y], np.c_[0 * ys + x0, ys], np.c_[0 * ys + x1, ys]])


BODY = body_outline()
# 차 테두리(왼쪽 앞 → 왼쪽 뒤 → 오른쪽 뒤 → 아크릴판 → 오른쪽 앞)
_h, _p = SPEC['width'] / 2, SPEC['panel']
OUTLINE = np.array([[SPEC['front'], _h], [SPEC['rear'], _h], [SPEC['rear'], -_h], [_p['x'][0], -_h], [_p['x'][0], -_p['y']],
                    [_p['x'][1], -_p['y']], [_p['x'][1], -_h], [SPEC['front'], -_h]])
PANEL = np.array([[x, -_p['y']] for x in np.linspace(*_p['x'], 5)])
CAR = np.vstack([BODY, PANEL])
# ↑ [바꿈 2026-12-13 사용자: 실차에 사이드미러 없음] 미러 점을 뺐다


def seg_dist(pts, poly):
    """점들 → 다각형 테두리 최소 거리"""
    a, e = poly, np.roll(poly, -1, 0) - poly
    u = np.clip(((pts[:, None] - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
    return np.hypot(*(pts[:, None] - a - u[..., None] * e).transpose(2, 0, 1)).min()


def inside(pts, poly):
    """다각형 안에 있는 점이 있는지"""
    a, b = poly, np.roll(poly, -1, 0)
    x, y = pts[:, None, 0], pts[:, None, 1]
    cross = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool((np.sum(cross & (x < xi), 1) % 2).any())


def clearance(state, poly):
    """차체·아크릴판과 장애물 사이 거리(겹치면 0)"""
    p = state.to_body(poly)
    if inside(p, OUTLINE) or inside(CAR, p):
        return 0.0
    return float(min(seg_dist(CAR, p), seg_dist(p, OUTLINE)))


_R_CAR = float(np.hypot(*np.vstack([CAR, OUTLINE]).T).max())   # 차 기준점에서 가장 먼 차체 점까지(아래 한계용)


def min_clearance(state, obstacles):
    """[추가 2026-12-15 속도] min(clearance) 와 같은 값. 중심 거리 - 반지름으로 아래 한계를 구해, 이미 찾은 최소보다 먼 장애물은 정밀 계산을 건너뜀"""
    lb = []
    for o in obstacles:
        q = np.asarray(o.poly)
        c = q.mean(0)
        lb.append((np.hypot(c[0] - state.x, c[1] - state.y) - _R_CAR - np.hypot(*(q - c).T).max(), o))
    best = np.inf
    for b, o in sorted(lb, key=lambda t: t[0]):
        if b >= best:
            break
        best = min(best, clearance(state, o.poly))
    return best


class Judge:
    def __init__(self, track, line_width):
        self.tr = track
        self.limit = track.lane_pitch + line_width / 2
        self.progress = 0.0              # 출발선부터 차 앞 끝이 간 거리
        self.last_s = None
        self.t = self.still = 0.0
        self.min_clear = np.inf
        self.events = []                 # (시각, 이름, 값)
        self.result = None               # 끝나면 이름: finish / off_road / collision / too_close / red_run / stuck / timeout
        # 앞으로 지날 정지선을 순서대로 펼침(신호등은 지날 때마다 상태가 다름)
        self.queue = []
        for i, st in enumerate(track.stops):
            first = (st.s - track.start_s) % track.length
            for n in range(10):
                at = first + n * track.length
                if at > track.end_s - track.start_s:
                    break
                light = {'red': RED, 'green': GREEN}[st.states[min(n, len(st.states) - 1)]] if st.states else NONE
                self.queue.append(dict(at=at, stop=st, light=light, waited=0.0, was_red=light == RED, stopped_at=None))
        self.queue.sort(key=lambda q: q['at'])

    def next_stop(self):
        """(차 앞 끝 → 다음 정지선 거리, 신호) 또는 None"""
        return (self.queue[0]['at'] - self.progress, self.queue[0]['light']) if self.queue else None

    def event(self, name, value=0.0):
        self.events.append((self.t, name, value))

    def finish(self, name, value=0.0):
        self.result = name
        self.event(name, value)

    def update(self, state, dt):
        if self.result:
            return
        self.t += dt
        front = state.to_world([[SPEC['front'], 0.0]])
        s = self.tr.project(front)[0][0]
        if self.last_s is None:
            self.progress = (s - self.tr.start_s + self.tr.length / 2) % self.tr.length - self.tr.length / 2
        else:
            self.progress += (s - self.last_s + self.tr.length / 2) % self.tr.length - self.tr.length / 2
        self.last_s = s

        if np.abs(self.tr.project(state.to_world(BODY))[1]).max() > self.limit:
            return self.finish('off_road')
        c = min_clearance(state, self.tr.obstacles)
        self.min_clear = min(self.min_clear, c)
        if c < C['clearance']:
            return self.finish('collision' if c <= 0 else 'too_close', c)

        stopped = abs(state.v) < C['stop_speed']
        self.still = self.still + dt if stopped else 0.0
        if self.queue:
            q = self.queue[0]
            d, z = q['at'] - self.progress, q['stop'].zone_len
            if d <= 0:
                if q['light'] == RED:
                    return self.finish('red_run', state.v)
                self.queue.pop(0)
            elif q['light'] == RED and stopped and d < z:
                self.still = 0.0                  # 신호 대기는 '이유 없는 정지'가 아님
                if q['stopped_at'] is None:
                    q['stopped_at'] = d
                    # 차 전체가 정차구역 안에 들어왔는지
                    self.event('stop_ok' if d + SPEC['front'] - SPEC['rear'] <= z else 'stop_short', d)
                q['waited'] += dt
                if q['waited'] >= q['stop'].green_delay:
                    q['light'] = GREEN
                    q['green_t'] = self.t
                    self.event('green')
            elif 'green_t' in q and not stopped:
                self.event('depart', self.t - q.pop('green_t'))
        if self.still >= C['stuck_time']:
            return self.finish('stuck')
        if self.progress >= self.tr.end_s - self.tr.start_s:
            return self.finish('finish', self.t)
        if self.t >= C['time_limit']:
            self.finish('timeout')
