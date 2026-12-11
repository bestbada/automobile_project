"""2D 차량. 동역학은 Gazebo와 같은 vehicle_model.py, 값은 vehicle_dynamics.yaml(실측 보정 결과)."""
from collections import deque

import numpy as np

from common.interfaces import VehicleState
from common.config import CFG, load
from simulation_pkg.vehicle_model import PARAMS, model_step, new_state

H = 0.01
SPEC = CFG['vehicle']


def base_params(slip=False):
    """slip=True: 슬립·관성 주행 시험용 추정값(실측 전 속도표 사용, 2026-12-11 실측은 슬립 없는 쪽에 맞춤)"""
    p = dict(PARAMS)
    p.update(load('src/simulation_pkg/config/vehicle_dynamics.yaml')['simulation_sender_node']['ros__parameters'])
    if slip and not p['slip_enable']:
        p.update({k: PARAMS[k] for k in ('cmd_delay', 'speed_table_cmd', 'speed_table_mps', 'steer_rate')}, slip_enable=True, motor_tau=0.15)
    return p


def random_params(rng, slip=False):
    p, r = base_params(slip), SPEC['randomize']
    for k in ('cmd_delay', 'motor_tau', 'steer_rate', 'understeer_k'):
        p[k] = float(rng.uniform(*r[k]))
    k = float(rng.uniform(*r['speed_scale']))
    p['speed_table_mps'] = [v * k for v in p['speed_table_mps']]
    p['mu_scale'] *= float(rng.uniform(*r['mu_scale']))
    return p


class Vehicle:
    def __init__(self, x, y, yaw, params=None):
        self.p = params or base_params()
        self.st = new_state()
        self.pose = [x, y, yaw]
        self.t = 0.0
        self.queue = deque()
        self.cmd = (0.0, 0.0, 0.0)

    @property
    def state(self):
        return VehicleState(*map(float, self.pose), float(self.st['v_x']), float(self.st['steer']))

    def command(self, steer_cmd, pwm):
        """MotionCommand와 같은 규격: 조향 -7~7(음수=좌), PWM -255~255"""
        self.queue.append((self.t, (-steer_cmd / 7 * SPEC['max_steer'], float(pwm), float(pwm))))

    def step(self):
        """H초 진행"""
        while self.queue and self.queue[0][0] <= self.t - self.p['cmd_delay'] + 1e-9:
            self.cmd = self.queue.popleft()[1]
        vx, vy, r = model_step(self.st, self.cmd, H, self.p, tuple(self.pose))
        vy_rear = vy - r * self.p['com_x']          # 모델의 v_y는 무게중심 기준
        a = self.pose[2] + r * H / 2
        self.pose[0] += (vx * np.cos(a) - vy_rear * np.sin(a)) * H
        self.pose[1] += (vx * np.sin(a) + vy_rear * np.cos(a)) * H
        self.pose[2] += r * H
        self.t += H
