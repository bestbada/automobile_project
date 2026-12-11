"""경로 추종 제어기: 조향은 Pure Pursuit, 속도는 모델로 추정한 속도를 목표에 맞춘다(제동 포함).
실차에서도 쓴다. 대회 때는 엔코더가 없으므로 속도를 재지 않고, 보정된 차량 모델에 같은 명령을 넣어 추정한다."""
import numpy as np

from common.interfaces import PATH_X
from common.vehicle import H, Vehicle


class Controller:
    def __init__(self, spec, cfg, params, dt):
        """params: 차량 모델 값(vehicle_dynamics.yaml). dt: 호출 주기"""
        self.L, self.max_steer, self.v_max = spec['wheelbase'], spec['max_steer'], spec['v_max']
        self.cfg, self.p, self.n = cfg, params, round(dt / H)
        self.est = Vehicle(0.0, 0.0, 0.0, params)
        self.k2 = params['drive_force_max'] / max(abs(v) for v in params['speed_table_mps'])   # 모터 힘(N) / 속도차(m/s)

    def steer_rad(self, path_y, v):
        x = np.clip(self.cfg['lookahead_k'] * v, *self.cfg['lookahead'])
        y = np.interp(x, np.r_[0, PATH_X], np.r_[0, path_y])
        return np.arctan2(2 * self.L * y, x * x + y * y)

    def wheel_speed(self, target):
        """모터에 줄 무부하 속도(m/s). 음수 = 역방향(제동)"""
        if not self.p['slip_enable']:
            # 실측 모델: 모터 시정수만큼 늦게 따라오므로, 원하는 가감속이 나오도록 그만큼 앞질러 명령한다.
            # 필요한 감속이 크면 0이 되어 바퀴가 잠기며(brake_decel) 선다
            v = self.est.state.v
            a = np.clip((target - v) / self.cfg['speed_tau'], -self.cfg['brake_max'], self.cfg['accel_max'])
            return 0.0 if target <= 0.02 else max(0.0, v + a * self.p['motor_tau'])
        v, m = self.est.state.v, self.p['mass']
        if target <= 0.02 and v < 0.05:
            return 0.0
        a = np.clip((target - v) / self.cfg['speed_tau'], -self.cfg['brake_max'], self.cfg['accel_max'])
        f = m * a + self.p['c_rr'] * m * 9.81
        if f >= 0:
            return v + f / self.k2
        # 역방향 PWM은 아무리 약해도 k2*v 만큼 세게 잡힌다. 필요한 힘이 그 절반도 안 되면 굴러가게 둔다
        return 0.0 if -f < self.k2 * v / 2 else min(v + f / self.k2, -0.01)

    def __call__(self, d):
        """DecisionOutput → (조향 명령 -7~7 음수=좌, PWM). dt마다 한 번씩 부른다"""
        target = float(np.clip(d.v_target, 0, self.v_max))
        steer = int(np.clip(round(-self.steer_rad(d.path_y, target) / self.max_steer * 7), -7, 7))
        w = self.wheel_speed(target if target > 0.02 else 0.0)
        pwm = int(round(np.interp(w, self.p['speed_table_mps'], self.p['speed_table_cmd'])))
        self.est.command(steer, pwm)
        for _ in range(self.n):
            self.est.step()
        return steer, pwm
