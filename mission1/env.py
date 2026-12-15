"""미션 1 2D 환경. reset/step은 Gymnasium과 같은 모양(gymnasium 설치는 필요 없음). 보상은 강화학습 단계에서 정한다."""
import numpy as np

from common.interfaces import DecisionOutput
from common.config import CFG
from common.controller import Controller
from mission1.fake_perception import FakePerception
from mission1.judge import Judge
from maps.trackgen import CFG as TRACK_CFG, make_track
from common.vehicle import H, Vehicle, base_params, random_params

SPEC = CFG['vehicle']
SUB = 5                                  # 판정 주기 = SUB * H


class Mission1Env:
    def reset(self, seed=0, track=None, noise=True, slip=False, start=None):
        """seed로 맵·차량 특성·노이즈가 모두 정해진다. noise=False면 무작위화 없는 깨끗한 상태
        start=(x, y, 방향, 속도)면 출발선 대신 그 상태에서 시작(실패 지점 연습, 2026-12-13 사용자). 심판 출발·도착은 부르는 쪽이 track에 맞춰 둔다"""
        rng = np.random.default_rng([seed, 1])
        self.track = track or make_track(seed)
        tr = self.track
        # 차 앞 끝이 출발선 2cm 뒤
        (x, y), h = tr.xy(tr.start_s - SPEC['front'] - 0.02, tr.lane_d(tr.home_lane))
        if start is not None:
            x, y, h = start[:3]
        self.vehicle = Vehicle(x, y, h, random_params(rng, slip) if noise else base_params(slip))
        if start is not None:
            self.vehicle.st['v_x'] = float(start[3])
        # 제어기는 차의 무작위 특성을 모르고 기본값만 안다
        self.controller = Controller(SPEC, CFG['controller'], base_params(slip), CFG['dt'])
        self.perception = FakePerception(tr, rng, noise)
        self.judge = Judge(tr, TRACK_CFG['road']['line_width'])
        self.judge.update(self.vehicle.state, 0.0)
        self.last = DecisionOutput()
        self.log = []
        return self._obs(), {}

    def _obs(self):
        st = self.vehicle.state
        return dict(perception=self.perception.observe(st, self.judge.next_stop(), self.judge.t),
                    v_cmd=float(self.last.v_target), steer=st.steer, last=self.last,
                    bev=self.perception.src)                 # 격자 형식용 칸 번호(mission1/bev.py, 2026-12-12 밤)

    def step(self, d):
        self.last = d
        self.vehicle.command(*self.controller(d))
        for _ in range(round(CFG['dt'] / H / SUB)):
            for _ in range(SUB):
                self.vehicle.step()
            self.judge.update(self.vehicle.state, SUB * H)
            if self.judge.result:
                break
        st = self.vehicle.state
        self.log.append((self.judge.t, st.x, st.y, st.yaw, st.v, st.steer))
        done = self.judge.result not in (None, 'timeout')
        return self._obs(), 0.0, done, self.judge.result == 'timeout', dict(result=self.judge.result)
