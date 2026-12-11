"""인지 → 판단 → 제어 공용 자료형(ROS 비의존). 좌표 base_link(뒷축 중심, +x 앞, +y 왼쪽), 단위 m·rad."""
from dataclasses import dataclass, field

import numpy as np

LANE_X = np.linspace(1.2, 3.9, 10)      # 차선 점의 고정 x
PATH_X = np.linspace(0.3, 3.0, 10)      # 경로 점의 고정 x
# 장애물 격자 범위. 실측 카메라 시야(앞 3.5m에서 왼쪽 약 2.6m, 오른쪽 약 1.9m)가 잘리지 않게 넓힘(전: 앞 3.0, 좌우 1.5)
GRID_X, GRID_Y, CELL = (-1.0, 3.5), (-2.5, 2.5), 0.05
GRID_SHAPE = (round((GRID_X[1] - GRID_X[0]) / CELL), round((GRID_Y[1] - GRID_Y[0]) / CELL))
NONE, RED, GREEN = 0, 1, 2
DRIVE, STOP = 0, 1
_f = lambda *shape: field(default_factory=lambda: np.zeros(shape, np.float32))


class _Arr:
    """필드를 선언 순서대로 이어 붙인 1차원 배열로 변환"""
    def to_array(self):
        return np.concatenate([np.ravel(v) for v in vars(self).values()]).astype(np.float32)

    @classmethod
    def from_array(cls, a):
        a, o, i = np.asarray(a, np.float32), cls(), 0
        for k, v in vars(o).items():
            n = np.size(v)
            setattr(o, k, a[i:i + n].reshape(v.shape).copy() if isinstance(v, np.ndarray) else type(v)(a[i]))
            i += n
        assert i == a.size, f'{cls.__name__}: 길이 {a.size}, 필요 {i}'
        return o


@dataclass
class PerceptionOutput(_Arr):
    lane_y: np.ndarray = _f(3, 10)      # 좌·중·우 선, LANE_X에서의 y (안 보이면 0)
    lane_vis: np.ndarray = _f(3, 10)    # 보임 0/1
    lane_type: np.ndarray = _f(3)       # 0 실선, 1 점선
    stopline_exists: int = 0
    stopline_dist: float = 0.0          # 차 앞 끝 → 정지선
    light_state: int = NONE
    occ_grid: np.ndarray = _f(*GRID_SHAPE)   # [x, y] 점유 확률
    conf: np.ndarray = _f(4)            # 차선, 정지선, 신호등, 장애물
    rear_lane: np.ndarray = _f(3)       # 후방 카메라: 보임 0/1, 차로 중심에서 벗어난 거리(m, +왼쪽), 차로와 차의 방향 차이(rad, +왼쪽). 차 뒤 0.75m 기준


@dataclass
class DecisionOutput(_Arr):
    path_y: np.ndarray = _f(10)         # PATH_X에서의 y
    v_target: float = 0.0
    mode: int = DRIVE


@dataclass
class VehicleState(_Arr):
    x: float = 0.0                      # 뒷축 중심, 월드
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    steer: float = 0.0                  # 실제 앞바퀴 각(+좌)

    def to_body(self, pts):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return (np.asarray(pts) - [self.x, self.y]) @ np.array([[c, -s], [s, c]])

    def to_world(self, pts):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.asarray(pts) @ np.array([[c, s], [-s, c]]) + [self.x, self.y]
