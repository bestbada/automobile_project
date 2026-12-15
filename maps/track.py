"""2차로 닫힌 트랙 맵. 중앙 점선을 기준으로 (s, d) 좌표를 쓴다: s = 진행 거리(반시계), d = +왼쪽(안쪽)."""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d


def resample(pts, ds):
    """닫힌 폴리라인 → 등간격 점, 한 바퀴 길이, 원래 점들의 s"""
    q = np.vstack([pts, pts[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.linspace(0, s[-1], round(s[-1] / ds), endpoint=False)
    return np.c_[np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], s[-1], s[:-1]


def normals(pts):
    """닫힌 폴리라인의 접선, 왼쪽 법선(단위 벡터)"""
    t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    t /= np.hypot(*t.T)[:, None]
    return t, np.c_[-t[:, 1], t[:, 0]]


@dataclass
class StopLine:
    s: float                 # 정지선 위치. 정차구역은 [s - zone_len, s]
    kind: str                # 'light' = 신호등, 'plain' = 신호등 없음
    zone_len: float = 0.0
    crosswalk_len: float = 0.0
    states: tuple = ()       # 지날 때마다의 신호: 예 ('green', 'red') = 첫 통과 초록, 다음 빨강
    green_delay: float = 0.0 # 빨간불에 정차한 뒤 초록으로 바뀔 때까지(초)


@dataclass
class Obstacle:
    s: float
    lane: int                # 0 = 안쪽(1차선), 1 = 바깥쪽(2차선)
    poly: np.ndarray         # 외곽 꼭짓점 (K, 2) 월드 좌표
    kind: str = 'official'   # 차종
    near_light: bool = False # [추가 2026-12-15 사용자] 매우 어려운 맵: 신호등 정지선 바로 앞에 일부러 둔 장애물(정지선 근처 금지 규칙에서 뺌)


@dataclass
class Track:
    name: str
    center: np.ndarray       # 중앙 점선 (N, 2), 반시계
    length: float
    lane_pitch: float
    start_s: float = 0.0     # 출발선(차 앞 끝)
    end_s: float = 0.0       # 도착(start_s부터 잰 누적 거리 기준, 한 바퀴보다 클 수 있음)
    home_lane: int = 1
    stops: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)

    def __post_init__(self):
        self.ds = self.length / len(self.center)
        self.tan, self.nor = normals(self.center)
        dh = np.diff(np.unwrap(np.arctan2(self.tan[:, 1], self.tan[:, 0])), append=np.nan)
        h0, h1 = self.tan[-1], self.tan[0]
        dh[-1] = np.arctan2(h0[0] * h1[1] - h0[1] * h1[0], h0 @ h1)
        self.curv = gaussian_filter1d(dh / self.ds, 3, mode='wrap')   # +좌회전

    def lane_d(self, lane):
        return self.lane_pitch / 2 * (1 - 2 * lane)

    def line(self, d):
        """중앙선에서 d만큼 왼쪽인 선. 점선 0, 안쪽 실선 +lane_pitch, 바깥 실선 -lane_pitch"""
        return self.center + d * self.nor

    def xy(self, s, d=0.0):
        """(s, d) → 월드 x, y, 진행 방향(rad)"""
        i = np.asarray(s) % self.length / self.ds
        j = np.floor(i).astype(int) % len(self.center)
        f = (i % 1)[..., None]
        lerp = lambda a: a[j] * (1 - f) + a[(j + 1) % len(a)] * f
        p, t = lerp(self.center), lerp(self.tan)
        n = np.stack([-t[..., 1], t[..., 0]], -1)
        return p + np.asarray(d)[..., None] * n, np.arctan2(t[..., 1], t[..., 0])

    def project(self, pts):
        """월드 점 (M, 2) → s, d"""
        pts = np.atleast_2d(pts)
        i = ((pts[:, None] - self.center) ** 2).sum(-1).argmin(1)
        e = pts - self.center[i]
        return (i * self.ds + (e * self.tan[i]).sum(1)) % self.length, (e * self.nor[i]).sum(1)
