"""미션 1 Gazebo 심판: /ego_pose를 2D 학습과 같은 심판(mission1/judge.py)으로 판정한다(2026-12-12).
옛 lap_monitor는 한 차로 가운데에서 떨어진 거리만 봐서 차로를 바꾸면 이탈로 판정했다 → 미션1은 두 차로 모두 허용, 바깥 실선 넘으면 실패.
- 트랙: 2D 공식 맵(같은 중심선 파일 lane2_center.npy, 같은 월드 좌표). Gazebo 월드에 장애물·신호등이 없으면 판정에서도 뺀다.
- 차가 처음 움직이기 전(그물 불러오는 동안)은 '이유 없는 정지'로 세지 않는다. 바퀴 수는 인자로.
- 출발점: Gazebo 출발 위치(launch SPAWN)는 M1 출발선보다 14m 앞이라, 차가 처음 움직인 자리(앞 끝)를 출발선으로 삼는다.
- ego_pose 원점(chassis) = 뒷축 가운데(2D 차 상태와 같은 기준, capture.py가 같은 가정으로 사진을 찍음).
사용(ROS 환경, 저장소 루트): python3 -m mission1.gz_judge <궤적 csv> [바퀴=2] [제한 초=600]
결과 한 줄 JSON을 표준 출력에 쓴다."""
import os
import json
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

from common.interfaces import VehicleState
from maps.track import StopLine
from maps.trackgen import CFG as TRACK_CFG, official_track
import mission1.judge as J


def gazebo_track():
    obst, hard = os.environ.get('OBST'), os.environ.get('HARD_SPEC')   # [추가 2026-12-13] run_nets.sh의 OBST=A|B: 월드에 올린 공식 배치를 심판도 본다
    if hard:                                            # [추가 2026-12-14] 어려운 맵 구간(mission1/gz_hard.py): 장면 트랙·장애물·신호등 정지선 하나
        from mission1.scene import scene_track
        tr = scene_track(json.load(open(hard))['scene'])
    else:
        tr = official_track(obst or 'A')
        if not obst:
            tr.obstacles = []
    tr.stops = [StopLine(t.s, t.kind, t.zone_len, t.crosswalk_len, (), 3.0) for t in tr.stops]   # 신호등 없음
    # [추가 2026-12-13] 시험 월드 신호등(run_nets.sh의 LIGHT)을 심판에도 알린다. 없으면 빨간불에 서 있는 것을 '막힘'으로 판정해 끝냈다.
    #   RED_THEN_GREEN=<초>면 첫 통과는 빨강(그만큼 서 있으면 초록, light_switch.py가 실제로 바꿈), 그 뒤는 초록. 'old'는 신호 없음 그대로
    light, rtg = os.environ.get('LIGHT', 'green'), os.environ.get('RED_THEN_GREEN')
    if light != 'old':
        states = ('red', 'green') if rtg else (light, light)
        # [바꿈 2026-12-13] RED_THEN_GREEN이면 심판이 스스로 초록으로 바꾸지 않고, light_switch.py가 실제로 바꾼 순간(light_switch.json)을 따른다.
        #   전에는 심판 시계(정지 4.5초)로 먼저 초록이 돼, 판단부가 꿈틀해 실제 전환이 늦어지면 '초록 뒤 멈춤'으로 끝냈다
        delay = 1e9 if rtg else 3.0
        tr.stops = [StopLine(t.s, t.kind, t.zone_len, t.crosswalk_len, states, delay) if t.kind == 'light' else t for t in tr.stops]
    return tr


class GzJudge(Node):
    def __init__(self, csv, laps, limit):
        super().__init__('mission1_gz_judge')
        J.C['time_limit'] = limit
        self.tr, self.laps, self.judge = gazebo_track(), laps, None
        self.f, self.t0, self.prev = open(csv, 'w'), None, None
        self.switch = os.path.join(os.path.dirname(os.path.abspath(csv)), 'light_switch.json') if os.environ.get('RED_THEN_GREEN') else None
        self.f.write('t,x,y,yaw,v,lap\n')
        self.create_subscription(Odometry, '/ego_pose', self.cb, 10)

    def cb(self, m):
        p, o, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
        yaw = float(np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y ** 2 + o.z ** 2)))
        st = VehicleState(p.x, p.y, yaw, float(np.hypot(tw.x, tw.y)))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.t0 is None:
            if st.v < 0.05:
                return                                  # 아직 출발 전
            self.t0 = self.prev = t
            self.tr.start_s = float(self.tr.project(st.to_world([[J.SPEC['front'], 0.0]]))[0][0])
            self.tr.end_s = self.tr.start_s + self.laps * self.tr.length
            if os.environ.get('HARD_SPEC'):             # 구간 시험: 구간 끝이 도착
                self.tr.end_s = self.tr.start_s + json.load(open(os.environ['HARD_SPEC']))['seg_len']
            self.judge = J.Judge(self.tr, TRACK_CFG['road']['line_width'])
        if self.switch and os.path.exists(self.switch):
            for q in self.judge.queue:                  # 실제로 초록이 된 순간 심판의 첫 빨간 신호도 초록으로(judge.py의 전환과 같은 처리)
                if q['light'] == J.RED:
                    q['light'], q['green_t'] = J.GREEN, self.judge.t
                    self.judge.event('green')
                    break
            self.switch = None
        self.judge.update(st, t - self.prev)
        self.prev = t
        self.f.write(f'{t - self.t0:.2f},{p.x:.3f},{p.y:.3f},{yaw:.3f},{st.v:.2f},{self.judge.progress / self.judge.tr.length:.3f}\n')


def main():
    a = sys.argv[1:]
    rclpy.init()
    n = GzJudge(a[0], int(a[1]) if len(a) > 1 else 2, float(a[2]) if len(a) > 2 else 600.0)
    while rclpy.ok() and not (n.judge and n.judge.result):
        rclpy.spin_once(n, timeout_sec=0.5)
    j = n.judge
    if j is None:
        return print(json.dumps(dict(result='never_moved')), flush=True)
    print(json.dumps(dict(result=j.result, t=round(j.t, 1), laps=round(j.progress / j.tr.length, 2),
                          min_clear=None if np.isinf(j.min_clear) else round(float(j.min_clear), 3),
                          events=[(round(t, 1), e) for t, e, *_ in j.events])), flush=True)


if __name__ == '__main__':
    main()
