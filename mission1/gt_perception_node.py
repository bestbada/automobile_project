"""미션 1 정답 인지 노드(ROS2, 원인 가르기용 2026-12-14 사용자): 인지 그물 대신 2D 학습과 같은 가짜 인지(잡음 없음)를 낸다.
/ego_pose(실제 차 위치)로 mission1/fake_perception.FakePerception(noise=False)을 돌려 perception_node와 같은 두 토픽을 보낸다:
  mission1/bev(격자 칸) → mission1/perception(PerceptionOutput). 판단 노드는 그대로.
Gazebo에서 이 노드로 완주하면 '인지 그물 출력' 탓, 이 노드로도 실패하면 판단 그물·Gazebo 동역학 탓.
정지선 거리·신호는 심판(judge.py)과 같은 방식으로 셈. 빨강→초록은 light_switch.py가 실제로 바꾼 순간(<OUT>/light_switch.json)을 따른다.
사용(ROS 환경, 저장소 루트, run_nets.sh가 GT_PERC=1일 때 부름): python3 -m mission1.gt_perception_node <OUT 폴더>"""
import os
import sys

import numpy as np

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

import mission1.judge as J
from common.interfaces import VehicleState
from maps.trackgen import CFG as TRACK_CFG
from mission1.bev import CHANNELS
from mission1.fake_perception import FakePerception
from mission1.gz_judge import gazebo_track


class GtPerception(Node):
    def __init__(self, out):
        super().__init__('mission1_perception')
        self.tr = gazebo_track()
        self.fp = FakePerception(self.tr, np.random.default_rng(0), noise=False)
        self.switch = os.path.join(out, 'light_switch.json') if os.environ.get('RED_THEN_GREEN') else None
        self.judge, self.state, self.prev = None, None, None
        self.delay = float(os.environ.get('GT_DELAY', 0))   # [추가 2026-12-14] 지연 흉내(초): 이만큼 전 위치로 만든 정답을 '지난 초 = delay'로 보냄(실제 인지 평균 0.18초)
        self.hist = []                                      # (시뮬 시각, 위치, 다음 정지선) 최근 2초
        self.create_subscription(Odometry, '/ego_pose', self.pose_cb, 10)
        self.pub = self.create_publisher(Float32MultiArray, 'mission1/perception', 1)
        self.bev_pub = self.create_publisher(Float32MultiArray, 'mission1/bev', 1)
        self.create_timer(0.1, self.tick)                   # 2D 학습의 판단 주기와 같게(지연 없음)

    def pose_cb(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        yaw = float(np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y ** 2 + o.z ** 2)))
        self.state = VehicleState(p.x, p.y, yaw, float(np.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.judge is None:                              # 첫 위치를 출발점으로(gz_judge와 같은 계산, 출발 전부터 인지를 내야 차가 움직임)
            self.tr.start_s = float(self.tr.project(self.state.to_world([[J.SPEC['front'], 0.0]]))[0][0])
            self.tr.end_s = self.tr.start_s + 10 * self.tr.length
            self.judge = J.Judge(self.tr, TRACK_CFG['road']['line_width'])
            self.prev = t
        if self.switch and os.path.exists(self.switch):
            for q in self.judge.queue:
                if q['light'] == J.RED:
                    q['light'] = J.GREEN
                    break
            self.switch = None
        self.judge.result = None                            # 판정으로 멈추지 않게(진행 거리 계산만 이어감)
        self.judge.update(self.state, t - self.prev)
        self.prev = t
        self.hist = [h for h in self.hist if h[0] > t - 2.0] + [(t, self.state, self.judge.next_stop(), self.judge.t)]

    def tick(self):
        if self.judge is None:
            return
        now = self.hist[-1][0]
        _, st, nxt, jt = next((h for h in reversed(self.hist) if h[0] <= now - self.delay), self.hist[0])   # delay초 전 상태(없으면 가장 오래된 것)
        out = self.fp.observe(st, nxt, jt)
        src = self.fp.src
        cells = np.vstack([[[-1, self.delay, 0]]] + [np.c_[np.full(len(src[k]), c), src[k]] for c, k in enumerate(CHANNELS)]).astype(np.float32)
        self.bev_pub.publish(Float32MultiArray(data=cells.ravel().tolist()))   # 격자 먼저(perception_node와 같은 순서)
        self.pub.publish(Float32MultiArray(data=out.to_array().tolist()))


def main():
    rclpy.init(args=sys.argv)
    node = GtPerception(sys.argv[1])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
