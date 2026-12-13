"""미션 1 인지 노드(ROS2): 전방 카메라·라이다·초음파 → 인지 그물 → mission1/perception (PerceptionOutput.to_array()),
mission1/bev (격자 칸: [채널 번호, i, j] × 칸 수를 한 줄로, bev.net_cells. 2026-12-13 격자 형식).
후방 카메라는 영상처리(camera_perception_pkg/rear_lane.py)로 rear_lane을 채운다.
기억(정지선·장애물·신호)은 넣지 않은 그물 그대로의 답이다(기억은 판단 노드가 제어기 추정 이동량으로 더한다).
→ 이 토픽만 보면 인지부 잘못인지 판단부 잘못인지 가를 수 있다.
사용(ROS 환경, 저장소 루트): python3 -m mission1.perception_node <인지 .pt>"""
import os
import struct
import sys
import time

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan, Range
from std_msgs.msg import Float32MultiArray

from mission1.capture import US
from mission1.bev import CHANNELS, net_cells
from mission1.labels import brighten
from mission1.model import prep, to_output
from mission1.view_perception import load_net

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src/camera_perception_pkg/camera_perception_pkg'))
from rear_lane import rear_lane  # noqa: E402



# ■ 역할: ROS 사진 메시지 → BGR 배열(학습 사진과 같은 색 순서)
# [추가 2026-12-13] 전방 카메라 토픽. 학습 사진은 Gazebo 원본(/camera/image_sim, 어두움)에 brighten을 해서 찍었다(capture.py).
#   /camera/image_raw는 camera_sim_node가 자동노출·번짐을 이미 입힌 사진이라 brighten을 한 번 더 하면 초록 램프가 하얗게 날아가
#   그물이 빨강으로 읽었다(Gazebo 합친 시험 1·2회). Gazebo 시험은 CAM_TOPIC=/camera/image_sim, 실차는 기본값(드라이버가 image_raw)
CAM_TOPIC = os.environ.get('CAM_TOPIC', '/camera/image_raw')
# [추가 2026-12-13] BRIGHTEN=0이면 밝기 보정 없이 카메라 사진을 그대로 그물에 넣는다(밝기 1배 생 Gazebo 시험, 사용자). 기본은 보정 켬
BRIGHTEN = os.environ.get('BRIGHTEN', '1') != '0'


def to_bgr(m):
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return img[..., ::-1] if m.encoding == 'rgb8' else img


class PerceptionNode(Node):
    def __init__(self, pt):
        super().__init__('mission1_perception')
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.net = load_net(pt, self.dev)
        self.last, self.rear = {}, np.zeros(3, np.float32)
        q = qos_profile_sensor_data
        self.create_subscription(LaserScan, '/scan', lambda m: self.last.__setitem__('scan', m), q)
        for u in US:
            # raw=True: 초음파가 '감지 없음'(inf)을 보내도 읽을 수 있게 바이트로 받아 마지막 4바이트(거리)만 읽는다
            self.create_subscription(Range, f'/ultrasonic/{u}', lambda m, u=u: self.last.__setitem__(u, m), q, raw=True)
        self.create_subscription(Image, '/rear_camera/image_raw', self.rear_cb, q)
        self.create_subscription(Image, CAM_TOPIC, self.cb, q)
        self.pub = self.create_publisher(Float32MultiArray, 'mission1/perception', 1)
        self.bev_pub = self.create_publisher(Float32MultiArray, 'mission1/bev', 1)
        self.n, self.t0 = 0, time.time()

    def rear_cb(self, m):
        r = rear_lane(to_bgr(m))
        if r is None:
            self.rear = np.zeros(3, np.float32)
            return
        off, head, _ = r
        # rear_lane.py의 위치는 이미 차 뒤 0.75m(REF) 지점 값이라 2D 학습(fake_perception.rear_lane)과 그대로 같다.
        # 부호(+왼쪽)도 같음: tests/test_sim2d.py::test_rear_lane_matches_2d(합성 후방 사진)
        self.rear = np.float32([1, off, head])

    def cb(self, m):
        if 'scan' not in self.last or not all(u in self.last for u in US):
            return
        num = lambda a: np.nan_to_num(np.asarray(a, np.float32), posinf=0.0)
        r = self.last['scan'].ranges
        scan = num(r[::len(r) // 360][:360])
        us = num([struct.unpack('<f', self.last[u][-4:])[0] for u in US])
        us[us > 4.0] = 0.0                      # 학습 때와 같게: 못 잰 값(4m 초과)은 0
        f = lambda v: torch.tensor(v[None], dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            raw = self.net(prep(brighten(to_bgr(m)) if BRIGHTEN else to_bgr(m))[None].to(self.dev), f(scan), f(us))
        out = to_output(raw)
        out.rear_lane[:] = self.rear
        src = net_cells(raw['bev'][0].float().sigmoid().cpu().numpy())
        cells = np.vstack([np.c_[np.full(len(src[k]), c), src[k]] for c, k in enumerate(CHANNELS)]).astype(np.float32)
        self.bev_pub.publish(Float32MultiArray(data=cells.ravel().tolist()))   # 격자 먼저: 판단 노드가 인지 토픽을 받을 때 같은 사진의 격자가 와 있게
        self.pub.publish(Float32MultiArray(data=out.to_array().tolist()))
        self.n += 1
        if self.n % 100 == 0:
            self.get_logger().info(f'인지 {self.n}장, 초당 {self.n / (time.time() - self.t0):.1f}장')


def main():
    rclpy.init()
    node = PerceptionNode(sys.argv[1])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
