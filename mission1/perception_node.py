"""미션 1 인지 노드(ROS2): 전방 카메라·라이다·초음파 → 인지 그물 → mission1/perception (PerceptionOutput.to_array()).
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
from mission1.labels import brighten
from mission1.model import prep, to_output
from mission1.view_perception import load_net

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src/camera_perception_pkg/camera_perception_pkg'))
from rear_lane import rear_lane  # noqa: E402

BACK = 0.75          # 2D 학습 때 rear_lane 기준 거리(차 뒤 0.75m, fake_perception.rear_lane)


# ■ 역할: ROS 사진 메시지 → BGR 배열(학습 사진과 같은 색 순서)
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
        self.create_subscription(Image, '/camera/image_raw', self.cb, q)
        self.pub = self.create_publisher(Float32MultiArray, 'mission1/perception', 1)
        self.n, self.t0 = 0, time.time()

    def rear_cb(self, m):
        r = rear_lane(to_bgr(m))
        if r is None:
            self.rear = np.zeros(3, np.float32)
            return
        off, head, back = r
        # 선이 보인 거리(back)의 값 → 2D 학습과 같은 0.75m 지점 값으로 옮긴다
        # shortcut: rear_lane.py와 2D의 부호(+왼쪽)가 같다고 봄(문서 기준), Gazebo에서 정답 위치와 비교해 확인할 것
        self.rear = np.float32([1, off - (BACK - back) * np.sin(head), head])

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
            out = to_output(self.net(prep(brighten(to_bgr(m)))[None].to(self.dev), f(scan), f(us)))
        out.rear_lane[:] = self.rear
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
