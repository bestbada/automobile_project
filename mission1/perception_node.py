"""미션 1 인지 노드(ROS2): 전방 카메라·라이다·초음파 → 인지 그물 → mission1/perception (PerceptionOutput.to_array()),
mission1/bev (격자 칸: [채널 번호, i, j] × 칸 수를 한 줄로, bev.net_cells. 2026-12-13 격자 형식. 맨 앞 [-1, 사진 찍은 뒤 지난 초, 0], 2026-12-14).
후방 카메라는 영상처리(camera_perception_pkg/rear_lane.py)로 rear_lane을 채운다.
기억(정지선·장애물·신호)은 넣지 않은 그물 그대로의 답이다(기억은 판단 노드가 제어기 추정 이동량으로 더한다).
→ 이 토픽만 보면 인지부 잘못인지 판단부 잘못인지 가를 수 있다.
사용(ROS 환경, 저장소 루트): python3 -m mission1.perception_node <인지 .pt>"""
import json
import os
import struct
import sys
import time

import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan, Range
from std_msgs.msg import Float32MultiArray

from mission1.capture import US
from mission1.bev import CHANNELS, net_cells
from mission1.labels import brighten
import array
import mission1.model as M
from mission1.model import prep_gpu, to_output
M.sensor_grid = M.sensor_grid_fast   # [추가 2026-12-15 속도] 실행은 1장씩이라 넘파이 판(학습은 원래 판). docs/mission1/추적/인지판단_속도/
fa = lambda a: array.array('f', np.ascontiguousarray(a, np.float32).tobytes())   # .tolist()보다 30배 빠른 메시지 채우기
from mission1.view_perception import load_net

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src/camera_perception_pkg/camera_perception_pkg'))
from rear_lane import rear_lane  # noqa: E402
REAR_NET = os.environ.get('REAR_NET')   # [추가 2026-12-14 사용자] 후방 그물(.pt, mission1/rear_net.py). 비우면 영상처리 rear_lane.py
REAR_LOG = os.environ.get('REAR_LOG')   # 후방 출력 기록(.jsonl): 사진 시각·출력·그 시각 차 자세·마지막 전방 사진 시각(검증용)



# ■ 역할: ROS 사진 메시지 → BGR 배열(학습 사진과 같은 색 순서)
# [추가 2026-12-13] 전방 카메라 토픽. 학습 사진은 Gazebo 원본(/camera/image_sim, 어두움)에 brighten을 해서 찍었다(capture.py).
#   /camera/image_raw는 camera_sim_node가 자동노출·번짐을 이미 입힌 사진이라 brighten을 한 번 더 하면 초록 램프가 하얗게 날아가
#   그물이 빨강으로 읽었다(Gazebo 합친 시험 1·2회). Gazebo 시험은 CAM_TOPIC=/camera/image_sim, 실차는 기본값(드라이버가 image_raw)
CAM_TOPIC = os.environ.get('CAM_TOPIC', '/camera/image_raw')
# [추가 2026-12-13] BRIGHTEN=0이면 밝기 보정 없이 카메라 사진을 그대로 그물에 넣는다(밝기 1배 생 Gazebo 시험, 사용자). 기본은 보정 켬
BRIGHTEN = os.environ.get('BRIGHTEN', '1') != '0'
# [추가 2026-12-13] SAVE_DIR=<폴더>면 그물에 넣은 사진을 학습 사진과 같은 형식(img/*.png 원본, samples.jsonl)으로 SAVE_EVERY장마다 저장한다.
#   Gazebo 시험 장면에서 인지가 틀린 사진만 골라 추가 학습하려고(사용자). 장면(scene) 번호와 scenes.jsonl은 시험이 끝난 뒤 붙인다.
#   그물 출력도 같이 적어(pred) 다시 돌리지 않고 실패를 고를 수 있게 한다. 실차(ROS 위치 토픽 없음)에서는 쓰지 않는다
SAVE_DIR, SAVE_EVERY = os.environ.get('SAVE_DIR'), int(os.environ.get('SAVE_EVERY', '3'))
PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]   # [추가 2026-12-15] 무손실 그대로, 압축만 약하게: 검토 중 저장 시간 줄임(기본 3)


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
        if REAR_NET:
            from mission1.rear_net import RearNet
            self.rear_net = RearNet().to(self.dev).eval()
            self.rear_net.load_state_dict(torch.load(REAR_NET, map_location=self.dev))
        self.front_stamp, self.poses = 0.0, []
        if REAR_LOG:
            self.rear_log = open(REAR_LOG, 'a', buffering=1)
            self.create_subscription(Odometry, '/ego_pose', self.pose_cb, 10)
        q1 = QoSProfile(depth=1, reliability=q.reliability, history=q.history, durability=q.durability)
        # ↑ [바꿈 2026-12-15 사용자] 카메라는 1장만 보관: 큐 5장이면 처리(약 0.1초)가 밀릴 때 옛 사진부터 꺼내 인지가 늦어짐
        self.create_subscription(Image, '/rear_camera/image_raw', self.rear_cb, q1)
        self.create_subscription(Image, CAM_TOPIC, self.cb, q1)
        self.pub = self.create_publisher(Float32MultiArray, 'mission1/perception', 1)
        self.bev_pub = self.create_publisher(Float32MultiArray, 'mission1/bev', 1)
        self.n, self.t0 = 0, time.time()
        if SAVE_DIR:
            os.makedirs(os.path.join(SAVE_DIR, 'img'), exist_ok=True)
            self.save = open(os.path.join(SAVE_DIR, 'samples.jsonl'), 'a')
            self.create_subscription(Odometry, '/ego_pose', lambda m: self.last.__setitem__('pose', m), 10)

    def pose_cb(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        yaw = 2 * np.arctan2(o.z, o.w)
        self.poses = self.poses[-200:] + [(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, yaw)]

    def rear_cb(self, m):
        if REAR_NET:
            from mission1.rear_net import to_input
            with torch.no_grad():
                o = self.rear_net(to_input(to_bgr(m))[None].to(self.dev))[0].float().cpu().numpy()
            # ↑ 후방 사진은 이미 자동노출을 거쳐 옴(camera_sim_node·실차 웹캠) → 밝기 맞춤 없이 그대로
            self.rear = np.float32([1, o[1], o[2]]) if o[0] > 0 else np.zeros(3, np.float32)
            if REAR_LOG:
                t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                near = min(self.poses, key=lambda q: abs(q[0] - t)) if self.poses else None
                rec = dict(t=t, out=[float(v) for v in o], pose=near, front_t=self.front_stamp)
                if SAVE_DIR:                    # [추가 2026-12-14 사용자] 후방도 검토로 채점·이어 학습: 원본 사진을 SAVE_EVERY장마다 저장
                    self.rn = getattr(self, 'rn', -1) + 1
                    if self.rn % SAVE_EVERY == 0:
                        rec['img'] = f'rear/{self.rn:05d}.png'
                        os.makedirs(os.path.join(SAVE_DIR, 'rear'), exist_ok=True)
                        cv2.imwrite(os.path.join(SAVE_DIR, rec['img']), to_bgr(m), PNG_FAST)
                self.rear_log.write(json.dumps(rec) + '\n')
            return
        r = rear_lane(to_bgr(m))
        if r is None:
            self.rear = np.zeros(3, np.float32)
            return
        off, head, _ = r
        # rear_lane.py의 위치는 이미 차 뒤 0.75m(REF) 지점 값이라 2D 학습(fake_perception.rear_lane)과 그대로 같다.
        # 부호(+왼쪽)도 같음: tests/test_sim2d.py::test_rear_lane_matches_2d(합성 후방 사진)
        self.rear = np.float32([1, off, head])

    def cb(self, m):
        self.front_stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if 'scan' not in self.last or not all(u in self.last for u in US):
            return
        num = lambda a: np.nan_to_num(np.asarray(a, np.float32), posinf=0.0)
        r = self.last['scan'].ranges
        scan = num(r[::len(r) // 360][:360])
        us = num([struct.unpack('<f', self.last[u][-4:])[0] for u in US])
        us[us > 4.0] = 0.0                      # 학습 때와 같게: 못 잰 값(4m 초과)은 0
        f = lambda v: torch.tensor(v[None], dtype=torch.float32, device=self.dev)
        with torch.inference_mode():          # [바꿈 2026-12-15 속도] no_grad → inference_mode, 정규화 GPU(prep_gpu, 값 같음)
            raw = self.net(prep_gpu(brighten(to_bgr(m)) if BRIGHTEN else to_bgr(m), self.dev), f(scan), f(us))
        out = to_output(raw)
        out.rear_lane[:] = self.rear
        src = net_cells(raw['bev'][0].float().sigmoid().cpu().numpy())
        age = (self.get_clock().now().nanoseconds - (m.header.stamp.sec * 10**9 + m.header.stamp.nanosec)) * 1e-9
        # ↑ [추가 2026-12-14 사용자] 사진 찍은 뒤 지난 초. 맨 앞 줄 [-1, 지난 초, 0]으로 보내 판단 노드 기억이 찍은 시각의 위치에 놓게 한다
        #   (절대 시각은 Float32에 안 담김). Gazebo는 이 노드도 시뮬 시계(use_sim_time)여야 맞음(run_nets.sh)
        cells = np.vstack([[[-1, age, 0]]] + [np.c_[np.full(len(src[k]), c), src[k]] for c, k in enumerate(CHANNELS)]).astype(np.float32)
        self.bev_pub.publish(Float32MultiArray(data=fa(cells.ravel())))   # 격자 먼저: 판단 노드가 인지 토픽을 받을 때 같은 사진의 격자가 와 있게
        self.pub.publish(Float32MultiArray(data=fa(out.to_array())))
        if SAVE_DIR and 'pose' in self.last and self.n % SAVE_EVERY == 0:
            self.keep(m, scan, us, out)
        self.n += 1
        if self.n % 100 == 0:
            self.get_logger().info(f'인지 {self.n}장, 초당 {self.n / (time.time() - self.t0):.1f}장')


    def keep(self, m, scan, us, out):
        p, o = self.last['pose'].pose.pose.position, self.last['pose'].pose.pose.orientation
        pose = [p.x, p.y, float(np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y ** 2 + o.z ** 2)))]   # capture.pose와 같은 계산
        name = f'img/{self.n:05d}.png'
        cv2.imwrite(os.path.join(SAVE_DIR, name), to_bgr(m), PNG_FAST)                 # 보정 전 원본(촬영 사진과 같음)
        st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
        self.save.write(json.dumps(dict(img=name, pose=pose, scan=np.round(scan, 3).tolist(), us=np.round(us, 3).tolist(),
                                        t=st(m.header), t_pose=st(self.last['pose'].header),
                                        pred=dict(light=int(out.light_state), stop=int(out.stopline_exists),
                                                  stop_dist=round(float(out.stopline_dist), 3), lane_vis=round(float(out.lane_vis.mean()), 3)))) + '\n')
        self.save.flush()


def main():
    rclpy.init(args=sys.argv)
    node = PerceptionNode(sys.argv[1])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
