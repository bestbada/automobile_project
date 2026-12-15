"""미션 1 그물 주행 보기 창(ROS2, 2026-12-13 사용자 요청): Gazebo 3D 창 위에 겹쳐 띄운다.
- 왼쪽 위: 인지 격자(mission1/bev: 장애물 빨강, 실선 흰색, 점선 노랑, 정지선 하늘색) + 차 + 판단 경로(초록, mission1/decision)
  + 신호·정지선 거리·목표 속도(mission1/perception, mission1/decision)
- 왼쪽 아래: 전방·후방 카메라(그물·후방 영상처리가 실제로 받는 사진: 전방 CAM_TOPIC(+brighten), rear_camera/image_raw)
격자는 그물 한 장의 답(기억 더하기 전)이다. 판단부는 여기에 3초 기억을 더해 받는다(memory.Memory.add_bev).
사용(ROS 환경, 저장소 루트): python3 -m mission1.nets_view   (mission1/run_nets.sh가 GUI 켤 때 같이 띄움)"""
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from common.interfaces import GREEN, PATH_X, RED, STOP, DecisionOutput, PerceptionOutput
from mission1.bev import BEV_CELL, BEV_SHAPE, BEV_X, BEV_Y
from mission1.judge import SPEC
from mission1.labels import brighten
from mission1.perception_node import CAM_TOPIC

SCREEN_H = 1080                        # shortcut: 화면 1920×1080 가정. 다른 화면이면 xdpyinfo로 읽게 바꿀 것
K = 2                                  # 격자 한 칸 = 화면 2픽셀(격자 창 400×360)
CAM_W, CAM_H = 480, 270
COLORS = ((0, 0, 255), (255, 255, 255), (0, 220, 255), (255, 255, 255), (255, 200, 0))   # BGR: 장애물·왼실선·점선·오른실선·정지선


def to_px(x, y):
    """차 기준 (x 앞, y 왼, m) → 격자 창 픽셀(앞이 위, 왼쪽이 왼쪽)"""
    return int((BEV_Y[1] - y) / BEV_CELL * K), int((BEV_X[1] - x) / BEV_CELL * K)


def keep_above(names):
    """창을 늘 맨 위에(Gazebo 3D 창에 가려지지 않게). OpenCV(Qt)의 WND_PROP_TOPMOST가 이 창 관리자에서 안 먹어
    X 창 관리자에 _NET_WM_STATE_ABOVE를 직접 요청한다. 올린 창 수를 돌려준다"""
    from Xlib import X, display, protocol
    d = display.Display()
    root = d.screen().root
    above, state = d.intern_atom('_NET_WM_STATE_ABOVE'), d.intern_atom('_NET_WM_STATE')
    stack, n = [root], 0
    while stack:
        w = stack.pop()
        try:
            stack += w.query_tree().children
            name = w.get_wm_name()
        except Exception:
            continue
        if name in names:
            root.send_event(protocol.event.ClientMessage(window=w, client_type=state, data=(32, [1, above, 0, 1, 0])),
                            event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            n += 1
    d.flush()
    return n


def to_bgr(m):
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return img[..., ::-1] if m.encoding == 'rgb8' else img


class View(Node):
    def __init__(self):
        super().__init__('mission1_view')
        self.bev, self.p, self.d = np.zeros((0, 3), int), None, None
        self.cam = {k: np.zeros((CAM_H, CAM_W, 3), np.uint8) for k in ('front', 'rear')}
        q = qos_profile_sensor_data
        self.create_subscription(Image, CAM_TOPIC, lambda m: self.set_cam('front', m, CAM_TOPIC.endswith('image_sim')), q)
        self.create_subscription(Image, '/rear_camera/image_raw', lambda m: self.set_cam('rear', m, True), q)
        # ↑ 후방은 camera_sim_node(자동노출)를 안 거쳐 Gazebo 원본(조명 0.35배)이라 어둡다 → 보기 창에서만 밝게. rear_lane은 원본 그대로 받음
        self.create_subscription(Float32MultiArray, 'mission1/bev',
                                 lambda m: setattr(self, 'bev', np.asarray(m.data, np.float32).reshape(-1, 3).astype(int)), 1)
        self.create_subscription(Float32MultiArray, 'mission1/perception_mem',
                                 lambda m: setattr(self, 'p', PerceptionOutput.from_array(m.data)), 1)
        self.create_subscription(Float32MultiArray, 'mission1/decision',
                                 lambda m: setattr(self, 'd', DecisionOutput.from_array(m.data)), 1)
        # [바꿈 2026-12-13 사용자: 발표 영상] 두 창을 왼쪽 한 줄(폭 480)에 모아 오른쪽 Gazebo 창(~/.gazebo/gui.ini)이 가려지지 않게
        for name, x, y in (('perception', 0, 0), ('cameras', 0, 420)):
            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(name, x, y)
        self.above = False
        self.create_timer(0.1, self.draw)

    def set_cam(self, k, m, bright=False):
        img = brighten(to_bgr(m)) if bright else to_bgr(m)            # 그물이 받는 것과 같게(perception_node)
        self.cam[k] = cv2.resize(img, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)

    def draw(self):
        g = np.zeros((BEV_SHAPE[0] * K, BEV_SHAPE[1] * K, 3), np.uint8)
        for c in (1, 2, 3, 4, 0):                                       # 장애물을 맨 위에
            ij = self.bev[self.bev[:, 0] == c, 1:]
            for i, j in ij:
                x, y = BEV_X[0] + (i + .5) * BEV_CELL, BEV_Y[0] + (j + .5) * BEV_CELL
                u, v = to_px(x, y)
                g[max(v - K, 0):v, max(u - K, 0):u] = COLORS[c]
        hw = SPEC['width'] / 2 if 'width' in SPEC else 0.25
        cv2.rectangle(g, to_px(SPEC['front'], hw), to_px(SPEC['rear'], -hw), (180, 180, 180), 2)   # 차체
        if self.d is not None:
            pts = np.array([to_px(x, y) for x, y in zip(PATH_X, self.d.path_y)], np.int32)
            cv2.polylines(g, [pts], False, (0, 255, 0), 2)
        txt = []
        if self.p is not None:
            txt.append('light ' + {RED: 'RED', GREEN: 'GREEN'}.get(self.p.light_state, '-'))
            txt.append(f'stopline {self.p.stopline_dist:.2f} m' if self.p.stopline_exists else 'stopline -')
        if self.d is not None:
            txt.append(f"v_target {self.d.v_target:.2f} m/s  {'STOP' if self.d.mode == STOP else 'DRIVE'}")
        for k, s in enumerate(txt):
            cv2.putText(g, s, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow('perception', g)
        cams = np.vstack([self.cam['front'], self.cam['rear']])       # 전방 위, 후방 아래(480×540)
        for s, x in (('front', 8), ('rear', CAM_W + 8)):
            cv2.putText(cams, s, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('cameras', cams)
        cv2.waitKey(1)
        if not self.above:
            self.above = keep_above(('perception', 'cameras')) == 2


def main():
    rclpy.init(args=sys.argv)
    rclpy.spin(View())


if __name__ == '__main__':
    main()
