"""미션 1 판단 노드(ROS2): mission1/perception·mission1/bev → 기억(memory.py) → 판단 그물 → 제어기 → topic_control_signal(MotionCommand).
격자(장애물·선·정지선)는 2D 학습과 같게 본 자리를 3초 기억해 차 기준으로 다시 그린다(Memory.add_bev). 2026-12-13 격자 형식으로 바꿈.
0.1초(시뮬 시간, 2D 학습의 dt)마다 한 번 판단한다. 이동량은 엔코더 없이 제어기가 명령으로 추정한 값(대회와 같음).
기억을 더한 인지는 mission1/perception_mem 으로도 내보낸다(원인 확인용).
사용(ROS 환경, 저장소 루트): python3 -m mission1.decision_node <판단 .pt> --ros-args -p use_sim_time:=true"""
import os
import array
import pickle
import sys
import time

import numpy as np

import rclpy
import torch
from rclpy.node import Node
from std_msgs.msg import Empty, Float32MultiArray

from common.config import CFG
from common.controller import Controller
from common.interfaces import DecisionOutput, PerceptionOutput
from common.vehicle import base_params
from interfaces_pkg.msg import MotionCommand
from mission1.bev import CHANNELS
from mission1.decide import FEAT, Net, load_net, decide_step, features
from mission1.memory import Memory
from mission1.key_gate import KeyGate


class DecisionNode(Node):
    def __init__(self, pt):
        super().__init__('mission1_decision')
        sd = torch.load(pt, map_location='cpu')
        self.net = load_net(sd)
        if torch.cuda.is_available():                  # [2026-12-16] 큰 그물(G)은 GPU로 판단(CPU면 p99 20ms 넘음), 작은 그물도 GPU가 같거나 빠름
            self.net.to('cuda')
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            # ↑ [2026-12-16 사용자] 빠른 근사 곱셈(TF32) 끔: 학습 2D 주행(decide._infer)과 같은 계산(G 출력 차이 1.5e-4 → 2.4e-7), 속도는 측정상 같음(8.6 → 8.5ms)
        self.ctrl = Controller(CFG['vehicle'], CFG['controller'], base_params(False), CFG['dt'])   # env.py와 같은 기본값
        self.mem, self.last, self.seen = Memory(), DecisionOutput(), None
        self.create_subscription(Float32MultiArray, 'mission1/perception',
                                 lambda m: setattr(self, 'seen', PerceptionOutput.from_array(m.data)), 1)
        self.create_subscription(Float32MultiArray, 'mission1/bev', self.bev_cb, 1)
        self.pub = self.create_publisher(MotionCommand, 'topic_control_signal', 1)
        self.mem_pub = self.create_publisher(Float32MultiArray, 'mission1/perception_mem', 1)
        self.dec_pub = self.create_publisher(Float32MultiArray, 'mission1/decision', 1)   # 보기 창(nets_view)용 판단 출력
        if os.environ.get('KEY_GATE') == '1':          # [추가 2026-12-28] 출발 전에 몇 번 계산해 걸린 시간을 적는다. 명령이 0.3초 늦으면 브리지가 멈추므로 확인용(GPU 첫 계산 준비도 겸함)
            t = [time.monotonic()]
            for _ in range(5):
                decide_step(self.net, *features(dict(perception=PerceptionOutput(), last=self.last, v_cmd=0.0, steer=0.0, bev=self.mem.bev_src())))
                t.append(time.monotonic())
            self.get_logger().info('판단 미리 계산(ms): ' + ' '.join(f'{x * 1000:.0f}' for x in np.diff(t)))
        self.create_timer(CFG['dt'], self.tick)
        # [추가 2026-12-13] KEY_GATE=1: 아무 키로 출발/정지(규정 3.1.4). 처음은 정지라 출발 신호 전에 모터가 안 돈다. 실차용(Gazebo 시험은 끔)
        self.gate = KeyGate() if os.environ.get('KEY_GATE') == '1' else None
        if self.gate:
            self.get_logger().info('정지 상태: 출발 신호 뒤 아무 키나 누르면 출발, 다시 누르면 정지')
            # [추가 2026-12-28 사용자] 실차 브리지(real_car.py)가 센서 끊김을 알리면 '정지'로. 센서가 돌아와도 키를 눌러야 출발
            self.create_subscription(Empty, 'mission1/motor_cut', lambda m: setattr(self.gate, 'go', False), 1)
        self.rec, self.rec_path = [], os.environ.get('NETS_LOG')   # 원인 확인용: (시각, 기억 더한 인지, 판단, 조향, PWM)를 npy로
        self.grid_rec, self.frame_rec, self.grid_path = [], [], os.environ.get('NETS_GRID')
        for f in ([self.grid_path, self.grid_path + '.frames'] if self.grid_path else []):
            open(f, 'wb').close()                           # 이어 쓰기 전에 지난 시험 기록을 비움
        # ↑ [추가 2026-12-14 사용자] 원인 확인용: 판단 그물 입력 그대로(시각, 격자 5채널 칸 번호, 숫자 벡터)를 pickle로. 정답 격자와 바꿔 넣어 보기(scratchpad 분석)

    def bev_cb(self, m):
        a = np.asarray(m.data, np.float32).reshape(-1, 3)
        age = float(a[a[:, 0] == -1, 1][0]) if (a[:, 0] == -1).any() else 0.0   # [추가 2026-12-14] 인지 노드가 붙인 '사진 찍은 뒤 지난 초'
        age = min(max(age, 0.0), 1.0)                       # 사진 시각이 비었거나 시계가 다르면 터무니없는 값 → 위치 기록(1초) 안으로 막음
        a = a[a[:, 0] >= 0].astype(int)
        frame = {k: a[a[:, 0] == c, 1:].astype(np.uint8) for c, k in enumerate(CHANNELS)}
        self.mem.add_bev(frame, self.get_clock().now().nanoseconds * 1e-9 - age)   # 찍은 시각의 위치에 놓음(memory.add_bev)
        if self.grid_path:                                  # [추가 2026-12-14 사용자] 사진 한 장의 격자(기억 더하기 전)도 기록: 선이 굵은 게 기억 탓인지 인지 탓인지
            self.frame_rec.append((self.get_clock().now().nanoseconds * 1e-9, frame, age))

    def tick(self):
        if self.gate:
            go = self.gate.poll()
            if go != getattr(self, 'was_go', False):
                self.was_go = go
                self.get_logger().info('출발' if go else '정지')
            if not go:
                self.pub.publish(MotionCommand())           # 정지 상태: 속도·조향 0만 보냄
                # [고침 2026-12-15 코드 검토] 추정 모델도 0 명령으로 진행(안 하면 멈추기 직전 속도가 남아 재출발 때 기억 위치·PWM이 어긋남)
                self.ctrl.advance(0, 0)
                if self.seen is not None:
                    self.mem.update(self.seen, *self.ctrl.odometry(), self.get_clock().now().nanoseconds * 1e-9)
                return
        if self.seen is None:
            return                                          # 첫 인지 전에는 명령을 안 보낸다(차는 서 있음)
        ds, dyaw = self.ctrl.odometry()
        p = self.mem.update(self.seen, ds, dyaw, self.get_clock().now().nanoseconds * 1e-9)
        self.mem_pub.publish(Float32MultiArray(data=array.array('f', np.float32(p.to_array()).tobytes())))   # [바꿈 2026-12-15 속도] .tolist()보다 빠름
        src, v = features(dict(perception=p, last=self.last, v_cmd=float(self.last.v_target), steer=self.ctrl.est.state.steer,
                               bev=self.mem.bev_src()))
        if self.grid_path:
            # [고침 2026-12-15 코드 검토] 2초마다 목록 전체를 다시 쓰면 시험이 길수록 판단 주기가 밀림 → 새 항목만 이어 씀(읽을 때 pickle.load를 끝까지 반복)
            self.grid_rec.append((self.get_clock().now().nanoseconds * 1e-9, src, v))
            if len(self.grid_rec) >= 20:
                with open(self.grid_path, 'ab') as f:
                    pickle.dump(self.grid_rec, f)
                with open(self.grid_path + '.frames', 'ab') as f:
                    pickle.dump(self.frame_rec, f)
                self.grid_rec, self.frame_rec = [], []
        self.last = decide_step(self.net, src, v)
        self.dec_pub.publish(Float32MultiArray(data=array.array('f', np.float32(self.last.to_array()).tobytes())))
        steer, pwm = self.ctrl(self.last)
        m = MotionCommand()
        m.steering, m.left_speed, m.right_speed = steer, pwm, pwm
        self.pub.publish(m)
        if self.rec_path:
            self.rec.append(np.r_[self.get_clock().now().nanoseconds * 1e-9, p.to_array(), self.last.to_array(), steer, pwm])
            if len(self.rec) % 20 == 0:
                np.save(self.rec_path, np.array(self.rec, np.float32))


def main():
    rclpy.init(args=sys.argv)
    node = DecisionNode(sys.argv[1])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(MotionCommand())                   # 끝날 때 정지
        if node.gate:
            node.gate.close()


if __name__ == '__main__':
    main()
