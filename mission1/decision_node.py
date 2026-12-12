"""미션 1 판단 노드(ROS2): mission1/perception → 기억(memory.py) → 판단 그물 → 제어기 → topic_control_signal(MotionCommand).
0.1초(시뮬 시간, 2D 학습의 dt)마다 한 번 판단한다. 이동량은 엔코더 없이 제어기가 명령으로 추정한 값(대회와 같음).
기억을 더한 인지는 mission1/perception_mem 으로도 내보낸다(원인 확인용).
사용(ROS 환경, 저장소 루트): python3 -m mission1.decision_node <판단 .pt> --ros-args -p use_sim_time:=true"""
import os
import sys

import numpy as np

import rclpy
import torch
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from common.config import CFG
from common.controller import Controller
from common.interfaces import DecisionOutput, PerceptionOutput
from common.vehicle import base_params
from interfaces_pkg.msg import MotionCommand
from mission1.decide import Net, features, to_decision
from mission1.memory import Memory


class DecisionNode(Node):
    def __init__(self, pt):
        super().__init__('mission1_decision')
        sd = torch.load(pt, map_location='cpu')
        self.net = Net(sd['mlp.0.weight'].shape[1] - 512)
        self.net.load_state_dict(sd)
        self.net.eval()
        self.ctrl = Controller(CFG['vehicle'], CFG['controller'], base_params(False), CFG['dt'])   # env.py와 같은 기본값
        self.mem, self.last, self.seen = Memory(), DecisionOutput(), None
        self.create_subscription(Float32MultiArray, 'mission1/perception',
                                 lambda m: setattr(self, 'seen', PerceptionOutput.from_array(m.data)), 1)
        self.pub = self.create_publisher(MotionCommand, 'topic_control_signal', 1)
        self.mem_pub = self.create_publisher(Float32MultiArray, 'mission1/perception_mem', 1)
        self.create_timer(CFG['dt'], self.tick)
        self.rec, self.rec_path = [], os.environ.get('NETS_LOG')   # 원인 확인용: (시각, 기억 더한 인지, 판단, 조향, PWM)를 npy로

    def tick(self):
        if self.seen is None:
            return                                          # 첫 인지 전에는 명령을 안 보낸다(차는 서 있음)
        ds, dyaw = self.ctrl.odometry()
        p = self.mem.update(self.seen, ds, dyaw, self.get_clock().now().nanoseconds * 1e-9)
        self.mem_pub.publish(Float32MultiArray(data=p.to_array().tolist()))
        g, v = features(dict(perception=p, last=self.last, v_cmd=float(self.last.v_target), steer=self.ctrl.est.state.steer))
        with torch.no_grad():
            self.last = to_decision(self.net(torch.tensor(g[None]), torch.tensor(v[None]))[0].numpy())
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


if __name__ == '__main__':
    main()
