"""Gazebo 심판 시험: 2D 정답 운전사 주행을 /ego_pose 메시지처럼 넣어 1바퀴 완주로 판정되는지,
차를 바깥 실선 밖으로 옮기면 off_road가 되는지 본다(Gazebo 없이)."""
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')


def feed(node, states):
    from nav_msgs.msg import Odometry
    for i, st in enumerate(states):
        m = Odometry()
        t = 100.0 + i * 0.1
        m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
        m.pose.pose.position.x, m.pose.pose.position.y = float(st.x), float(st.y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = float(np.sin(st.yaw / 2)), float(np.cos(st.yaw / 2))
        m.twist.twist.linear.x = float(st.v)
        node.cb(m)
        if node.judge and node.judge.result:
            return node.judge.result


def test_gz_judge(tmp_path):
    from common.interfaces import VehicleState
    from mission1.env import Mission1Env
    from mission1.expert import expert
    from mission1.gz_judge import GzJudge, gazebo_track
    env = Mission1Env()
    env.reset(0, gazebo_track(), noise=False)
    states = []
    while not env.judge.result and env.judge.t < 200:
        env.step(expert(env.vehicle.state, env.track, env.judge.next_stop()))
        s = env.vehicle.state
        states.append(VehicleState(s.x, s.y, s.yaw, s.v))
    assert env.judge.result == 'finish'
    rclpy.init()
    try:
        assert feed(GzJudge(str(tmp_path / 'a.csv'), 1, 600), states) == 'finish'
        # 출발 뒤 차를 왼쪽으로 1m 옮김(바깥 실선 밖) → 실선 이탈
        moved = states[:30] + [VehicleState(s.x - np.sin(s.yaw), s.y + np.cos(s.yaw), s.yaw, s.v) for s in states[30:40]]
        assert feed(GzJudge(str(tmp_path / 'b.csv'), 1, 600), moved) == 'off_road'
    finally:
        rclpy.shutdown()
