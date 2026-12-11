"""영상처리 차선 인식 노드(YOLO 미사용): camera/image_raw → 2차선 중심 곡선 → path_planning_result.
motion_planner_node가 그대로 쓰도록 경로를 lane_info_extractor ROI 픽셀 좌표로 바꿔 발행한다.
검출 실패 프레임은 직전 경로를 차량 이동(명령값 추정)만큼 옮긴 예측을 발행(최대 약 1.5초, LaneDetector.miss 15).
motion_planner는 경로가 안 오면 직전 경로를 차량 좌표 그대로 유지해서, 급커브에서 선이 시야 밖으로 나가면
조향이 한쪽에 고정돼 이탈했음(track_real 0.6바퀴 지점)."""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from interfaces_pkg.msg import PathPlanningResult, MotionCommand
from . import lane_cv as L
from .dash_odom import SIDE, DashOdom, beside, dash_ends, visible_mask
from .lane_cv import LaneDetector, IW, IH
from .rear_lane import TurnCheck, rear_lane

# 명령값 → 차량 이동 추정(검출기 예측용). 조향 cmd ±7 ↔ ±0.31rad(음수=좌), 속도는 PWM별 실측표(2026-12-11, vehicle_dynamics.yaml과 같은 값)
WHEELBASE, MAX_STEER, STEER_SIGN = 0.59, 0.31, -1
SPEED_TABLE = (0, 51, 102, 153, 204, 255), (0, 0.555, 0.98, 1.11, 1.20, 1.25)
# motion_planner_node.roi_to_vehicle의 역변환
CAM_X, BEV_FAR, BEV_NEAR, BEV_H, ROI_CUT, PX_PER_M, IMG_CX = 0.16, 2.5, 0.85, 576, 300, 410 / 0.866, 512


def vehicle_to_roi(fwd, left):
    return IMG_CX - left * PX_PER_M, (CAM_X + BEV_FAR - fwd) / (BEV_FAR - BEV_NEAR) * BEV_H - ROI_CUT


SEEN = visible_mask(L.MAP_U, L.MAP_V, IW, 500)      # 500행 아래는 라이다가 가림


class LaneCvNode(Node):
    def __init__(self):
        super().__init__('lane_cv_node')
        self.bridge = CvBridge(); self.det = LaneDetector()
        # speed_scale: 실제 속도 / 명령 환산 속도. 실차는 엔코더·IMU 측정으로 보정(시뮬 1.0)
        self.speed_scale = self.declare_parameter('speed_scale', 1.0).value
        self.cmd = MotionCommand(); self.last_t = None
        self.create_subscription(MotionCommand, 'topic_control_signal', lambda m: setattr(self, 'cmd', m), QoSProfile(depth=1))
        self.pub = self.create_publisher(PathPlanningResult, 'path_planning_result', QoSProfile(depth=1))
        # 밀린 옛 화면은 버리고 가장 새 화면만 쓴다
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, 'camera/image_raw', self.cb, newest)
        # 후방 카메라: 지나온 차선으로 차의 위치·방향과 회전을 확인(주행에는 아직 쓰지 않음)
        #   rear_lane 토픽 = [차로 중심에서 벗어난 거리 m(+왼쪽), 차로와 차의 방향 차이 rad(+왼쪽),
        #     약 3초 동안 실제로 돈 각도 - 명령한 각도 rad(+면 왼쪽으로 더 돎), 회전 비율(최근 20초 실제 ÷ 명령),
        #     거리 비율(점선으로 잰 실제 거리 ÷ 명령으로 추정한 거리)]. 모르는 값은 NaN
        self.turn = TurnCheck(); self.odom = DashOdom()
        self.dist = self.cmd_yaw = self.v_est = self.st_est = 0.0   # 명령으로 추정한 거리·회전·속도·조향각
        self.target = (0.0, 0.0)                                    # 직전 화면 때의 명령(지연만큼 늦게 적용)
        self.rear_pub = self.create_publisher(Float32MultiArray, 'rear_lane', QoSProfile(depth=1))
        self.create_subscription(Image, 'rear_camera/image_raw', self.rear_cb, newest)

    def cb(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.5); self.last_t = t
        pwm = (self.cmd.left_speed + self.cmd.right_speed) / 2
        v = math.copysign(float(np.interp(abs(pwm), *SPEED_TABLE)), pwm) * self.speed_scale
        delta = STEER_SIGN * self.cmd.steering / 7 * MAX_STEER
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        if img.shape[:2] != (IH, IW):   # BEV 변환은 시뮬 카메라(1024x576, model.sdf) 기준 → 다른 해상도면 결과가 틀림
            self.get_logger().error(f'카메라 해상도 {img.shape[1]}x{img.shape[0]} != {IW}x{IH}: lane_cv 카메라 상수 확인 필요',
                                    throttle_duration_sec=2.0)
            return
        ctr = self.det.detect(img, dx=v * dt, dyaw=v * math.tan(delta) / WHEELBASE * dt)
        ends = [] if ctr is None else self.front_ends(img, ctr)
        self.move(dt, delta, v, ends)
        if ctr is not None:
            self.turn.front(self.dist, ctr, self.cmd_yaw)
        if ctr is None:
            ctr = self.det.prev   # 검출 실패: 오도메트리로 옮긴 직전 경로(1.5초 넘으면 None)
        if ctr is None:
            return
        out = PathPlanningResult()
        # 먼 곳 → 가까운 곳 순서(기존 경로와 같은 방향)
        for fwd, left in ctr[::-1]:
            x, y = vehicle_to_roi(float(fwd), float(left))
            out.x_points.append(x); out.y_points.append(y)
        self.pub.publish(out)

    def front_ends(self, img, ctr):
        """앞 화면에서 중앙 점선(차로 중심에서 왼쪽 SIDE)의 끝 [(x, y, 종류)]"""
        out = []
        for r, c, k in dash_ends(L.line_mask(L.bev(img)), SEEN):
            x, y = L.X1 - r * L.RES, L.Y1 - c * L.RES
            if abs(beside(ctr, x, y) - SIDE) < 0.10:
                out.append((x, y, k))
        return out

    def move(self, dt, delta, v, ends):
        """명령대로라면 차가 얼마나 가고 돌았을지 누적한다. 값은 실측(vehicle_dynamics.yaml과 같음):
        조향 1.2rad/s, 속도 시정수 0.51s, 가속 1.43·감속 1.85m/s², 오른쪽 1.085배, 언더스티어 0.08"""
        goal, vt = self.target
        self.target = (delta, v)
        est = turn = 0.0
        for _ in range(round(dt / 0.01)):
            self.st_est += max(-0.012, min(0.012, goal - self.st_est))
            self.v_est += max(-0.0185, min(0.0143, (vt - self.v_est) * 0.01 / 0.51))
            est += self.v_est * 0.01
            turn += self.yaw_rate() * 0.01
        # 점선 끝으로 실제 거리를 재서 고친다. 같은 조향이면 돈 각도는 달린 거리에 비례하므로 회전도 같은 비율로 고친다
        d = self.odom.step(ends, est, turn * self.odom.gain)
        self.dist += d
        self.cmd_yaw += turn * d / est if est > 0 else 0.0

    def yaw_rate(self):
        d = self.st_est * (1.085 if self.st_est < 0 else 1.0)
        return self.v_est * math.tan(d) / WHEELBASE / (1 + 0.08 * self.v_est ** 2)

    def rear_cb(self, msg):
        r = rear_lane(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'))
        if r is None or self.last_t is None:
            return
        off, head, back = r
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        ahead = max(-0.3, min(0.3, t - self.last_t))      # 전방 화면은 지연돼 들어오므로 그 시각 차이만큼 더 간 것으로 본다
        k = self.odom.gain * ahead
        q = self.turn.rear(t, self.dist + self.v_est * k, head, back, self.cmd_yaw + self.yaw_rate() * k)
        self.rear_pub.publish(Float32MultiArray(data=[off, head, *(q or (math.nan, math.nan)), self.odom.gain]))


def main(args=None):
    rclpy.init(args=args)
    node = LaneCvNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
