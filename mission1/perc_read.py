"""실차 측정용(2026-12-30): 인지 노드가 낸 값을 1초마다 숫자로 보여 준다. 모터는 안 건드린다.
  python3 -m mission1.perc_read      (ROS 환경, 저장소 루트. mission1/run_real.sh 를 --go 없이 켜 둔 채 다른 터미널에서)
줄자로 잰 거리와 비교할 값: 정지선(앞 범퍼 끝부터), 장애물(차 폭 안에서 앞 범퍼 끝부터 가장 가까운 칸), 후방(차로 가운데에서 벗어난 거리·방향)"""
import numpy as np

from common.config import CFG
from common.interfaces import CELL, GRID_X, GRID_Y, GREEN, RED, PerceptionOutput


# ■ 역할: 최근 1초의 인지 출력들 → 한 줄 글
def line(outs):
    stop = [p.stopline_dist * 100 for p in outs if p.stopline_exists]
    light = [{RED: '빨강', GREEN: '초록'}.get(int(p.light_state), '없음') for p in outs]
    front, half = CFG['vehicle']['front'], CFG['vehicle']['width'] / 2
    obs = []
    for p in outs:
        i, j = np.nonzero(p.occ_grid > .5)
        x, y = GRID_X[0] + (i + .5) * CELL, GRID_Y[0] + (j + .5) * CELL
        k = (np.abs(y) <= half) & (x > front)
        if k.any():
            obs.append((x[k].min() - front) * 100)
    rear = [p.rear_lane for p in outs if p.rear_lane[0] > .5]
    near = lambda v: f'{np.median(v):.0f}cm({min(v):.0f}~{max(v):.0f}, {len(v)}/{len(outs)}장)' if v else '없음'
    back = f'{np.median([r[1] for r in rear]) * 100:+.0f}cm {np.degrees(np.median([r[2] for r in rear])):+.1f}도' if rear else '없음'
    return f'{len(outs)}장 | 정지선 {near(stop)} | 앞 장애물 {near(obs)} | 신호 {max(set(light), key=light.count)} | 후방 {back}'


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from std_msgs.msg import Float32MultiArray
    rclpy.init()
    node, got = rclpy.create_node('mission1_perc_read'), []
    node.create_subscription(Float32MultiArray, 'mission1/perception', lambda m: got.append(PerceptionOutput.from_array(np.array(m.data))), 10)

    def show():
        print(line(got) if got else '인지 값이 안 들어옴', flush=True)
        got.clear()
    node.create_timer(1.0, show)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
