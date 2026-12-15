"""Gazebo 합친 시험에서 신호등을 빨강 → 초록으로 바꾼다(2026-12-13 사용자: 빨간불에 차가 서고 5초 뒤 초록불).
사용: run_nets.sh가 RED_THEN_GREEN=<초> 일 때 띄운다(LIGHT=red와 같이). 직접: python3 -m mission1.light_switch <OUT 폴더> <초>
- 궤적 기록 $OUT/nets.csv(gz_judge가 씀)의 속도 v로 판단: 한 번 0.2m/s 넘게 달린 뒤, 0.02m/s 아래가 <초> 동안 이어지면 바꾼다.
- 바꾸는 법: 시험 월드의 신호등 모델(test_light)을 지우고 같은 자리·같은 크기의 초록 신호등을 만든다(scene.test_world와 같은 값).
- WORLD_1X=1이면 켜진 등 색도 run_nets.sh와 같게 키운다(색이 안 바뀌게 가장 큰 값이 1이 될 때까지). 한 번 바꾸면 끝난다."""
import os
import re
import sys
import time

import numpy as np
import rclpy
from gazebo_msgs.srv import DeleteEntity

from mission1.capture import Capture
from mission1.scene import _gantry

K = 0.35   # 월드 조명 배율(run_nets.sh의 WORLD_1X와 같음)


def green_sdf():
    t = dict(x=-1.85, y=6.07, z=0.85, yaw=np.pi, flip=False, state='green', size=2.14)   # scene.test_world와 같은 값
    if os.environ.get('HARD_SPEC'):                     # [추가 2026-12-14] 어려운 맵 구간: 명세의 신호등 자리(mission1/gz_hard.py)
        import json
        t = dict(json.load(open(os.environ['HARD_SPEC']))['light'], state='green')
    xml = f'<sdf version="1.6"><model name="test_light_green"><static>true</static>{_gantry(0, t)}</model></sdf>'
    if os.environ.get('WORLD_1X', '0') == '1':
        def up(m):
            v = [float(x) for x in m.group(2).split()]
            k = min(1 / K, 1 / max(v[:3]))
            return m.group(1) + ' '.join(f'{min(x * k, 1.0):.4g}' for x in v[:3]) + f' {v[3]:g}' + m.group(3)
        xml = re.sub(r'(<emissive>)([^<]*)(</emissive>)', up, xml)
    return xml


def stopped_for(csv, hold):
    """궤적 기록에서 '달린 뒤 hold초 동안 멈춤'이면 True"""
    try:
        a = np.loadtxt(csv, delimiter=',', skiprows=1, ndmin=2)
    except (OSError, ValueError, StopIteration):   # 아직 빈 파일(머리줄도 없음)
        return False
    if len(a) < 2 or not (a[:, 4] > 0.2).any():
        return False
    t, v = a[:, 0], a[:, 4]
    moving = np.nonzero(v >= 0.15)[0]   # 판단부가 빨간불에서 몇 mm 꿈틀대도(0.1m/s 아래) 멈춤 시계를 다시 세지 않게
    last_move = t[moving[-1]] if len(moving) else t[0]
    return t[-1] - last_move >= hold


def main():
    out, hold = sys.argv[1], float(sys.argv[2])
    rclpy.init()
    node = Capture()
    while not stopped_for(os.path.join(out, 'nets.csv'), hold):
        time.sleep(0.2)
    node.call(node.delete, DeleteEntity.Request(name='test_light'), '빨강 신호등 삭제')
    node.add('test_light_green', green_sdf())
    node.wait(lambda: 'pose' in node.last, '위치')
    with open(os.path.join(out, 'light_switch.json'), 'w') as f:   # 바뀐 시뮬 시각(사진 기록 t와 같은 시계): gz_failures가 장면을 나눌 때 씀
        f.write(f'{{"t": {node.stamp("pose"):.3f}}}')
    print(f'{time.strftime("%H:%M:%S")} 차가 {hold:g}초 멈춰 있어 초록불로 바꿈', flush=True)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
