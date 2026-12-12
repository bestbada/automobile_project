"""Gazebo에서 차가 트랙을 달리는 동안 인지부가 지금 무엇을 인지하는지 정답과 비교해 실시간으로 보여준다.
사용(저장소 루트, ROS 환경): timeout 3600 python3 -m mission1.live_perception <인지 .pt> [첫 장면 시드=300] [월드=track_real_noon]
- Gazebo 3D 창(gzclient)과 비교 창(위 왼쪽 인지, 위 오른쪽 인지·정답 비교표, 아래 정답·장애물 격자)이 뜬다.
- 주행은 2D 시뮬의 정답 운전사가 하고, 그 위치를 매 순간 Gazebo 차에 옮긴다(장애물·신호 위치를 정확히 알아 정답을 계산하려고).
  인지는 위치·장면에만 좌우되므로 비교 결과는 Gazebo 물리로 달릴 때와 같다.
- 한 장면을 다 돌면 다음 시드 장면으로 바뀐다. .pt 파일이 새로 저장되면(학습 중) 다음 화면부터 새 그물을 쓴다.
- --drive=<판단 .pt>: 정답 운전사 대신 판단 그물이 운전한다. 판단 그물 입력의 인지 부분은 인지 그물 출력으로 바꾸고
  (rear_lane만 2D 값, 후방 카메라 노드 몫), 0.2초마다 새로 찍고 그 사이는 마지막 인지를 쓴다. 인지+판단 연결 시험(2026-12-12)
- 비교 창을 닫거나 timeout으로 끝나면 Gazebo도 끈다. 다른 Gazebo가 켜져 있으면 시작하지 않는다."""
import os
import signal
import subprocess
import sys
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import rclpy
import torch
from gazebo_msgs.srv import DeleteEntity

from common.interfaces import PATH_X, STOP, DecisionOutput
from maps.track import StopLine
from mission1.capture import PKG, Capture, set_sun, start_gazebo, us_no_floor
from mission1.env import Mission1Env
from mission1.decide import Net, features, to_decision
from mission1.expert import expert
from mission1.model import prep, to_output
from mission1.labels import brighten
from mission1.labels import label
from mission1.scene import make_scene, scene_sdf, scene_track
from mission1.view_perception import load_net, predict, render, setup_fig

EVERY = 2          # 2D 시뮬 몇 걸음(0.1초)마다 Gazebo 화면을 찍어 비교할지


# ■ 역할: 장면 트랙에 신호 색을 넣는다(scene_track은 신호 상태를 비워 두어, 그대로면 정답 운전사가 빨간불에도 안 선다).
def with_lights(tr, scene):
    tr.stops = [StopLine(t.s, t.kind, t.zone_len, t.crosswalk_len,
                         () if st['state'] == 'none' else ('green' if st['state'] == 'green' else 'red',), 3.0)
                for t, st in zip(tr.stops, scene['stops'])]
    return tr


def main():
    drive = next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--drive=')), None)
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    dnet = None
    if drive:
        sd = torch.load(drive, map_location='cpu')
        dnet = Net(sd['mlp.0.weight'].shape[1] - 512)
        dnet.load_state_dict(sd)
        dnet.eval()
    pt = a[0]
    seed = int(a[1]) if len(a) > 1 else 300
    world = a[2] if len(a) > 2 else 'track_real_noon'
    if subprocess.run(['pgrep', '-x', 'gzserver'], capture_output=True).returncode == 0:
        sys.exit('이미 Gazebo가 켜져 있음: 먼저 끄세요(동시에 두 개 실행 금지)')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('중단됨'))      # timeout으로 꺼져도 아래 finally에서 Gazebo를 끈다
    log = tempfile.NamedTemporaryFile('w', prefix='live_gazebo_', suffix='.log', delete=False)
    print('Gazebo 로그:', log.name, flush=True)
    gz, tmp = start_gazebo(world, log)
    gui = None
    try:
        rclpy.init()
        node = Capture()
        node.add('ego_vehicle', us_no_floor(open(os.path.join(PKG, 'models/cle53/model.sdf')).read()))
        gui = subprocess.Popen(['gzclient'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        stamp, net = None, None
        fig, ax = setup_fig()
        plt.show(block=False)
        while plt.fignum_exists(fig.number):
            scene, rng = make_scene(seed), np.random.default_rng([seed, 11])
            node.add(f'scene_{seed}', scene_sdf(scene, f'scene_{seed}'))
            set_sun(rng)
            tr_label = scene_track(scene)
            env = Mission1Env()
            obs, _ = env.reset(0, with_lights(scene_track(scene), scene), noise=False)
            k, seen = 0, None
            while plt.fignum_exists(fig.number) and not env.judge.result:
                if dnet is None:
                    env.step(expert(env.vehicle.state, env.track, env.judge.next_stop()))
                elif seen is not None:
                    seen.rear_lane = obs['perception'].rear_lane
                    g, v = features(dict(obs, perception=seen))
                    with torch.no_grad():
                        obs = env.step(to_decision(dnet(torch.tensor(g[None]), torch.tensor(v[None]))[0].numpy()))[0]
                else:
                    obs = env.step(DecisionOutput(np.zeros(len(PATH_X), np.float32), 0.0, STOP))[0]   # 첫 인지 전에는 제자리
                k += 1
                if k % EVERY:
                    continue
                if gz.poll() is not None:
                    raise RuntimeError(f'Gazebo가 꺼짐: {log.name} 확인')
                if os.path.exists(pt) and os.path.getmtime(pt) != stamp:      # 학습이 새 그물을 저장했으면 바꾼다
                    try:
                        net, stamp = load_net(pt, dev), os.path.getmtime(pt)
                    except (RuntimeError, EOFError):
                        pass                                  # 저장 도중이면 다음 화면에서 다시 읽는다
                img, pose, scan, us = node.shoot(env.vehicle.state)
                if dnet is not None and net is not None:
                    f = lambda x: torch.tensor([x], dtype=torch.float32, device=dev)
                    with torch.no_grad():
                        seen = to_output(net(prep(brighten(img))[None].to(dev), f(scan), f(us)))
                if net is None:
                    ax[0, 1].clear()
                    ax[0, 1].axis('off')
                    ax[0, 1].set_title(f'그물 저장 대기 중: {pt}\n(학습이 첫 저장을 하면 비교가 시작됩니다)   주행 {env.judge.t:.1f}초')
                    plt.pause(0.001)
                    continue
                render(ax, img, scene, pose, label(scene, pose, tr_label), predict(net, dev, img, scan, us),
                       f'인지 vs 정답 (Gazebo 실시간)   장면 {seed}   주행 {env.judge.t:.1f}초\n'
                       f'그물 {os.path.basename(pt)} 저장 {time.strftime("%H:%M:%S", time.localtime(stamp))}')
                plt.pause(0.001)
            print(f'장면 {seed}: {env.judge.result} {env.judge.t:.1f}초{" (판단 그물 운전)" if dnet else ""}', flush=True)
            node.call(node.delete, DeleteEntity.Request(name=f'scene_{seed}'), '장면 삭제')
            seed += 1
    finally:
        for p in (gui, gz):
            if p is not None:
                os.killpg(p.pid, signal.SIGKILL)
        os.unlink(tmp)


if __name__ == '__main__':
    main()
