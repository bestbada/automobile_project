"""Gazebo 합친 시험에서 저장한 사진(perception_node의 SAVE_DIR) 중 인지가 틀린 사진만 골라 학습 사진 폴더로 만든다(2026-12-13 사용자).
사용(저장소 루트, ROS 환경): python3 -m mission1.gz_failures <인지 .pt> <결과 폴더> <시험 폴더 OUT>...
- 시험 폴더마다 run_nets.sh가 남긴 config.json(월드·장애물·신호·조명)과 light_switch.json(초록으로 바뀐 시각)으로 장면(scenes.jsonl)을 만든다.
  장면 번호: 시험 폴더 순서 k → 빨강(또는 고정 신호) 900000 + 2k, 초록으로 바뀐 뒤 900001 + 2k.
- 정답은 학습과 같은 labels.label / bev_label, 채점도 train.evaluate와 같은 계산을 사진 한 장씩 한다(변형 없음, 밝기 보정 brighten).
  시험에서 그물이 본 입력과 조금 다를 수 있다: BRIGHTEN=0 시험도 여기서는 보정한다(1배·자동노출 사진은 평균 밝기가 이미 110 근처라 거의 그대로).
- 실패 기준(초안, Claude 2026-12-13, 위치 허용은 학습 평가보다 넓게: 장애물·선 칸 ±2칸, 차선 5cm. 아래 near 주석): 신호 틀림 / 정지선 있음 틀림 / 정지선 거리 10cm 넘게 틀림 / 차선 점 5cm 안 80% 미만(점 5개 이상) /
  앞쪽 장애물 칸 재현 80% 미만(정답 20칸 이상) / 선 칸(실선·점선·정지선) 재현 80% 미만(정답 30칸 이상)
- 결과 폴더: img/(실패 사진), samples.jsonl(학습 형식 + 실패 이유 why), scenes.jsonl, summary.json(시험별·이유별 수)"""
import json
import os
import re
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from maps.trackgen import official_track
from mission1.gpu_aug import finish
from mission1.bev import BEV_CELL, BEV_SHAPE
from mission1.gz_scene import official_scene
from mission1.model import sensor_grid
from mission1.train import Shots
from mission1.view_perception import load_net

PKG_WORLDS = 'install/simulation_pkg/share/simulation_pkg/worlds'
LIGHT = dict(x=-1.85, y=6.07, z=0.85, yaw=float(np.pi), flip=False, size=2.14)   # scene.test_world와 같은 값


def world_sun(world, cfg):
    """월드 파일의 sun_light 세기·방향(SUN_DIR이 있으면 그 방향). 학습 장면 기록의 sun과 같은 모양"""
    xml = open(os.path.join(PKG_WORLDS, world)).read()
    blk = re.search(r'<light name="sun_light".*?</light>', xml, re.S).group(0)
    dif = [float(v) for v in re.search(r'<diffuse>([^<]*)</diffuse>', blk).group(1).split()[:3]]
    d = cfg.get('SUN_DIR') or re.search(r'<direction>([^<]*)</direction>', blk).group(1)
    return dict(direction=[float(v) for v in d.split()], diffuse=dif)


def fix_poses(out, rows):
    """사진 시각(t)의 차 위치로 고친다. 인지 노드가 적은 pose는 마지막으로 받은 위치라 사진보다 평균 0.11초 늦다(1m/s면 11cm).
    심판 궤적(nets.csv, 30Hz, 시각은 출발 기준)과 저장된 위치를 맞춰 시계 차이를 구한 뒤 사진 시각으로 보간한다. 출발 전 사진은 그대로"""
    a = np.genfromtxt(os.path.join(out, 'nets.csv'), delimiter=',', skip_header=1, invalid_raise=False)
    a = a[np.isfinite(a).all(1)]
    if len(a) < 10:
        return rows
    off = []
    for r in rows:
        dist = np.hypot(a[:, 1] - r['pose'][0], a[:, 2] - r['pose'][1])
        i = int(dist.argmin())
        if dist[i] < .01 and a[i, 4] > .3:                     # 달리는 중이고 궤적 위 같은 점
            off.append(r['t_pose'] - a[i, 0])
    if not off:
        return rows
    off = float(np.median(off))
    yaw = np.unwrap(a[:, 3])
    for r in rows:
        tr = r['t'] - off
        if a[0, 0] <= tr <= a[-1, 0]:
            r['pose'] = [float(np.interp(tr, a[:, 0], a[:, 1])), float(np.interp(tr, a[:, 0], a[:, 2])),
                         float((np.interp(tr, a[:, 0], yaw) + np.pi) % (2 * np.pi) - np.pi)]
    return rows


def run_switch(out):
    p = os.path.join(out, 'light_switch.json')
    return json.load(open(p))['t'] if os.path.exists(p) else None


def run_scenes(out, k):
    """시험 폴더 하나 → (장면 목록, 사진 시각 → 장면 번호 함수)"""
    cfg = json.load(open(os.path.join(out, 'config.json')))
    obst = cfg.get('OBST')
    hard = cfg.get('HARD_SPEC') and json.load(open(cfg['HARD_SPEC']))
    if hard:
        sc = hard['scene']                    # [추가 2026-12-14] 어려운 맵 구간: 신호등 자리는 명세 값 그대로(아래 LIGHT로 덮지 않음)
    elif obst:
        sc = official_scene(obst, int(cfg.get('OBST_SEED') or 0))
    else:
        tr = official_track('A')
        sc = dict(stops=[dict(s=t.s, painted=True, zone_len=t.zone_len, crosswalk_len=t.crosswalk_len) for t in tr.stops], obstacles=[])
    world = cfg.get('WORLD', 'track_real_noon.world')
    base = dict(sc, lamp_v=3, world=world.replace('.world', ''), sun=world_sun(world, cfg))
    light = cfg.get('LIGHT', 'green')
    switch = None
    if cfg.get('RED_THEN_GREEN') and os.path.exists(os.path.join(out, 'light_switch.json')):
        switch = json.load(open(os.path.join(out, 'light_switch.json')))['t']
    scenes = []
    for phase, state in enumerate([light, 'green'] if switch is not None else [light]):
        s = json.loads(json.dumps(base))
        s['seed'] = 900000 + 2 * k + phase
        for i, st in enumerate(s['stops']):
            if not hard:
                st.update(LIGHT if i == 0 else dict(x=0.0, y=0.0, z=0.0, yaw=0.0, flip=False, size=1.0))
            st['state'] = (state if light != 'old' else 'none') if i == 0 else 'none'   # 첫 정지선 = 신호등 정지선(s 24.3)
        scenes.append(s)
    return scenes, lambda t: scenes[int(switch is not None and t >= switch)]['seed']


def main():
    pt, dst, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(os.path.join(dst, 'img'), exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = load_net(pt, dev)
    # 학습 평가(±1칸)보다 넓게 ±2칸(5cm): Gazebo에서는 라이다 한 바퀴·사진·위치 시각이 달라 달리는 중 몇 cm 어긋난다(실패가 아님)
    near = lambda a: F.max_pool2d(a[:, None], 5, 1, 2)[:, 0]
    nb = lambda a: F.max_pool2d(a, 5, 1, 2)
    summary, all_scenes, kept = {}, [], []
    for k, out in enumerate(runs):
        scenes, seed_at = run_scenes(out, k)
        rows = [json.loads(l) for l in open(os.path.join(out, 'shots', 'samples.jsonl'))]
        rows = fix_poses(out, rows)
        sw = run_switch(out)
        if sw is not None:                                     # 전환 앞뒤 사진은 신호 정답이 불확실(빨강을 지우고 초록을 올리는 사이)해서 뺀다
            rows = [r for r in rows if not sw - 1.5 < r['t'] < sw + .5]
        for r in rows:
            r['scene'] = seed_at(r['t'])
        tmp = os.path.join(out, 'shots')
        with open(os.path.join(tmp, 'scenes.jsonl'), 'w') as f:
            f.writelines(json.dumps(s) + '\n' for s in scenes)
        ds = Shots(tmp, rows, False)
        why = []
        with torch.no_grad():
            for b in DataLoader(ds, 16, num_workers=0):
                b = finish({kk: v.to(dev) for kk, v in b.items()}, noise=False)
                o = net(b['img'], b['scan'], b['us'])
                c = b['conf']
                m = b['lane_vis'] * c[:, 0, None, None]
                lane3 = (((o['lane_y'] - b['lane_y']).abs() < .05) * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
                light_bad = (o['light'].argmax(1) != b['light']) & (c[:, 2] > 0)
                ex_bad = ((o['stop'][:, 0] > 0) != (b['stop_exists'] > 0)) & (c[:, 1] > 0)
                d_bad = ((o['stop'][:, 1] - b['stop_dist']).abs() > .10) & (b['stop_exists'] > 0) & (o['stop'][:, 0] > 0) & (c[:, 1] > 0)
                # [바꿈 2026-12-13 사용자] 장애물: 판단부가 쓰는 격자 형식(bev 장애물 채널)으로, 볼 수 있는 칸만 센다.
                #   전에는 옛 5cm 격자로 가려진 칸(장애물 뒷면·차 옆)까지 세어, 놓친 칸의 95%가 라이다도 못 본 칸이었다(hard1 실패 146장)
                #   shortcut: '볼 수 있음' = 라이다가 맞은 칸 ±2칸. 라이다 높이(0.265m, 숙임 9°)보다 낮은 물체는 빠진다 → 그런 물체가 나오면 카메라 기준 추가
                lid = near(sensor_grid(b['scan'], b['us'], BEV_CELL, BEV_SHAPE)[:, 0])
                f = (b['bev'][:, 0] > .5).float() * lid * c[:, 3, None, None]
                f[:, :round(1.0 / BEV_CELL)] = 0                       # 뒷축 뒤(x<0) 빼기: 격자는 x -1m부터
                obs_rec = (f * near((o['bev'][:, 0] > 0).float())).sum((1, 2)) / f.sum((1, 2)).clamp(min=1)
                cm = c[:, [3, 0, 0, 0, 1], None, None]
                pb, gb = (o['bev'] > 0).float() * cm, (b['bev'] > .5).float() * cm
                lg = gb[:, 1:].sum((1, 2, 3))
                line_rec = (gb[:, 1:] * nb(pb[:, 1:])).sum((1, 2, 3)) / lg.clamp(min=1)
                for n in range(len(c)):
                    w = [name for name, bad in (('light', light_bad[n]), ('stop', ex_bad[n]), ('stop_dist', d_bad[n]),
                                                ('lane5cm', m[n].sum() >= 5 and lane3[n] < .8),
                                                ('obstacle', f[n].sum() >= 20 and obs_rec[n] < .8),
                                                ('line', lg[n] >= 30 and line_rec[n] < .8)) if bool(bad)]
                    why.append(w)
        name = os.path.basename(out.rstrip('/'))
        cnt = {}
        for r, w in zip(rows, why):
            for x in w:
                cnt[x] = cnt.get(x, 0) + 1
            if w:
                new = f'img/{name}_{os.path.basename(r["img"])}'
                shutil.copy(os.path.join(tmp, r['img']), os.path.join(dst, new))
                kept.append(dict(r, img=new, why=w))
        summary[name] = dict(photos=len(rows), failed=sum(bool(w) for w in why), why=cnt)
        all_scenes += scenes
        print(name, summary[name], flush=True)
    with open(os.path.join(dst, 'samples.jsonl'), 'w') as f:
        f.writelines(json.dumps({kk: v for kk, v in r.items() if kk != 'pred'}) + '\n' for r in kept)
    with open(os.path.join(dst, 'scenes.jsonl'), 'w') as f:
        f.writelines(json.dumps(s) + '\n' for s in all_scenes)
    json.dump(summary, open(os.path.join(dst, 'summary.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
