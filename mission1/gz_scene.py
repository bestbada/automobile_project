"""Gazebo 합친 시험용 장애물·사람·기둥 배치(2026-12-13 사용자: 공식 배치 A·B 둘 다, 감독관과 기둥·사람도).
사용: run_nets.sh가 OBST=A 또는 OBST=B 일 때 부른다. 직접: python3 -m mission1.gz_scene <A|B> [시드=0] > 모델.sdf
- 장애물: 규정집 공식 배치(maps.trackgen.official_track) 그대로, 모양·높이·색은 학습 사진과 같은 장면 SDF(scene.scene_sdf).
- 사람·기둥: 학습 사진과 같은 규칙(scene.add_people): 관객 6~12명(절반은 실선 바로 밖), 오른쪽 감독관 2~4명(정지선·장애물 앞),
  실선 밖 기둥 2~5개. 시드를 고정해 같은 배치가 다시 나온다. 모두 차선 밖이라 심판(gz_judge)은 장애물 3개만 본다.
- 신호등은 넣지 않는다(시험 월드 신호등은 scene.test_world가 따로 놓음). 정지선은 바닥 그림에 이미 있다."""
import sys

import numpy as np

from maps.trackgen import official_track
from mission1.scene import add_people, scene_sdf, scene_track


def official_scene(layout, seed=0):
    tr = official_track(layout)
    rng = np.random.default_rng([seed, 13])
    scene = dict(seed=f'gz_{layout}', stops=[dict(s=t.s, state='none', painted=True, zone_len=t.zone_len, crosswalk_len=t.crosswalk_len)
                                              for t in tr.stops],
                 obstacles=[dict(s=o.s, lane=o.lane, kind=o.kind, poly=o.poly.tolist(), height=float(rng.uniform(.30, .50)),
                                 color=rng.uniform(.03, .9, 3).tolist(), mesh=True) for o in tr.obstacles])   # 공식 장애물 = 우리 차 크기(track.yaml) → 우리 차 껍데기 모양
    return add_people(scene, scene_track(scene), rng)


def model_xml(layout, seed=0):
    """월드 파일 </world> 앞에 넣을 <model> 글자(<sdf> 껍데기 없이)"""
    s = scene_sdf(official_scene(layout, seed), f'gz_obstacles_{layout}')
    return s[s.index('<model'):s.rindex('</model>') + len('</model>')]


if __name__ == '__main__':
    sys.stdout.write(model_xml(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0))
