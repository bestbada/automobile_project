"""Gazebo 시험에서 인지가 틀린 사진들을 '주변 촬영 목록' 파일 하나로 묶는다(사용자 2026-12-13: 촬영은 다른 노트북에서).
사용: python3 -m mission1.spots_export <출력.jsonl> <gz_failures 폴더> ...
줄마다 {scene: 장면 기록(배치·신호·장애물·사람·해·월드), pose: 틀린 사진의 차 위치, img: 원래 사진 이름}. 사진·라이다는 안 넣어 작다.
노트북: bash mission1/shoot_spots.sh <목록.jsonl> <첫 시드> [장당 촬영 수]"""
import json
import os
import sys

out, folders = sys.argv[1], sys.argv[2:]
rows = []
for f in folders:
    sc = {json.loads(l)['seed']: json.loads(l) for l in open(os.path.join(f, 'scenes.jsonl'))}
    for l in open(os.path.join(f, 'samples.jsonl')):
        r = json.loads(l)
        rows.append(dict(scene=sc[r['scene']], pose=r['pose'], img=r['img'], why=r.get('why')))
open(out, 'w').writelines(json.dumps(r) + '\n' for r in rows)
print(out, len(rows), '장면,', '월드별', {w: sum(r['scene']['world'] == w for r in rows) for w in sorted({r['scene']['world'] for r in rows})})
