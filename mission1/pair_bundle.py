"""전·후방 짝 촬영 폴더들(m1_shots_pair_*)을 학습 묶음 하나로 합친다(2026-12-14). 사진은 복사하지 않고 경로만(../폴더/img/...).
사용: python3 mission1/pair_bundle.py <묶음 폴더> <촬영 폴더 글롭>...
학습: 전방 train.py <묶음> ...(평가는 장면 번호순 5개마다 하나, 기본 규칙), 후방 rear_net.py train <pt> <에폭> <묶음>"""
import glob, json, os, sys
out = os.path.expanduser(sys.argv[1]); os.makedirs(out, exist_ok=True)
rows, scenes = [], {}
for f in sorted({f for g in sys.argv[2:] for f in glob.glob(os.path.join(os.path.expanduser(g), 'samples.jsonl'))}):
    d = os.path.dirname(f); rel = os.path.relpath(d, out)
    for s in map(json.loads, open(os.path.join(d, 'scenes.jsonl'))):
        assert s['seed'] not in scenes or scenes[s['seed']] == s, f'장면 번호 겹침 {s["seed"]}'
        scenes[s['seed']] = s
    for r in map(json.loads, open(f)):
        if os.path.exists(os.path.join(d, r['img'])) and os.path.exists(os.path.join(d, r.get('rear', r['img']))):
            rows.append(dict(r, img=f'{rel}/{r["img"]}', **({'rear': f'{rel}/{r["rear"]}'} if 'rear' in r else {})))
open(os.path.join(out, 'samples.jsonl'), 'w').writelines(json.dumps(r) + '\n' for r in rows)
open(os.path.join(out, 'scenes.jsonl'), 'w').writelines(json.dumps(s) + '\n' for s in scenes.values())
print(f'{out}: 사진 {len(rows)}장(후방 {sum("rear" in r for r in rows)}), 장면 {len(scenes)}개')
