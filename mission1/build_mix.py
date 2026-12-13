# 인지 학습 묶음 만들기(사용자 2026-12-13): 실패 사진 ×k + 트러스 n장(all이면 전부) + 평소(mix5 학습분) m장(all이면 전부). 평가는 늘 같은 val(평소 검증 2,461 + 트러스 검증 288)
# 사용: python3 build_mix.py <묶음 이름> <트러스 수|all> <평소 수|all> <실패 배수> <실패 폴더:장면번호 더할 값> ...
import json, os, random, glob, sys
D = os.path.expanduser('~/cle53_data')
name, n_truss, n_mix, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
fails = [a.split(':') for a in sys.argv[5:]]
OUT = f'{D}/{name}'; os.makedirs(OUT, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p)]
rel = lambda folder, r: dict(r, img=os.path.relpath(os.path.join(D, folder, r['img']), OUT))
rng = random.Random(0)
mix = rd(f'{D}/m1_shots_mix5/samples.jsonl'); seeds = sorted({r['scene'] for r in mix}); val = set(seeds[4::5])
mix_tr = [rel('m1_shots_mix5', r) for r in mix if r['scene'] not in val]; mix_va = [rel('m1_shots_mix5', r) for r in mix if r['scene'] in val]
scenes = {s['seed']: s for s in rd(f'{D}/m1_shots_mix5/scenes.jsonl')}
tr_tr, tr_va = [], []
for f in sorted(glob.glob(f'{D}/m1_shots_light_10000_*/samples.jsonl')):      # build_hard1.py와 같은 나누기(같은 난수) → 트러스 검증 288장이 같다
    folder = os.path.basename(os.path.dirname(f)); rows = rd(f)
    for s in rd(f.replace('samples', 'scenes')):
        scenes[s['seed']] = s
    sc = sorted({r['scene'] for r in rows}); rng.shuffle(sc); hold = set(sc[:2])
    pool = [rel(folder, r) for r in rows if r['scene'] not in hold]
    pick = rng.sample(pool, 22)                                       # 'all'이어도 뽑아 난수 순서를 같게(트러스 검증이 hard1과 같도록)
    tr_tr += pool if n_truss == 'all' else pick
    tr_va += rng.sample([rel(folder, r) for r in rows if r['scene'] in hold], 9)
if n_truss != 'all':
    tr_tr = tr_tr[:int(n_truss)]
tr_va = tr_va[:300]
fail = []
for folder, off in fails:
    off = int(off)
    for s in rd(f'{D}/{folder}/scenes.jsonl'):
        scenes[s['seed'] + off] = dict(s, seed=s['seed'] + off)
    fail += [rel(folder, dict(r, scene=r['scene'] + off)) for r in rd(f'{D}/{folder}/samples.jsonl')]
fail = [{kk: v for kk, v in r.items() if kk not in ('why', 'pred', 't', 't_pose', 'sat')} for r in fail]
extra = []                                                            # [추가 2026-12-14] EXTRA='폴더글롭 ...': ×1로 더하는 새 촬영(역광·주변, 사용자: 주변 ×1)
for g in os.environ.get('EXTRA', '').split():
    for f in sorted(glob.glob(f'{D}/{g}/samples.jsonl')):
        folder = os.path.basename(os.path.dirname(f))
        for s in rd(f.replace('samples', 'scenes')):
            scenes[s['seed']] = s
        extra += [{kk: v for kk, v in rel(folder, r).items() if kk not in ('why', 'pred', 't', 't_pose', 'sat')} for r in rd(f)]
train = fail * k + extra + tr_tr + (mix_tr if n_mix == 'all' else rng.sample(mix_tr, int(n_mix)))
assert all(r['scene'] in scenes for r in train + mix_va + tr_va)
assert all(os.path.exists(os.path.join(OUT, r['img'])) for r in train + mix_va + tr_va)
w = lambda fn, rows: open(f'{OUT}/{fn}', 'w').writelines(json.dumps(r) + '\n' for r in rows)
w('samples.jsonl', train); w('val.jsonl', mix_va + tr_va)
open(f'{OUT}/scenes.jsonl', 'w').writelines(json.dumps(s) + '\n' for s in scenes.values())
print(f'{name}: 학습 {len(train)}장(실패 {len(fail)}×{k}, 새 촬영 {len(extra)}, 트러스 {len(tr_tr)}, 평소 {n_mix}), 평가 {len(mix_va)}+{len(tr_va)}장, 장면 {len(scenes)}개')
