# 시뮬 사진(변형 없음, brighten) 300장에 run_real.py와 같은 재현·정밀 측정(비교 기준). 실차 4:3과 같게 좌우 128px을 검게
# 사용(저장소 루트, ROS 환경): python3 docs/mission1/추적/인지_실차영상/sim_base.py <인지 .pt>
import json, sys, os, importlib.util, cv2, numpy as np, torch
sys.path.insert(0, os.getcwd())
spec = importlib.util.spec_from_file_location('rr', 'docs/mission1/추적/인지_실차영상/run_real.py'); rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
from mission1.labels import brighten
from mission1.model import prep
from mission1.view_perception import load_net
src = os.path.expanduser('~/cle53_data/m1_shots_mix5')
rows = [json.loads(l) for l in open(f'{src}/samples.jsonl')]
rng = np.random.default_rng(3); pick = [rows[i] for i in rng.choice(len(rows), 300, replace=False)]
net = load_net(sys.argv[1], 'cuda'); f = lambda v: torch.tensor(v[None], dtype=torch.float32, device='cuda')
wh = wn = th = tn = 0
for r in pick:
    img = brighten(cv2.imread(f"{src}/{r['img']}")); img[:, :rr.PAD] = 0; img[:, -rr.PAD:] = 0
    with torch.no_grad():
        raw = net(prep(img)[None].cuda(), f(np.float32(r['scan'])), f(np.float32(r['us'])))
    p = raw['bev'][0].float().sigmoid().cpu().numpy()
    a, b = rr.on_white(p, img); wh += a; wn += b
    a, b = rr.recall(p, img); th += a; tn += b
print('시뮬 선 칸이 흰색 위', round(wh / wn, 3), ' 흰 칸 재현', round(th / tn, 3))
