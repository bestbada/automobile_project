# 판단 그물 Grad-CAM(2026-12-14 사용자): Gazebo 실제 격자 vs 같은 자세의 정답 격자에서, 2m 앞 경로 옆 위치(y[i2])를 만드는 근거
# (1) Grad-CAM: 마지막 합성곱 층(12×13) 활성 × 기울기 평균 → 격자 위 어디를 보고 판단했나(그림)
# (2) 채널별 기여(기울기×입력 합): 장애물·왼쪽 실선·점선·오른쪽 실선·정지선 각각이 2m 경로를 몇 cm 밀었나(숫자)
# 사용: python3 gradcam.py <Gazebo 결과 폴더> <판단 .pt> <그림.png>
import sys, os, json, pickle, numpy as np, torch, cv2
sys.path.insert(0, '/home/lee/automobile_project'); os.environ.update(OBST='A', LIGHT='red', RED_THEN_GREEN='5')
import mission1.judge as J
from mission1.gz_judge import gazebo_track
from mission1.fake_perception import FakePerception
from mission1.bev import CHANNELS, render
from mission1.decide import FEAT, Net
from common.interfaces import VehicleState, PATH_X
D, NET, PNG = sys.argv[1:4]
sd = torch.load(NET, map_location='cpu'); net = Net(sd['mlp.0.weight'].shape[1] - FEAT); net.load_state_dict(sd); net.eval()
rec = pickle.load(open(f'{D}/decision_grid.pkl', 'rb')); a = np.genfromtxt(f'{D}/nets.csv', delimiter=',', names=True)
r = json.loads(open(f'{D}/result.txt').read().split('\n')[0])
off = json.load(open(f'{D}/light_switch.json'))['t'] - [e[0] for e in r['events'] if e[1] == 'green'][0]
i2 = int(np.argmin(abs(PATH_X - 2.0)))
LAST = max(i for i, m in enumerate(net.cnn) if isinstance(m, torch.nn.Conv2d)) + 1   # 마지막 합성곱 뒤 ReLU


def explain(src, vec):
    x = torch.from_numpy(render(src)[None]).requires_grad_(True)
    acts = {}
    def hook(m, i, o):                                        # 출력은 그대로 두고 기울기만 남김
        o.retain_grad(); acts['a'] = o
    h = net.cnn[LAST].register_forward_hook(hook)
    y = net(x, torch.tensor(vec[None]))[0, i2]
    y.backward(); h.remove()
    A, G = acts['a'][0], acts['a'].grad[0]
    cam = torch.relu((G.mean((1, 2))[:, None, None] * A).sum(0)).detach().numpy()        # 경로를 +쪽(왼쪽)으로 미는 근거
    camn = torch.relu(-(G.mean((1, 2))[:, None, None] * A).sum(0)).detach().numpy()      # -쪽(오른쪽)으로 미는 근거
    contrib = (x.grad[0] * x[0]).sum((1, 2)).detach().numpy() * 100                       # 채널별 기울기×입력(cm)
    return float(y) * 100, cam, camn, contrib, x[0].detach().numpy()


def picture(g, cam):
    # 격자(위=앞, 가운데=차) 위에 Grad-CAM을 빨갛게. 장애물 흰색, 실선 파랑, 점선 노랑, 정지선 초록
    H, W = g.shape[1:]
    img = np.zeros((H, W, 3), np.float32)
    for c, col in enumerate([(1, 1, 1), (1, .4, .2), (0, .9, 1), (1, .4, .2), (0, 1, 0)]):
        img = np.maximum(img, g[c][..., None] * np.array(col) * .7)
    c = cv2.resize(cam, (W, H)); c = c / (c.max() + 1e-9)
    img = np.clip(img * (1 - .6 * c[..., None]) + c[..., None] * np.array([0, 0, 1.0]) * .9, 0, 1)
    img = img[::-1, ::-1]                                    # 첫 번호 = x(뒤→앞) → 위가 앞, 둘째 번호 = y(오른쪽→왼쪽) → 왼쪽이 왼쪽
    return cv2.resize((img * 255).astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)


tr = gazebo_track(); fp = None; rows, tiles = [], []
print('  s     | 2m 경로 실제/정답 | 채널 기여(cm) 실제: ' + ' '.join(CHANNELS) + ' | 정답: ' + ' '.join(CHANNELS))
for t, src, vec in rec:
    tt = t - off; i = np.searchsorted(a['t'], tt)
    if i <= 0 or i >= len(a): continue
    st = VehicleState(a['x'][i], a['y'][i], a['yaw'][i])
    if fp is None:
        tr.start_s = float(tr.project(st.to_world([[J.SPEC['front'], 0.0]]))[0][0]); tr.end_s = tr.start_s + 10 * tr.length
        fp = FakePerception(tr, np.random.default_rng(0), noise=False)
    fp.observe(st, None, tt); gt = fp.src
    (s,), _ = tr.project([[st.x, st.y]])
    if not 28.9 < s < 30.3: continue
    yr, cr, crn, kr, gr = explain(src, vec); yg, cg, cgn, kg, gg = explain(gt, vec)
    print(f'{s:6.2f} | {yr:+5.0f} {yg:+5.0f} | ' + ' '.join(f'{v:+5.0f}' for v in kr) + ' | ' + ' '.join(f'{v:+5.0f}' for v in kg))
    if len(tiles) < 4 and (not tiles or s - tiles[-1][0] > 0.3):
        tiles.append((s, yr, yg, picture(gr, cr), picture(gr, crn), picture(gg, cg), picture(gg, cgn)))
row = []
for s, yr, yg, *ims in tiles:
    lab = [f's={s:.1f} real +L ({yr:+.0f}cm)', 'real +R', f'truth +L ({yg:+.0f}cm)', 'truth +R']
    ims = [cv2.putText(im.copy(), l, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1) for im, l in zip(ims, lab)]
    row.append(np.hstack(ims))
cv2.imwrite(PNG, np.vstack(row)); print('그림', PNG)
