"""실차처럼 같이 돌리기: 인지 프로세스(전방 P9b32 + 후방 R2q, 같은 GPU) + 판단 프로세스(0.1초마다 기억→격자 그리기→그물).
사용: python3 corun.py <10|free> [칸당 초=12]   10 = 전방·후방 초당 10장, free = 인지를 쉬지 않고(최대 장수)"""
import os, sys, time, json, multiprocessing as mp
import numpy as np
sys.path.insert(0, '/home/lee/automobile_project'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'perc_{sys.argv[1]}.log')

def perception(rate, stop):
    import torch, cv2
    from mission1.model import Model, prep_gpu
    from mission1.rear_net import RearNet, to_input
    from mission1.bev import net_cells
    H = os.path.expanduser('~/cle53_data/')
    m = Model(pretrained=False).cuda().eval(); m.load_state_dict(torch.load(H + 'm1_perc_P9b32.pt', map_location='cuda'))
    r = RearNet().cuda().eval(); r.load_state_dict(torch.load(H + 'm1_rear_R2q.pt', map_location='cuda'))
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (480, 640, 3), np.uint8)       # 가정: 카메라 640×480
    f = lambda v: torch.tensor(v[None], dtype=torch.float32, device='cuda')
    scan, us = rng.random(360, np.float32), rng.random(6, np.float32)
    out = open(LOG, 'w', buffering=1); nxt = time.time()
    while not stop.is_set():
        t = time.time()
        with torch.inference_mode():                           # perception_node.cb와 같은 순서
            raw = m(prep_gpu(img, 'cuda'), f(scan), f(us))
            net_cells(raw['bev'][0].float().sigmoid().cpu().numpy())
        t1 = time.time()
        with torch.no_grad():                                  # rear_cb
            r(to_input(img)[None].cuda())[0].float().cpu().numpy()
        t2 = time.time()
        out.write(f'{t} {t1 - t} {t2 - t1}\n')
        if rate:
            nxt = max(nxt + 1 / rate, time.time() - 1); time.sleep(max(0, nxt - time.time()))

if __name__ == '__main__':
    mp.set_start_method('spawn')
    rate = 0 if sys.argv[1] == 'free' else float(sys.argv[1]); T = float(sys.argv[2]) if len(sys.argv) > 2 else 12
    stop = mp.Event(); p = mp.Process(target=perception, args=(rate, stop)); p.start()
    sys.argv[1] = 'none'
    import torch
    import bench_net as B
    from mission1.bev import render
    from mission1.memory import Memory
    rng = np.random.default_rng(0); mem = Memory(); n = 16000
    mem.bev_pts = np.c_[rng.uniform(-1, 3.5, n), rng.uniform(-2.5, 2.5, n), rng.integers(0, 5, n), np.zeros(n)]
    vec = np.random.rand(1, B.NV).astype(np.float32)
    while not os.path.exists(LOG) or os.path.getsize(LOG) < 2000: time.sleep(0.5)   # 인지 준비·워밍업 기다림(실패하면 바깥 timeout이 끊음)
    rows = []
    for name, dev in [('판단 없음', None)] + [(k, d) for k in B.CANDS if not os.environ.get('ONLY') or k[0] in os.environ['ONLY'] for d in os.environ.get('DEVS', 'cuda,cpu').split(',')]:
        ts = []; t0 = time.time()
        if dev:
            net = B.CANDS[name]().eval().to(dev)
            def step():
                with torch.inference_mode():
                    g = torch.from_numpy(render(mem.bev_src())[None]).to(dev)
                    return net(g, torch.from_numpy(vec).to(dev))[0].cpu().numpy()
            for _ in range(10): step()
            t0 = time.time(); nxt = t0
            while time.time() < t0 + T:
                t = time.perf_counter(); step(); ts.append(time.perf_counter() - t)
                nxt += 0.1; time.sleep(max(0, nxt - time.time()))
        else:
            time.sleep(T)
        rows.append((name, dev, t0, time.time(), ts))
    stop.set(); p.join(10)
    L = np.loadtxt(LOG)
    print(f'## 같이 돌리기: 인지 {"쉬지 않고" if not rate else f"초당 {rate:g}장"}, 칸당 {T:g}초. 판단 = 기억→칸 번호+격자 그리기+그물(ms). 인지 = 전방(준비+그물+칸 고르기)·후방 ms')
    print(f'{"후보":26s}{"장치":5s} | 판단 평균/p99      | 전방 평균/p99    | 후방 평균/p99  | 인지 초당 장수')
    for name, dev, a, b, ts in rows:
        w = L[(L[:, 0] >= a) & (L[:, 0] < b)]; ts = np.array(ts or [0]) * 1e3
        print(f'{name:26s}{dev or "-":5s} | {ts.mean():6.2f} / {np.percentile(ts, 99):6.2f} | {w[:, 1].mean() * 1e3:6.2f} / {np.percentile(w[:, 1], 99) * 1e3:6.2f} | {w[:, 2].mean() * 1e3:5.2f} / {np.percentile(w[:, 2], 99) * 1e3:5.2f} | {len(w) / (b - a):5.1f}')
