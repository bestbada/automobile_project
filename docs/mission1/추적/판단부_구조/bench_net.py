"""판단부 그물 후보 비교(측정만, 프로젝트 파일은 안 건드림). 사용: python3 bench_net.py gpu|cpu|perc|train|prep"""
import sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/home/lee/automobile_project')
from mission1.decide import Net as Base
NV = 25
torch.manual_seed(0)

import os
NORM = os.environ.get('NORM', 'bn')
norm = lambda o: nn.BatchNorm2d(o) if NORM == 'bn' else nn.GroupNorm(8, o) if NORM == 'gn' else nn.Identity()
def cbr(i, o, k=3, s=1): return [nn.Conv2d(i, o, k, s, k // 2, bias=NORM == 'none'), norm(o), nn.ReLU(inplace=True)]
class Res(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.a = nn.Sequential(*cbr(i, o, 3, st), nn.Conv2d(o, o, 3, 1, 1, bias=NORM == 'none'), norm(o))
        s.sc = None if (i == o and st == 1) else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), norm(o))
    def forward(s, x): return torch.relu(s.a(x) + (x if s.sc is None else s.sc(x)))
class Cand(nn.Module):
    def __init__(s, cnn, feat, mlp):
        super().__init__()
        s.cnn = nn.Sequential(*cnn, nn.Flatten())
        d, L = feat + NV, []
        for h in mlp: L += [nn.Linear(d, h), nn.ReLU()]; d = h
        s.mlp = nn.Sequential(*L, nn.Linear(d, 12))
    def forward(s, bev, vec): return s.mlp(torch.cat([s.cnn(bev.float() if bev.dtype == torch.uint8 else bev), vec], 1))
pc = lambda i, o, k=3: [nn.Conv2d(i, o, k, 2, k // 2), nn.ReLU()]
CANDS = {
 '0 기준(지금)': lambda: Base(NV),
 'A 풀만 12x13': lambda: Cand([*pc(5, 16, 5), *pc(16, 32), *pc(32, 64), *pc(64, 64)], 64 * 156, [512, 256]),
 'B 폭2배': lambda: Cand([*pc(5, 32, 5), *pc(32, 64), *pc(64, 128), *pc(128, 128), *cbr(128, 32, 1)], 32 * 156, [512, 256]),
 'C 잔차 중형': lambda: Cand([*cbr(5, 32, 5, 2), Res(32, 64, 2), Res(64, 128, 2), Res(128, 128, 2), *cbr(128, 32, 1)], 32 * 156, [512, 256]),
 'E 잔차 고해상(23x25)': lambda: Cand([*cbr(5, 32, 5, 2), Res(32, 64, 2), Res(64, 128, 2), Res(128, 128, 1), *cbr(128, 16, 1)], 16 * 575, [512, 256]),
 'D 잔차 대형': lambda: Cand([*cbr(5, 48, 5, 2), Res(48, 96, 2), Res(96, 96, 1), Res(96, 192, 2), Res(192, 192, 1), Res(192, 256, 2), Res(256, 256, 1), *cbr(256, 48, 1)], 48 * 156, [1024, 512]),
 'G 잔차 대형 고해상(23x25)': lambda: Cand([*cbr(5, 48, 5, 2), Res(48, 96, 2), Res(96, 96, 1), Res(96, 192, 2), Res(192, 192, 1), Res(192, 256, 1), *cbr(256, 24, 1)], 24 * 575, [1024, 512]),
 'F 잔차 초대형': lambda: Cand([*cbr(5, 64, 5, 2), Res(64, 128, 2), Res(128, 128, 1), Res(128, 256, 2), Res(256, 256, 1), Res(256, 384, 2), Res(384, 384, 1), *cbr(384, 64, 1)], 64 * 156, [1024, 512]),
 'H 잔차 최대(ResNet34급)': lambda: Cand([*cbr(5, 64, 5, 2), Res(64, 128, 2), Res(128, 128, 1), Res(128, 128, 1), Res(128, 256, 2), Res(256, 256, 1), Res(256, 256, 1), Res(256, 256, 1), Res(256, 512, 2), Res(512, 512, 1), Res(512, 512, 1), *cbr(512, 64, 1)], 64 * 156, [1024, 512]),
}
def macs(net):
    tot = [0]
    def h(m, i, o):
        if isinstance(m, nn.Conv2d): tot[0] += o.numel() * m.weight[0].numel()
        if isinstance(m, nn.Linear): tot[0] += m.weight.numel()
    hs = [m.register_forward_hook(h) for m in net.modules()]
    with torch.no_grad(): net(torch.zeros(1, 5, 180, 200), torch.zeros(1, NV))
    [x.remove() for x in hs]; return tot[0]
def stat(ts): a = np.array(ts) * 1e3; return f'{a.mean():6.2f} / {np.median(a):6.2f} / {np.percentile(a, 99):6.2f} | 최소 {a.min():6.2f}'
def table(title, res, base='0 기준(지금)'):
    print(f'\n## {title}  (평균 / 중앙 / p99 ms, 기준 대비 중앙값 배수)')
    b = np.median(res[base])
    for k, v in res.items(): print(f'{k:24s} {stat(v)}   중앙 x{np.median(v) / b:.2f} 최소 x{np.min(v) / np.min(res[base]):.2f}')
def interleave(fns, n, warm):
    res = {k: [] for k in fns}
    for it in range(n + warm):
        for k in np.random.permutation(list(fns)):
            f = fns[k]; t = time.perf_counter(); f(); dt = time.perf_counter() - t
            if it >= warm: res[k].append(dt)
    return res

mode = sys.argv[1]
nets = {k: f().eval() for k, f in CANDS.items()}
bev_np, vec_np = (np.random.rand(1, 5, 180, 200) < 0.02).astype(np.float32), np.random.rand(1, NV).astype(np.float32)
if mode == 'info':
    for k, n in nets.items(): print(f'{k:24s} 파라미터 {sum(p.numel() for p in n.parameters()) / 1e6:6.2f}M  MACs {macs(n) / 1e9:6.3f}G')
if mode in ('gpu', 'train', 'perc'):
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("FRAC", 0.12)))       # 기본 약 0.98GB 넘으면 OOM(다른 학습 보호)
if mode == 'gpu':
    for name, half, cl in (('GPU fp32', 0, 0), ('GPU fp32 channels_last', 0, 1), ('GPU fp16 channels_last', 1, 1)):
        fns = {}
        for k, n in nets.items():
            n = n.float().cuda().to(memory_format=torch.channels_last if cl else torch.contiguous_format)
            if half: n = n.half()
            def f(n=n):
                with torch.inference_mode():          # CPU 배열 → GPU → 답을 CPU로(실제 한 걸음과 같게)
                    b, v = torch.from_numpy(bev_np).cuda(), torch.from_numpy(vec_np).cuda()
                    if half: b, v = b.half(), v.half()
                    if cl: b = b.contiguous(memory_format=torch.channels_last)
                    n.mlp(torch.cat([n.cnn(b), v], 1))[0].float().cpu().numpy()
            fns[k] = f
        table(name + ' 배치 1 (400번)', interleave(fns, 400, 50))
    print('GPU 최대 메모리 MB', torch.cuda.max_memory_allocated() / 2**20)
if mode == 'cpu':
    for th in ((1,) if NORM != 'bn' else (1, 6)):
        torch.set_num_threads(th)
        fns = {}
        for k, n in nets.items():
            def f(n=n):
                with torch.inference_mode(): n(torch.from_numpy(bev_np), torch.from_numpy(vec_np))[0].numpy()
            fns[k] = f
        table(f'CPU 스레드 {th} 배치 1 (60번) NORM={NORM}', interleave(fns, 60, 5))
if mode == 'perc':
    from mission1.model import Model
    from mission1.rear_net import RearNet
    m, r = Model(pretrained=False).cuda().eval(), RearNet().cuda().eval()
    img, sc, us, rim = torch.randn(1, 3, 432, 768).cuda(), torch.rand(1, 360).cuda(), torch.rand(1, 6).cuda(), torch.rand(1, 3, 144, 256).cuda()
    def fp():
        with torch.inference_mode(): m(img, sc, us)['bev'][0].float().sigmoid().cpu().numpy()
    def fr():
        with torch.inference_mode(): r(rim)[0].float().cpu().numpy()
    n0 = nets['0 기준(지금)'].cuda()
    def fb():
        with torch.inference_mode(): n0(torch.from_numpy(bev_np).cuda(), torch.from_numpy(vec_np).cuda())[0].cpu().numpy()
    res = interleave({'전방 인지 그물(GPU)': fp, '후방 인지 그물(GPU)': fr, '0 기준(지금)': fb}, 300, 30)
    table('인지 그물 추론(배치 1, GPU fp32, 300번)', res)
    print('GPU 최대 메모리 MB', torch.cuda.max_memory_allocated() / 2**20)
if mode == 'prep':
    from mission1.bev import render, cells
    from mission1.memory import Memory
    rng = np.random.default_rng(0)
    # 흉내: 3초 기억 = 사진 약 25장 × (선 3줄 약 150칸씩 + 정지선 60 + 장애물 150) ≈ 1.6만 점
    mem = Memory(); n = 16000
    mem.bev_pts = np.c_[rng.uniform(-1, 3.5, n), rng.uniform(-2.5, 2.5, n), rng.integers(0, 5, n), np.zeros(n)]
    src = mem.bev_src()
    res = interleave({'0 기준(지금)': lambda: None, '기억 → 칸 번호(bev_src, 1.6만 점)': mem.bev_src, '격자 그리기(render)': lambda: render(src)}, 200, 10)
    for k, v in list(res.items())[1:]: print(f'{k:36s} {stat(v)}')
if mode == 'train':
    from mission1.bev import blur_gpu
    from mission1.decide import loss_fn
    only = sys.argv[2:]
    for k, f in CANDS.items():
        if only and k[0] not in only: continue
        for bs in (256, 128, 64):
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                n = f().cuda().train(); opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-4)
                g = (torch.rand(bs, 5, 180, 200, device='cuda') < 0.02).to(torch.uint8); v = torch.rand(bs, NV, device='cuda'); y = torch.rand(bs, 12, device='cuda')
                ts = []
                for it in range(23):
                    torch.cuda.synchronize(); t = time.perf_counter()
                    loss = loss_fn(n(blur_gpu(g), v), y); opt.zero_grad(); loss.backward(); opt.step(); loss.item()
                    ts.append(time.perf_counter() - t)
                ms = np.median(ts[3:]) * 1e3
                print(f'{k:24s} 배치 {bs}: 한 걸음 {ms:7.1f}ms → 256개당 {ms * 256 / bs:7.1f}ms → 94만 개 에폭 {ms / bs * 940000 / 6e4:5.1f}분(GPU 계산만)  최대 메모리 {torch.cuda.max_memory_allocated() / 2**20:.0f}MB', flush=True)
                del n, opt; break
            except torch.OutOfMemoryError:
                print(f'{k:24s} 배치 {bs}: 1GB 제한에 걸림', flush=True); n = opt = None

if mode == 'batch':          # 2D 주행 일꾼 여러 개의 관측을 모아 GPU로 한 번에(대안)
    for bs in (6, 12):
        b, v = torch.rand(bs, 5, 180, 200), torch.rand(bs, NV); fns = {}
        for k, n in nets.items():
            n = n.cuda()
            def f(n=n):
                with torch.inference_mode(): n(b.cuda(), v.cuda()).cpu().numpy()
            fns[k] = f
        table(f'GPU 배치 {bs} 한 번(200번) NORM={NORM}', interleave(fns, 200, 20))
