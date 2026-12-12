"""인지 모델 1회 처리 시간 측정. 대회 노트북의 프로젝트 폴더에서 실행:  python3 bench_model.py
GPU(CUDA)가 잡히면 GPU로, 아니면 CPU로 잰다. 가중치는 무작위(계산량은 같음)."""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import mission1.model as M

print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU로 측정')
img = np.random.randint(0, 255, (576, 1024, 3), np.uint8)
for dev, half in ([('cuda', False), ('cuda', True)] if torch.cuda.is_available() else [('cpu', False)]):
    m = M.Model(pretrained=False).eval().to(dev)
    ts = []
    n = 110 if dev == 'cuda' else 14
    with torch.inference_mode(), torch.autocast(dev, torch.float16 if dev == 'cuda' else torch.bfloat16, enabled=half):
        for i in range(n):
            t = time.perf_counter()
            x = M.prep(img)[None].to(dev)                      # 사진 준비(CPU) + GPU로 옮기기까지 포함
            m(x, (torch.rand(1, 360) * 5).to(dev), torch.rand(1, 6).to(dev))
            if dev == 'cuda':
                torch.cuda.synchronize()                       # GPU 계산이 끝날 때까지 기다려야 시간이 맞다
            if i >= n // 10 + 2:                               # 처음 몇 번은 준비 시간이라 뺀다
                ts.append((time.perf_counter() - t) * 1e3)
    print(f'{dev}{" 16비트" if half else ""}: 중앙 {np.median(ts):.1f}ms, 가장 느린 것 {max(ts):.1f}ms  (목표: 100ms 안)')
