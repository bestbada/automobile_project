# 판단부 2D 주행의 GPU 묶음 추론(DECIDE_INFER=gpu, decide.serving) = CPU 한 걸음 추론(decide_step)인지 확인(2026-12-16)
import numpy as np, pytest, torch
import mission1.decide as D
from mission1.bev import unpack

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU 없음')


@pytest.mark.parametrize('kind', [D.Net, D.NetG])       # 옛 작은 그물, 큰 그물 G
def test_same_as_cpu(kind, monkeypatch):
    torch.manual_seed(0)
    sd = kind(25).state_dict()                          # 학습 안 한 그물(구조만 같으면 됨). 금방 차선을 벗어나 주행이 짧다
    cpu = [D.rollout((s, 0.0, sd, 0)) for s in (9000, 9001)]
    monkeypatch.setattr(D, 'INFER', 'gpu')
    with D.serving(sd) as tok:
        assert isinstance(tok, str)                     # 창구가 켜졌는지(안 켜지면 sd가 그대로 나와 아래가 CPU끼리 비교가 됨)
        gpu = [D.rollout((s, 0.0, tok, 0)) for s in (9000, 9001)]
        # 1) 같은 입력의 출력: CPU 주행이 본 걸음들을 한 묶음으로 창구 계산에 넣어 비교
        (flat, n), vec = cpu[0][0], cpu[0][1]
        asks = [(unpack(flat, n, i), vec[i]) for i in range(min(len(vec), 12))]
        net = D.load_net(sd)
        want = np.stack([np.r_[d.path_y, d.v_target, d.mode] for d in (D.decide_step(net, *a) for a in asks)])
        got = np.stack([np.r_[d.path_y, d.v_target, d.mode] for d in map(D.to_decision, D._infer(D._SERVE['net'], asks))])
        assert np.abs(want - got).max() < 1e-5          # 실측 약 3e-7. TF32가 켜지면 1.5e-4로 커져 걸린다
    assert D._SERVE['net'] is None                      # 주행 뒤 GPU에서 그물을 내렸는지
    # 2) 주행 결과: 판정과 걸음 수가 같고, 걸음마다 본 숫자 입력(직전 판단 포함)도 거의 같다
    for a, b in zip(cpu, gpu):
        assert a[3] == b[3] and len(a[2]) == len(b[2])
        assert np.abs(a[1] - b[1]).max() < 1e-3
