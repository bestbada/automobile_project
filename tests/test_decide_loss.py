# 판단부 손실: 정답이 '서라'·속도 0인 걸음만 속도 오차가 STOP_V_W배로 커지는지
import torch
import mission1.decide as D


def test_stop_speed_weight():
    out = torch.zeros(2, 12); out[:, 10] = 0.5          # 그물이 속도 0.5(정규화)를 냄
    y = torch.zeros(2, 12)
    y_stop, y_go = y.clone(), y.clone()
    y_stop[:, 11] = 1                                    # 서라 + 속도 0
    y_go[:, 10] = 1.0                                    # 달려라 + 속도 1 (오차 크기는 같음)
    base = D.loss_fn(out, y_go) - 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(out[:, 11], y_go[:, 11])
    stop = D.loss_fn(out, y_stop) - 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(out[:, 11], y_stop[:, 11])
    assert torch.isclose(stop, base * D.STOP_V_W)
