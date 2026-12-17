"""학습 도중 꺼진 회차를 끊긴 에폭부터 이어 배우고, 주행을 다시 하지 않는가(decide.train ck)"""
import sys

import numpy as np
import pytest
import torch

import mission1.decide as D


def one(_=None):
    n, rng = 4, np.random.default_rng(0)
    cnt = np.ones((n, 5), np.int32)
    return (rng.integers(0, 40, (n * 5, 2)).astype(np.uint8), cnt), rng.random((n, 25)).astype(np.float32), rng.random((n, 12)).astype(np.float32), 'finish'


class FakePool:
    def __init__(self, *_): pass
    def __enter__(self): return self
    def __exit__(self, *_): pass


def test_resume(tmp_path, monkeypatch):
    drives, stop = [], [23]
    real = D.loss_fn

    def loss(*a):
        stop[0] -= 1
        if stop[0] == 0:
            raise KeyboardInterrupt                             # 배우는 도중 꺼짐
        return real(*a)
    monkeypatch.setattr(D, 'loss_fn', loss)
    monkeypatch.setattr(D, 'Pool', FakePool)
    monkeypatch.setattr(D, 'run_maps', lambda p, jobs, what: drives.append(what) or [one() for _ in jobs])
    monkeypatch.setattr(D, 'EVAL_EVERY', 100)
    monkeypatch.setenv('DECIDE_DEVICE', 'cpu')
    monkeypatch.setenv('LOAD_WORKERS', '0')
    monkeypatch.setattr(D, 'keep_best', lambda *a: None)
    monkeypatch.setattr(D, 'evaluate', lambda *a, **k: ({'finish': 0}, []))
    monkeypatch.setattr(D, 'official_lag_eval', lambda *a: ({'finish': 0}, 0))
    out = str(tmp_path)
    torch.save(D.make_net(25).state_dict(), out + '/model.pt')
    (a, b), v, y, _ = one()
    np.savez(out + '/round0.npz', flat=a, n=b, vec=v, y=y)
    monkeypatch.setattr(sys, 'argv', ['d', out, '1', '2', '1', '--resume'])
    stop[0] = 4                                                # 회차 1: 3에폭 끝, 4번째에서 꺼짐
    with pytest.raises(KeyboardInterrupt):
        D.main()
    assert torch.load(out + '/train_ck.pt')['ep'] == 3 and drives == ['회차 1 주행']
    stop[0] = 10 ** 6
    D.main()
    log = open(out + '/log.txt').read()
    assert '회차 1(이어 학습' in log and log.count('에폭 4/10') == 2 and log.count('에폭 3/10') == 2   # 회차 1(나눠서 한 번)·회차 2
    assert drives == ['회차 1 주행', '회차 2 주행'] and log.count('에폭 10/10') == 2
    assert not (tmp_path / 'train_ck.pt').exists()


def test_resume_mid_epoch(tmp_path, monkeypatch):
    """에폭 도중 저장에서 이으면, 안 끊긴 학습과 그물이 같고 이미 배운 묶음은 다시 안 배움"""
    monkeypatch.setenv('DECIDE_DEVICE', 'cpu'); monkeypatch.setenv('LOAD_WORKERS', '0'); monkeypatch.setenv('CK_SEC', '0')
    monkeypatch.setattr(D, 'PREV_DROP', 0.0)
    (a, b), v, y, _ = one()
    data = [(np.tile(a, (150, 1)), np.tile(b, (150, 1)), np.tile(v, (150, 1)) * np.linspace(.1, 1, 600, dtype=np.float32)[:, None], np.tile(y, (150, 1)))]   # 600걸음 = 에폭당 3묶음
    torch.manual_seed(0); start = D.make_net(25).state_dict()
    real, calls, stop = D.loss_fn, [0], [None]

    def loss(*x):
        calls[0] += 1
        if calls[0] == stop[0]:
            raise KeyboardInterrupt
        return real(*x)
    monkeypatch.setattr(D, 'loss_fn', loss)

    def run(f, at):
        net = D.make_net(25); net.load_state_dict(start); net.train(); calls[0], stop[0] = 0, at
        D.train(net, data, 2, lambda s: None, ck=(str(tmp_path / f), 7))
        return net.state_dict()
    whole = run('a', None)
    with pytest.raises(KeyboardInterrupt):
        run('b', 5)                                            # 2에폭 2번째 묶음에서 꺼짐
    c = torch.load(tmp_path / 'b'); assert (c['ep'], c['i']) == (1, 1)
    part = run('b', None); assert calls[0] == 2                   # 남은 2묶음만
    assert all(torch.allclose(whole[k].float(), part[k].float(), atol=1e-5) for k in whole)
