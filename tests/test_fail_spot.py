# 실패 지점 연습(mission1/fail_spot.py): 시작 상태가 지점 2~4m 앞이고, 정답 운전사는 그 구간을 지나간다
import json
import os

import numpy as np


def test_spot_start_and_expert_passes(tmp_path, monkeypatch):
    f = tmp_path / 'spots.json'
    json.dump([dict(layout='B', s=26.88, **{'from': ['t']})], open(f, 'w'))
    monkeypatch.setenv('SPOTS', str(f))
    import importlib
    import mission1.fail_spot as fs
    importlib.reload(fs)
    from mission1.decide import rollout
    tr, st, sp = fs.start(np.random.default_rng([0, 9]))
    ahead = (sp['s'] - tr.start_s) % tr.length
    assert 2.0 <= ahead <= 4.0 and tr.end_s - tr.start_s == ahead + fs.AFTER
    assert 0.1 < st[3] < 1.5
    for seed in (1, 2):
        assert rollout((seed, 1.0, None, 0, 'spot'))[3] == 'finish'
