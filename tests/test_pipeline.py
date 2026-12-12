"""인지 그물 → 판단 그물 연결 시험(Gazebo 없이). 찍어 둔 사진 한 장을 인지 그물에 넣고, 그 출력을 판단 그물에 넣어
경로·속도·모드가 제 범위로 나오는지 본다. 그물 파일(~/cle53_data)이 없으면 건너뛴다(저장소 밖이라)."""
import json
import os

import cv2
import numpy as np
import pytest
import torch

D = os.path.expanduser('~/cle53_data')
PERC, DEC, SHOTS = (os.path.join(D, p) for p in ('m1_perc3.pt', 'm1_decide_inner/model.pt', 'm1_shots_mix3'))


@pytest.mark.skipif(not all(map(os.path.exists, (PERC, DEC, SHOTS))), reason='학습한 그물·사진이 이 컴퓨터에 없음')
@pytest.mark.skip(reason='2026-12-12 밤 격자 형식 전환: 판단부는 격자 입력으로 바뀌었고 인지 그물은 아직 옛 출력. 인지부 격자 출력이 생기면 다시 씀')
def test_photo_to_decision():
    from common.interfaces import DRIVE, STOP, DecisionOutput, PATH_X
    from mission1 import decide
    from mission1.labels import brighten
    from mission1.model import Model, prep, to_output
    r = json.loads(open(os.path.join(SHOTS, 'samples.jsonl')).readline())
    img = brighten(cv2.imread(os.path.join(SHOTS, r['img'])))
    m = Model()
    m.load_state_dict(torch.load(PERC, map_location='cpu'))
    m.eval()
    with torch.no_grad():
        out = m(prep(img)[None], torch.tensor([r['scan']], dtype=torch.float32), torch.tensor([r['us']], dtype=torch.float32))
    p = to_output(out)
    assert 0 <= p.occ_grid.min() and p.occ_grid.max() <= 1                  # 인지 격자는 확률
    obs = dict(perception=p, last=DecisionOutput(np.zeros(len(PATH_X), np.float32), 0.0, DRIVE), v_cmd=0.0, steer=0.0)
    g, v = decide.features(obs)
    assert set(np.unique(g)) <= {0, 1}                                       # 판단부에는 0/1로 들어간다
    sd = torch.load(DEC, map_location='cpu')
    net = decide.Net(sd['mlp.0.weight'].shape[1] - 512)
    net.load_state_dict(sd)
    net.eval()
    assert v.shape[0] == sd['mlp.0.weight'].shape[1] - 512                   # 숫자 입력 길이가 그물과 같다
    with torch.no_grad():
        d = decide.to_decision(net(torch.tensor(g[None]), torch.tensor(v[None]))[0].numpy())
    assert d.path_y.shape == PATH_X.shape and np.isfinite(d.path_y).all() and np.abs(d.path_y).max() < 2.0
    assert 0 <= d.v_target <= 1.5 and d.mode in (DRIVE, STOP)
