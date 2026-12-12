"""인지 정답(mission1/labels.py) 시험"""
from common.interfaces import GREEN, RED
from mission1.labels import label
from mission1.scene import make_scene, scene_track


def test_yellow_means_stop():
    # 같은 자리에서 불 색만 바꿔 본다: 초록만 '가도 됨', 빨강과 노랑은 '정지'
    sc = make_scene(0)
    sc['obstacles'] = []
    sc['stops'][0].update(z=.9, flip=False)
    tr = scene_track(sc)
    p, h = tr.xy(sc['stops'][0]['s'] - 2.5)
    for state, want in (('green', GREEN), ('red', RED), ('yellow', RED)):
        for t in sc['stops']:
            t['state'] = 'none'
        sc['stops'][0]['state'] = state
        assert label(sc, [float(p[0]), float(p[1]), float(h)]).light_state == want


def test_drop_lone_hits():
    # 점 1개만 닿은 물체는 빠지고, 2개 이상 닿은 물체와 격자 밖 점은 규칙대로
    import numpy as np
    from mission1.labels import drop_lone_hits
    sq = lambda x, y, r: np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]])
    polys = [sq(1.0, 0.0, .05), sq(2.0, 1.0, .05), sq(3.0, -1.0, .05)]
    pts = np.array([[0.95, 0.0], [0.95, 0.03],   # 물체 0: 2점 → 남음
                    [1.95, 1.0],                 # 물체 1: 1점 → 빠짐
                    [2.95, -1.0], [2.95, -0.97]])  # 물체 2: 2점 → 남음
    out = drop_lone_hits(pts, polys)
    assert len(out) == 4 and not any(np.allclose(p, [1.95, 1.0]) for p in out)
    assert len(drop_lone_hits(np.zeros((0, 2)), polys)) == 0
