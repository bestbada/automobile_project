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
    p, h = tr.xy(sc['stops'][0]['s'] - 3.0)
    for state, want in (('green', GREEN), ('red', RED), ('yellow', RED)):
        for t in sc['stops']:
            t['state'] = 'none'
        sc['stops'][0]['state'] = state
        assert label(sc, [float(p[0]), float(p[1]), float(h)]).light_state == want
