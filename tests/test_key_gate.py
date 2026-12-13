"""출발·정지 키(mission1/key_gate.py) 시험: 처음은 정지, 키마다 출발 ↔ 정지"""
import os

from mission1.key_gate import KeyGate


def test_toggle_by_keys():
    r, w = os.pipe()
    g = KeyGate(r)
    assert not g.poll()                 # 출발 신호 전: 정지
    os.write(w, b' ')
    assert g.poll()                     # 한 번 누름: 출발
    assert g.poll()                     # 새 키가 없으면 그대로
    os.write(w, b'q')
    assert not g.poll()                 # 다시 누름: 정지
    os.write(w, b'ab')
    assert not g.poll()                 # 두 번 눌리면 제자리
    g.close()
