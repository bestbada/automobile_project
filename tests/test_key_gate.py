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
    os.write(w, b'\x1b[1~')
    assert g.poll()                     # 여러 바이트 키(Home 등) 하나 = 한 번 누름: 출발
    os.write(w, b'\x1bx')
    assert not g.poll()                 # Alt+x(2바이트) = 한 번 누름: 정지
    g.close()
