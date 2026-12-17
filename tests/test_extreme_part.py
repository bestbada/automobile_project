"""맵 거르기를 도중에 끊었다 이어 할 때(학습과 동시에 거르기) 믿을 수 있는 앞부분만 이어 쓰는지"""
import json

from mission1.extreme_maps import load_part


def test_load_part(tmp_path):
    p, key = tmp_path / 'a.part', [100, 'extreme', '']
    row = lambda s: json.dumps(dict(seed=s, result='finish')) + '\n'
    assert load_part(p, key, 100) == []                                       # 처음
    p.write_text(json.dumps(key) + '\n' + row(100) + row(101) + '{"seed": 10')
    assert [r['seed'] for r in load_part(p, key, 100)] == [100, 101]          # 쓰다 만 줄은 버림
    assert load_part(p, [100, 'hard', ''], 100) == []                         # 조건이 다르면 처음부터
    p.write_text(json.dumps(key) + '\n' + row(100) + row(102))
    assert [r['seed'] for r in load_part(p, key, 100)] == [100]               # 건너뛴 시드부터 버림
