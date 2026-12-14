"""미션1 Gazebo 검토 후방 채점(2026-12-14 사용자: 후방 카메라도 검토 결과로 채점).
검토 주행 폴더의 rear.jsonl(후방 그물 출력 + 그 시각 차 자세)을 학습 정답(rear_net.rear_truth)과 비교한다.
트랙: 공식 트랙(OBST 배치 포함 같은 모양), HARD_SPEC 구간 시험이면 명세의 장면 트랙.

사용(저장소 루트): python3 -m mission1.gz_rear <검토 폴더>... [--out=<후방 실패 사진 폴더> --rep=3 --seed0=910000(폴더마다 다르게, 5의 배수)]   예: ~/cle53_data/review_P5b32/*
--out: 틀린 순간 중 사진이 저장된 것(perception_node SAVE, 3장마다)을 rear_net 학습 형식(samples.jsonl·scenes.jsonl·rear/)으로, 줄을 rep번 되풀이(틀린 사진 배수)
실패 = 보임 판정이 틀림, 또는 둘 다 보임인데 위치 오차 > FAIL_CM 또는 방향 오차 > FAIL_DEG."""
import json
import os
import sys

import numpy as np

from maps.trackgen import official_track
from mission1.rear_net import rear_truth

FAIL_CM, FAIL_DEG = 3.0, 3.0        # 사용자 2026-12-14: 3cm·3°. 차로 사이를 지날 때(차로 바꾸기)도 채점에서 빼지 않음(사용자: 그때도 맞혀야 함)


# ■ 역할: 시험 폴더의 트랙(설정 기록 config.json으로)
def run_track(out):
    cfg = json.load(open(os.path.join(out, 'config.json')))
    if cfg.get('HARD_SPEC'):
        from mission1.scene import scene_track
        return scene_track(json.load(open(cfg['HARD_SPEC']))['scene'])
    return official_track('A')       # 공식 트랙 모양은 배치(A·B)와 무관, gz_failures와 같음


# ■ 역할: 한 폴더 채점 → (요약, 틀린 줄 목록)
def score(out):
    p = os.path.join(out, 'rear.jsonl')
    if not os.path.exists(p):
        return None, []
    tr = run_track(out)
    o, y, rows = [], [], []
    for line in open(p):
        r = json.loads(line)
        if not r.get('pose'):
            continue                 # 시작 직후 자세가 아직 없음
        o.append(r['out']); y.append(rear_truth(tr, r['pose'][1:])); rows.append(r)
    if not o:
        return None, []
    o, y = np.float32(o), np.float32(y)
    seen, said = y[:, 0] > .5, o[:, 0] > 0
    e_off = np.abs(o[:, 1] - y[:, 1]) * 100
    e_head = np.degrees(np.abs((o[:, 2] - y[:, 2] + np.pi) % (2 * np.pi) - np.pi))
    both = seen & said
    bad = (seen != said) | (both & ((e_off > FAIL_CM) | (e_head > FAIL_DEG)))
    q = lambda a, k: round(float(np.percentile(a, k)), 2) if len(a) else None
    summ = dict(장수=len(y), 실패=int(bad.sum()), 보임맞힘=round(100 * float((seen == said).mean()), 1),
                위치중앙cm=q(e_off[both], 50), 위치90cm=q(e_off[both], 90), 방향중앙도=q(e_head[both], 50), 방향90도=q(e_head[both], 90))
    fails = [dict(t=rows[i]['t'], pose=rows[i]['pose'], out=o[i].tolist(), truth=y[i].tolist(), img=rows[i].get('img')) for i in np.flatnonzero(bad)]
    return summ, fails


# ■ 역할: 틀린 후방 사진을 학습 폴더로(장면은 gz_failures.run_scenes와 같은 것, 번호만 학습 쪽: % 5 != 4)
def export(dst, k, out, fails, rep, seed0):
    import shutil
    from mission1.gz_failures import run_scenes
    sc = dict(run_scenes(out, k)[0][0], seed=seed0 + 5 * k)    # 후방 정답은 트랙 모양만 씀(신호 상태 무관). 장면 번호는 폴더마다 달라야 함(cached_track이 번호로 기억)
    os.makedirs(os.path.join(dst, 'rear'), exist_ok=True)
    with open(os.path.join(dst, 'scenes.jsonl'), 'a') as f:
        f.write(json.dumps(sc) + '\n')
    n = 0
    with open(os.path.join(dst, 'samples.jsonl'), 'a') as f:
        for x in fails:
            if not x['img']:
                continue
            name = f"rear/{os.path.basename(out.rstrip('/'))}_{os.path.basename(x['img'])}"
            shutil.copy(os.path.join(out, 'shots', x['img']), os.path.join(dst, name))
            f.write((json.dumps(dict(img=name, rear=name, pose=x['pose'][1:], scene=sc['seed'])) + '\n') * rep)
            n += 1
    return n


def main():
    opt = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
    dst, rep, seed0 = opt.get('out'), int(opt.get('rep', 3)), int(opt.get('seed0', 910000))
    if dst and os.path.exists(dst):
        sys.exit(f'{dst} 이미 있음')
    tot_n = tot_f = n_img = 0
    for k, out in enumerate(a for a in sys.argv[1:] if not a.startswith('--')):
        summ, fails = score(out)
        if summ is None:
            continue
        json.dump(fails, open(os.path.join(out, 'rear_fails.json'), 'w'))
        if dst:
            n_img += export(dst, k, out, fails, rep, seed0)
        tot_n += summ['장수']; tot_f += summ['실패']
        print(os.path.basename(out.rstrip('/')), summ, flush=True)
    if tot_n:
        print(f'후방 합계: 실패 {tot_f}/{tot_n} = {100 * tot_f / tot_n:.2f}%' + (f', 학습 폴더 {dst}에 사진 {n_img}장 ×{rep}' if dst else ''))


if __name__ == '__main__':
    main()
