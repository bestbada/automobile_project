"""미션 1 어려운 맵 구간 Gazebo 시험(2026-12-14 사용자): 2D 어려운 맵에서 판단부가 많이 실패한 자리의 앞뒤 10m를 로비 바닥에 깔고 달린다.
어려운 맵은 140~170m라 로비(공식 트랙 9×12m)에 통째로 안 들어간다 → 촬영과 같은 방식(hard_scene: 20×20m 바닥 그림 + 장면 SDF)으로 구간만.
신호는 2D와 같을 필요 없다(사용자): 구간 안 2D 정지선은 빼고, 정지선 하나 + 신호등을 '가장 껄끄러운 자리'에 둔다
  = 빨간 등이 가장 늦게(정지선에 가장 가까이 와서야) 화면에 들어오는 자리·높이·크기·불 순서. 단 정지선 앞에 섰을 때(0.3m)는
    빨강·초록 둘 다 보여야 한다(초록을 영영 못 보면 시험이 안 됨). 화면 판정은 2D 가짜 인지(fake_perception.lamp_seen)와 같다.

1) 실패 자리 찾기(2D, 무거움: Gazebo 작업 없을 때):
   python3 -m mission1.gz_hard find <출력 .json> <이름>=<판단 .pt> ... [--procs=4]
   후보 = 평가 어려운 맵 100개 + 학습 중 실패 맵(failed_maps.json, stuck_maps.json). 그물마다 튼튼함 평가와 같은 흔들기로 달려
   실패한 (맵, 자리)를 모으고, 같은 맵 5m 안 실패를 한 자리로 묶어 많이 실패한 순으로 적는다.
2) 시험 명세 만들기: python3 -m mission1.gz_hard spec <find 결과 .json> <순위(0부터)> <명세 .json>
3) 시험: HARD_SPEC=<명세 .json> LIGHT=red RED_THEN_GREEN=5 LAPS=1 setsid -w bash mission1/run_nets.sh <인지 .pt> <판단 .pt> <월드>
   (run_nets.sh가 월드·출발 위치·신호등을, gz_judge가 구간 트랙과 도착(구간 끝)을, light_switch가 그 신호등 자리를 읽는다)"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

SEG = 10.0                      # 실패 자리 앞뒤 거리(m, 사용자)
DATA = os.path.expanduser('~/cle53_data/m1_decide_bev')


# ---------- 1) 2D 실패 자리 ----------
def _drive(args):
    """decide.rollout을 그대로 쓰고, 환경을 가로채 차 궤적(s, d)과 끝 자리를 남긴다"""
    pt, seed, variant, near = args
    import torch
    import mission1.decide as D
    torch.set_num_threads(1)
    D.HARD = True
    rec = {}

    D._BaseEnv = getattr(D, '_BaseEnv', D.Mission1Env)   # [고침 2026-12-15 코드 검토] 원래 환경을 한 번만 잡아 둠(안 하면 같은 일꾼에서 Rec이 겹겹이 쌓여 느려지고 메모리 샘)

    class Rec(D._BaseEnv):                        # shortcut: decide.rollout 안의 환경을 바꿔치기, rollout 구조가 바뀌면 같이 볼 것
        def step(self, act):
            st = self.vehicle.state
            (s,), (d,) = self.track.project(st.to_world([[0.81, 0.0]]))
            rec.setdefault('sd', []).append((float(s), float(d)))
            return super().step(act)
    D.Mission1Env = Rec
    sd = torch.load(pt, map_location='cpu')
    res = D.rollout((seed, 0.0, sd, 2, variant, near))[3]
    return pt, seed, variant, near, res, rec.get('sd', [])


def find(out, nets, procs):
    from mission1.decide import EVAL_SEEDS
    cand = [(s, 'hard', 0.0) for s in EVAL_SEEDS]
    for f in ('failed_maps.json', 'stuck_maps.json'):
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            for a in json.load(open(p)):
                a = a if isinstance(a, list) else [a]
                cand.append((int(a[0]), a[1] if len(a) > 1 and a[1] else 'hard', float(a[2]) if len(a) > 2 else 0.0))
    cand = list(dict.fromkeys(cand))
    jobs = [(pt, s, v, n) for pt in nets.values() for s, v, n in cand]
    with Pool(procs) as pool:
        runs = pool.map(_drive, jobs, chunksize=2)
    name = {v: k for k, v in nets.items()}
    fails = [dict(net=name[pt], seed=s, variant=v, near=n, result=r, s=sd[-1][0], d=sd[-1][1], sd=sd)
             for pt, s, v, n, r, sd in runs if r != 'finish' and sd]
    spots = []                                    # 같은 맵 5m 안 실패 = 한 자리
    for f in fails:
        sp = next((p for p in spots if p['seed'] == f['seed'] and p['variant'] == f['variant'] and abs(p['s'] - f['s']) < 5.0), None)
        if sp is None:
            spots.append(dict(seed=f['seed'], variant=f['variant'], near=f['near'], s=f['s'], fails=[]))
            sp = spots[-1]
        sp['fails'].append(dict(net=f['net'], result=f['result'], s=f['s'], sd=f['sd']))
    for sp in spots:
        sp['nets'] = sorted({x['net'] for x in sp['fails']})
    spots.sort(key=lambda p: (-len(p['nets']), -len(p['fails'])))
    json.dump(dict(nets=nets, n_maps=len(cand), spots=spots), open(out, 'w'), ensure_ascii=False)
    for i, sp in enumerate(spots[:20]):
        print(i, sp['seed'], sp['variant'], f"s={sp['s']:.1f}", '실패한 그물', sp['nets'], [x['result'] for x in sp['fails']])


# ---------- 1b) 무작위 자리(2026-12-14 사용자: 검토를 공식 트랙 말고 다른 맵에서도). 2D 주행 없이 find와 같은 모양의 결과 ----------
def pick(out, n, seed=0):
    """평가 어려운 맵(EVAL_SEEDS)에서 장애물이 1개 이상 든 20m 구간 n개를 무작위로 고른다. 출발 차로는 무작위"""
    from maps.trackgen import make_track
    from mission1.decide import EVAL_SEEDS
    rng = np.random.default_rng(seed)
    spots = []
    while len(spots) < n:
        ms = int(rng.choice(list(EVAL_SEEDS)))
        tr = make_track(ms, variant='hard')
        s = float(rng.uniform(SEG, tr.length - SEG))
        if not any(abs(o.s - s) < SEG - 3 for o in tr.obstacles):
            continue                                   # 장애물 없는 구간은 건너뜀(인지·판단 둘 다 볼 거리가 적음)
        lane = int(rng.integers(2))
        sd = [(s - SEG, float(tr.lane_d(lane)))]
        spots.append(dict(seed=ms, variant='hard', near=0.0, s=s, nets=['random'], fails=[dict(net='random', result='pick', s=s, sd=sd)]))
    json.dump(dict(nets={}, n_maps=n, spots=spots), open(out, 'w'), ensure_ascii=False)
    for i, sp in enumerate(spots):
        print(i, sp['seed'], f"s={sp['s']:.1f}")


# ---------- 2) 구간 장면 + 가장 껄끄러운 신호등 ----------
def worst_light(tr, s0, s1, obstacles):
    """정지선 자리 s와 신호등(뒤 거리·높이·크기·뒤집기) 중 빨간 등이 가장 늦게 보이는 것. 두 차로 중 더 일찍 보이는 쪽을 그 자리의 값으로"""
    from common.interfaces import GREEN, RED, VehicleState
    import mission1.fake_perception as fpm
    fp = fpm.FakePerception(tr, np.random.default_rng(0), noise=False)
    front = 0.81
    obs_s = [o['s'] for o in obstacles]
    best = None
    for s in np.arange(s0 + 4.0, s1 - 2.5, 0.5):              # 출발 뒤 4m(속도가 붙은 뒤) ~ 구간 끝 2.5m 전
        if any(abs((s - q + tr.length / 2) % tr.length - tr.length / 2) < 1.5 for q in obs_s):
            continue                                           # 장애물 바로 옆 정지선은 빼기(서는 자리가 겹침)
        for back in (1.2, 1.6, 2.0):
            (p, h) = tr.xy(s + back, 0.0)
            nor = np.array([-np.sin(h), np.cos(h)])
            for z in (.70, .85, 1.05):
                for size in (1.0, 1.5, 2.15):
                    for flip in (False, True):
                        sg = -1 if flip else 1
                        fp.lamps = {s: {RED: (p + nor * .11 * size * sg, z), GREEN: (p - nor * .11 * size * sg, z)}}
                        first, ok = 0.0, True
                        for lane in (0, 1):
                            seen = lambda d, c: fp.lamp_seen(VehicleState(*tr.xy(s - d - front, tr.lane_d(lane))[0],
                                                                          float(tr.xy(s - d - front)[1])), d, c)
                            ok &= seen(0.3, RED) and seen(0.3, GREEN)
                            fd = next((d for d in np.arange(3.3, 0.25, -0.05) if seen(d, RED)), 0.0)
                            first = max(first, fd)
                        if ok and (best is None or first < best[0]):
                            best = (first, dict(s=float(s), back=back, z=z, size=size, flip=flip, x=float(p[0]), y=float(p[1]), yaw=float(h)))
    return best


def spec(found, rank, out):
    from mission1.hard_scene import KEEP, shifted
    from maps.trackgen import make_track
    from mission1.scene import scene_track
    sp = json.load(open(found))['spots'][rank]
    tr0 = make_track(sp['seed'], variant=sp['variant'])
    sf = sp['s']
    shift = tr0.xy(sf)[0]
    tr = shifted(tr0, shift)
    s0, s1 = sf - SEG, sf + SEG
    ins = lambda q: (q - s0) % tr.length <= (s1 - s0)
    obstacles = [dict(s=o.s, lane=o.lane, kind=o.kind, poly=(o.poly - shift).tolist(), height=.40, color=[.2, .3, .7], mesh=False)
                 for o in tr0.obstacles if np.abs(o.poly - shift).max() < KEEP]
    first, L = worst_light(tr, s0, s1, [o for o in obstacles if ins(o['s'])])
    st = tr0.stops[0]
    stop = dict(s=L['s'], painted=False, state='red', zone_len=st.zone_len, crosswalk_len=st.crosswalk_len,
                x=L['x'], y=L['y'], z=L['z'], yaw=L['yaw'], flip=L['flip'], size=L['size'])
    scene = dict(seed=700000 + sp['seed'] * 10 + rank % 10, hard=sp['seed'], variant=sp['variant'],
                 shift=[float(shift[0]), float(shift[1])], stops=[stop], obstacles=obstacles)
    # 출발: 구간 시작(차 앞 끝), 2D가 그 자리에서 달리던 차로
    sd = sp['fails'][0]['sd']
    d0 = min(sd, key=lambda q: abs((q[0] - s0 + tr.length / 2) % tr.length - tr.length / 2))[1]
    lane = int(np.argmin([abs(d0 - tr.lane_d(k)) for k in (0, 1)]))
    (x, y), h = tr.xy(s0 - 0.81, tr.lane_d(lane))
    trs = scene_track(scene)
    assert abs(trs.length - tr.length) < 1e-6                 # 장면 트랙 = 구간을 만든 트랙(같은 맵·같은 이동)
    json.dump(dict(scene=scene, spawn=[float(x), float(y), float(h)], seg_len=float(s1 - s0 - 0.5), light=stop,
                   source=dict(found=found, rank=rank, seed=sp['seed'], variant=sp['variant'], s=sf, nets=sp['nets'],
                               fails=[x['result'] for x in sp['fails']], lane=lane, red_first_seen_m=first)),
              open(out, 'w'), ensure_ascii=False, indent=1)
    print(f"맵 {sp['seed']}({sp['variant']}) s={sf:.1f}: 구간 {s0:.1f}~{s1:.1f}, 장애물 {len(obstacles)}개, 출발 차로 {lane}, "
          f"신호등 정지선 s={L['s']:.1f} 뒤 {L['back']}m 높이 {L['z']} 크기 {L['size']} 뒤집기 {L['flip']} → 빨강이 정지선 {first:.2f}m 앞에서 처음 보임")


# ---------- 3) run_nets.sh가 부름: 월드에 바닥·장면·신호등 넣기 ----------
def world(spec_path, base, out):
    import re
    from mission1.hard_scene import LOBBY_INSIDE, floor_sdf
    from mission1.scene import _gantry, scene_sdf
    sp = json.load(open(spec_path))
    xml = open(base).read()
    for n in ['tl_[a-z_]*'] + [re.escape(n) for n in LOBBY_INSIDE]:          # 바닥 그림 위 로비 가구·월드 신호등 빼기(촬영과 같음)
        xml = re.sub(rf'<model name="{n}">.*?</model>', '', xml, flags=re.S)
    draw = dict(sp['scene'], stops=[dict(t, state='none') for t in sp['scene']['stops']])   # 신호등은 따로(light_switch가 바꿈), 정지선만 그림
    strip = lambda s: re.sub(r'^<sdf[^>]*>|</sdf>$', '', s)
    light = f'<model name="test_light"><static>true</static>{_gantry(0, dict(sp["light"], state=os.environ.get("LIGHT", "red")))}</model>'
    return xml.replace('</world>', strip(floor_sdf(sp['scene'], out)) + strip(scene_sdf(draw, 'hard_scene')) + light + '</world>')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    procs = int(next((x[8:] for x in sys.argv if x.startswith('--procs=')), 4))
    if a[0] == 'find':
        find(a[1], dict(x.split('=', 1) for x in a[2:]), procs)
    elif a[0] == 'pick':
        pick(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 0)
    elif a[0] == 'spec':
        spec(a[1], int(a[2]), a[3])
    elif a[0] == 'world':
        sys.stdout.write(world(a[1], a[2], a[3]))
