"""정리 문서의 '4. 커브' 전체를 다시 만든다. 80%는 60%와 100% 사이를 이은 추정값(* 표시)"""
import io, contextlib, math
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import tables as T
F8 = 0.6            # 80%가 60%→100% 사이 어디인지. 직진 최고 속도(1.11, 1.20, 1.25)의 비율 0.64를 참고
PW = ('20%', '40%', '60%', '80%', '100%')
CH = {'왼쪽': (1.03, 2.26, 2.12, None, 2.29), '오른쪽': (1.09, 1.82, 2.07, None, 2.27)}
SEC = {'왼쪽': (2.0, 2.5, 2.0, 2.0, 2.0), '오른쪽': (2.0,) * 5}


def accel_speed(n):
    t, I, b, _ = T.imu(n); m0 = (t > -.25) & (t < -.02); m = (t >= 0) & (t < .8); a = I[m, 1] - I[m0, 1].mean()
    return t[m], np.r_[0, np.cumsum((a[1:] + a[:-1]) / 2 * np.diff(t[m]))]


D = {}
for k, n in T.C:
    g, w, off, R = T.W[k]; at, av = accel_speed(n)
    def sp(lo, hi, g=g, w=w, R=R, at=at, av=av):
        # 출발 0.5초 전에는 회전속도x반지름이 부정확해 앞뒤 가속도로 구한다
        return av[(at >= lo) & (at < hi)].mean() if hi <= .51 else w[(g >= lo) & (g < hi)].mean() * R
    r = lambda lo, hi, g=g, w=w: math.degrees(w[(g >= lo) & (g < hi)].mean())
    D[k] = dict(off=off, R=R, yaw=math.degrees(w.sum() * .005), end=w[(g >= off - .2) & (g < off)].mean() * R,
                sp=[sp(x, x + .25) if x + .25 <= off + .02 else None for x in np.arange(0, 2.4, .25)],
                rt=[r(x, x + .25) if x + .25 <= off + .02 else None for x in np.arange(0, 2.4, .25)],
                br=[r(off + x, off + x + .1) for x in np.arange(0, .85, .1)], bt=math.degrees(w[g >= off].sum() * .005))
    i = np.searchsorted(g, off); v0 = w[i - 20:i].mean() * R
    v = np.maximum(0, v0 - 1.75 * np.maximum(0, g[i:] - off - .08)); D[k]['nd'] = math.degrees((v / R).sum() * .005)
    D[k]['bv'] = [float(np.interp(x, g[i:] - off, v)) for x in np.arange(0, .85, .1)]
mix = lambda a, b: None if a is None or b is None else a + F8 * (b - a)
for s in ('왼쪽', '오른쪽'):
    a, b = D[s + ' 60%'], D[s + ' 100%']
    D[s + ' 80%'] = {q: ([mix(x, y) for x, y in zip(a[q], b[q])] if isinstance(a[q], list) else mix(a[q], b[q])) for q in a}
K = [f'{s} {p}' for s in ('왼쪽', '오른쪽') for p in PW]
star = lambda k: '*' if ' 80%' in k else ''
head = lambda first: f'| {first} | ' + ' | '.join(k + star(k) for k in K) + ' |\n|---' + '|---' * len(K) + '|\n'
row = lambda name, f: f'| {name} | ' + ' | '.join(f(k) for k in K) + ' |\n'
fm = lambda x, n: '-' if x is None else f'{x:.{n}f}'
o = "## 4. 커브 (최대 조향, 실차 배터리)\n\n**`*` 표시한 80%는 재지 않았고, 60%와 100%의 측정값 사이를 이어 추정한 값**\n\n"
o += "반지름은 차 중심(뒷축 가운데) 기준이고, 제동 중 드리프트로 돈 만큼을 뺀 값. 좌우 바퀴 간격 0.44m, 축간거리 0.59m 사용.\n\n"
o += "### 요약\n\n| 방향 | PWM | 시간(초) | 바깥 뒷바퀴 직선거리(m) | 전체 돈 각도 | **반지름(m)** | 앞바퀴 각도 | 끝 속도(m/s) | 옆 가속도(m/s²) |\n|---|---|---|---|---|---|---|---|---|\n"
for s in ('왼쪽', '오른쪽'):
    for p, c, t in zip(PW, CH[s], SEC[s]):
        d = D[f'{s} {p}']; o += f"| {s} | {p}{'*' if p == '80%' else ''} | {t} | {c if c else '안 잼'} | {d['yaw']:.0f}° | **{d['R']:.2f}** | {math.degrees(math.atan(.59 / d['R'])):.1f}° | {d['end']:.2f} | {d['end'] ** 2 / d['R']:.2f} |\n"
L, Rr = ([D[f'{s} {p}']['R'] for p in PW if p != '80%'] for s in ('왼쪽', '오른쪽'))
o += f"\n- 평균 반지름(측정값만): **왼쪽 {np.mean(L):.2f}m, 오른쪽 {np.mean(Rr):.2f}m**\n- 빨라질수록 반지름이 약 10% 커짐(왼쪽 {L[0]:.2f} → {L[-1]:.2f}m). 앞이 조금씩 밀리는 것으로 보임\n- 왼쪽 40%·60%·100%는 다 달린 뒤 굴러가던 중 벽을 감지해 긴급제동\n- 오른쪽 40% 1차의 직선거리 1.44m는 잘못 잰 값으로 제외\n"
o += "\n### 달리는 동안 시간대별 차 속도 (m/s)\n\n0.5초까지는 앞뒤 가속도, 그 뒤는 `IMU 회전 속도 × 반지름`으로 구함(커브에서는 초록 선으로 거리를 잴 수 없음).\n\n" + head('구간')
for i, x in enumerate(np.arange(0, 2.4, .25)): o += row(f'{x:.2f}~{x + .25:.2f}초', lambda k: fm(D[k]['sp'][i], 2))
o += "\n### 달리는 동안 시간대별 회전 속도 (도/초)\n\n" + head('구간')
for i, x in enumerate(np.arange(0, 2.4, .25)): o += row(f'{x:.2f}~{x + .25:.2f}초', lambda k: fm(D[k]['rt'][i], 0))
o += "\n### 제동: 모터를 끈 뒤 차 속도 (m/s)\n\n직진에서 잰 감속(약 1.75m/s²)으로 계산한 값.\n\n" + head('모터 끈 뒤')
for i, x in enumerate(np.arange(0, .85, .1)): o += row(f'{x:.1f}초', lambda k: '정지' if D[k]['bv'][i] < .01 else fm(D[k]['bv'][i], 2))
o += "\n### 제동: 모터를 끈 뒤 회전 속도 (도/초)\n\n바퀴가 잠겨 뒤가 옆으로 밀린다(드리프트). **차는 느려지는데 회전은 오히려 최대 25% 빨라진다.**\n\n" + head('모터 끈 뒤')
for i, x in enumerate(np.arange(0, .85, .1)): o += row(f'{x:.1f}~{x + .1:.1f}초', lambda k: fm(D[k]['br'][i], 0))
o += row('**제동 중 돈 각도**', lambda k: f"**{D[k]['bt']:.0f}°**") + row('드리프트가 없었다면', lambda k: f"{D[k]['nd']:.0f}°") + '\n'
p = '측정결과_20261211.md'; s = open(p).read(); i, j = s.index('## 4. 커브'), s.index('## 5. 장비 상태')
open(p, 'w').write(s[:i] + o + s[j:]); print(o)
