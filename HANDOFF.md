# HANDOFF (갱신: 2026-12-16 03:50)
옛 내용(12-14·12-15 시각별 기록 전부): `docs/mission1/HANDOFF_기록_20261216.md`. 브랜치 `mission1/bev-grid`. 사용자는 한국어, 답 끝에 확인 질문 2개 이상.

## 지금 상태
- **판단부 G 구조 처음부터 학습 중**(12-16 00:45 시작, 사용자 'G로 가자'): `mission1/decide.py` `NetG`(잔차, 23×25 지도, GroupNorm, 17.3M). 20에폭, 에폭당 약 28분, 끝 10:20쯤.
  - 명령: `DECIDE_ARCH=G python3 -m mission1.decide --fresh ~/cle53_data/m1_decide_bev 20`(회차 43개 97.8만 개). 에폭마다 `model.pt`·`models/freshG_e<N>.pt`, 로그 `~/cle53_data/m1_decide_G_fresh.out`.
  - 옛 그물 보관: `models/base_model_before_G_r42.pt`. `load_net`이 저장된 그물 구조를 알아봄(판단 노드·explain_*도).
- **자동 뒤처리 `~/cle53_data/g_after.sh`**: 10에폭 그물 작은 평가(`g_eval_e10.log`) → 20에폭 끝 작은 평가(`g_eval_e20.log`) → 멈춘 원인 분석(explain_fail) 이어 감 → 모드 decide(지킴이가 --resume으로 G 반복 학습 시작). 20에폭 평가가 옛 그물보다 나빠도 반복은 G로 다시 켬(사용자 03:05). 나쁘면 원인 파악.
  - 옛 그물 기준(회차 40): 작은 평가 어려운 맵 100·튼튼함 100·지연 6 → 99·90·6. 최종 비교는 작은 평가·지난 실패 344·매우 어려운 맵 500.
- **지킴이 모드는 pause 유지**: 다른 모드면 지킴이가 옛 판단부를 `--resume`으로 켜서 `model.pt`를 G 학습과 같이 씀. g_after.sh가 끝에 decide로 바꿈. 모드 바꾸기 `~/cle53_data/mode.sh <모드>`.
- **전방 인지 P9b32 유지**(추가 학습 안 함, 사용자 00:45): 자동 학습(`perc_loop.sh`)은 P10~P12 3번 연속 탈락으로 멈춤. 어려운 맵에서도 성공률 높았음.
- **후방 인지 R2q 채택 상태**(`rear_adopted.txt`). `rear_cycle.sh`가 R2를 새 조건으로 다시(R2q)·R4 검토 → 채택 → 3% 이하면 멈춤, 아니면 R5까지.
- **반복 회차 이름 어긋남**(`~/cle53_data/bridge_any2.sh`): 반복의 이름 N = 실제 판단부 회차 − 8(36 ← 44, 40 ← 48 …). best.json·`best_r<N>.pt`의 회차도 반복 이름. 실제 회차는 pipeline의 '[반복] … 실제 회차 m' 줄. 쓴 원본은 `r<m>_as_r<N>.pt`로 이름만 바꿈(지우지 않음).
- 결과 보고는 사용자에게 11~12시에 한꺼번에(Sonnet이 표·요약 초안 → 메인 검토).
- 시뮬 라이다 5 → 7.4 Hz는 다음 사진 촬영부터 바꿈(`src/simulation_pkg/models/prius_hybrid_ob2/model1.sdf` lidar `update_rate`, colcon build 뒤 install 쪽 cmp). 바꾼 뒤 Gazebo 검토는 이전과 조건이 달라지니 표에 적을 것.

## 정해진 규칙·결정(사용자)
- 판단부 속도 기준: 실차에서 전방·후방 인지와 같은 GPU로 돌 때 판단 한 걸음 **p99 20ms 이하**(3060 Ti 가정), 인지 초당 8장 유지. PPO로 넘어갈 때 가치 머리·확률 정책을 붙일 수 있게.
- **판단부는 G로 확정, H는 취소**(학습이 너무 느림).
- GPU 묶음 추론 `DECIDE_INFER=auto`(G만 GPU). 학습된 G(1에폭)로 cpu·gpu 2D 결과 같음 확인(맵 10개, 걸음당 12.5→2.9ms). 다르게 나오면 `decide_env`에 `DECIDE_INFER=cpu`.
- 판단부 되돌리기: 최신 그물에서 이어 가고, 크게 나빠질 때만(튼튼함 10판 넘게·평가 맵 5판 넘게 낮음, `BACK_ROBUST=10 BACK_EVAL=5`) 가장 좋은 그물로 되돌림.
- 가장 좋은 판단부는 4회차마다 큰 평가(공식 새 300 + 매우 어려운 맵 500 완주율 합)로 `best_watch.sh`가 `decide --set-best`로 정함. **옛 best는 지우지 않음**(`m1_decide_bev/best_r<회차>.pt`, best.json history).
- **빨간불은 학습으로만**: 판단부 출력 뒤 정지 규칙 안 둠(대회 감점). 빨간불 실패 지점은 3배로 뽑음.
- 매우 어려운 맵(extreme)은 **정답 운전사가 완주한 것만** 학습·평가에 씀. 반복 평가의 새 맵 500 = 그렇게 거른 맵. 학습용 목록 `~/cle53_data/extreme_train.json`.
- 정답 운전사 정지 감속 `expert.yaml` a_stop은 0.5 유지(실차 측정 결과 여유 있으면 1.0, 이상하게 학습되면 안 됨).
- 후방 인지 공식 후방 실패율 3% 이하면 후방 학습 멈춤. 채택 기준: 지금 채택 그물보다 낮은 실패율(1%p 안이어도).
- 인지 노드 카메라 구독 큐 1장(검토 사진 PNG 빠른 압축). 이후 Gazebo 검토는 '새 조건'.
- 그물 이름엔 늘 '전방 인지/후방 인지/판단부'를 붙임. 인지 그물은 회차마다 백업(`~/cle53_data/snapshots/perc_bev/`), 전전 그물까지 남김.
- 학습 속도 개선은 묻지 말고 적용(결과가 바뀌는 변경은 제안만). 성능은 `docs/mission1/성능기록/`에 한 줄씩.
- Gazebo 시험·영상 중엔 판단·인지 학습 둘 다 SIGSTOP, 촬영은 1000장 이상이면 노트북(CLAUDE.md 규칙).

## 다음 할 일 (우선순위 순)
1. G 학습 감시(10분 점검: `~/cle53_data/health.log`·`pipeline_1214.log`). 에폭이 안 늘거나 `[이상]`이면 원인 보고. 멈춘 원인 분석이 이어 가는지, 모드가 decide로 바뀌어 G 반복이 시작되는지 확인.
2. 10에폭(`freshG_e10.pt`)·20에폭 작은 평가 결과(`g_eval_e10.log`·`g_eval_e20.log`)를 옛 그물과 표로 비교 → 11~12시 보고(Sonnet 초안 → 메인 검토).
3. G 반복 시작 뒤 `decide_loop.sh`가 4회차마다 큰 평가·`best_watch.sh`·후방 검토를 이어 가는지, 반복의 '실제 회차'·이름 어긋남(N=실제−8) 확인.
4. 전방 인지는 다음 후보만 보류 중: 새 장면 촬영(노트북) 또는 검토 판 수 늘리기. 매우 어려운 맵 구간을 Gazebo로 만들어 전방 인지 검토(10구간)도 보류(노트북 못 쓰는 동안).
5. 실차(시험장은 대회 일주일 전만 가능): 측정 목록 `docs/mission1/실차_측정목록.md`(출력 줄이기 제동 `drive_run.py --cut`, 라이다 회전 속도 다시 재기(12-11 7.4 Hz), 실차 인지 초당 장수, 무게·높이 등). 사양·실측 `docs/mission1/mission1_spec.md`.
6. 실차 카메라 각도 확인: 정지선 앞 0.3m에 섰을 때 신호등이 화면 위로 벗어날 수 있음(대회장 실측 때).

## 주요 파일·도구
- `mission1/decide.py` : 판단부 학습·평가(`NetG`, `--fresh`, `--resume`, `--set-best`). `mission1/explain_fail.py` : 실패 원인 분석(IG·FA + 정답 운전사)
- `~/cle53_data/decide_loop.sh`·`loop_lib.sh`·`spots_add.py` : 반복(4회차마다 새 맵 평가 → 원인 분석 → 실패 지점 `fail_spots_2d.json`에 더함), 결과 `~/cle53_data/loop/`
- `~/cle53_data/decide_env` : 판단부 환경 변수(`DECIDE_INFER`, `BACK_ROBUST`, `BACK_EVAL`, `EVAL_PROCS=10`, `EVAL_EVERY=2` 등)
- `~/cle53_data/mem_guard.v9.sh` : 메모리 지킴이(램 2GB 남김, 3GB 이상 10분이면 늘림, 1.5GB 미만 줄임). `mode.sh` : 모드 바꾸기(perc·decide·both·gazebo·shoot·pause)
- `~/cle53_data/g_after.sh` : G 학습 뒤 자동 처리(작은 평가는 `g_small_eval.py`). `check_brief.md` : 10분 점검 지시서(Sonnet용, 읽기 전용, 이상 없으면 '없음').  `bridge_any2.sh` : 반복 평가 그물 이름 잇기. `best_watch.sh` : 가장 좋은 판단부 정하기
- `~/cle53_data/perc_loop.sh`(전방 인지 자동 학습, `PERC_WORKERS=4`)·`review_net.sh`(Gazebo 검토, 후방 그물 = rear_adopted)·`rear_cycle.sh`(후방 인지 R 학습·검토)
- `~/cle53_data/progress.py` : 진행 창(`gnome-terminal --title=학습진행 -- python3 ~/cle53_data/progress.py`). `health.sh` → `health.log`(10분 검사, `[이상]` 줄, GPU 60% 미만 10분이면 표시)
- `docs/mission1/실차_측정목록.md`·`mission1_spec.md`·`인지부_학습규칙.md`·`판단부_학습규칙.md`·`성능기록/`·`다른노트북_촬영.md`
- 백업·기록: `~/cle53_data/pipeline_1214.log`, `snapshots/decide_bev/`·`snapshots/perc_bev/`, 판단부 `m1_decide_bev/log.txt`·`progress.txt`

## 주의(함정)
- `pgrep -f`/`pkill -f` 금지(자기 명령줄에 걸림). PID·세션(`pkill -s <sid>`)으로.
- `git commit -a` 금지: 작업 폴더에 사용자 미커밋 변경이 많음. 바꾼 파일만 add.
- 지킴이는 메모리 1.5GB 아래면 판단부를 재시작해 진행 중 학습 에폭을 잃음. 인지 학습과 겹치면 램 부족. 판단부 학습은 GPU 메모리 1.5GB 없으면 CPU로 감(느림).
- 지킴이 v9는 다음 회차 주행이 막 시작(progress '주행 3/30 이하')일 때만 일꾼을 늘림(회차 저장 직후 재시작이 학습·평가를 날렸음).
- Gazebo 검토 중 CPU 많이 쓰는 일 금지(인지 초당 8장 미만이면 그 판은 조건 미달로 표시). 검토 결과에 인지 초당 장수를 적을 것.
- 동시에 두 시뮬 금지. 병렬 촬영 이 컴퓨터는 최대 3칸. 끝나면 `ps -eo pid,cmd | grep -E "simulation_sender|camera_sim|gzserver"`가 비어야 함.
- 모델·월드·launch 수정 뒤 `colcon build --packages-select simulation_pkg`, install 쪽 `cmp` 확인.
- 이 컴퓨터(RTX 3060 Ti)는 밤 점광원 16개를 다 그려 노트북 밤 사진(30~40)보다 밝음(원인 추정, 사용자 판단 필요).
- 새 세션이면 10분 점검 cron을 다시 걸 것(`health.sh`·지킴이는 세션과 별개로 돌고 있음).
