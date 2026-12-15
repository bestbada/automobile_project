# HANDOFF (갱신: 2026-12-15 00:10) — 맨 위 이 절이 최신

## 12-15 04:00 할 일 메모(사용자)
- **19:07 지킴이 v9**(`~/cle53_data/mem_guard.v9.sh`): v8의 '회차 막 끝남'은 회차 주행 데이터가 저장된 순간(=학습 시작)이라, 일꾼 늘리기 재시작이 그 회차 학습·평가를 날렸음(18:55 판단부 회차 38 학습·평가 잃음, 데이터는 남아 회차 39 학습에 들어감). v9는 다음 회차 주행이 막 시작(progress '주행 3/30 이하')일 때만 늘림. 나머지 규칙 같음. 전방 인지 P8b32 탈락(1.20%), P9b32 검토 중
- **17:10**: 전방 인지 P6b32 채택(새 조건 0.78% < P5b32q 0.92%), P7b32 학습 중. perc_loop 다시 켬: 학습 일꾼 4(`PERC_WORKERS=4`, 램 부족으로 지킴이가 판단부 재시작하던 것), 다시 켜도 이어 감(`perc_lineage.txt`, 다음 번호 자동). 반복이 기다리는 평가 그물은 `bridge_any.sh`가 이어 줌(재시작으로 평가 회차를 건너뛰면 다음 평가 그물을 r<N>으로 복사, 로그에 남김). 판단부 17:08 새 코드로 다시 켬(회차 37~)
- **16:20 학습 속도 개선 적용(결과 같음, 0933d7c, Fable 조사 보고 기반)**: 2D 걸음 `bev.cells` 1차원 열쇠(2.4→0.6ms)·`judge.min_clearance` 아래 한계로 먼 장애물 건너뜀(3.6→0.5ms) → 걸음당 약 26% 빠름(학습 주행·작은 평가·큰 평가·거르기·explain_fail 모두) / `extreme_maps` 완주 다 차면 멈춤(거르기 약 23% 줄음) / `train_device` GPU 모자라면 30분까지 기다림(CPU 학습 방지) / 작은 평가만 일꾼 10(`EVAL_PROCS=10`, decide_env). 판단부는 지금 검토 끝나면 `restart_after_review.sh`가 다시 켬.
  안 한 것(후보): 씨앗 거르기를 학습 중 미리 하기, 학습 데이터 칸 번호만 넘기고 GPU에서 칠하기(학습 중 CPU 6코어 풀림), 큰 평가 동안 GPU 학습 안 멈추기, 지킴이가 학습 에폭 중 재시작하지 않게, 전방 인지 일꾼 4(PERC_WORKERS). 결과 바뀌는 것(제안만): 작은 평가 4회차마다, 회차당 에폭 줄이기, 판단부 AMP
  실수: 16:13 P5b32q 검토 morning_A 중에 테스트를 돌려 인지 초당 7.4장(8 미만) → 그 판은 조건 미달로 표시할 것. 검토 중엔 CPU 많이 쓰는 일 금지
- **16:10 적용(사용자: 묻지 말고 적용, 물으면 설명)**: ① 코드 검토 7개 고침(dac68de, PR #3 댓글) ② 인지·판단 실행 속도 1~4(dd53ab3: sensor_grid 넘파이 빠른 판은 인지 노드만, prep_gpu, inference_mode, array 메시지) → 이후 Gazebo 검토는 '빠른 인지' 조건(P5b32q부터) ③ PR #3 main에 merge commit으로 합침(89ed69b, CLAUDE.md 충돌은 브랜치 쪽 v8로) ④ 판단부 다시 켬(16:07, 회차 36부터), 반복의 '회차 32' 평가는 회차 36 그물(bridge_r32.sh). 
  주의: 지킴이가 메모리 1.5GB 아래면 판단부를 재시작해 진행 중 학습 에폭을 잃음(16:03 회차 34 학습 잃음). 전방 인지 학습과 겹칠 때 램 부족. 판단부 학습은 GPU 메모리 1.5GB 없으면 CPU로 감(느림)
- **전방 인지 자동 학습(사용자 15:50)**: `~/cle53_data/perc_loop.sh` P5b32에서 P6b32 이어 학습(묶음 = mixP5 + 지금·바로 전 채택 그물 틀린 사진 ×3, `perc_mix.py`가 겹치는 장면 번호 바꿈) → P5b32를 새 조건으로 다시 검토(P5b32q, 비교 기준) → P6 검토 → 거르기 전 실패율이 낮으면 채택(`perc_adopted.txt`) → P7 … 3번 연속 탈락이면 멈춤. 검토는 Gazebo·판단부 큰 평가가 없을 때. `review_net.sh` 후방 그물 = rear_adopted(R2q), 옛 판 review_net.v1.sh
- **나중에 할 일(사용자 15:45 보류)**: 매우 어려운 맵 구간을 Gazebo로 만들어 전방 인지 P5b32 검토(10구간) → 실패 많으면 촬영 → 판단부 평가 중 GPU로 이어 학습(P6). 노트북을 못 쓰는 동안은 판단부 학습 시간을 뺏지 않게 보류. 촬영 1000장 이상이면 노트북
- **판단부 되돌리기 규칙 바꿈(사용자 15:10, 3a51ab6)**: 되돌리지 않고 최신 그물에서 이어 감. 크게 나빠질 때만(튼튼함 10판 넘게·평가 맵 5판 넘게 낮음, decide_env `BACK_ROBUST=10 BACK_EVAL=5`) 가장 좋은 그물로 되돌림. 가장 좋은 판단부는 4회차마다 큰 평가(공식 새 300 + 매우 어려운 맵 500 완주율 합)로 `~/cle53_data/best_watch.sh`가 `decide --set-best`로 정함. **예전 가장 좋은 그물은 지우지 않음**(`m1_decide_bev/best_r<회차>.pt`, best.json history). 15:15 회차 24 그물(공식 새 300 91.3%)에서 다시 출발. 회차 32 학습이 끊겨 반복의 '회차 32' 평가는 회차 34 그물(`bridge_r32.sh`가 r34→r32 복사)
- 배치 B 영상(15:00): 최고 조합 `~/cle53_data/videos/gz_B_1lap_P5b32_R2q_r24.mp4`(완주), 처음 그물 `gz_B_1lap_first_e20_r1.mp4`(근접 실패). 영상 도구 고친 판은 scratchpad(재부팅하면 사라짐): `gz_try_b.sh`, `pb_rec2.sh`(녹화 직전 되감기·멈춤 → 3초 뒤 재생), `compose2.py`(BAR_BOX·BAR_ENDS 창 배치값)
- **시뮬 라이다 5 Hz → 7.4 Hz(실차 실측)**: 다음 사진 촬영 때부터 바꿈(지금 진행 중인 후방 검토·반복 평가 조건은 그대로). `src/simulation_pkg/models/prius_hybrid_ob2/model1.sdf` lidar `update_rate` 5 → 7.4, colcon build 뒤 install 쪽 cmp. 바꾼 뒤 Gazebo 검토는 이전 검토와 조건이 달라짐(표에 적기)
- **[04:45 수정, 사용자 승인] 인지 노드 카메라 구독 큐 5장 → 1장 + 검토 사진 PNG 빠른 압축(무손실 그대로, 71→48ms/장)**. 이후 Gazebo 검토는 '새 조건'. 후방은 `~/cle53_data/rear_cycle.sh`가 R2를 새 조건으로 다시(R2q)·R4 검토 → 채택(`rear_adopted.txt`) → 3% 이하면 멈춤, 아니면 R5까지(사용자) 이어 학습. `decide_loop.sh` 시작 때와 바퀴마다 부름
- **클리어 뒤 이어서 할 일(04:10)**: ① R2·R3 후방 검토 결과 보고(감시: `grep "후방 비교\|검토 끝" ~/cle53_data/pipeline_1214.log`), R1 13.81%와 비교 → `docs/mission1/성능기록/후방인지.md`에 줄 추가·커밋. `rear_after_review.sh`가 R4 학습을 시작했는지 확인 ② 회차 24 뒤 `after4_offrand.sh`가 공식+장애물 무작위 300(30300~)·빨간불 300(40000~) 평가(07:30~08:00 예상) → 회차 15(80.3%)와 비교, 성능기록/판단부.md, `~/cle53_data/loop/*_why/표.md` 원인 요약. 빨간불 통과가 안 줄면 '정지 걸음 2배로 뽑기' 추가(사용자 승인됨) ③ 그 뒤 `decide_loop.sh`가 4회차마다 반복
- **매우 어려운 맵(extreme, 사용자 05:00~05:15)**: `maps/track.yaml` extreme + `trackgen.chicane_center`·`light_block_obstacles`(연속 S자 4~5개·출렁 직선·좁은 장애물·신호 앞 장애물, 길이 30~75m). 정답 운전사가 완주하는 씨앗만 씀(`mission1/extreme_maps.py`). 기존 맵 지문 그대로 확인.
  정답 운전사 고침 `EXPERT_LC_EXACT=1`(커브 위 차로 변경 길이를 실제 곡률로, 기본 꺼짐) 조정 중. 결정(사용자 05:15): ① 회차 24 평가 뒤 반복 시작 때 판단부 학습 맵을 어려운 절반 + 매우 어려운 절반으로 ② 고친 정답 운전사는 기존 어려운 맵 100·공식 트랙에서 나빠지지 않으면 같이 씀(나빠지면 매우 어려운 맵에만) ③ 생성기는 정답 운전사 완주 비율 50% 이상 되게 난이도 조정. **학습·평가에 쓰는 매우 어려운 맵은 정답 운전사가 완주한 것만(사용자 05:25)**, 정답 운전사는 최대한 많이 통과하게 조정. 반복 평가의 새 맵 500 = 정답 운전사로 거른 매우 어려운 맵. [05:25] 차로 변경 길이 고침(LC_EXACT)은 오히려 완주 16→7/30이라 되돌림: 실패 원인은 '차로가 번갈아 놓인 연속 장애물 간격이 기하학적으로 모자람' → 생성기에 gap_switch 추가. 조정 결과(06:50): gap_switch 3.0·커브 60~110°·장애물 6~10·길이 35~100m(75m 상한이면 맵 못 만드는 씨앗 생김), 정답 운전사 pass_gap 0.25→0.10(expert.yaml, 매우 어려운 맵 55→58/80, 어려운 맵 100·공식 A·B 그대로 완주). narrow_gap 12cm는 +4/−4로 이득 없어 안 씀. 남은 실패는 배치가 너무 좁은 맵(계획 여유 6~7cm)·지그재그 빠듯 → 거름. 커밋 945b395. 학습용 목록 `~/cle53_data/extreme_train.json`(씨앗 100000~100599) 만드는 중. 완주 맵 100개 그림 보여 드리기
- **인지·판단 속도 개선**(04:55, Fable 탐색 중): 적용은 후방 R5 검토 끝난 뒤(사용자). 판단 간격은 0.1초 타이머 유지 추천(학습은 인지 지연만 무작위 `LAG_P`, 판단 간격은 고정)
- **실차 측정은 `docs/mission1/실차_측정목록.md`에 명령까지 정리**(출력 줄이기 제동 `drive_run.py --cut`, 라이다 Hz, 실차 인지 초당 장수, 무게·높이 등). 아래 줄도 거기 들어 있음
- **실차 시험(2주 뒤) 항목 추가**: 라이다 회전 속도 다시 재기(12-11은 7.4 Hz, 모터 PWM 설정이 바뀌면 달라짐). 사양·실측은 `docs/mission1/mission1_spec.md`

## 12-15 03:05 현재
- 큰 평가 끝(판단부 회차 15): ① 어려운 맵 1000 97.2%, ② 공식+장애물 무작위 300 80.3% (`docs/mission1/성능기록/판단부.md`). ② 실패 59판 원인 = `docs/mission1/추적/판단부_큰평가2_IGFA/`(`mission1/explain_fail.py`), ① 분석 `~/cle53_data/explain_fail_hard/`
- 판단부 회차 18이 가장 좋은 판단부(평가 99, 튼튼함 88, 지연 6/6, 실패 지점 39/40). 02:56 다시 켬(`EXPERT_SEEN=1 SPOT2D=6 PREV_DROP=0.2`, ce64009)
  - 직전 경로 지우기(학습 때 20% 걸음), 큰 평가 실패 지점 86곳(`~/cle53_data/fail_spots_2d.json`, ① 27 + ② 59, 정답 운전사가 통과한 것만)
  - 실패 지점 목록은 회차 19 시작 뒤 만들어져 연습 맵은 회차 20부터 들어감
- **빨간불은 규칙 없이 학습으로만**(사용자 03:20, 대회에서 빨간불 통과는 감점): 판단부 출력 뒤 '빨간불+정지선 가까우면 0' 규칙은 안 둠. 대신 `fail_spots_2d.json`에서 빨간불 실패 지점 8곳을 3배로(86→102곳, 원본 `fail_spots_2d.before_red3.json`)
- **후방 인지(사용자 03:35~03:40)**: `rear_review_r23.sh` 판단부 회차 20 학습 끝나면 R2·R3 Gazebo 공식 10판씩(판단부 회차 15, R1 검토와 같은 조건) → `rear_after_review.sh` 실패율 가장 낮은 그물 채택(R1 13.81%보다 낮아야) → 새것이면 R4 이어 학습(채택 그물 + 바로 전 R1 틀린 사진). 반복 평가에도 공식 새 300판 추가(30600~)
- 후방 다음 검토(R4~)는 `decide_loop.sh`가 반복 평가 직후 판단부가 멈춘 김에 `rear_review.sh R4`로 돌림(사용자 03:45). 채택 기준: 지금 채택 그물보다 공식 후방 실패율이 낮으면(1%p 안이어도). 채택·다음 학습은 Claude가 결과 보고 진행. **후방 인지 공식 후방 실패율 3% 이하면 후방 학습 멈춤**(사용자 03:50)
- **반복(사용자 03:30)**: `after4_offrand.sh`(회차 24 → 공식 새 300 + 빨간불 많은 맵 300 → 원인 분석·실패 지점 더함) 끝나면 `decide_loop.sh` 자동 시작: 4회차마다(28, 32, …) 새 어려운 맵 1000(21000~, 22000~ …) + 지난 평가 실패 다시 → `explain_fail`(IG·FA + 정답 운전사) → 정답은 완주한 실패를 `fail_spots_2d.json`에(빨간불 3배). 결과 `~/cle53_data/loop/`, 줄은 pipeline_1214.log. 공용 함수 `loop_lib.sh`, `spots_add.py`. 7일까지
- (옛) `after4_offrand.sh`: 회차 24 평가(models/r24.pt, 사용자 03:10: 실패 지점 연습 4회차 채움) 뒤 판단부 멈추고 공식 트랙 장애물 무작위 **새 300판(30300~)만**(사용자 03시) — 회차 24 그물 + best(다르면)

## 12-15 00:10 현재
- **실차 측정(2주 뒤, 사용자)에 넣을 것**: 출력을 50·30·0%로 줄여 서는 제동의 감속·뒷바퀴 영상(직진·커브). 바퀴 잠김(1.85)·커브 드리프트는 12/11에 재서 모델에 있음, '출력 줄이기 제동'만 시뮬 추정(안 잠기고 1.85까지).
  결과에 여유가 있으면 정답 운전사 정지 감속 `expert.yaml` a_stop 0.5 → 1.0(정지마다 약 0.6초 단축). **그때까지 0.5 유지**(사용자 00:10: 이상하게 학습되면 안 됨)
- 정답 운전사 '보이는 신호만'(`EXPERT_SEEN=1`, 8f8bb96)은 만들고 2D 확인(다른 맵 10구간 모두 정지)만, 판단부 학습에 켤지는 사용자 결정 대기
- 다른 맵 Gazebo 10판(전방 인지 P5b32 + 후방 인지 R1 + 판단부 회차 16): 완주 2, 빨간불 통과 8 — `gz_hard.worst_light`가 '가장 늦게 보이는 신호등'(정지선 0.9~1.46m 앞에서야 보임)을 골라 넣은 탓. 이탈·장애물 실패는 거의 못 봄 → 무작위 신호등으로 다시 할지 사용자 결정 대기. map4는 정지 뒤 빨간불 출발(원인 미확인)
- 후방 인지: **R1 채택**(공식 13.81% < pairAll 17.50%, 다른 맵 12.67%). R2(R1에서, 틀린 사진 = R1 + 바로 전 pairAll 것, 사용자 규칙) 2D 숫자 R1과 거의 같음, Gazebo 검토·R3는 사용자: 아직 안 함
- 판단부: 회차 18 학습 끝, 큰 평가 끝날 때까지 멈춤(`hold_decide_for_eval.sh`). `restart_decide_best.sh`가 회차 18 평가 뒤 '가장 좋은 판단부' 기록(b398cdd, 지연 시험 완주 우선, 2번 연속 나쁘면 되돌림) 적용해 다시 켬. 격자 흐림 GPU(7d7448a) 적용됨
- 큰 평가(판단부 회차 16, 어려운 맵 1000 + 공식 트랙 장애물 무작위 300, 실선 밟음): `~/cle53_data/eval_big_latest.log`, 끝나면 pipeline_1214.log에 한 줄. 실패는 규칙 7(원인 가림) 뒤 `fail_spot.py --2d`로 연습에 넣음
- **큰 평가 뒤 순서(사용자 01:10)**: ① 1000 끝 → ①·② 결과 표 한 번에 보고 + `docs/mission1/성능기록/판단부.md` → 실패를 종류·자리로 묶어 원인 가리기(2D는 판단, 대표 자리는 Gazebo로 인지 여부) → 재학습(실패 지점 `fail_spot.py --2d`, 가장 좋은 판단부 기준) → **새 맵 1000개(씨앗 21000~21999) + 공식 트랙 장애물 무작위 새 300(30300~30599)으로 다시 큰 평가** → 전·후 비교 표
  **후방 인지 같이(사용자 01:20)**: 판단부 반복 중 여유가 있으면(GPU가 놀 때, 큰 평가 중엔 빼고) 후방 인지도 같이: R2 Gazebo 검토(공식 10, 다음 Gazebo 때 묶음) → 나으면 채택 → 지금 + 바로 전 그물 틀린 사진으로 R3 … (후방 학습은 GPU, 일꾼 4)
  **반복(사용자 01:15)**: 판단부 재학습 4회차 → 새 맵 500(사용자 04:50 1000→500, 매번 새 씨앗: 21000~, 21500~, …) + 공식 장애물 무작위 새 300 → 틀린 것 고르기·원인 가리기 → 재학습 4회차 → … 계속
- 진행 보기 창 `~/cle53_data/progress.py`에 '지금 진행 중인 작업' 목록. 지킴이 v8, health.sh GPU 60% 기준(main f7eb33d)

## 20:47 현재: 후방 인지 학습 바로 + 검토
- 후방 인지 R1 학습 중(`rear_r1.sh`, 후방 인지 pairAll에서 10에폭, P5 검토 틀린 후방 사진 238장 ×3, 끝나면 `rear_r1.done`). `rear_focus.sh`(v2)는 찾기 동안 모드 shoot, 맵·공식 Gazebo 뒤 후방 인지 R2(R1에서, 틀린 사진 전부) → R2 검토 → '후방 비교' 줄. 옛 판 rear_focus.v1.sh
- 검토 판단부 = 판단부 최신(사용자). 판단부 r11 vs 최신 같은 조건 2D 비교 `~/cle53_data/cmp_decide_r11_latest.log`(스크립트 scratchpad/cmp_decide.py) → 표로 사용자에게(사용자가 판단). 그때까지 판단부 학습 멈춤(사용자)

## 20:25 현재: 후방 검토 위주 + 다른 맵(사용자 20:15~20:20)
- `~/cle53_data/rear_focus.sh`(20:22 시작): 'P5b32 검토 끝' 기다림 → 후방 채점 `mission1/gz_rear.py`(새) → 다른 맵 구간 10판(`gz_maps/spec_0~9.json`, `gz_hard pick`로 어려운 맵 무작위 20m, 날씨 돌림, HARD_SPEC Gazebo 첫 실행) → 후방 R1 이어 학습(pairAll 묶음 + 틀린 후방 사진 ×3, 10에폭) → R1로 공식 10 + 맵 10 다시 → '후방 비교' 줄
- 인지 노드가 SAVE 때 후방 사진도 저장(`shots/rear/`, rear.jsonl의 img). gz_failures가 HARD_SPEC 장면 앎
- 후방 실패 기준 3cm·3°, 차로 바꾸는 중도 채점(사용자 20:30). P3 검토 후방 19.7%(604/3068), 5cm·5°였으면 6.5%. 출발 직후 차로 바꿀 때·커브 이탈 직전에 몰림
- 전방 인지 P5b32 채택(20:36, 거른 뒤 13/1233=1.05% < 전방 인지 P3b32 1.07%, 신호 실패 0). 그물 이름엔 늘 전방 인지/후방 인지/판단부를 붙일 것(사용자)
- 다른 맵은 판단부 r11 + 판단부 최신(회차 16 학습 뒤 model.pt, `snapshots/decide_bev/latest_for_find_1214.pt`) 2D 실패 자리(`gz_hard find` → `gz_maps/found_r11.json` → `use_0~9.json`, 모자라면 무작위 spec_i, 사용자 20:30). find는 P5 검토 뒤 모드 gazebo 동안 6프로세스
- 상태줄 아래 줄에 학습·검토·판단 진행 표시(`~/plugins/handoff-guard/scripts/statusline.py`)

## 18:10 현재 (사용자 21:00 복귀 전 자동 진행)
- 검토 10판(인지 + 후방 pairAll, 판단 r11) 걸러낸 실패율: pairAll e30 4.9%(56/1136) → 규칙 3 이어 학습 P1 배치16(5e-5) 2.1%(20/965), **배치32(1e-4) 1.4%(15/1036) 채택** (hard2 2.1%보다 낮음)
  - 평가 숫자는 셋 다 비슷(차선 3cm 98%, 신호 99%, obs재현 89%). 배치32 GPU 87%(16은 77%)
  - 뺀 사진 목록 `~/cle53_data/m1_shots_gzfail_<이름>/claude_drop.txt`(빨간불 정지 중 같은 자리 중복, 램프 화면 밖·가장자리 정답 틀림). 신호 실패는 모두 정답 틀림이었음 → 정답 만드는 쪽(램프 보임 판정) 고칠 거리
  - 배치 B는 어느 그물이든 s≈27 커브 이탈, 배치 A는 장애물 근접(최소 6~7cm) → 판단부 r11 약점(이전 기록과 같음)
  - 인지 노드 초당 7.7~8.4장(기준 8 근처, 후방 그물 같이 돌린 영향 확인 필요)
- 2회차 P2b32(P1b32에서, 배치32): 평가 차선RMSE 3.33(나빠짐)·신호 99.29, 검토 거른 뒤 1.70%(21/1236) > 1.45% → **P1b32 유지**(아침 A 완주·A 3판 1.75바퀴는 더 좋았음)
- **3회차 P3b32 채택**(19:10): 검토 거른 뒤 0.78%(8/1028), 평가 차선RMSE 3.11·신호 99.39. 남은 8장은 모두 배치 B 커브 이탈 순간의 선(line). 신호 실패 7장은 모두 정답·판정 틀림
## 20:15 현재
- **새 세션이면 먼저**: 10분 점검 cron 다시 걸기(health.log·pipeline_1214.log 확인, 세션 cron은 세션과 함께 사라짐). health.sh(7일)·지킴이·p5_train.sh·restart_decide_eval2.sh는 세션과 별개로 돌고 있음
- 남은 할 일: P5 검토 끝나면('P5b32 검토 끝' 줄) m1_shots_gzfail_P5b32 거르기(같은 기준: 빨간불 정지 중 중복은 판마다 1장, 판정 가짜 실패만 뺌. 신호는 고친 정답이라 그대로 셈) → P3(1.07%)와 비교해 채택 → 21시 보고
- 사용자 답 대기: 인지 학습 중 판단부 일꾼 미리 줄일지, 옆 향한 신호등 장면 따로 촬영할지
- **신호 정답 고침**(사용자 20시 "화면에 안 보이면 없음", add363d): 등 중심 한 점 → 등 원판 9점, 절반 이상 보이면 채점·절반 미만 채점 안 함. 이전 '정답 틀림' 판정 중 역광 빨강(램프 화면 안, 눈부심에 묻힘)은 내 착오였음 → 진짜 실패. 옆 향한 신호등을 초록으로 본 것도 진짜 실패(위험)
- 고친 정답으로 다시 고른 실패율(m1_shots_gzfail_*_v2): P1b32 1.83%, **P3b32 1.07%(유지)**, P4b32 1.20%
- 5회차(20:08~): `p5_train.sh` P3b32에서 틀린 사진 ×3·평소 2400(사용자 승인), 묶음 mixP5 → 검토 자동(review_P5b32). 검토는 판단부 회차와 맞추지 않음(사용자)
- 판단부 평가 2회차에 한 번(사용자): decide.py EVAL_EVERY, decide_env에 EVAL_EVERY=2(백업 decide_env.bak_2010). `restart_decide_eval2.sh`가 회차 17 학습 끝(model.pt 저장)에 판단부를 다시 켜 적용
- 판단부가 오후에 느렸던 이유: 검토 6번(약 2시간 10분 멈춤) + 13:56~20:01 일꾼 4개(인지 학습 중 메모리 부족으로 못 늘림)

- 4회차 P4b32 결과(19:40): 평가 차선RMSE 3.24, 검토 거른 뒤 1.20%(11/913) > 0.78% → **P3b32 유지(현재 최선)**. P4는 램프 화면 밖 빨간불을 초록으로 본 사진 1장(위험). 이어 학습은 여기서 멈춤: 회차마다 차선 RMSE 늘어남(2.47→2.69→3.33→3.11→3.24), 규칙 3 숫자(배수 5·평소 1200) 바꿀지 사용자 답 대기
- (지난) 4회차(19:12~): `~/cle53_data/p4_train.sh` P3b32에서 P1+P2+P3 틀린 사진(44장×5) 묶음 mixP4 → 검토 자동(review_P4b32). 백업: pairAll_e30·P1b32(전전)·P3b32(전)·P4(진행)
- (지난) 3회차(18:45~): `~/cle53_data/p3_train.sh` P1b32에서 P1b32+P2b32 틀린 사진(36장×5) 묶음 m1_shots_mixP3 → 검토 자동(review_P3b32). 차선 RMSE가 회차마다 늘어남(2.47→2.69→3.33) 주의
- (지난) 2회차: `~/cle53_data/p2_train.sh` P1b32에서 배치32 10에폭(묶음 m1_shots_mixP2) → 끝나면 `review_net.sh P2b32` 검토 자동
- pairAll용 묶음 도구는 `~/cle53_data/build_mix_pair.py`(build_mix.py는 옛 mix5·옛 트러스 기준이라 안 맞음), 틀린 사진 그림은 `~/cle53_data/fail_sheets.py`
- 백업 snapshots/perc_bev: pairAll_e30.pt(전전), P1b16_e10.pt, P1b32_e10.pt(전), P2b32_e10.pt(진행)

## 12:10 현재
- pairA 20에폭 끝(07:16): 전방 차선3cm 97.01·신호 99.40·격자재현앞 97.42·obs재현 87.84, 후방 위치 중앙 1.62cm·90% 4.36cm·방향 중앙 1.02° (평가 장면 % 5 == 4라 예전 그물과 직접 비교 불가)
- 노트북 57묶음 받기 성공(09:25). 이 컴퓨터 몫 5묶음이 4칸 시간 초과로 모자라 09:25 멈춤(1,310장 ≥ 1000) → 사용자 12:05 허락: 이 컴퓨터 3칸으로 다시 찍고 바로 pairAll 30에폭 이어 학습(`after_all.sh` 진행 중, 모드 shoot)
- 규칙: 이 컴퓨터 병렬 촬영 최대 3칸(main b2bf42a, 브랜치 d3fea27)
- 10분 검사: `~/cle53_data/health.sh`(→ `health.log`, 이상은 '[이상]' 줄, 7일) + 세션 cron(10분마다 Claude가 읽고 조치, 세션 끝나면 사라짐 → 새 세션이면 다시 걸 것)
- `~/cle53_data/review_pairAll.sh` 대기 중: 합친 학습 끝나면 Gazebo 검토 10판(인지 pairAll + 후방 REAR_NET, 판단 r11, 모드 gazebo) → `gz_failures` → `m1_shots_gzfail_pairAll`(Claude가 걸러야 함, 규칙 2)
- **밤 사진 밝기 문제**(12:55 발견): 이 컴퓨터에서 찍은 밤 6묶음(map_night_normal/occl_ppl, hard_night_normal/occl_ppl, lighta/lightb_night_ppl)이 평균 밝기 110~150(노트북 밤 30~40, 낮은 두 컴퓨터 비슷). 월드 파일·해 설정 같음 → 렌더링 차이 추정(확인 필요). 사용자: 학습은 계속, 합친 학습 끝난 뒤 검토 전에 원인 확인. `review_pairAll.sh`가 `~/cle53_data/night_ok`를 기다림(확인 뒤 Claude가 만듦). 못 고치면 노트북 재촬영·밤 검토 노트북에서 할지 사용자 답 대기
- **사용자 21:00까지 부재(13:20 결정)**: Claude가 보폭 조정·메모리 보며 인지부 위주 진행. 순서: 30에폭 끝(15:40쯤) → train.py GPU 짧은 시험·커밋 → 밤 렌더링 원인(공용 파일 건드리지 말 것, 이 컴퓨터만 바뀌는 방법만) → 검토 10판(밤 포함, 밤 경과 지켜봄) → 틀린 사진 거르기 → 규칙 3 이어 학습 10에폭 배치 16(5e-5) vs 32(1e-4)(틀린 사진 적어도 진행) → 나은 쪽 검토. 판단부는 함께 돌림. **학습 회차마다 인지 그물(전방·후방) 백업** `~/cle53_data/snapshots/perc_bev/`, 전전 그물까지 늘 남김, 평가+검토 실패율로 비교해 나은 그물을 다음 출발점으로(검토 실패율 우선, 1%p 안이어도 낮아지면 채택, 메모리 perc-model-backup)
- GPU 70%(사용자 13:15): train.py 손실 모으기를 GPU로(.item() 걸음마다 대기 없앰, 미커밋) + `PERC_BATCH`(기본 16). **검토 주행 뒤 짧은 이어 학습에서 배치 16 vs 32 비교**(같은 묶음·에폭, 평가 숫자·에폭 시간·GPU 사용률, 32는 보폭 맞춰야 할 수 있음)
- 학습 시작 때 트랙 계산 21분(노트북 새 장면, 한 줄 처리) → `~/.cache/cle53_tracks`에 저장돼 다음부터 빠름. 여러 코어로 미리 계산은 제안만
- **밤 밝기 원인(15:30 확인)**: 이 컴퓨터에서 밤 월드 천장 점광원 수만 바꿔 같은 장면 촬영 → 16개 127, 8개 65, 4개 37, 0개 26. 노트북 밤(30~40)은 점광원 3~4개만 그린 것과 같음 → 노트북(인텔 내장)이 점광원을 일부만 그림, 이 컴퓨터(RTX 3060 Ti)는 월드 설계대로 16개 다 그림(추정이지만 밝기가 개수에 비례). 공용 파일은 안 건드림. 검토 주행은 이 컴퓨터에서 진행(night_ok 만듦). 노트북 밤 사진은 '어두운 밤' 변형으로 그대로 둠(사용자 판단 필요)
- 다시 찍기에서 또 실패한 묶음은 건너뛰지 말고 원인 분석(사용자)
- fetch_laptop.log의 back 묶음 '모자람'은 점검 기준 착오(200장이 정상)

## 05:35 현재
- **인지부 처음부터 다시**(사용자): 전방·후방을 같은 순간에 새로 찍는다(재현 시험에서 옛 사진 61%가 옛 신호등 모양이라 새로 찍기로).
  - 촬영 `mission1/shoot_pairs.sh`(76묶음 약 19,360장, 시드 70000~, REAR=1): 이 컴퓨터 몫 `here` 19묶음 4칸 병렬 진행 중(5칸은 과부하로 Gazebo 서비스·센서 시간 초과 → 4칸, 기록 `~/cle53_data/shoot_pairs.log`),
    노트북 몫 `laptop` 57묶음은 사용자가 내일 노트북에서(`docs/mission1/다른노트북_후방촬영.md`) → rsync로 `~/cle53_data/m1_shots_pair_70000_*`
  - 이 컴퓨터 몫이 끝나면 자동: 모드 perc로 되돌림(판단부 다시 진행) + `~/cle53_data/after_here.sh`가 묶음 `m1_shots_pairA` 만들고
    전방 `train.py` 처음부터 20에폭(사용자 06:15, 200→100→20)(`m1_perc_pairA.log`) + 후방 `rear_net.py` 20에폭(`m1_rear_pairA.log`). 기록 `~/cle53_data/pipeline_1214.log`
  - 노트북 사진 받기: `~/cle53_data/fetch_laptop.sh`(05:42 시작)가 5분마다 노트북 rsync 데몬(172.30.1.17:8730)에서 기록만 받아 `shoot_pairs_laptop.log`에 두고, 'laptop 촬영 전부 끝'이면 사진 폴더를 받아 57묶음 장수 확인(기록 `fetch_laptop.log`)
  - 내일: 노트북 사진 합쳐(`mission1/pair_bundle.py`) 인지부 처음부터 다시 학습 **80에폭**(사용자 확정). `~/cle53_data/after_all.sh`(05:46 시작)가 노트북 받기 끝 + pairA 100에폭 끝을 기다렸다가 `m1_shots_pairAll` 묶음 → pairA 그물에서 이어서 전방 30에폭(--cont=5e-5)·후방 30에폭(REAR_INIT·REAR_CONT=1e-4) 자동 시작(사용자: 처음 20, 그 뒤 30). 76묶음 중 모자란 묶음(이 컴퓨터 몫도 2개 210·215장) 1000장 미만이면 먼저 다시 찍음. 평가 장면은 장면 번호 % 5 == 4로 바꿈(train.py·rear_net.py 미커밋, pairA→pairAll 이어 학습 때 평가 오염 막기). 사진 비율 규칙(틀린 사진 ×5 등)은 새 그물 Gazebo 검토 뒤부터(사용자: 100에폭 끝까지 기다린 뒤, 검토 주행 없이 바로. 노트북 묶음이 모자라면 1000장 미만은 이 컴퓨터에서 다시 찍고 진행, 이상이면 멈춤), 오늘 결과와 함께 한꺼번에 보고(사용자)
  - 인지 정답·판단부 가짜 인지: 차선은 장애물에 가려도 그림(사용자, `labels.py`·`fake_perception.py` 미커밋), 정지선은 가림 유지
  - 후방: 시뮬 후방에도 자동노출(공용 파일 브랜치 커밋 882d48f, main은 자동 모드가 막아 승인 대기). 후방 그물 `mission1/rear_net.py`(3칸, 자가 확인 통과), 인지 노드 `REAR_NET`·`REAR_LOG`
- **판단부**: 정답 운전사 4cm 여유(`expert.yaml` 미커밋: side_gap 0.10·line_gap 0.10·stop_dist 0.39, 2D 확인 40맵·A·B 모두 완주) + 가려진 차선 입력으로
  새 폴더 `m1_decide_bev`에서 r22 그물로 회차 0부터(옛 폴더 `m1_decide_bev_r22_oldexpert`). 지금 촬영 때문에 멈춤(shoot 모드)
- **메모리 지킴이 v7**(`~/cle53_data/mem_guard.v7.sh`, `mode.sh <perc|decide|both|gazebo|shoot|pause>`): 1분마다 확인, 줄인 쪽은 자원이 남으면 다시 늘림
  (판단부 2→4→6, 인지부는 `perc_job.py`로 기록·이어 학습). 규칙은 CLAUDE.md에
- 학습 규칙 문서: `docs/mission1/인지부_학습규칙.md`, `판단부_학습규칙.md`(효과 확인된 것만). 실패 맵 다시 달리기 효과 재기(`AGAIN=0`)는 인지 학습 뒤로
- 이 컴퓨터 촬영이 끊긴 묶음이 있으면 `setsid bash mission1/shoot_pairs.sh here 4` 다시 실행(다 찍은 묶음은 건너뜀). 끝나면 모드 perc·학습은 자동
- 05:50 처리: 공용 시뮬(후방 자동노출·SPAWN_POSE)과 규칙을 main에 올림(77b40f3), 병렬 촬영 최대 4칸 규칙(브랜치 ef4649d)
- 그물 구조(사용자 05:55): 이번은 전방 resnet18 + 후방 작은 그물(113만 개, resnet18의 1/10, CPU 4.6ms vs 40ms) 따로. 후방이 약하면 몸통 공유·후방 resnet18을 비교 실험
- 실차 컴퓨터 기종이 기록(메모리·문서·HANDOFF)에 없음 → 사용자에게 물음
- 답 대기: 실선 여유 4.8cm 맵 원인 볼지

# (이전) HANDOFF 2026-12-14 02:30

## 02:30 현재 (자동 진행, scratchpad = /tmp/claude-1000/s/837086501686/scratchpad)
- 원인: Gazebo 장애물 근접 실패 = ① 인지 격자를 지금 위치에 놓던 것(고침 f2b65ae, 장애물 2 해결) ② 인지 0.1~0.4초 늦음에 판단 그물이 약함(장애물 3). 기록 docs/mission1/추적/판단부_인지지연/
- 판단부: 회차 20부터 PERC_LAG=1 REAL_ERR=1(decide_env, 백업 decide_env.before_lag, 그물 백업 snapshots/decide_bev/r18_before_lag.pt). 회차마다 log.txt에 '공식 배치 지연 시험' 줄. 4cm 여유는 안 넣음(사용자)
- 인지 long3: 판단부와 같이(nice 15, PERC_WORKERS=4 — train.py 한 줄 미커밋, 커밋하지 말 것: 사용자) `scratchpad/long3_low.sh` → m1_perc_long3.log
- `gz_after_r20.sh`: 회차 20 끝나면 r20_lag.pt로 Gazebo 공식 A·B 각 2판(인지 hard2) → ~/cle53_data/gz_r20.log
- `after_long3.sh`: long3 끝나면 검토 10판(batch8, 판단 r11) → pipeline_1213.log에 'long3: 실패 n/m장'
- 사용자 결정: 판단부 해결 기준 = 4판 모두 완주 + 장애물 3 간격 12cm 이상 → 넘으면 영상 찍기. long3 실패율 < hard2 2.1%면 이후 판단부 Gazebo 인지를 long3로, 아니면 실패 사진 모아 long4 준비. 결과는 나오는 대로 보고
- 영상: 배치 A 1바퀴, 인지 hard2(long3 결과가 먼저 나와 hard2보다 좋으면 long3). long4 묶음: Gazebo 실패 사진 + 인지 평가(val.jsonl, Gazebo 사진)에서 틀린 장면 조건을 본떠 새 장면 번호로 촬영(평가 사진·같은 장면은 넣지 않음, 1000장 이상이면 노트북). long3 검토 확인 뒤 애매하지 않으면(2.1~2.5% 사이·깨진 판 아니면) 바로 long4 시작(사용자)
- `decide6.sh`: 회차 20 Gazebo 뒤 다음 회차 끝(_y.npy)에 판단부 일꾼 6개로 재시작, 이후 남은 메모리 1.2GB 미만 30초면 long3 끔 → 5GB 10분이면 long3 일꾼 2개로 다시(long3_low2.sh)+검토 대기 다시, 일꾼 2개로도 또 꺼지면 long3는 판단부 학습 끝난 뒤로 미룸(사용자). 지킴이 사본 ~/cle53_data/mem_guard.v6.sh(실제 일꾼 수 따라감)는 다음에 지킴이 켤 때 사용
- PR #3 합치기는 승인 대기


브랜치 `mission1/bev-grid`. 이전 인계 내용(12월 12~13일 프로젝트 전체 상태: 받기·빌드 절차, 실차 측정, 학습 역사)은 git의 이전 HANDOFF.md(`git show c5c0fee:HANDOFF.md`)에 있다.
CLAUDE.md의 Gazebo 규칙(학습 둘 다 SIGSTOP, 1분·2~3분마다 확인, 실행 중 스크립트 수정 금지)을 지킨다. 사용자는 한국어, 답 끝에 확인 질문 2개 이상.

## 목표
미션1(인지 5채널 격자 그물 + 판단 DAgger 그물)을 Gazebo 공식 배치에서 완주시키기. 오늘 밤: 04:00까지 발표 영상, 그 뒤 판단부 오류 흉내 학습·인지 long3 학습·어려운 맵 구간 Gazebo 시험.

## 완료한 것
- long2 인지 학습(hard2에서 20에폭) 끝, 검토 주행 9판(1판 깨짐): 인지 실패 2.5%(17/672) > hard2 2.1% → 영상은 hard2. 백업 `~/cle53_data/snapshots/perc_bev/hard2_2.1pct_gz.pt`, `long2_2.5pct_gz.pt`
- long2 차선 실패 원인: 공식 배치의 커브 두 곳(사진 번호 120~132, 234~243)에서 먼 쪽 선이 4~10cm 어긋남. 밝기 보정 탓 아님(보정 유무 같음). `long2_noon_B_00138`은 정답 틀림(빛 든 램프 보이는데 '없음') → 실패 묶음에서 뺌(원본 `m1_shots_gzfail_cmp_long2/samples.all.jsonl`)
- 추적 기록(docs/mission1/추적/): `인지부_신호오판/`(청록 물체를 초록불로, 잘린 램프 놓침, 실패 판정의 밝기 보정 가짜 실패), `판단부_실패지점/`(r11 배치 A는 선 격자에 끌려 장애물 근접, B는 입력 하나 탓 아님, r17은 둘 다 10/10), `신호_2m앞에서봄/`(빨강을 정지선 2m 앞에서야 보는 건 카메라 화각), `인지부_장애물옆/README.md` 해석 고침
- Gazebo 기록 셈: 가짜 초록·가짜 빨강 0번, 빨간불 통과 8판 모두 인지는 끝까지 빨강(판단부 탓)
- 노트북 촬영 받음: 역광 `m1_shots_lightbk_12000_*` 2,160장, 틀린 장면 주변 `m1_shots_spots_40000_*` 360장
- 규칙(main·브랜치 CLAUDE.md): 촬영 1000장 이상 노트북, 미만 이 컴퓨터(모아서 한 번에)
- 판단부 실제 인지 오류 흉내 코드(1eb13a4, 학습 주행만, 환경 변수 REAL_ERR=1): 선 한 줄 밀림·놓침, 장애물 놓침, 신호 늦게 앎, 차선 신뢰도 흔들기
- 어려운 맵 구간 Gazebo 시험 코드(99ad80f): `mission1/gz_hard.py`(find/spec/world), run_nets.sh `HARD_SPEC`, gz_judge 구간 도착, light_switch 명세 신호등. 가짜 자리로 명세·월드 생성까지 확인(Gazebo 실행은 아직)

## 진행 중인 것 (자동, 상태는 로그로)
- 영상: `scratchpad/video_final.sh`(after_review.sh PID 727994가 부름) → `/tmp/mission1_video/final.log`. v1(e20+r1)·v2(e60+r8) 끝, v3(hard2+r17, 6번 연속 실패면 r11) 완주까지 반복, 03:50 마감. 결과 `~/cle53_data/videos/gz_A_1lap_*.mp4`
- 판단부 학습: 회차 18 평가 중(검토·영상 동안 SIGSTOP). 기록은 `~/cle53_data/m1_decide_bev/log.txt`·`progress.txt`(.out은 늦게 써짐). 백업 `snapshots/decide_bev/r18_trained.pt`
- `~/cle53_data/restart_decide_realerr.sh`(대기 중): 회차 19 주행 시작 + `~/cle53_data/realerr_ok` 둘 다면 r18 백업 후 decide_env에 REAL_ERR=1 넣고 판단부 --resume 재시작
- `scratchpad/after_video.sh`(영상 끝나면, 기록 `~/cle53_data/after_video.log`): ① simulation_pkg 빌드·launch cmp ② 2D 확인 `scratchpad/selfcheck.py`(통과면 realerr_ok 생성) ③ 깨진 long2_cloudy_B 다시(`scratchpad/batch7b.sh`) ④ `gz_hard find`(r11·r14·r17·r18) → `~/cle53_data/gz_hard_found.json`, 1~3위 명세 `gz_hard_spec_{0,1,2}.json` ⑤ "영상 뒤 작업 끝"
- `scratchpad/after_video2.sh`: ⑤ 뒤 인지 long3 학습 시작(`scratchpad/long3.sh`: long2에서 20에폭, 실패 223장×5 + 역광·주변 2,520장×1 + 트러스·평소, 묶음 18,698장 미리 만들어 봄 OK) → `~/cle53_data/m1_perc_long3.log`
- scratchpad = /tmp/claude-1000/s/143854772408/scratchpad (재부팅하면 사라짐)

## 다음 할 일 (우선순위 순)
1. 영상 진행 감시(2~3분마다 Gazebo·final.log), 04:00 전 영상 목록과 v3 완주 여부 보고. 끝나면 `~/.gazebo/gui.ini`를 `gui.ini.before_video`로 되돌리기
2. after_video.log 확인: 빌드·cmp '같음', 2D 확인 통과(실패면 원인 보고, 판단부는 그대로), cloudy_B 결과를 long2 실패율에 반영
3. launch의 SPAWN_POSE 줄(공용)을 main에 올리기(빌드·cmp 확인 뒤). 아직 미커밋
4. `gz_hard_spec_0.json`으로 구간 Gazebo 1판(학습 둘 다 정지, 인지 그물은 영상에서 고른 것=hard2): `HARD_SPEC=... LIGHT=red RED_THEN_GREEN=5 LAPS=1 GUI=false BRIGHTEN=0 CAM_TOPIC=/camera/image_raw OUT=... setsid -w bash mission1/run_nets.sh <인지> <판단> track_real_noon.world` — 차 출발 위치·도착·신호 전환 확인
5. 판단부 REAL_ERR 회차 결과 지켜보기(평가 떨어져도 오류 빈도 그대로 두기로 사용자 결정)
6. fake_perception.py 신호 화각 판정(미커밋, 2D 확인 통과 뒤 커밋): 신호등 자리 촬영과 같은 무작위, 켜진 등이 화면 안일 때만, 1m 안은 보인다고 침, 늦게 앎 0.3~1.5초
7. 촬영 목록 모으기(1000장 넘으면 노트북, 미만 이 컴퓨터): 청록 물체 장면, 화면 끝 잘린 램프, long2 실패 장면 주변(`docs/mission1/촬영목록/검토_long2_1214.jsonl`)
8. 미커밋 `mission1/nets_view.py`(창 배치) 정리, 미션1 PR은 사용자 승인 뒤

## 건드린 파일
- mission1/fake_perception.py : REAL_ERR 오류 흉내(커밋됨) + 신호등 화각 판정 lamp_seen(미커밋)
- mission1/decide.py : 학습 주행만 REAL_ERR 켬(커밋됨)
- mission1/explain_light.py, explain_spot.py : 신호·판단부 추적 도구(커밋됨)
- mission1/gz_hard.py(새), gz_judge.py, light_switch.py, run_nets.sh, hard_scene.py(hard_track variant) : 구간 시험(커밋됨)
- src/simulation_pkg/launch/cle53_test.launch.py : SPAWN_POSE 환경 변수(미커밋, 미빌드), GZ_EXTRA(이전부터 미커밋)
- CLAUDE.md : 촬영 장수 기준(main d1bb7c5, 브랜치 3cdb24b)

## 실행 / 검증 방법
- 진행 창: `gnome-terminal --title=학습진행 -- python3 ~/cle53_data/progress.py`
- 2D 확인: `cd ~/automobile_project && python3 /tmp/claude-1000/s/143854772408/scratchpad/selfcheck.py /tmp/claude-1000/s/143854772408/scratchpad/sig_new.npy` → "끔: 이전과 같음 | 켬 ... 모두 finish", 종료 코드 0
- 인지 그물 평가 로그 `grep 평가: ~/cle53_data/m1_perc_long3.log | tail -1`
- Gazebo 끝난 뒤 `ps -eo pid,cmd | grep -E "simulation_sender|camera_sim|gzserver"` 비어 있어야 함

## 막힌 점 / 결정 필요
- r17 영상이 6번 연속 실패하면 r11로 바꾸는데, 검토에서 r11은 9판 모두 완주 못 함 → 사용자에게 r17만 계속할지 물어 둠(답 없음)
- 어려운 맵 구간 시험 첫 판의 인지 그물(hard2 제안) 답 없음

## 확인하지 못한 가정
- 무작위 신호등 배치에서 정지선 앞(0.3m)에 섰을 때 10%는 등이 화면 위로 벗어남 → 실차에서도 같은 위험(대회장 실측 때 카메라 각도 확인 필요)
- r17 배치 A가 인지 신뢰도 숫자에 크게 기댐(지우면 10→3/10). Gazebo 신뢰도 분포는 2D와 비슷(평균 0.76 vs 0.74)
- 구간 시험의 바닥 그림 밖(공식 로비 바닥 선)이 카메라에 보여 인지를 헷갈리게 할 수 있음
