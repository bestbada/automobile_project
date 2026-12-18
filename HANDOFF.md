# HANDOFF (갱신: 2026-12-18 18:50)
옛 내용·결정 전체: `docs/mission1/HANDOFF_기록_20261217.md`(12-16~17), `HANDOFF_기록_20261216.md`. 브랜치 `mission1/bev-grid`. 사용자는 한국어, 답 끝에 확인 질문 2개 이상.

## 목표
판단부 G(`mission1/decide.py` NetG 17.3M)를 자동 반복 학습(DAgger)으로 올림: 4회차마다 큰 평가 → 새 매우 어려운 맵 1000 → 틀린 장면을 전체 데이터의 15%로 새로 만들어 섞음. G n회차 = 실제 회차 − 42.

## 완료한 것
- 실패 데이터 15%(`round_fail0.npz` 182,512걸음), 정지 목표 39→35cm(옛 46회차 정답도 고침), 실패 지점 연습 9곳×4번. 모두 커밋.
- 기준 성적 = G 2회차(실제 44, 가장 좋은 판단부): 매우 어려운 새 500 83.0%, 추가 1000 82.1%, 공식 장애물 300 100%, 빨간불 100 99%(`docs/mission1/성능기록/판단부.md`). 원인 분석: 정답 운전사는 264판 모두 완주, 틀린 쪽으로 끈 입력은 없음.
- 큰 평가·FA·IG도 GPU 추론(`DECIDE_INFER=auto|gpu|cpu`). 평가 중 CPU 100%·GPU 20~40%는 정상.
- 학습을 5분마다 `m1_decide_bev/train_ck.pt`에 저장, 꺼져도 그 자리부터 이어 배움(tests/test_resume_train.py).
- 실제 46(G 4회차) 학습은 12-17 메모리 부족으로 잃음(그물·평가 없음, 주행 데이터는 있음).

## 진행 중인 것
- **12-18 06:06 사용자 요청으로 다시 켬.** 실제 47 끝, 실제 48(G 6회차) 학습 끝(17:4x). **18:01부터 반복 40 큰 평가 중**(r40_new, 판단부는 일부러 멈춤), 이어서 지난 실패 다시 → 원인 분석 → `fail_cycle.sh 40`(첫 자동 실행). 켜기 `resume_all.sh`, 멈추기 `stop_all.sh`(둘 다 `~/cle53_data`).
- **GPU는 80%만**(사용자 12-18): `decide_env`의 `GPU_SHARE=0.8`(묶음마다 쉼). 실측 평균 79%, 에폭 약 35 → 46분. 순간값도 낮추려 쉬는 틈을 앞·뒤 계산·갱신마다 나눔(순간값 가운데 86%).
- **다른 세션과 나눠 쓰기**(사용자 12-18): `share.sh`가 blenderdev 세션·Blender의 CPU를 1분마다 재고 20분마다 판단, 일꾼 최대 수를 `procs_cap`에 씀(일하는 중 2~8, 20분 동안 일 없음 = 11). 평가·맵 거르기·실패 모으기에만 걸리고 그물 학습은 GPU 80% 그대로. 기록 `share.log`.
- 20분 점검(cron `7,27,47 * * * *`, 사용자 요청, 새 세션에서 다시 켤 것): 세션 cron(`check30.sh` + `share.log`, 이상·상태 변화 없으면 '없음'). 세션이 닫히면 사라지니 새 세션에서 다시 켤 것.
- 맵 거르기를 학습과 동시에(12-18 사용자): `decide_loop.sh`가 다음 그물을 기다리는 동안 `ahead`(`loop_lib.sh`)로 평가용 500 + 실패 모으기용 1000을 nice 19·autogroup 19(세션끼리는 nice가 안 먹힘), 일꾼 = procs_cap의 절반으로 미리 거름. 남은 메모리 4.5GB 이상에서 시작, 2.5GB 아래·Gazebo/촬영/멈춤 모드면 물러남, `.part`부터 이어 함. 그물이 먼저 나오면 평가 때 학습을 멈추고 남은 것만 거름. 기록 pipeline '[미리 거르기]'. 학습과 함께 돌린 속도는 아직 못 잼. 옛 판 `*.before_ahead.sh`.
- 학습 속도 측정(도중에 멈춤): 데이터 준비 9,131걸음/초(일꾼 2), GPU 학습 689걸음/초 → 병목은 GPU. 남은 측정 = bf16·channels_last·compile, CPU 단독(사용자 GPU 작업이 끝난 뒤).

## 다음 할 일
1. 실제 48 큰 평가 결과 보고: G 2회차와 비교(완주율, 종류별 실패, 출발 시간, 정차 거리·구역 벗어남), 성능기록에 한 줄. 맵이 달라 2~3%p 차이는 우연일 수 있음.
2. 매우 어려운 맵이 83%보다 안 오르면 실패 데이터를 늘리기 전에 **원인부터**(사용자).
3. `fail_cycle.sh` 첫 자동 실행이 끝까지 되는지 확인(pipeline '[실패 반복 40] 끝: 판단부 다시 켬').
4. 답 안 온 질문: 6회차 평가 때 G 2회차도 같은 맵에서 함께 달릴지(권장), 추가 1000맵에 공식 맵 섞을지(권장 안 섞음), 공식 맵 실패를 3배로 넣을지, 정답 운전사 설정을 바꿔야 하면 먼저 물을지.

## 건드린 파일
- 저장소(커밋함): `mission1/decide.py`·`fail_round.py`·`explain_fail.py`·`expert.yaml`, `tests/test_resume_train.py`, 실차_측정목록·성능기록.
- `~/cle53_data`(저장소 밖): `resume_all.sh`, `fail_cycle.sh`, `decide_loop.sh`, `loop_lib.sh`(memrun·nproc_mem), `mem_guard.v9.sh`, `check30.sh`, `progress.py`, `eval_decide_big.py`, `decide_env`, `decide_max_workers`(4).
- 사용자의 미커밋 변경(`fake_perception.py`, `nets_view.py`, `.gitignore`, graphify-out)은 건드리지 말 것.

## 실행/검증 방법
- 상태: `bash ~/cle53_data/check30.sh`, `tail ~/cle53_data/pipeline_1214.log ~/cle53_data/m1_decide_bev/log.txt`
- 재부팅 뒤 사용자가 "이어서 해"라고 하면: `bash ~/cle53_data/resume_all.sh`(이미 도는 것은 건너뜀, 미리 보기 `DRY=1`) + 30분 점검 cron. 부팅만으로 저절로 켜지 않음.
- 시험: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/<파일>`(플러그인 충돌로 이 변수 필요)

## 막힌 점·주의
- 메모리 16GB, **에뮬레이터 우선, 디스크 스왑 만들지 않음**(사용자). 1.5GB 아래면 학습·평가가 스스로 양보하고 나중에 이어 감(pipeline '[메모리 양보]').
- 공식 장애물 완주율 **98%** 아래면 실패 데이터 비율을 5%p씩 낮춤(사용자, `fail_frac`).
- 빨간불은 학습으로만, 판단부에 센서 생 데이터 금지, 옛 best 지우지 않음, 동시에 두 시뮬 금지, `pgrep -f`/`pkill -f` 금지, `git commit -a` 금지, `stop_after_r44.sh` 켜지 말 것.
