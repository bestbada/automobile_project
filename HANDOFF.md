# HANDOFF (갱신: 2026-12-25 13:5x, 재부팅 전 정리)
옛 내용: `docs/mission1/HANDOFF_기록_20261217.md`, `HANDOFF_기록_20261216.md`. 브랜치 `mission1/bev-grid`. 사용자는 한국어, 답 끝에 확인 질문 2개 이상.

## 목표
판단부 G(`mission1/decide.py` NetG)를 자동 반복(DAgger)으로 올림: 4회차마다 큰 평가 → 새 매우 어려운 맵 1000 → 틀린 장면으로 실패 데이터 → 반복. G n회차 = 실제 회차 − 42. 공식 장애물 맵 빨간불 통과는 G 14회차에서 0판. 지금 남은 실패는 대부분 근접.

## 완료한 것
- 원인 조사(12-21): 공식 맵 빨간불 통과는 **모두 한 신호등**(2바퀴째 41.3m, 커브 출구에 걸친 정차구역·정지선 앞 직선 1.15m·결승선 2.25m, 같은 신호등을 초록 다음 빨강) → 매우 어려운 맵 분포 밖. 대부분 정지선 앞에 섰다가 기다리는 중 몇 cm씩 기어 나가 통과. 추정: 카메라 근거리 한계 34cm ≈ 정답 정차 목표 35cm라 기다리는 동안 격자에서 정지선·차선이 빠짐(확인 안 함).
- 실패 데이터 규칙 바꿈(커밋 `8f5e685`, 사용자): 늘 15% 노리고 모은 걸음이 모자라면 5%p씩 낮춤(최소 5%), 다음 반복에 다시 15%부터(`fail_round.fit`, `~/cle53_data/fail_cycle.sh`, 보관은 `cp -n`). 15% 데이터 214,572걸음 만들어 G 12회차 8에폭부터 적용.
- 공식 트랙 변형 맵 섞기(커밋 `8f5e685`): `maps/track.yaml offwarp` + `decide.py OFFWARP=<맵 수>`(홀수 자리, 씨앗 5억~). `decide_env`에 `OFFWARP=4`. 회차 55부터 적용.
- **빠른 공식 평가(씨앗 38000~38299, `quick_off54.sh`): G 12회차 95.0%(완주 285·빨간불 14·이탈 1)** vs G 11회차 73.0%(빨간불 78) vs G 10회차 62.3%(106). 공식 변형 맵 효과는 아직 반영 전.
- G 11회차 백업 `~/cle53_data/snapshots/decide_bev/G11_real53_backup.pt`(쓰기 금지). G 12회차는 `real54.pt`.

- **12-24 반복 48 큰 평가(G 14회차, 실제 56): 매우 어려운 500 92.0%, 추가 1000 94.3%, 공식 새 300 100%(빨간불 0)** → 가장 좋은 판단부로 바꿈(`best.pt`=`best_r48.pt`). 표는 `docs/mission1/성능기록/판단부.md`.

## 진행 중인 것
- **12-25 14:00 NVIDIA 드라이버 580.196.07 → 620.73.04(`nvidia-driver-620-open`, DKMS) 설치 끝, 재부팅 전.** 커널 6.8.0-149용 모듈 확인함(6.8.0-40에는 없음 → 부팅 메뉴에서 149 고를 것). 재부팅 뒤: `nvidia-smi`, torch cuda 계산 확인 → 사용자가 말하면 학습 켜기. 되돌리기: `sudo apt-get install nvidia-driver-580-open linux-modules-nvidia-580-open-6.8.0-149-generic`(안 돌려 봄).
- **12-25 13:5x 재부팅 때문에 모두 멈춤(mode pause, 세션 1이 전한 사용자 요청). 사용자가 다시 시작하라고 할 때까지 켜지 말 것.** 켜는 법: `bash ~/cle53_data/resume_all.sh > /dev/null`(반복 52부터, 학습은 `train_ck.pt`에서 이어 감. 남은 램 7GB 미만이면 지킴이가 자리가 날 때 켬) → 2분 뒤 `bash ~/cle53_data/check30.sh` → 20분 점검 cron 다시 등록. 앱 우선 규칙·app_need 약속은 그대로.
- **판단부 회차 57(G 15회차) 멈춤, 자동 재개 대기**: 에폭 1/10 끝, 에폭 2 도중 12-24 13:09 저장(`train_ck.pt`). 데이터 1,491,117걸음(실패 데이터 15% 새로). 12-24 데이터 59개 파일·그물 검사 이상 없음.
- 멈춘 이유는 고장이 아님: 우선순위 앱 > 학습 > 포켓몬(사용자 12-24). 앱 세션이 `~/cle53_data/app_need`를 만들면 90분까지 학습·평가가 비킴. 지킴이는 4.5GB 아래면 끄고(12-24 앱 세션과 합의해 4GB에서 올림, 백업 `mem_guard.v9.before_low4500.sh`) 7GB 이상 10분이면 일꾼 2로 다시 켬. 다른 세션이 만든 app_need는 지우지 말 것.
- **12-24 13:11부터 12-25 01:5x까지 학습은 한 번도 다시 안 켜짐**(앱 세션이 app_need를 약 20분마다 갱신, 이상 없음). 앱 세션 일정(어림): 세션 2의 가상 폰 시험 늦어도 06시쯤 끝 → 바로 세션 1의 시험 몇 시간 → 둘 다 쉬면 세션 1이 app_need를 지우고 알림 → 빌드 뒤 2회차 시험. 속도 측정은 밤 계획에 없고, 할 때 세션 1이 app_need를 다시 만듦.
- 램 약속: 가상 폰 켜는 순간 6GB, 도는 동안 4.5GB 남김. 세션 3은 최대 1GB, 세션 4는 도커 검사(engine-lint) 전에 알림.
- 사용자 답 대기: 앱 1회차 시험이 끝나고 2회차 전에 학습 7~8시간을 먼저 돌릴지. 정해지기 전에는 앱 우선 그대로.
- decide_loop는 `models/r52.pt`(반복 52)를 기다리는 중. 미리 거른 새 맵 500은 준비됨. 실제 회차 60 그물을 반복 52로 잇는 것은 bridge_any2가 맡음(되는지 확인).
- 20분 점검 cron(`7,27,47 * * * *`, check30.sh + mem_guard.log, 이상·상태 변화 없으면 '없음')은 세션 전용 → 새 세션에서 다시 등록.

## 다음 할 일
1. 메모리가 나면 회차 57이 이어지는지(에폭 2부터, train_ck.pt 저장) 확인.
2. 튼튼함이 G 12회차 97 → G 14회차 90으로 내려간 것: 다음 작은 평가에서 다시 보고 더 내려가면 원인 확인.
3. 반복 52 큰 평가를 G 14회차와 비교, 성능기록에 추가. 사용자 결정 대기: PR 만들지, 후방 인지 더 할지(R2q 유지 중).

## 건드린 파일
- 저장소(커밋함): `mission1/fail_round.py`, `mission1/decide.py`, `maps/track.yaml`, HANDOFF.md.
- `~/cle53_data`: `fail_cycle.sh`(규칙, 백업 `fail_old/fail_cycle.sh.bak_1221`), `decide_env`(OFFWARP=4, 백업 `fail_old/decide_env.bak_1221`), `fail_frac`=0.15, `quick_off54.sh`·`fail_now_1221.sh`(새), 보관 `fail_old/r44_5pct_before_1221.npz`(옛 5% 실패 데이터).
- 사용자 미커밋 변경(`fake_perception.py`, `nets_view.py`, `.gitignore`, graphify-out)은 건드리지 말 것.

## 실행/검증 방법
- 상태 `bash ~/cle53_data/check30.sh`, `tail ~/cle53_data/pipeline_1214.log ~/cle53_data/m1_decide_bev/log.txt`. 켜기 `bash ~/cle53_data/resume_all.sh > /dev/null`(파이프 금지), 멈추기 `timeout 450 setsid -w bash stop_all.sh > /dev/null`. 환경 바꾼 뒤 `restart_decide_env.sh "이유"`(train_ck.pt에서 이어 감, 지우지 않음).
- 시험: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_decide_loss.py`, `python3 -c "import mission1.fail_round as R; assert R.fit(100,900,.15)==.1"`.
- 원인 조사 스크립트(임시): `/tmp/claude-1000/s/578304653202/scratchpad/trace2.py`, `a2.py`(배치 비교).

## 막힌 점·주의
- 판단부를 일부러 멈춰 둘 때: `hold_flag`가 있으면 hold 루프가 10초마다 STOP. 지우면 CONT됨.
- 실패 데이터 만들기 끝에 `_serve_loop` AttributeError 한 번 찍히는 건 창구 닫힐 때라 무해(데이터 정상).
- 빨간불은 학습으로만(출력 뒤 규칙 금지), 메모리 2GB 아래면 멈추고 대기, 동시에 두 시뮬 금지, `pgrep -f`/`pkill -f`·`git commit -a` 금지, 데이터·그물 지우지 않음, blenderdev 프로세스 건드리지 않음.
