# HANDOFF (갱신: 2026-12-21 05:4x)
옛 내용: `docs/mission1/HANDOFF_기록_20261217.md`, `HANDOFF_기록_20261216.md`. 브랜치 `mission1/bev-grid`. 사용자는 한국어, 답 끝에 확인 질문 2개 이상.

## 목표
판단부 G(`mission1/decide.py` NetG)를 자동 반복(DAgger)으로 올림: 4회차마다 큰 평가 → 새 매우 어려운 맵 1000 → 틀린 장면으로 실패 데이터 → 반복. G n회차 = 실제 회차 − 42. 가장 좋은 판단부는 G 2회차(실제 44) 그대로.

## 완료한 것
- 반복 44 큰 평가(G 10회차, 실제 52): 매우 어려운 500 89.6%, **공식 장애물 300 66.7%(빨간불 통과 91판, G 6회차 8판)** → fail_frac 0.05(규칙).
- 원인: 공식 맵 마지막 신호등에서 '서라' 점수는 맞는데 **속도 출력이 0.1~0.6m/s**라 밀려 나가 통과(씨앗 31805·31822 다시 달려 확인). 빨간불 많은 맵은 멀쩡. 정차 거리 가운데는 34cm(목표 35)로 정상, 공식 맵만 30cm 안쪽 24.5%.
- 수정(커밋 `adeb0da`): `fail_round.sources()` 비율에 공식 맵도 셈(빨간불 몫 8,569→28,901걸음), `decide.loss_fn` 정지·속도 0 걸음 속도 손실 `STOP_V_W=4`. 시험 `tests/test_decide_loss.py`. 실패 데이터 새로 만듦(14:47, 63,053걸음=5%).
- 빠른 공식 평가(`~/cle53_data/quick_off53.sh`, 씨앗 38000~38299): G 11회차(수정 1에폭만) 73.0%·빨간불 78판 vs G 10회차 62.3%·106판.

## 진행 중인 것
- **12-20 18:31 사용자 요청으로 모두 멈춤(mode pause).** G 12회차(실제 54) 학습 중 18:31 저장(`m1_decide_bev/train_ck.pt`). **12-20 23:05 멈췄다가 12-21 04:5x 다시 켬(mode decide), 04:58 에폭 7/10 저장 확인.** 다시 켤 땐 `bash ~/cle53_data/resume_all.sh`(파이프 `| tail` 붙이지 말 것: 출력 연결을 붙잡아 멈춤. `> /dev/null` 로).
- 20분 점검 cron(`7,27,47 * * * *`, check30.sh + share.log, 이상·상태 변화 없으면 '없음')은 세션 전용 → 새 세션에서 다시 등록.
- GPU 80%(`decide_env` GPU_SHARE=0.8), share.sh로 다른 세션(blenderdev)과 일꾼 나눔.

- **12-21 05:44 학습 다시 켬:** 실패 데이터 15%(214,572걸음, 빨간불 98k) + 공식 변형 맵 `OFFWARP=4`(decide_env)로 G 12회차 8에폭부터 이어 감(데이터 1,429,988). 코드 커밋 `8f5e685`(fail_round.fit·fail_cycle.sh 규칙: 15% 노리고 모자라면 5%p씩 낮춤, offwarp 맵). 원인 조사: 공식 빨간불 통과는 모두 한 신호등(커브 출구 정차구역·결승선 2.25m, 매우 어려운 맵 분포 밖), 대부분 섰다가 기어 나감. `quick_off54.sh`가 G 12회차 끝나면 공식 300판 평가. G 11회차 백업 `snapshots/decide_bev/G11_real53_backup.pt`(나빠져도 되돌리지 말고 계속 쌓기, 사용자).

## 다음 할 일
1. resume_all.sh로 다시 켜고, 첫 저장(5분 안) 확인. 평가 뒤 학습이 멈추는 일이 두 번 있었음(12-18 20:59, 12-20 07:07): 일시정지 풀린 뒤 train_ck.pt 저장이 이어지는지 볼 것. 멈췄으면 `restart_decide_env.sh "이유"`.
2. 답 안 온 질문: G 12회차 끝나면 같은 300판 빠른 평가 다시(quick_off53.sh를 회차만 바꿔), 빨간불이 안 줄면 STOP_V_W 올릴지·실패 비율 규칙 바꿀지, 재발 방지 2가지(fail_cycle 보관 파일 덮지 않기·실패 반복 도중 멈추지 않기), 17:51 메모리 1.6GB 원인.
3. 다음 큰 평가 반복 48(실제 56) 결과를 G 10회차와 비교, 성능기록에 한 줄.

- (나중에, 12-21 사용자) NVIDIA 드라이버 580.196.07 → `nvidia-driver-620-open`(권장). sudo 필요, 재부팅 필요하니 학습 모두 멈춘 뒤 사용자가 직접 설치.

- (12-21 사용자) G 12회차 빠른 평가 뒤: 빨간불 통과가 남으면 정답 운전사 목표 정차거리 35cm → 40~45cm(카메라 근거리 한계 34cm와 겹침, 추정 원인). 공식 변형 맵 효과 보이면 OFFWARP 4 → 5(`~/cle53_data/decide_env`).

## 건드린 파일
- 저장소: `mission1/fail_round.py`, `mission1/decide.py`, `tests/test_decide_loss.py`(커밋함), HANDOFF.md.
- `~/cle53_data`: `quick_off53.sh`(새), pipeline_1214.log 기록. 보관: `fail_old/r44_first_before_fix.npz`(수정 전 실패 데이터). **`fail_old/before_r44.npz`는 12-20 14:55 재실행 때 새 데이터로 덮여 반복 40 실패 데이터 보관본을 잃음**(사용자에게 보고함).
- 사용자 미커밋 변경(`fake_perception.py`, `nets_view.py`, `.gitignore`, graphify-out)은 건드리지 말 것.

## 실행/검증 방법
- 상태 `bash ~/cle53_data/check30.sh`, `tail ~/cle53_data/pipeline_1214.log ~/cle53_data/m1_decide_bev/log.txt`. 켜기 `resume_all.sh`, 멈추기 `timeout 450 setsid -w bash stop_all.sh > /dev/null`.
- 시험: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/<파일>`.
- 한 판 다시 달려 신호등 앞 상태 보기: `/tmp/claude-1000/s/465325183515/scratchpad/trace_red.py <씨앗> <그물.pt>`(PYTHONPATH=저장소, 임시 파일).

## 막힌 점·주의
- 멈출 때 실패 반복(fail_cycle)이 '끝' 기록 전이면 다시 켤 때 처음부터 재실행됨. fail_cycle을 PID로 끄면 hold_on의 이어 가기도 사라져 판단부가 T(멈춤)로 남음 → `pkill -CONT -s <판단부 sid>`.
- 빨간불은 학습으로만(출력 뒤 규칙 금지), 메모리 2GB 아래면 멈추고 대기, 동시에 두 시뮬 금지, `pgrep -f`/`pkill -f`·`git commit -a` 금지, 데이터·그물 지우지 않음, blenderdev 프로세스 건드리지 않음.
