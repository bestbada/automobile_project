# HANDOFF (갱신: 2026-12-14 00:20)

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
