# Graph Report - automobile_project  (2026-12-12)

## Corpus Check
- 139 files · ~1,433,986 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1365 nodes · 2817 edges · 81 communities (78 shown, 3 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 185 edges (avg confidence: 0.67)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `8a102635`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- set_light.py
- test_sim2d.py
- Gazebo 실행·조명
- augment.py
- model.py
- 트랙 장애물 종류
- 012_deploy_lib.py
- 트랙 생성 설정
- 2D 시뮬 센서 설정
- decide.py
- CLE53 실차 측정 결과 (2026-12-11)
- calibrate.py
- 실측 절차와 동역학 값
- Yolov8Node
- measure/measure.py
- env.py
- 보정 실험 설계
- 차량 설정값
- 기타 18
- 시뮬 명령 전달
- trackgen.py
- vehicle_model.py
- 정답 운전사 시험
- test_expert.py
- simulation_sender_node.py
- camera_sim_node.py
- judge.py
- capture.py
- lane_cv_node.py
- CLE53 실측 절차
- test_track.py
- steer_cal.py
- 경로 계획 노드
- FakePerception
- image_saver_node.py
- 기타 35
- README.md
- 기타 37
- math
- labels.py
- PathVisualizerNode
- 기타 41
- 코드 스타일 검사
- ament_pep257_main
- 기타 44
- 저작권 검사
- drive_run.py
- lane_cv.py
- numpy
- time
- drift_fit.py
- 기타 51
- 기타 52
- Gazebo 설정
- 기타 54
- 기타 55
- 기타 56
- Mission1Env
- train.py
- make_track
- rear_lane.py
- 가속 한계 (접지력, 약 1.2 m/s²)
- 기타 67
- 기타 68
- scene.py
- lap_monitor.py
- 기타 71
- 기타 72
- Capture
- simulation_pkg/config.py
- camera_perception_pkg/lib/__init__.py
- simulation_pkg/__init__.py
- 기타 77
- 클로드에게 줄 글 (아래 전체를 복사하고, hardware.py · measure.py · 기존 코드 3가지를 함께 준다)
- grid_center
- test_pep257

## God Nodes (most connected - your core abstractions)
1. `CLE53 실차 측정 결과 (2026-12-11)` - 32 edges
2. `ros__parameters` - 31 edges
3. `make_track()` - 29 edges
4. `Mission1Env` - 24 edges
5. `VehicleState` - 23 edges
6. `label()` - 22 edges
7. `scene_track()` - 21 edges
8. `expert()` - 20 edges
9. `FakePerception` - 19 edges
10. `DecisionOutput` - 18 edges

## Surprising Connections (you probably didn't know these)
- `직진 측정 (PWM별 최고 속도·시정수)` --shares_data_with--> `test_straight_position_speed_accel()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `직진 제동 (감속 1.6~1.8 m/s²)` --shares_data_with--> `test_straight_brake()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)` --shares_data_with--> `test_curve()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `가속 한계 (접지력, 약 1.2 m/s²)` --shares_data_with--> `test_limits_not_exceeded()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `정규화 RMS` --references--> `scale_of()`  [INFERRED]
  common/calibration/MEASUREMENT.md → common/calibration/calibrate.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Gazebo 안전 실행 규칙** — claude_주기적_상태_확인, claude_모든_대기에_시간_제한, claude_pgrep_f_금지, claude_프로세스_그룹_정리, claude_동시_시뮬_실행_금지 [EXTRACTED 1.00]
- **실측 → 보정 → 시뮬 반영 흐름** — common_calibration_real_logger, common_calibration_test_sequence, common_calibration_calibrate, src_simulation_pkg_config_vehicle_dynamics, src_simulation_pkg_simulation_pkg_vehicle_model, common_calibration_measurement_보정 [EXTRACTED 1.00]
- **실차 측정값의 시뮬 반영·검증** — common_calibration_측정결과_20261211_직진, common_calibration_측정결과_20261211_직진_제동, common_calibration_측정결과_20261211_커브, common_calibration_측정결과_20261211_제동_드리프트, src_simulation_pkg_config_vehicle_dynamics, tests_test_real_car [INFERRED 0.95]

## Communities (81 total, 3 thin omitted)

### Community 0 - "기타 0"
Cohesion: 0.25
Nodes (13): 햇빛 방향·세기와 바닥 햇빛 조각을 무작위로, set_sun(), apply_random_sun(), light_msg(), main(), random_sun(), 고도·방위·세기 → set_light 인자. direction은 빛이 '향하는' 방향(아래쪽 -z), 에피소드 시작 때 1회 호출. 반환: (요약 dict, sun_light 인자, [sun_patch_k 인자 dict 또는 None(숨김)])… (+5 more)

### Community 1 - "제어기와 미션1 환경"
Cohesion: 0.13
Nodes (17): _Arr, DecisionOutput, 필드를 선언 순서대로 이어 붙인 1차원 배열로 변환, VehicleState, base_params(), slip=True: 슬립·관성 주행 시험용 추정값(실측 전 속도표 사용, 2026-12-11 실측은 슬립 없는 쪽에 맞춤), MotionCommand와 같은 규격: 조향 -7~7(음수=좌), PWM -255~255, Vehicle (+9 more)

### Community 2 - "Gazebo 실행·조명"
Cohesion: 0.10
Nodes (34): _checksum(), FakeCar, _find_ports(), _is_f9r(), lidar_scans(), 차와 연결하는 파일. 측정 프로그램(measure.py)은 이 파일을 통해서만 차를 움직이고 센서값을 읽는다. - RealCar: 진짜 차.…, RealCar, _s24() (+26 more)

### Community 3 - "기타 3"
Cohesion: 0.23
Nodes (13): augment_image(), augment_sensors(), lamp_bloom(), main(), 학습용 사진·센서값 변형: 깨끗한 원본에 노이즈·역광·색조를 매번 다르게 입힌다. 원본 파일은 바꾸지 않는다. 주행용 카메라…, venue_look(), brighten(), 월드는 어둡게 렌더링돼 있음(EXPOSURE_K 0.35). 확인용으로 평균 밝기만 맞춘다 (+5 more)

### Community 4 - "인지 신경망과 기억"
Cohesion: 0.12
Nodes (26): 인지 모델 1회 처리 시간 측정. 대회 노트북의 프로젝트 폴더에서 실행: python3 bench_model.py GPU(CUDA)가 잡히면…, pixel(), 차량 좌표 점 (N, 3) → 사진 좌표 (N, 2), 화면 안에 있는지, cell(), conv(), lane_col(), loss_fn(), Model (+18 more)

### Community 5 - "트랙 장애물 종류"
Cohesion: 0.04
Nodes (45): length, outline, width, length, outline, width, length, outline (+37 more)

### Community 6 - "파일 처리 도구"
Cohesion: 0.15
Nodes (11): datetime, py_compile, shutil, get_base_path(), get_data(), get_lib(), get_model(), get_path() (+3 more)

### Community 7 - "트랙 생성 설정"
Cohesion: 0.05
Nodes (41): 안쪽 차로 회전 가능 여부, A, B, count, gap, keep_out, lateral, official_size (+33 more)

### Community 8 - "2D 시뮬 센서 설정"
Cohesion: 0.05
Nodes (38): floor, hfov, pitch, x, z, judge, clearance, stop_speed (+30 more)

### Community 9 - "트랙 생성기"
Cohesion: 0.07
Nodes (39): draw(), main(), 맵 미리보기. 사용(저장소 루트): python3 -m maps.plot_tracks <출력.png> [맵 수=18] [첫 시드=0], matplotlib, matplotlib_pyplot, evaluate(), features(), lane_dropout() (+31 more)

### Community 10 - "실차 측정 결과"
Cohesion: 0.12
Nodes (26): CLE53 실차 측정 결과 (2026-12-11), IMU (ZED-F9R), NEO-D9S, 라이다, 매트 위 색 (밝기·BGR), 미션 1 인지 모델 처리 시간, 시뮬레이션 설정과 다른 점 (미반영), 속도가 오르면 반지름 약 10% 증가 (+18 more)

### Community 11 - "차량 보정 도구"
Cohesion: 0.20
Nodes (16): calibrate(), commands(), fit(), fit_lift(), load(), 앞바퀴 엔코더(비구동) + IMU 가속도 상보 필터 → 차체 속도, 뒷바퀴와 비교한 슬립률, 정답 파라미터(기본값과 다름)로 가짜 실측 → 보정 → 회복 확인, vehicle_dynamics.yaml → PARAMS 덮어쓴 dict(주석 보존 위해 PyYAML로 읽기만) (+8 more)

### Community 12 - "실측 절차와 동역학 값"
Cohesion: 0.18
Nodes (17): E2 직진, 정적 측정 (줄자·저울), c_rr, cg_h, com_x, drive_force_max, drive_frac, mass (+9 more)

### Community 13 - "YOLO 인식 노드"
Cohesion: 0.08
Nodes (21): array, BoundingBox2D, Detection, KeyPoint2DArray, KeyPoint3D, Marker, Mask, Results (+13 more)

### Community 14 - "기타 14"
Cohesion: 0.13
Nodes (26): FakeCar, lidar_scans(), RealCar, ask(), average(), brake(), by_hand(), curve() (+18 more)

### Community 15 - "가짜 인지와 정답 운전사"
Cohesion: 0.14
Nodes (15): load(), 곡률 kappa(뒷축 기준)로 돌 때 차의 점 (x, y)가 바깥으로 더 튀어나오는 길이. 기본은 앞 모서리, swing(), 경로 추종 제어기: 조향은 Pure Pursuit, 속도는 모델로 추정한 속도를 목표에 맞춘다(제동 포함). 실차에서도 쓴다. 대회 때는…, random_params(), 2D 차량. 동역학은 Gazebo와 같은 vehicle_model.py, 값은 vehicle_dynamics.yaml(실측 보정 결과)., 미션 1 2D 환경. reset/step은 Gymnasium과 같은 모양(gymnasium 설치는 필요 없음). 보상은 강화학습 단계에서…, known_obstacles() (+7 more)

### Community 16 - "보정 실험 설계"
Cohesion: 0.19
Nodes (10): cut_in(), main(), MotionPlanningNode, pure_pursuit_cmd(), Node, PathPlanningResult, ROI 픽셀 → 뒷바퀴축 기준 (전방 m, 좌측 m), 목표점(차량 좌표)으로 pure pursuit 조향 명령(-7~7) (+2 more)

### Community 17 - "차량 설정값"
Cohesion: 0.11
Nodes (19): x, y, x, y, cmd_delay, motor_tau, mu_scale, speed_scale (+11 more)

### Community 18 - "기타 18"
Cohesion: 0.06
Nodes (31): 10. 조향 모터 세기별 속도 (정지 상태, 바닥), 11. 초음파 6개, 1. 직진 (실차 배터리, 완충 → 확정값), 2. 미끄러짐 (뒷바퀴 영상), 3. 조향, 4. 커브 (최대 조향, 실차 배터리), 5. 장비 상태, 6. 확인이 필요한 것 (+23 more)

### Community 19 - "시뮬 명령 전달"
Cohesion: 0.15
Nodes (13): interfaces_pkg CMakeLists.txt, BoundingBox2D.msg, BoundingBox3D.msg, Detection.msg, KeyPoint2D.msg, KeyPoint2DArray.msg, KeyPoint3D.msg, KeyPoint3DArray.msg (+5 more)

### Community 20 - "기타 20"
Cohesion: 0.11
Nodes (23): copy, functools, normals(), Obstacle, 2차로 닫힌 트랙 맵. 중앙 점선을 기준으로 (s, d) 좌표를 쓴다: s = 진행 거리(반시계), d = +왼쪽(안쪽)., 닫힌 폴리라인의 접선, 왼쪽 법선(단위 벡터), 중앙선에서 d만큼 왼쪽인 선. 점선 0, 안쪽 실선 +lane_pitch, 바깥 실선 -lane_pitch, (s, d) → 월드 x, y, 진행 방향(rad) (+15 more)

### Community 21 - "차량 동역학 모델"
Cohesion: 0.07
Nodes (32): 차량 동역학 (슬립·지연 모델), main(), MotorControlNode, Node, drive_speed(), floor_scale(), lat_force(), model_step() (+24 more)

### Community 22 - "정답 운전사 시험"
Cohesion: 0.28
Nodes (8): main(), 정답 운전사 시험. 사용(저장소 루트): python3 -m mission1.evaluate [맵 수=100] [첫 시드=1000] [slip], run(), summary(), multiprocessing, parametrize, test_official(), test_random_maps()

### Community 23 - "기타 23"
Cohesion: 0.29
Nodes (16): place(), expert(), nxt = (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, 정답 운전사 시험. 많은 맵 시험은 python3 -m mission1.evaluate, straight(), test_lane_choice(), test_returns_to_center(), test_same_input_same_output() (+8 more)

### Community 24 - "차선 정보 추출"
Cohesion: 0.10
Nodes (27): 실차 토픽 규격, cv_bridge, geometry_msgs_msg, interfaces_pkg_msg, message_filters, rclpy, rclpy_duration, rclpy_lifecycle (+19 more)

### Community 25 - "카메라 시뮬레이션"
Cohesion: 0.17
Nodes (11): CameraSimNode, glare(), knee(), main(), Node, 시뮬 전용 카메라 후처리: camera/image_sim(Gazebo 원본) → 역광 + 자동노출 흉내 → camera/image_raw.…, 찍은 시각(header.stamp)에서 latency가 지난 화면 중 가장 새것을 내보낸다. 전에는 다음 화면이 와야 내보내서, 화면이 느릴…, 햇빛 방향(빛이 향하는 방향, 월드) + 차량 자세 쿼터니언(x,y,z,w) → 카메라 좌표(전방, 왼쪽, 위)의 태양 단위벡터 (+3 more)

### Community 26 - "기타 26"
Cohesion: 0.21
Nodes (7): clearance(), inside(), Judge, 심판: 신호등 상태를 바꾸고 이탈·충돌·빨간불 통과·정지 위치·완주를 판정한다., 차체·사이드미러·아크릴판과 장애물 사이 거리(겹치면 0), (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, seg_dist()

### Community 27 - "사진 변형"
Cohesion: 0.14
Nodes (27): gazebo_msgs_srv, official_center(), 공식 트랙 중앙 점선 = 2차선 중심선을 반 차로 안쪽으로 옮긴 것(픽셀 계단은 평활화), main(), 인지부 학습 사진 촬영: Gazebo에서 차를 순간이동시키며 카메라·라이다·초음파를 저장한다(주행하지 않으므로 슬립과 무관). 사용(저장소…, 원본 월드에서 기존 신호등을 빼고 순간이동 기능을 더한 사본으로 화면 없이 실행, 촬영 위치: 1/3 정지선 앞, 1/3 장애물 뒤, 1/3 아무 데나. 장애물과 겹치면 다시, sample_pose() (+19 more)

### Community 28 - "모션 플래너"
Cohesion: 0.11
Nodes (16): beside(), dash_ends(), DashOdom, 위에서 본 그림에서 카메라에 실제로 찍힌 칸. 가장자리는 잘린 점선을 끝으로 잘못 보지 않게 조금 깎는다, 선 그림에서 선 조각의 양 끝 → [(행, 열, 위쪽 끝이면 -1 아래쪽 끝이면 1)]. 화면 가장자리에서 잘린 끝은 뺀다, 점 (x, y)가 차로 중심 곡선에서 왼쪽으로 떨어진 거리(m), ends: 이번 앞 화면의 점선 끝(차 좌표). est·dyaw: 직전 화면 뒤로 명령으로 추정한 거리·회전 → 고친 거리(m), _selftest() (+8 more)

### Community 29 - "커브 측정과 조향 값"
Cohesion: 0.24
Nodes (11): CLE53 실측 절차, E3 원 선회, E4 스텝 조향, E5 커브 급가속·좌우 PWM 차, 보정 (calibrate.py), 실차 엔코더·IMU 브리지 (미구현), 정규화 RMS, alpha_peak (+3 more)

### Community 30 - "기타 30"
Cohesion: 0.13
Nodes (16): car_shape(), check_obstacles(), official_obstacles(), official_track(), Exception, random_obstacles(), 장애물이 차지하는 [앞쪽 s, 뒤쪽 s] (ob.s 기준 상대값), 정지선·출발점 근처 금지, 앞뒤 간격, 옆으로 지나갈 폭 (+8 more)

### Community 31 - "기타 31"
Cohesion: 0.12
Nodes (18): Car, drive(), Fake, find_end(), key(), main(), measure(), Exception (+10 more)

### Community 32 - "경로 계획 노드"
Cohesion: 0.25
Nodes (5): LaneInfo, DetectionArray, main(), PathPlannerNode, Node

### Community 33 - "기타 33"
Cohesion: 0.25
Nodes (5): FakePerception, nxt = (정지선까지 거리, 신호) 또는 None, 후방 카메라: 차 뒤 0.75m에서 가장 가까운 차로 중심과 차의 위치·방향 차이, 후방 카메라에서 뒤로 back, 오른쪽으로 side(m) 떨어진 바닥 점이 화면(16:9)에 들어오는지, rear_seen()

### Community 34 - "차선 인식 노드"
Cohesion: 0.40
Nodes (3): ImageSaverNode, main(), Node

### Community 35 - "기타 35"
Cohesion: 0.22
Nodes (8): 직진 제동 (감속 1.6~1.8 m/s²), controller, brake_max, lookahead, lookahead_k, speed_tau, dt, brake_decel

### Community 36 - "Gazebo 실행 파일"
Cohesion: 0.05
Nodes (44): ament_index_python_packages, CLAUDE.md 프로젝트 작업 규칙, Gazebo 시뮬 실행, 대기 조건에 pgrep -f 금지, 동시에 두 시뮬 실행 금지, 모든 대기에 시간 제한, colcon build 후 install cmp 확인, 일정 주기로 확인 (+36 more)

### Community 37 - "기타 37"
Cohesion: 0.25
Nodes (8): main(), copyright, linter, test_copyright(), copyright, linter, skip, test_copyright()

### Community 38 - "Gazebo 정답 주행"
Cohesion: 0.17
Nodes (8): math, nav_msgs_msg, Expert, main(), Node, steer_cmd(), Node, Rec

### Community 39 - "공용 인터페이스"
Cohesion: 0.14
Nodes (19): PerceptionOutput, 인지 → 판단 → 제어 공용 자료형(ROS 비의존). 좌표 base_link(뒷축 중심, +x 앞, +y 왼쪽), 단위 m·rad., dataclasses, build_rays(), 가짜 인지부: 지도와 차 위치로 PerceptionOutput을 만든다. 센서로 보이는 것만, 노이즈를 섞어서., (시작점, 방향, 센서 번호) 차량 좌표. 센서 0 = 라이다, 1 = 전방 카메라, -1 = 후방 카메라, 2~ = 초음파, 센서에 실제로 잡히는 다각형 번호들(노이즈 없음), 광선마다 가장 가까운 다각형 변까지 거리(없으면 inf) (+11 more)

### Community 40 - "경로 시각화"
Cohesion: 0.25
Nodes (5): main(), PathVisualizerNode, Image, Node, PathPlanningResult

### Community 41 - "기타 41"
Cohesion: 0.50
Nodes (3): flake8, linter, test_flake8()

### Community 42 - "코드 스타일 검사"
Cohesion: 0.22
Nodes (7): ament_flake8_main, flake8, linter, test_flake8(), flake8, linter, test_flake8()

### Community 43 - "실차 기록 도구"
Cohesion: 0.22
Nodes (7): ament_pep257_main, linter, pep257, test_pep257(), linter, pep257, test_pep257()

### Community 44 - "기타 44"
Cohesion: 0.24
Nodes (5): Controller, params: 차량 모델 값(vehicle_dynamics.yaml). dt: 호출 주기, 직전 호출 동안 추정한 이동 거리(m)와 돈 각도(rad). 대회 때는 엔코더·IMU가 없어 mission1/memory.py가 이 값을 쓴다, 모터에 줄 무부하 속도(m/s). 음수 = 역방향(제동), DecisionOutput → (조향 명령 -7~7 음수=좌, PWM). dt마다 한 번씩 부른다

### Community 46 - "기타 46"
Cohesion: 0.10
Nodes (14): argparse, baseline(), drain(), key(), main(), obstacle(), PWM별 주행 측정(엔코더 없이). 카메라(초록 선) + IMU + 라이다 긴급제동. python3 drive_run.py --pwm 20…, 라이다·카메라·IMU를 각각 스레드로 받아 저장하고 최신 값만 보관한다 (+6 more)

### Community 47 - "기타 47"
Cohesion: 0.13
Nodes (16): dist(), bev(), find_lines(), LaneDetector, lateral_at(), offset_curve(), 선 점들을 2차 다항식 y(x)로 맞춘 뒤 좌측 법선 방향으로 off(m) 평행이동. 근거리는 0.3m까지 연장. a: 점이 적을 때(햇빛…, 보이는 선마다 가능한 해석(바깥 실선/중앙 점선/안쪽 실선)으로 2차선 중심 후보를 만들고, 직전 차로 중심(1.2m 지점 횡위치)에 가장… (+8 more)

### Community 48 - "주행 기록기"
Cohesion: 0.12
Nodes (14): drive_run.py 기록 분석: 카메라의 초록 선(50cm 간격)과 IMU로 이동거리·속도를 구한다. python3…, 커브 분석: python3 curve.py 폴더 바깥뒷바퀴_직선거리(m) 돌아간 각도(IMU, 중력축 기준)와 바깥 뒷바퀴의 직선거리로 회전…, 스텝 조향 분석: python3 step.py 폴더 꺾은시각(초), csv, cv2, json, numpy, os (+6 more)

### Community 49 - "기타 49"
Cohesion: 0.24
Nodes (8): analyze(), grab(), main(), 카메라 영상 지연 측정: 노트북 화면을 흑백으로 번갈아 바꾸고, 카메라 영상에 나타날 때까지의 시간을 잰다. 정면 카메라에 노트북 화면이…, selftest(), 초음파 6개 기록: python3 us_log.py 초 파일.csv (읽기만 한다), 차와 연결하는 파일. 측정 프로그램(measure.py)은 이 파일을 통해서만 차를 움직이고 센서값을 읽는다. - RealCar: 진짜 차.…, time

### Community 50 - "기타 50"
Cohesion: 0.17
Nodes (7): 정리 문서의 '4. 커브' 전체를 다시 만든다. 80%는 60%와 100% 사이를 이은 추정값(* 표시), path(), 커브 제동 드리프트 맞춤: 바퀴가 잠기면 회전속도 r = min(k * v*tan(δ)/L, c * 잠기기 직전 r) 앞바퀴는 구르므로 앞축은…, 잰 회전속도 w(t) + 반지름 R → 바깥 뒷바퀴가 출발점에서 떨어진 거리. 구동 중 v=wR, 제동 중 v는 일정 감속, 뒤축은 바깥으로…, resid(), 정리 문서용 표: 직진 제동 시간대별 속도·거리, 커브 시간대별 속도·회전, scipy_optimize

### Community 51 - "기타 51"
Cohesion: 0.50
Nodes (4): copyright, linter, skip, test_copyright()

### Community 52 - "기타 52"
Cohesion: 0.25
Nodes (7): Gazebo 시험 요령 (CLAUDE.md 규칙과 함께), 다음 할 일, 받기, 실차가 있어야 하는 일 (당분간 못 함), 이어서 작업하기 (2026-12-12 기준), 지금 상태, 코드 지도

### Community 53 - "Gazebo 설정"
Cohesion: 0.50
Nodes (3): gazebo, ros__parameters, publish_rate

### Community 54 - "기타 54"
Cohesion: 0.50
Nodes (4): copyright, linter, skip, test_copyright()

### Community 55 - "기타 55"
Cohesion: 0.50
Nodes (3): flake8, linter, test_flake8()

### Community 56 - "기타 56"
Cohesion: 0.17
Nodes (3): FakeCar, 차와 연결하는 파일. 측정 프로그램(measure.py)은 이 파일을 통해서만 차를 움직이고 센서값을 읽는다. - RealCar: 진짜 차.…, RealCar

### Community 57 - "기타 57"
Cohesion: 0.24
Nodes (9): Mission1Env, seed로 맵·차량 특성·노이즈가 모두 정해진다. noise=False면 무작위화 없는 깨끗한 상태, follow(), parametrize, 시험용 운전: 지도를 보고 차로 중앙을 따라가고 빨간불에 선다(정답 운전사 아님), test_judge_failures(), test_lane_follow_finishes(), test_official_light_green_then_red() (+1 more)

### Community 59 - "기타 59"
Cohesion: 0.15
Nodes (12): Dataset, evaluate(), loader(), main(), pass98(), 미션 1 인지부 그물 학습. 실행(저장소 루트): timeout 3600 python3 -m mission1.train <촬영 폴더> <저장할…, Real, seed_worker() (+4 more)

### Community 64 - "기타 64"
Cohesion: 0.21
Nodes (15): check_shape(), make_track(), floor_sdf(), hard_track(), make_hard_scene(), pick_center(), 인지부 학습용 어려운 맵 장면: 어려운 맵(maps.trackgen.make_track(seed, hard=True))에서 90도 꺾임·연속…, real_colors() (+7 more)

### Community 65 - "기타 65"
Cohesion: 0.14
Nodes (12): collections, line_mask(), 밝은 얇은 선(폭 5cm) 강조: top-hat(주변 대비) + 적응 임계값 → 조명 변화에 강함, 후방 카메라로 지나온 차선을 보고 차의 위치·방향을 잰다. 엔코더·IMU 없이 '명령한 만큼 돌고 있는지' 확인하는 용도. 좌표: 차량(뒷바퀴…, 후방 사진 → (차로 중심에서 벗어난 거리 m(+왼쪽), 차로와 차의 방향 차이 rad(+왼쪽), 선이 보인 곳의 평균 back m). 선이…, 명령대로라면 돌았을 각도와 실제로 돈 각도를 비교한다. 전방 카메라가 본 길의 한 지점을 약 3초 뒤 후방 카메라가 다시 본다. 길은…, 전방 차로 중심 곡선(x, y)을 본 순간 부른다. dist·cmd: 지금까지 간 거리와 명령으로 돈 각도, 후방 차선을 본 순간 부른다. 아직 모르면 None, 알면 다음 둘: - 약 3초 동안 (실제로 돈 각도 - 명령한 각도) rad. 최근 1초… (+4 more)

### Community 66 - "가속 한계와 제어 설정"
Cohesion: 0.22
Nodes (9): 가속 한계 (접지력, 약 1.2 m/s²), 미끄러짐 (출발·제동 슬립율), 모터를 끄면 바퀴가 잠겨 미끄러짐, 커브 제동 드리프트, accel_max, accel_max, brake_mode, brake_yaw_cap (+1 more)

### Community 67 - "기타 67"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

### Community 68 - "기타 68"
Cohesion: 0.31
Nodes (8): board(), feature(), find(), main(), 노트북 화면의 체크무늬로 카메라 화각·렌즈 왜곡 측정: python3 calib_cam.py front|rear 카메라 앞에서 노트북 화면을…, 화면 크기에 맞춘 체크무늬. 둘레는 흰 여백, 찍은 자세가 서로 다른지 비교할 값: 중심 위치, 크기, 기울기(좌우·상하 변의 길이 비), solve()

### Community 69 - "기타 69"
Cohesion: 0.44
Nodes (11): _box(), _car(), _gantry(), _link(), _obstacle(), _poly(), 인지부 학습용 Gazebo 장면: 공식 트랙 위에 장애물·신호등·정지선을 무작위로 놓는다(시드 하나 = 장면 하나). 장면은 JSON으로…, 신호등: 기둥 2개 + 가로대 + 등 3개. 등은 다가오는 차 쪽(-x)을 본다 (+3 more)

### Community 70 - "기타 70"
Cohesion: 0.32
Nodes (4): lat_err(), Mon, Node, unwrap_step()

### Community 71 - "기타 71"
Cohesion: 0.29
Nodes (6): 노트북 쪽(hardware.py) 조건, 다 만든 뒤 확인 순서 (뒷바퀴를 든 채로), 모르면 나에게 물어볼 것, 아두이노 쪽 조건 (중요), 클로드에게 줄 글 (아래 전체를 복사하고, hardware.py · measure.py · 기존 코드 3가지를 함께 준다), 할 일

### Community 72 - "기타 72"
Cohesion: 0.38
Nodes (7): E1 무부하, 직진 측정 (PWM별 최고 속도·시정수), 출발 때 절음 (전원 접촉 의심), cmd_delay, motor_tau, speed_table_cmd, speed_table_mps

### Community 73 - "기타 73"
Cohesion: 0.29
Nodes (3): Capture, Node, st로 순간이동 → (사진, 실제 위치, 라이다 거리, 초음파 거리). 못 맞은 광선은 0

### Community 74 - "기타 74"
Cohesion: 0.22
Nodes (6): Config, LaneInfoExtractorSettings, MotionPlannerSettings, RecordingSettings, SimulationSenderSettings, Yolov8Settings

### Community 75 - "기타 75"
Cohesion: 0.36
Nodes (6): marshal, get_path(), get_pyc(), get_path(), get_pyc(), types

### Community 78 - "기타 78"
Cohesion: 0.29
Nodes (6): 노트북 쪽(hardware.py) 조건, 다 만든 뒤 확인 순서 (뒷바퀴를 든 채로), 모르면 나에게 물어볼 것, 아두이노 쪽 조건 (중요), 클로드에게 줄 글 (아래 전체를 복사하고, hardware.py · measure.py · 기존 코드 3가지를 함께 준다), 할 일

### Community 79 - "기타 79"
Cohesion: 0.33
Nodes (6): grid_center(), random_center(), 무작위 다각형의 모서리를 원호로 깎은 닫힌 길(직선 + 원호), 꼭짓점 v(반시계 순서)의 모서리를 반지름 radii의 원호로 깎은 닫힌 길. 원호끼리 겹치면 Reject, 어려운 맵: 바둑판 칸을 이어 붙인 덩어리의 테두리. 모서리가 모두 90도이고, 계단 모양 가장자리에서 왼쪽·오른쪽 꺾임이 번갈아 나와 S자가…, round_corners()

### Community 80 - "기타 80"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

## Knowledge Gaps
- **188 isolated node(s):** `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings`, `MotionPlannerSettings`, `RecordingSettings` (+183 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CLE53 실차 측정 결과 (2026-12-11)` connect `CLE53 실차 측정 결과 (2026-12-11)` to `가속 한계 (접지력, 약 1.2 m/s²)`, `기타 35`, `README.md`, `트랙 생성 설정`, `기타 72`, `vehicle_model.py`, `CLE53 실측 절차`?**
  _High betweenness centrality (0.163) - this node is a cross-community bridge._
- **Why does `안쪽 차로 회전 가능 여부` connect `트랙 생성 설정` to `CLE53 실차 측정 결과 (2026-12-11)`?**
  _High betweenness centrality (0.110) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `CLE53 실차 측정 결과 (2026-12-11)` (e.g. with `CLE53 실측 절차` and `CLE53 자율주행 차량`) actually correct?**
  _`CLE53 실차 측정 결과 (2026-12-11)` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings` to the rest of the system?**
  _188 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_sim2d.py` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Should `Gazebo 실행·조명` be split into smaller, more focused modules?**
  _Cohesion score 0.0975177304964539 - nodes in this community are weakly interconnected._
- **Should `model.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11553030303030302 - nodes in this community are weakly interconnected._