# Graph Report - automobile_project  (2026-12-12)

## Corpus Check
- 95 files · ~631,425 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1009 nodes · 1962 edges · 69 communities (64 shown, 5 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 148 edges (avg confidence: 0.7)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `34e90f2d`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- capture.py
- test_sim2d.py
- requirements.txt
- augment.py
- model.py
- types
- 012_deploy_lib.py
- official
- perception
- VehicleState
- CLE53 실차 측정 결과 (2026-12-11)
- calibrate.py
- ros__parameters
- Yolov8VisualizerNode
- Yolov8Node
- numpy
- judge.py
- vehicle
- train.py
- interfaces_pkg CMakeLists.txt
- trackgen.py
- vehicle_model.py
- test_expert.py
- labels.py
- rclpy_node
- camera_sim_node.py
- drive
- simulation_sender_node.py
- lane_cv.py
- 커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)
- yolov8_node.py
- README.md
- rclpy_qos
- lap_monitor.py
- lane_cv_node.py
- controller
- cle53_test.launch.py
- FakePerception
- expert_driver.py
- Gazebo 시뮬 실행
- rclpy
- MotorControlNode
- ament_flake8_main
- ament_pep257_main
- lane_info_extractor_node.py
- pytest
- 가속 한계 (접지력, 약 1.2 m/s²)
- run_world.sh
- os
- test_pep257
- main
- test_copyright
- decision_making_pkg/test/test_flake8.py
- gazebo
- test_copyright
- simulation_pkg/test/test_flake8.py
- 직진 측정 (PWM별 최고 속도·시정수)
- 보정 (calibrate.py)
- setuptools
- .__call__
- install.sh
- test_pep257
- .odometry

## God Nodes (most connected - your core abstractions)
1. `CLE53 실차 측정 결과 (2026-12-11)` - 32 edges
2. `ros__parameters` - 31 edges
3. `VehicleState` - 22 edges
4. `make_track()` - 20 edges
5. `label()` - 18 edges
6. `Vehicle` - 17 edges
7. `FakePerception` - 17 edges
8. `perception` - 17 edges
9. `interfaces_pkg CMakeLists.txt` - 17 edges
10. `PerceptionOutput` - 16 edges

## Surprising Connections (you probably didn't know these)
- `직진 측정 (PWM별 최고 속도·시정수)` --shares_data_with--> `test_straight_position_speed_accel()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)` --shares_data_with--> `test_curve()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `가속 한계 (접지력, 약 1.2 m/s²)` --shares_data_with--> `test_limits_not_exceeded()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `직진 제동 (감속 1.6~1.8 m/s²)` --shares_data_with--> `test_straight_brake()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `E1 무부하` --references--> `fit_lift()`  [INFERRED]
  common/calibration/MEASUREMENT.md → common/calibration/calibrate.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Gazebo 안전 실행 규칙** — claude_주기적_상태_확인, claude_모든_대기에_시간_제한, claude_pgrep_f_금지, claude_프로세스_그룹_정리, claude_동시_시뮬_실행_금지 [EXTRACTED 1.00]
- **실측 → 보정 → 시뮬 반영 흐름** — common_calibration_real_logger, common_calibration_test_sequence, common_calibration_calibrate, src_simulation_pkg_config_vehicle_dynamics, src_simulation_pkg_simulation_pkg_vehicle_model, common_calibration_measurement_보정 [EXTRACTED 1.00]
- **실차 측정값의 시뮬 반영·검증** — common_calibration_측정결과_20261211_직진, common_calibration_측정결과_20261211_직진_제동, common_calibration_측정결과_20261211_커브, common_calibration_측정결과_20261211_제동_드리프트, src_simulation_pkg_config_vehicle_dynamics, tests_test_real_car [INFERRED 0.95]

## Communities (69 total, 5 thin omitted)

### Community 0 - "Gazebo 실행·조명"
Cohesion: 0.08
Nodes (30): argparse, gazebo_msgs_srv, Capture, main(), Node, 인지부 학습 사진 촬영: Gazebo에서 차를 순간이동시키며 카메라·라이다·초음파를 저장한다(주행하지 않으므로 슬립과 무관). 사용(저장소…, st로 순간이동 → (사진, 실제 위치, 라이다 거리, 초음파 거리). 못 맞은 광선은 0, 햇빛 방향·세기와 바닥 햇빛 조각을 무작위로 (+22 more)

### Community 1 - "제어기와 미션1 환경"
Cohesion: 0.13
Nodes (27): Controller, 경로 추종 제어기: 조향은 Pure Pursuit, 속도는 모델로 추정한 속도를 목표에 맞춘다(제동 포함). 실차에서도 쓴다. 대회 때는…, params: 차량 모델 값(vehicle_dynamics.yaml). dt: 호출 주기, DecisionOutput, base_params(), random_params(), slip=True: 슬립·관성 주행 시험용 추정값(실측 전 속도표 사용, 2026-12-11 실측은 슬립 없는 쪽에 맞춤), MotionCommand와 같은 규격: 조향 -7~7(음수=좌), PWM -255~255 (+19 more)

### Community 2 - "필요 라이브러리"
Cohesion: 0.20
Nodes (9): numpy, opencv-python, pynput, pyserial, setuptools, torch, torchvision, ultralytics (+1 more)

### Community 3 - "사진 변형"
Cohesion: 0.20
Nodes (14): augment_image(), augment_sensors(), lamp_bloom(), main(), 학습용 사진·센서값 변형: 깨끗한 원본에 노이즈·역광·색조를 매번 다르게 입힌다. 원본 파일은 바꾸지 않는다. 주행용 카메라…, brighten(), pixel(), 월드는 어둡게 렌더링돼 있음(EXPOSURE_K 0.35). 확인용으로 평균 밝기만 맞춘다 (+6 more)

### Community 4 - "인지 신경망과 기억"
Cohesion: 0.09
Nodes (35): 미션 1 인지 모델 처리 시간, PerceptionOutput, dataclasses, cells_to_points(), Memory, points_to_cells(), 기억 장치: 사진 한 장만 보는 AI의 답에 '조금 전에 본 것'을 더한다. - 장애물: 본 자리를 3초 동안 기억(옆·뒤로 지나간 차도 잊지…, cell() (+27 more)

### Community 5 - "트랙 장애물 종류"
Cohesion: 0.04
Nodes (45): length, outline, width, length, outline, width, length, outline (+37 more)

### Community 6 - "파일 처리 도구"
Cohesion: 0.09
Nodes (18): datetime, importlib_util, marshal, py_compile, shutil, get_path(), get_pyc(), get_path() (+10 more)

### Community 7 - "트랙 생성 설정"
Cohesion: 0.05
Nodes (39): A, B, count, gap, keep_out, lateral, official_size, pass_width (+31 more)

### Community 8 - "2D 시뮬 센서 설정"
Cohesion: 0.05
Nodes (38): floor, hfov, pitch, x, z, judge, clearance, stop_speed (+30 more)

### Community 9 - "공용 인터페이스"
Cohesion: 0.22
Nodes (3): _Arr, 필드를 선언 순서대로 이어 붙인 1차원 배열로 변환, VehicleState

### Community 10 - "실차 측정 결과"
Cohesion: 0.21
Nodes (16): CLE53 실차 측정 결과 (2026-12-11), IMU (ZED-F9R), NEO-D9S, 라이다, 시뮬레이션 설정과 다른 점 (미반영), 우측 아크릴판, 정면 카메라 영상 지연 (77ms), 정면 카메라 화각 (68.1°) (+8 more)

### Community 11 - "차량 보정 도구"
Cohesion: 0.18
Nodes (16): calibrate(), commands(), fit(), fit_lift(), load(), 앞바퀴 엔코더(비구동) + IMU 가속도 상보 필터 → 차체 속도, 뒷바퀴와 비교한 슬립률, 정답 파라미터(기본값과 다름)로 가짜 실측 → 보정 → 회복 확인, vehicle_dynamics.yaml → PARAMS 덮어쓴 dict(주석 보존 위해 PyYAML로 읽기만) (+8 more)

### Community 12 - "실측 절차와 동역학 값"
Cohesion: 0.18
Nodes (17): E2 직진, 정적 측정 (줄자·저울), c_rr, cg_h, com_x, drive_force_max, drive_frac, mass (+9 more)

### Community 13 - "YOLO 시각화"
Cohesion: 0.18
Nodes (10): array, Detection, KeyPoint3D, Marker, DetectionArray, Image, LifecycleNode, LifecycleState (+2 more)

### Community 14 - "YOLO 인식 노드"
Cohesion: 0.16
Nodes (10): BoundingBox2D, KeyPoint2DArray, Mask, Results, main(), Image, LifecycleNode, LifecycleState (+2 more)

### Community 15 - "가짜 인지와 정답 운전사"
Cohesion: 0.13
Nodes (20): load(), 곡률 kappa(뒷축 기준)로 돌 때 차의 점 (x, y)가 바깥으로 더 튀어나오는 길이. 기본은 앞 모서리, swing(), 인지 → 판단 → 제어 공용 자료형(ROS 비의존). 좌표 base_link(뒷축 중심, +x 앞, +y 왼쪽), 단위 m·rad., 2D 차량. 동역학은 Gazebo와 같은 vehicle_model.py, 값은 vehicle_dynamics.yaml(실측 보정 결과)., known_obstacles(), lane_target(), 미션 1 정답 운전사: 바깥 차로 우선(실차 최소 회전 반지름 1.85m라 안쪽 차로의 급커브를 못 돎), 장애물 회피, 빨간불 정지, 커브… (+12 more)

### Community 16 - "심판과 2D 차량"
Cohesion: 0.19
Nodes (8): clearance(), inside(), Judge, 심판: 신호등 상태를 바꾸고 이탈·충돌·빨간불 통과·정지 위치·완주를 판정한다., 차체·사이드미러·아크릴판과 장애물 사이 거리(겹치면 0), (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, seg_dist(), test_clearance()

### Community 17 - "차량 설정값"
Cohesion: 0.11
Nodes (19): x, y, x, y, cmd_delay, motor_tau, mu_scale, speed_scale (+11 more)

### Community 18 - "인지 신경망 학습"
Cohesion: 0.20
Nodes (11): Dataset, prep(), evaluate(), loader(), main(), 미션 1 인지부 그물 학습. 실행(저장소 루트): timeout 3600 python3 -m mission1.train <촬영 폴더> <저장할…, seed_worker(), Shots (+3 more)

### Community 19 - "시뮬 명령 전달"
Cohesion: 0.15
Nodes (13): interfaces_pkg CMakeLists.txt, BoundingBox2D.msg, BoundingBox3D.msg, Detection.msg, KeyPoint2D.msg, KeyPoint2DArray.msg, KeyPoint3D.msg, KeyPoint3DArray.msg (+5 more)

### Community 20 - "트랙 생성기"
Cohesion: 0.05
Nodes (65): csv, Exception, functools, draw(), main(), 맵 미리보기. 사용(저장소 루트): python3 -m maps.plot_tracks <출력.png> [맵 수=18] [첫 시드=0], normals(), Obstacle (+57 more)

### Community 21 - "차량 동역학 모델"
Cohesion: 0.15
Nodes (15): drive_speed(), floor_scale(), lat_force(), model_step(), motor_force(), mu_of(), CLE53 차량 동역학 모델(ROS 비의존). simulation_sender_node(시뮬)와 common/calibration(실측…, cmd=(조향 목표 rad, PWM 좌, PWM 우). st 갱신 후 (v_x, v_y, r) 반환. pose 있으면 바닥 배율 적용 (+7 more)

### Community 22 - "정답 운전사 시험"
Cohesion: 0.17
Nodes (24): place(), main(), 정답 운전사 시험. 사용(저장소 루트): python3 -m mission1.evaluate [맵 수=100] [첫 시드=1000] [slip], run(), summary(), expert(), nxt = (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, multiprocessing (+16 more)

### Community 23 - "인지 정답과 사진 변형"
Cohesion: 0.16
Nodes (18): 센서에 실제로 잡히는 다각형 번호들(노이즈 없음), 광선마다 가장 가까운 다각형 변까지 거리(없으면 inf), 센서별로 실제 감지되는 광선. h = 장애물 높이(광선마다 다르게 줄 수 있음), raycast(), raycast_owner(), visible(), draw(), hidden() (+10 more)

### Community 24 - "보정 실험 설계"
Cohesion: 0.19
Nodes (11): CLE53 실측 절차, E4 스텝 조향, E5 커브 급가속·좌우 PWM 차, 실차 엔코더·IMU 브리지 (미구현), 실차 토픽 규격, 앞·뒤 엔코더 사용 불가, interfaces_pkg_msg, rclpy_node (+3 more)

### Community 25 - "카메라 시뮬레이션"
Cohesion: 0.15
Nodes (13): collections, 매트 위 색 (밝기·BGR), nav_msgs_msg, CameraSimNode, glare(), knee(), main(), Node (+5 more)

### Community 26 - "실차 대조 시험"
Cohesion: 0.25
Nodes (7): new_state(), cmds: (조향, PWM좌, PWM우) 목록을 dt 간격으로 → 각 스텝 (v_x, v_y, r, w_l, w_r) 배열, run(), drive(), t=0에 PWM(%)을 sec초 주고 끈다. 조향은 출발 전에 이미 꺾어 둠(커브 측정과 같게). 반환 [i] = i*DT 시각의 (v_x,…, test_curve(), test_straight_position_speed_accel()

### Community 27 - "시뮬 설정 코드"
Cohesion: 0.18
Nodes (8): geometry_msgs_msg, Config, LaneInfoExtractorSettings, MotionPlannerSettings, RecordingSettings, SimulationSenderSettings, Yolov8Settings, MotionCommand(조향 -7~7, 좌·우 PWM -255~255) → 차량 동역학 모델(vehicle_model.py) → Gazebo…

### Community 28 - "모션 플래너"
Cohesion: 0.07
Nodes (28): math, bev(), find_lines(), LaneDetector, lateral_at(), line_mask(), offset_curve(), 선 점들을 2차 다항식 y(x)로 맞춘 뒤 좌측 법선 방향으로 off(m) 평행이동. 근거리는 0.3m까지 연장. a: 점이 적을 때(햇빛… (+20 more)

### Community 29 - "커브 측정과 조향 값"
Cohesion: 0.18
Nodes (11): E3 원 선회, 안쪽 차로 회전 가능 여부, 속도가 오르면 반지름 약 10% 증가, 커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m), 커브 80% 추정값, r_min, accel_turn_k, alpha_peak (+3 more)

### Community 30 - "ROS 노드 공통"
Cohesion: 0.14
Nodes (13): ament_index_python_packages, message_filters, rclpy_duration, rclpy_lifecycle, main(), DetectionArray.msg, std_srvs_srv, torch (+5 more)

### Community 31 - "프로젝트 문서·규칙"
Cohesion: 0.24
Nodes (9): CLE53 자율주행 차량, End-to-End 모델 계획 (모방학습 → 강화학습), 대회 온라인 교육 템플릿 simulation_ws, 2027 경기도 대학생 자율주행 경진대회, 모방학습 준비, 시뮬레이션 환경, 시뮬레이터 실행, 조명 대응 (+1 more)

### Community 32 - "경로 계획 노드"
Cohesion: 0.24
Nodes (6): rclpy_qos, scipy_interpolate, main(), PathPlannerNode, Node, PathPlanningResult.msg

### Community 33 - "랩 판정"
Cohesion: 0.28
Nodes (5): lat_err(), Mon, Node, unwrap_step(), time

### Community 34 - "차선 인식 노드"
Cohesion: 0.17
Nodes (10): cv_bridge, sensor_msgs_msg, LaneCvNode, main(), Node, 영상처리 차선 인식 노드(YOLO 미사용): camera/image_raw → 2차선 중심 곡선 → path_planning_result.…, vehicle_to_roi(), ImageSaverNode (+2 more)

### Community 35 - "가속 한계와 제어 설정"
Cohesion: 0.20
Nodes (9): 직진 제동 (감속 1.6~1.8 m/s²), controller, brake_max, lookahead, lookahead_k, speed_tau, dt, brake_decel (+1 more)

### Community 36 - "Gazebo 실행 파일"
Cohesion: 0.27
Nodes (9): launch_actions, launch_ros_actions, launch_substitutions, re, generate_launch_description(), launch_setup(), 월드의 sun_light 방향·색 → camera_sim_node 역광 초기값, sun_params() (+1 more)

### Community 38 - "Gazebo 정답 주행"
Cohesion: 0.32
Nodes (4): Expert, main(), Node, steer_cmd()

### Community 39 - "기타 39"
Cohesion: 0.46
Nodes (8): CLAUDE.md 프로젝트 작업 규칙, Gazebo 시뮬 실행, 대기 조건에 pgrep -f 금지, 동시에 두 시뮬 실행 금지, 모든 대기에 시간 제한, colcon build 후 install cmp 확인, 일정 주기로 확인, 정리는 프로세스 그룹 전체

### Community 40 - "경로 시각화"
Cohesion: 0.22
Nodes (6): rclpy, main(), PathVisualizerNode, Image, Node, PathPlanningResult

### Community 41 - "모터 제어 노드"
Cohesion: 0.24
Nodes (5): main(), MotorControlNode, Node, 시뮬 센서값(실차와 같은 규격): 바퀴 둘레 속도 [앞왼, 앞오, 뒤왼, 뒤오] m/s, 요레이트, 가속도 x·y (차체 좌표) 앞바퀴는…, sensors()

### Community 42 - "코드 스타일 검사"
Cohesion: 0.22
Nodes (7): ament_flake8_main, flake8, linter, test_flake8(), flake8, linter, test_flake8()

### Community 43 - "문서 형식 검사"
Cohesion: 0.22
Nodes (7): ament_pep257_main, linter, pep257, test_pep257(), linter, pep257, test_pep257()

### Community 44 - "차선 정보 추출"
Cohesion: 0.25
Nodes (6): LaneInfo, main(), DetectionArray, Node, Yolov8InfoExtractor, LaneInfo.msg

### Community 46 - "제동과 드리프트"
Cohesion: 0.22
Nodes (9): 가속 한계 (접지력, 약 1.2 m/s²), 미끄러짐 (출발·제동 슬립율), 모터를 끄면 바퀴가 잠겨 미끄러짐, 커브 제동 드리프트, accel_max, accel_max, brake_mode, brake_yaw_cap (+1 more)

### Community 47 - "기타 47"
Cohesion: 0.32
Nodes (5): 미션 2 (평행주차), 환경 확인 (run_world.sh PASS), cleanup(), run_world.sh script, 토너먼트

### Community 48 - "주행 기록기"
Cohesion: 0.15
Nodes (10): cv2, json, os, 차선 인식 파이프라인 (lane_cv), gt_lateral(), main(), 중심선 위 점 중 차량 좌표 전방거리가 f에 가장 가까운(앞쪽, 근처) 점의 횡위치, Node (+2 more)

### Community 49 - "기타 49"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

### Community 50 - "실차 기록 도구"
Cohesion: 0.25
Nodes (8): main(), copyright, linter, test_copyright(), copyright, linter, skip, test_copyright()

### Community 51 - "기타 51"
Cohesion: 0.50
Nodes (4): copyright, linter, skip, test_copyright()

### Community 52 - "기타 52"
Cohesion: 0.50
Nodes (3): flake8, linter, test_flake8()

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
Cohesion: 0.38
Nodes (7): E1 무부하, 직진 측정 (PWM별 최고 속도·시정수), 출발 때 절음 (전원 접촉 의심), cmd_delay, motor_tau, speed_table_cmd, speed_table_mps

### Community 57 - "기타 57"
Cohesion: 0.40
Nodes (5): residual(), scale_of(), 보정 (calibrate.py), 정규화 RMS, simulation_sender_node

### Community 66 - "기타 66"
Cohesion: 0.67
Nodes (3): add_alias(), install.sh script, 패키지 빌드

### Community 67 - "기타 67"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

## Knowledge Gaps
- **146 isolated node(s):** `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings`, `MotionPlannerSettings`, `RecordingSettings` (+141 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CLE53 실차 측정 결과 (2026-12-11)` connect `CLE53 실차 측정 결과 (2026-12-11)` to `controller`, `model.py`, `가속 한계 (접지력, 약 1.2 m/s²)`, `numpy`, `run_world.sh`, `rclpy_node`, `camera_sim_node.py`, `직진 측정 (PWM별 최고 속도·시정수)`, `보정 (calibrate.py)`, `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)`, `README.md`?**
  _High betweenness centrality (0.229) - this node is a cross-community bridge._
- **Why does `안쪽 차로 회전 가능 여부` connect `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)` to `CLE53 실차 측정 결과 (2026-12-11)`, `official`?**
  _High betweenness centrality (0.145) - this node is a cross-community bridge._
- **Why does `official` connect `official` to `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)`?**
  _High betweenness centrality (0.140) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `CLE53 실차 측정 결과 (2026-12-11)` (e.g. with `CLE53 실측 절차` and `CLE53 자율주행 차량`) actually correct?**
  _`CLE53 실차 측정 결과 (2026-12-11)` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 9 inferred relationships involving `VehicleState` (e.g. with `Vehicle` and `lamp_bloom()`) actually correct?**
  _`VehicleState` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings` to the rest of the system?**
  _146 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `capture.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0753045404208195 - nodes in this community are weakly interconnected._