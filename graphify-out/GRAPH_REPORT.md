# Graph Report - automobile_project  (2026-12-12)

## Corpus Check
- 98 files · ~634,374 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1057 nodes · 2053 edges · 65 communities (63 shown, 2 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 151 edges (avg confidence: 0.7)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `3e7bfd08`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- capture.py
- test_sim2d.py
- 필요 라이브러리
- augment.py
- model.py
- 트랙 장애물 종류
- 파일 처리 도구
- official
- 2D 시뮬 센서 설정
- interfaces.py
- CLE53 실차 측정 결과 (2026-12-11)
- calibrate.py
- ros__parameters
- YOLO 시각화
- YOLO 인식 노드
- common/config.py
- 보정 실험 설계
- vehicle
- train.py
- 시뮬 명령 전달
- trackgen.py
- vehicle_model.py
- evaluate.py
- test_expert.py
- simulation_sender_node.py
- 카메라 시뮬레이션
- judge.py
- numpy
- lane_cv_node.py
- CLE53 실측 절차
- yolov8_node.py
- README.md
- 경로 계획 노드
- FakePerception
- image_saver_node.py
- 직진 측정 (PWM별 최고 속도·시정수)
- Gazebo 실행 파일
- main
- rclpy_qos
- 기타 39
- path_visualizer_node.py
- 기타 41
- 코드 스타일 검사
- ament_pep257_main
- Controller
- 저작권 검사
- simulation_pkg/config.py
- 기타 47
- os
- test_pep257
- MotorControlNode
- 기타 51
- 이어서 작업하기 (2026-12-12 기준)
- Gazebo 설정
- 기타 54
- 기타 55
- E4 스텝 조향
- 기타 64
- 기타 66
- 기타 67

## God Nodes (most connected - your core abstractions)
1. `CLE53 실차 측정 결과 (2026-12-11)` - 32 edges
2. `ros__parameters` - 31 edges
3. `VehicleState` - 22 edges
4. `make_track()` - 20 edges
5. `FakePerception` - 19 edges
6. `label()` - 18 edges
7. `Vehicle` - 17 edges
8. `perception` - 17 edges
9. `interfaces_pkg CMakeLists.txt` - 17 edges
10. `PerceptionOutput` - 16 edges

## Surprising Connections (you probably didn't know these)
- `커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m)` --shares_data_with--> `test_curve()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `가속 한계 (접지력, 약 1.2 m/s²)` --shares_data_with--> `test_limits_not_exceeded()`  [INFERRED]
  common/calibration/측정결과_20261211.md → tests/test_real_car.py
- `직진 측정 (PWM별 최고 속도·시정수)` --shares_data_with--> `test_straight_position_speed_accel()`  [INFERRED]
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

## Communities (65 total, 2 thin omitted)

### Community 0 - "Gazebo 실행·조명"
Cohesion: 0.08
Nodes (30): argparse, gazebo_msgs_srv, Capture, main(), Node, 인지부 학습 사진 촬영: Gazebo에서 차를 순간이동시키며 카메라·라이다·초음파를 저장한다(주행하지 않으므로 슬립과 무관). 사용(저장소…, st로 순간이동 → (사진, 실제 위치, 라이다 거리, 초음파 거리). 못 맞은 광선은 0, 햇빛 방향·세기와 바닥 햇빛 조각을 무작위로 (+22 more)

### Community 1 - "제어기와 미션1 환경"
Cohesion: 0.12
Nodes (26): 경로 추종 제어기: 조향은 Pure Pursuit, 속도는 모델로 추정한 속도를 목표에 맞춘다(제동 포함). 실차에서도 쓴다. 대회 때는…, DecisionOutput, base_params(), random_params(), slip=True: 슬립·관성 주행 시험용 추정값(실측 전 속도표 사용, 2026-12-11 실측은 슬립 없는 쪽에 맞춤), MotionCommand와 같은 규격: 조향 -7~7(음수=좌), PWM -255~255, Vehicle, copy (+18 more)

### Community 2 - "필요 라이브러리"
Cohesion: 0.20
Nodes (9): numpy, opencv-python, pynput, pyserial, setuptools, torch, torchvision, ultralytics (+1 more)

### Community 3 - "사진 변형"
Cohesion: 0.15
Nodes (20): augment_image(), augment_sensors(), lamp_bloom(), main(), 학습용 사진·센서값 변형: 깨끗한 원본에 노이즈·역광·색조를 매번 다르게 입힌다. 원본 파일은 바꾸지 않는다. 주행용 카메라…, brighten(), draw(), label() (+12 more)

### Community 4 - "인지 신경망과 기억"
Cohesion: 0.13
Nodes (24): 미션 1 인지 모델 처리 시간, PerceptionOutput, pixel(), 차량 좌표 점 (N, 3) → 사진 좌표 (N, 2), 화면 안에 있는지, cell(), conv(), lane_col(), loss_fn() (+16 more)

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
Cohesion: 0.13
Nodes (17): _Arr, 인지 → 판단 → 제어 공용 자료형(ROS 비의존). 좌표 base_link(뒷축 중심, +x 앞, +y 왼쪽), 단위 m·rad., 필드를 선언 순서대로 이어 붙인 1차원 배열로 변환, VehicleState, dataclasses, cells_to_points(), Memory, points_to_cells() (+9 more)

### Community 10 - "실차 측정 결과"
Cohesion: 0.16
Nodes (19): CLE53 실차 측정 결과 (2026-12-11), NEO-D9S, 라이다, 미끄러짐 (출발·제동 슬립율), 모터를 끄면 바퀴가 잠겨 미끄러짐, 시뮬레이션 설정과 다른 점 (미반영), 안쪽 차로 회전 가능 여부, 우측 아크릴판 (+11 more)

### Community 11 - "차량 보정 도구"
Cohesion: 0.17
Nodes (19): calibrate(), commands(), fit(), fit_lift(), load(), 앞바퀴 엔코더(비구동) + IMU 가속도 상보 필터 → 차체 속도, 뒷바퀴와 비교한 슬립률, 정답 파라미터(기본값과 다름)로 가짜 실측 → 보정 → 회복 확인, vehicle_dynamics.yaml → PARAMS 덮어쓴 dict(주석 보존 위해 PyYAML로 읽기만) (+11 more)

### Community 12 - "실측 절차와 동역학 값"
Cohesion: 0.11
Nodes (27): E2 직진, E3 원 선회, 정적 측정 (줄자·저울), 속도가 오르면 반지름 약 10% 증가, 커브 제동 드리프트, 커브 (최대 조향 반지름 왼쪽 1.98m, 오른쪽 1.83m), accel_turn_k, alpha_peak (+19 more)

### Community 13 - "YOLO 시각화"
Cohesion: 0.18
Nodes (10): array, Detection, KeyPoint3D, Marker, DetectionArray, Image, LifecycleNode, LifecycleState (+2 more)

### Community 14 - "YOLO 인식 노드"
Cohesion: 0.16
Nodes (10): BoundingBox2D, KeyPoint2DArray, Mask, Results, main(), Image, LifecycleNode, LifecycleState (+2 more)

### Community 15 - "가짜 인지와 정답 운전사"
Cohesion: 0.13
Nodes (17): load(), 곡률 kappa(뒷축 기준)로 돌 때 차의 점 (x, y)가 바깥으로 더 튀어나오는 길이. 기본은 앞 모서리, swing(), 2D 차량. 동역학은 Gazebo와 같은 vehicle_model.py, 값은 vehicle_dynamics.yaml(실측 보정 결과)., known_obstacles(), lane_target(), 미션 1 정답 운전사: 바깥 차로 우선(실차 최소 회전 반지름 1.85m라 안쪽 차로의 급커브를 못 돎), 장애물 회피, 빨간불 정지, 커브…, 지금 센서에 잡히는 장애물 + 바로 옆·뒤의 장애물(인지부가 기억하는 범위) (+9 more)

### Community 16 - "보정 실험 설계"
Cohesion: 0.17
Nodes (11): cut_in(), main(), MotionPlanningNode, pure_pursuit_cmd(), Node, PathPlanningResult, ROI 픽셀 → 뒷바퀴축 기준 (전방 m, 좌측 m), 목표점(차량 좌표)으로 pure pursuit 조향 명령(-7~7) (+3 more)

### Community 17 - "차량 설정값"
Cohesion: 0.10
Nodes (20): dt, x, y, x, y, cmd_delay, motor_tau, mu_scale (+12 more)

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
Cohesion: 0.12
Nodes (19): 차량 동역학 (슬립·지연 모델), drive_speed(), floor_scale(), lat_force(), model_step(), motor_force(), mu_of(), new_state() (+11 more)

### Community 22 - "정답 운전사 시험"
Cohesion: 0.50
Nodes (4): main(), 정답 운전사 시험. 사용(저장소 루트): python3 -m mission1.evaluate [맵 수=100] [첫 시드=1000] [slip], summary(), multiprocessing

### Community 23 - "기타 23"
Cohesion: 0.22
Nodes (20): place(), run(), expert(), nxt = (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, parametrize, 정답 운전사 시험. 많은 맵 시험은 python3 -m mission1.evaluate, straight(), test_lane_choice() (+12 more)

### Community 24 - "차선 정보 추출"
Cohesion: 0.16
Nodes (13): collections, E5 커브 급가속·좌우 PWM 차, geometry_msgs_msg, interfaces_pkg_msg, rclpy, rclpy_node, sensor_msgs_msg, main() (+5 more)

### Community 25 - "카메라 시뮬레이션"
Cohesion: 0.16
Nodes (12): 매트 위 색 (밝기·BGR), CameraSimNode, glare(), knee(), main(), Node, 시뮬 전용 카메라 후처리: camera/image_sim(Gazebo 원본) → 역광 + 자동노출 흉내 → camera/image_raw.…, 찍은 시각(header.stamp)에서 latency가 지난 화면 중 가장 새것을 내보낸다. 전에는 다음 화면이 와야 내보내서, 화면이 느릴… (+4 more)

### Community 26 - "기타 26"
Cohesion: 0.19
Nodes (8): clearance(), inside(), Judge, 심판: 신호등 상태를 바꾸고 이탈·충돌·빨간불 통과·정지 위치·완주를 판정한다., 차체·사이드미러·아크릴판과 장애물 사이 거리(겹치면 0), (차 앞 끝 → 다음 정지선 거리, 신호) 또는 None, seg_dist(), test_clearance()

### Community 27 - "기타 27"
Cohesion: 0.20
Nodes (12): build_rays(), 가짜 인지부: 지도와 차 위치로 PerceptionOutput을 만든다. 센서로 보이는 것만, 노이즈를 섞어서., (시작점, 방향, 센서 번호) 차량 좌표. 센서 0 = 라이다, 1 = 전방 카메라, -1 = 후방 카메라, 2~ = 초음파, 광선마다 가장 가까운 다각형 변까지 거리(없으면 inf), 센서별로 실제 감지되는 광선. h = 장애물 높이(광선마다 다르게 줄 수 있음), raycast(), visible(), hidden() (+4 more)

### Community 28 - "모션 플래너"
Cohesion: 0.05
Nodes (44): math, beside(), dash_ends(), DashOdom, 중앙 점선의 끝을 표식으로 써서 달린 거리를 바로잡는다(엔코더 없이). 앞 화면: 같은 점선 끝이 다음 화면까지 다가온 거리 = 실제로 달린…, 위에서 본 그림에서 카메라에 실제로 찍힌 칸. 가장자리는 잘린 점선을 끝으로 잘못 보지 않게 조금 깎는다, 선 그림에서 선 조각의 양 끝 → [(행, 열, 위쪽 끝이면 -1 아래쪽 끝이면 1)]. 화면 가장자리에서 잘린 끝은 뺀다, 점 (x, y)가 차로 중심 곡선에서 왼쪽으로 떨어진 거리(m) (+36 more)

### Community 29 - "커브 측정과 조향 값"
Cohesion: 0.40
Nodes (5): CLE53 실측 절차, 실차 엔코더·IMU 브리지 (미구현), 실차 토픽 규격, 앞·뒤 엔코더 사용 불가, simulation_sender_node

### Community 30 - "ROS 노드 공통"
Cohesion: 0.17
Nodes (11): message_filters, rclpy_duration, rclpy_lifecycle, main(), DetectionArray.msg, std_srvs_srv, typing, ultralytics (+3 more)

### Community 31 - "프로젝트 문서·규칙"
Cohesion: 0.27
Nodes (8): CLE53 자율주행 차량, End-to-End 모델 계획 (모방학습 → 강화학습), 대회 온라인 교육 템플릿 simulation_ws, 모방학습 준비, 시뮬레이션 환경, 조명 대응, 차선 인식 파이프라인 (lane_cv), collect_demos.sh script

### Community 32 - "경로 계획 노드"
Cohesion: 0.20
Nodes (7): LaneInfo, scipy_interpolate, DetectionArray, main(), PathPlannerNode, Node, PathPlanningResult.msg

### Community 33 - "기타 33"
Cohesion: 0.24
Nodes (5): FakePerception, nxt = (정지선까지 거리, 신호) 또는 None, 후방 카메라: 차 뒤 0.75m에서 가장 가까운 차로 중심과 차의 위치·방향 차이, 후방 카메라에서 뒤로 back, 오른쪽으로 side(m) 떨어진 바닥 점이 화면(16:9)에 들어오는지, rear_seen()

### Community 34 - "차선 인식 노드"
Cohesion: 0.33
Nodes (4): cv_bridge, ImageSaverNode, main(), Node

### Community 35 - "가속 한계와 제어 설정"
Cohesion: 0.11
Nodes (22): E1 무부하, 가속 한계 (접지력, 약 1.2 m/s²), 직진 측정 (PWM별 최고 속도·시정수), 직진 제동 (감속 1.6~1.8 m/s²), 출발 때 절음 (전원 접촉 의심), controller, accel_max, brake_max (+14 more)

### Community 36 - "Gazebo 실행 파일"
Cohesion: 0.21
Nodes (11): ament_index_python_packages, launch_actions, launch_ros_actions, launch_substitutions, re, 시뮬레이터 실행, generate_launch_description(), launch_setup() (+3 more)

### Community 37 - "기타 37"
Cohesion: 0.25
Nodes (8): main(), copyright, linter, test_copyright(), copyright, linter, skip, test_copyright()

### Community 38 - "Gazebo 정답 주행"
Cohesion: 0.28
Nodes (5): rclpy_qos, Expert, main(), Node, steer_cmd()

### Community 39 - "기타 39"
Cohesion: 0.46
Nodes (8): CLAUDE.md 프로젝트 작업 규칙, Gazebo 시뮬 실행, 대기 조건에 pgrep -f 금지, 동시에 두 시뮬 실행 금지, 모든 대기에 시간 제한, colcon build 후 install cmp 확인, 일정 주기로 확인, 정리는 프로세스 그룹 전체

### Community 40 - "경로 시각화"
Cohesion: 0.24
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
Cohesion: 0.20
Nodes (7): Config, LaneInfoExtractorSettings, MotionPlannerSettings, RecordingSettings, SimulationSenderSettings, Yolov8Settings, torch

### Community 47 - "기타 47"
Cohesion: 0.32
Nodes (5): 미션 2 (평행주차), 환경 확인 (run_world.sh PASS), cleanup(), run_world.sh script, 토너먼트

### Community 48 - "주행 기록기"
Cohesion: 0.11
Nodes (15): cv2, json, nav_msgs_msg, os, gt_lateral(), main(), 중심선 위 점 중 차량 좌표 전방거리가 f에 가장 가까운(앞쪽, 근처) 점의 횡위치, lat_err() (+7 more)

### Community 49 - "문서 형식 검사"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

### Community 50 - "기타 50"
Cohesion: 0.24
Nodes (5): main(), MotorControlNode, Node, 시뮬 센서값(실차와 같은 규격): 바퀴 둘레 속도 [앞왼, 앞오, 뒤왼, 뒤오] m/s, 요레이트, 가속도 x·y (차체 좌표) 앞바퀴는…, sensors()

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
Cohesion: 0.29
Nodes (7): E4 스텝 조향, IMU (ZED-F9R), 조향 측정 (ADC·각도), 조향 모터 세기별 속도, max_steer, steer_rate, yaw_inertia

### Community 66 - "기타 66"
Cohesion: 0.67
Nodes (3): add_alias(), install.sh script, 패키지 빌드

### Community 67 - "기타 67"
Cohesion: 0.50
Nodes (3): linter, pep257, test_pep257()

## Knowledge Gaps
- **152 isolated node(s):** `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings`, `MotionPlannerSettings`, `RecordingSettings` (+147 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CLE53 실차 측정 결과 (2026-12-11)` connect `CLE53 실차 측정 결과 (2026-12-11)` to `직진 측정 (PWM별 최고 속도·시정수)`, `model.py`, `ros__parameters`, `common/config.py`, `기타 47`, `E4 스텝 조향`, `카메라 시뮬레이션`, `CLE53 실측 절차`, `README.md`?**
  _High betweenness centrality (0.210) - this node is a cross-community bridge._
- **Why does `안쪽 차로 회전 가능 여부` connect `CLE53 실차 측정 결과 (2026-12-11)` to `ros__parameters`, `official`?**
  _High betweenness centrality (0.140) - this node is a cross-community bridge._
- **Why does `official` connect `official` to `CLE53 실차 측정 결과 (2026-12-11)`?**
  _High betweenness centrality (0.136) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `CLE53 실차 측정 결과 (2026-12-11)` (e.g. with `CLE53 실측 절차` and `CLE53 자율주행 차량`) actually correct?**
  _`CLE53 실차 측정 결과 (2026-12-11)` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Are the 9 inferred relationships involving `VehicleState` (e.g. with `Vehicle` and `lamp_bloom()`) actually correct?**
  _`VehicleState` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `collect_demos.sh script`, `Yolov8Settings`, `LaneInfoExtractorSettings` to the rest of the system?**
  _152 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `capture.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0753045404208195 - nodes in this community are weakly interconnected._