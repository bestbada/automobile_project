# Graph Report - automobile_project  (2026-12-14)

## Corpus Check
- 161 files · ~138,317 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1892 nodes · 4526 edges · 142 communities (107 shown, 35 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 206 edges (avg confidence: 0.84)
- Token cost: 286,847 input · 0 output

## Community Hubs (Navigation)
- 실차 측정 스크립트
- ROS2 노드 의존성
- 트랙 생성·공식 맵
- YOLOv8 검출 노드
- 대회 규정집
- 2D 시뮬·정답운전사 시험
- 측정 분석 도구
- 가짜 인지·광선 추적
- 실차 측정 결과 문서
- Gazebo 장면·구간 시험
- 판단부 DAgger 학습
- 실시간 인지 파이프라인
- 실패 지점 추적
- 인지 학습·GPU 증강
- 동역학 파라미터 YAML
- 차량 설정 vehicle.yaml
- 어려운 장면 촬영
- 차선 거르개 진단
- 인지 격자 모델
- 판단부 추적 도구
- 격자 기억 Memory
- 조향 보정
- 실차 하드웨어(GPS·IMU)
- Gazebo 실패 장면 모음
- 측정 하드웨어 공용
- 인지 정답 라벨
- 측정 캠페인 요약
- 공용 인터페이스·판단 노드
- 실차 영상 인지 시험
- BEV 설명 도구
- 차선 거르개 LaneFilter
- 고전 차선 인식 lane_cv
- 인계·구간 신호 시험
- Mission1 환경·평가
- 촬영 셸 스크립트
- 트랙 자료형
- 배포 라이브러리 로더
- 트랙 무작위 설정
- 2D 심판 Judge
- 시뮬 차량 동역학
- 장애물 종류 설정
- 영상 증강·햇빛
- Gazebo 사진 촬영기
- 인지 오류 흉내 설정
- 정답 운전사(ROS 스크립트)
- 동역학 보정 calibrate
- 다른 노트북 촬영 절차
- 차선 노드·점선 주행거리
- Gazebo launch 설정
- 트랙 배치 YAML
- 인지 ROS 노드
- 움직임 계획 노드
- ROS 메시지 정의
- 설치·의존성
- 그물 보기 창
- 주행 측정 실행
- 실측 절차·보정 계획
- 인지 격자 선굵기 추적
- 빨간불 판단 추적
- 장애물 배치 규칙
- Gazebo 햇빛 설정
- 키 입력 측정 도구
- 학습 데이터셋
- Gazebo 신호 오판 시험
- 판단부 같은 자리 실패
- 공식 배치 A/B
- 재생·pyc 로더
- Gazebo 심판
- 점선 끝 표식
- 센서 스레드 수집
- 신호 오판 역추적
- 뒤 카메라 차선
- Gazebo 사람·기둥 배치
- 모터 제어 노드
- flake8 시험
- 측정 표 생성
- 측정 원자료 안내
- 미션1 작업 지시서
- 미션1 설계 확정안
- 회전 확인 TurnCheck
- 경로 시각화 노드
- 카메라 시뮬 노드
- 시뮬 설정 Config
- test_real_car.py
- 2026-12-11 실차 보정 측정 캠페인(속도·조향별
- Controller
- 판단부 빨간불 기어 나감 추적
- KeyGate
- README.md
- latency_cam.py
- 클로드에게 줄 글 (아래 전체를 복사하고, hardwa
- 실차 측정 프로그램 합치기 지침
- main()
- Vehicle
- sim_base.py
- 이어서 작업하기 (2026-12-12 기준)
- PathPlannerNode
- 클로드에게 줄 글 (아래 전체를 복사하고, hardwa
- make_scene()
- camera
- clutter
- lidar
- ament_pep257_main
- interfaces.py
- HANDOFF.infra-old.md
- plot_run.py
- road
- judge
- lane_noise
- drift_fit.py
- FakeCar
- E1 무부하
- new_state()
- FakeCar
- rear_camera
- eval_perception.py
- cone
- hatchback
- microcar
- sedan
- sports
- suv
- van
- test_copyright()
- debug_pkg/test/test_flake8.py
- test_copyright()
- test_pep257()
- gazebo
- test_copyright()
- simulation_pkg/test/test_flake
- test_pep257()
- slip_report()
- 신호오판_long1_2장 점수 기록
- 경기심판 전권(이의제기는 당일만)
- collect_demos.sh

## God Nodes (most connected - your core abstractions)
1. `make_track()` - 47 edges
2. `Mission1Env` - 38 edges
3. `VehicleState` - 37 edges
4. `ros__parameters` - 31 edges
5. `label()` - 31 edges
6. `DecisionOutput` - 30 edges
7. `Net` - 29 edges
8. `main()` - 28 edges
9. `scene_track()` - 28 edges
10. `PerceptionOutput` - 27 edges

## Surprising Connections (you probably didn't know these)
- `E4 스텝 조향` --references--> `steer_rate`  [EXTRACTED]
  common/calibration/MEASUREMENT.md → src/simulation_pkg/config/vehicle_dynamics.yaml
- `E2 직진` --references--> `c_rr`  [EXTRACTED]
  common/calibration/MEASUREMENT.md → src/simulation_pkg/config/vehicle_dynamics.yaml
- `정적 측정 (줄자·저울)` --references--> `cg_h`  [EXTRACTED]
  common/calibration/MEASUREMENT.md → src/simulation_pkg/config/vehicle_dynamics.yaml
- `정적 측정 (줄자·저울)` --references--> `com_x`  [EXTRACTED]
  common/calibration/MEASUREMENT.md → src/simulation_pkg/config/vehicle_dynamics.yaml
- `E2 직진` --references--> `drive_force_max`  [EXTRACTED]
  common/calibration/MEASUREMENT.md → src/simulation_pkg/config/vehicle_dynamics.yaml

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **실측 → 보정 → 시뮬 반영 흐름** — common_calibration_real_logger, common_calibration_test_sequence, common_calibration_calibrate, src_simulation_pkg_config_vehicle_dynamics, src_simulation_pkg_simulation_pkg_vehicle_model, common_calibration_measurement_보정 [EXTRACTED 1.00]
- **실차 측정 데이터 흐름** — common_calibration_measure_20261211_readme_실차_측정_원자료_2026_12_11, common_calibration_측정결과_20261211_측정결과_20261211, common_calibration_measure_20261211_합치기_안내_실차_측정_프로그램_합치기_지침 [INFERRED 0.75]
- **Gazebo 시험 실패 원인 추적(인지·판단 분리)** — docs_mission1_추적_인지_신호_gazebo_readme_oldlight, docs_mission1_추적_인지부_장애물옆_readme_blame_decide, docs_mission1_추적_판단부_실패지점_readme_ablate_spot, docs_mission1_추적_판단부_빨간불_readme_creep [INFERRED 0.75]
- **인지 학습 사진 촬영 흐름** — docs_mission1_다른노트북_촬영_shoot_more, docs_mission1_다른노트북_촬영_shoot_light, docs_mission1_촬영_속도_개선_par3, docs_mission1_촬영_속도_개선_lifetime [INFERRED 0.75]
- **미션1 구성** — _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_mission1, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_obstacle_avoidance, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_traffic_light, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_stop_zone [EXTRACTED 1.00]
- **미션2 평행주차 성공 판정** — _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_mission2, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_parking_zone, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_parking_success, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_parking_method [EXTRACTED 1.00]
- **시간 측정 경기 실패 규칙** — _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_time_trial, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_start_fail, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_no_progress, _2027년_경기도_대학생_자율주행_경진대회_규정집__v2_2_time_limit [EXTRACTED 1.00]

## Communities (142 total, 35 thin omitted)

### Community 0 - "실차 측정 스크립트"
Cohesion: 0.09
Nodes (44): ask(), average(), brake(), by_hand(), curve(), done(), keep(), key() (+36 more)

### Community 1 - "ROS2 노드 의존성"
Cohesion: 0.07
Nodes (10): 실차 토픽 규격, Rec, main(), Yolov8InfoExtractor, ImageSaverNode, main(), main(), DetectionArray.msg (+2 more)

### Community 2 - "트랙 생성·공식 맵"
Cohesion: 0.08
Nodes (26): main(), add_stops(), build(), build_official(), at(), car_shape(), check_obstacles(), check_shape() (+18 more)

### Community 3 - "YOLOv8 검출 노드"
Cohesion: 0.08
Nodes (3): main(), Yolov8Node, Yolov8VisualizerNode

### Community 4 - "대회 규정집"
Cohesion: 0.05
Nodes (38): 횡단보도 1000x100mm, 참가 자격·팀 구성(1~5인, 지도교수 1인), 대회 방식(토너먼트 13팀+패자부활 7팀=20팀 미션 진출), 하드웨어 규정(개조 금지, 제공 부품만, 검차 상태 유지), IN/OUT 지점(IN에서 출발, OUT 도달 시 미션 성공), 검차(규정 위반 실격, 30분 내 수정 시 1회 재검차), 1차선(안쪽)/2차선(바깥쪽), 반시계 주행, 침범(점선 밟음)·이탈(실선 넘음) 판정 (+30 more)

### Community 5 - "2D 시뮬·정답운전사 시험"
Cohesion: 0.12
Nodes (27): DecisionOutput, place(), expert(), straight(), test_lane_choice(), test_official(), test_returns_to_center(), test_same_input_same_output() (+19 more)

### Community 6 - "측정 분석 도구"
Cohesion: 0.08
Nodes (6): board(), feature(), find(), main(), solve(), dist()

### Community 7 - "가짜 인지·광선 추적"
Cohesion: 0.10
Nodes (19): 빨간불을 정지선 약 2m 앞에서야 보는 이유, 카메라 화각 때문에 빨간 램프가 화면 밖(2m에서야 보임), 2D 가짜 인지가 3.3m부터 알려줘 실제보다 1m 이상 일찍, known_obstacles(), lane_target(), relative(), behind(), build_rays() (+11 more)

### Community 8 - "실차 측정 결과 문서"
Cohesion: 0.06
Nodes (31): 10. 조향 모터 세기별 속도 (정지 상태, 바닥), 11. 초음파 6개, 1. 직진 (실차 배터리, 완충 → 확정값), 2. 미끄러짐 (뒷바퀴 영상), 3. 조향, 4. 커브 (최대 조향, 실차 배터리), 5. 장비 상태, 6. 확인이 필요한 것 (+23 more)

### Community 9 - "Gazebo 장면·구간 시험"
Cohesion: 0.13
Nodes (21): official_center(), warp_official(), _drive(), step(), find(), spec(), world(), worst_light() (+13 more)

### Community 10 - "판단부 DAgger 학습"
Cohesion: 0.13
Nodes (20): pack(), render(), unpack(), decide_step(), evaluate(), features(), load_round(), loss_fn() (+12 more)

### Community 11 - "실시간 인지 파이프라인"
Cohesion: 0.16
Nodes (15): set_sun(), start_gazebo(), us_no_floor(), brighten(), main(), with_lights(), prep(), to_output() (+7 more)

### Community 12 - "실패 지점 추적"
Cohesion: 0.13
Nodes (16): 판단부 실패 지점 추적: 입력 하나씩 지우고 다시 달리기, explain_spot: 입력 12종 지우고 같은 시작 10번 달리기, r17은 인지 신뢰도에 크게 기댐(확인 필요), r11 배치 B 커브 이탈: 한 입력 탓 아님, r11은 배치 A에서 차선 따라가기를 장애물 피하기보다 크게 봄, r17(실패 지점 연습 후) 두 곳 10/10, 판단부 실패 지점 지우기 시험 표, r11/r17 × 배치 A/B 입력 지우기 완주 표 (+8 more)

### Community 13 - "인지 학습·GPU 증강"
Cohesion: 0.15
Nodes (14): lane_washout(), obstacle_mask(), _area(), blank(), _consts(), glare_low(), plan_image(), plan_washout() (+6 more)

### Community 14 - "동역학 파라미터 YAML"
Cohesion: 0.11
Nodes (25): E2 직진, 정적 측정 (줄자·저울), accel_max, accel_turn_k, brake_decel, brake_mode, brake_yaw_cap, brake_yaw_gain (+17 more)

### Community 15 - "차량 설정 vehicle.yaml"
Cohesion: 0.08
Nodes (24): controller, accel_max, brake_max, lookahead, lookahead_k, speed_tau, dt, x (+16 more)

### Community 16 - "어려운 장면 촬영"
Cohesion: 0.14
Nodes (16): 촬영 속도 개선(3칸 병렬, 바닥 미리 그리기), Gazebo 3칸 병렬 촬영(약 2.5배), clear_of_people: 사람·기둥과 겹친 위치 순간이동 실패 방지, 어려운 맵 바닥 그림 미리 그리기 ProcessPoolExecutor, clear_of_people(), jitter_pose(), prerender_floor(), floor_sdf() (+8 more)

### Community 17 - "차선 거르개 진단"
Cohesion: 0.14
Nodes (9): attribute(), drive(), load(), main(), picture(), road_d(), FakePerception, test_rear_lane_matches_2d() (+1 more)

### Community 18 - "인지 격자 모델"
Cohesion: 0.14
Nodes (15): cell(), conv(), lane_col(), loss_fn(), Model, sensor_grid(), test_random_maps(), run() (+7 more)

### Community 19 - "판단부 추적 도구"
Cohesion: 0.14
Nodes (14): 판단부 추적: 차선 밖 물체를 넣자 완주가 무너진 원인, 입력 묶음 지우기: 실패 직전 차선 밖 칸에 10cm 넘게 끌림, 차선 밖 물체 학습으로 어려운 맵 완주 98→2/100 붕괴, 거르개 기준 미달(차 옆 앞뒤 확인 실패), 인지 차선 기준 거르개(규칙으로 차선 밖 칸 지움), 반사실 실험: 차선 밖 칸만 지우면 거의 100 완주, Net, ablate() (+6 more)

### Community 20 - "격자 기억 Memory"
Cohesion: 0.21
Nodes (13): cells(), cells_to_points(), Memory, points_to_cells(), see(), test_bev_remembered_and_moved(), test_false_stopline_forgotten(), test_hidden_stopline_not_overwritten() (+5 more)

### Community 21 - "조향 보정"
Cohesion: 0.15
Nodes (9): Car, drive(), Fake, find_end(), key(), main(), measure(), selftest() (+1 more)

### Community 22 - "실차 하드웨어(GPS·IMU)"
Cohesion: 0.14
Nodes (9): _checksum(), FakeCar, _find_ports(), _is_f9r(), lidar_scans(), RealCar, _s24(), _ubx() (+1 more)

### Community 23 - "Gazebo 실패 장면 모음"
Cohesion: 0.18
Nodes (10): forward_bev(), blur(), finish(), _one(), _up(), main(), run_scenes(), run_switch() (+2 more)

### Community 24 - "측정 하드웨어 공용"
Cohesion: 0.11
Nodes (4): lidar_scans(), RealCar, lidar_scans(), RealCar

### Community 25 - "인지 정답 라벨"
Cohesion: 0.18
Nodes (11): VehicleState, lamp_bloom(), draw(), hidden(), label(), main(), scene_obstacles(), venue_objects() (+3 more)

### Community 26 - "측정 캠페인 요약"
Cohesion: 0.12
Nodes (19): run_100_1 memo, 측정결과_20261211_이전, mission1/dash_odom.py, mission1/lane_cv.py, mission1/rear_lane.py, us_read/us_read.ino, 바퀴 미끄러짐(슬립), 센서 인식 각도·범위 (+11 more)

### Community 27 - "공용 인터페이스·판단 노드"
Cohesion: 0.15
Nodes (7): load(), swing(), PerceptionOutput, base_params(), random_params(), DecisionNode, main()

### Community 28 - "실차 영상 인지 시험"
Cohesion: 0.23
Nodes (12): main(), on_white(), overlay(), recall(), scan360(), to_input(), top_view(), white() (+4 more)

### Community 29 - "BEV 설명 도구"
Cohesion: 0.16
Nodes (13): dash 채널 근거 기록(배치B hard1 noon), dash 채널: 근거는 사진, 라이다 몫 0, obs 채널 근거 기록(배치B hard1 noon), obs 채널: 라이다 +·사진 − 근거, 지우기 시험, right 채널 근거 기록(배치B hard1 noon), right 채널: 정답 칸 전부 맞힘, 근거는 사진, box_mask(), diverge() (+5 more)

### Community 30 - "차선 거르개 LaneFilter"
Cohesion: 0.23
Nodes (11): center_line(), drop_outliers(), LaneFilter, kept(), put(), scene(), test_curve_beside_car(), test_hidden_right_line_keeps_obstacle() (+3 more)

### Community 31 - "고전 차선 인식 lane_cv"
Cohesion: 0.14
Nodes (7): bev(), _build_map(), find_lines(), lateral_at(), offset_curve(), _runs(), track_line()

### Community 32 - "인계·구간 신호 시험"
Cohesion: 0.13
Nodes (8): mission1 bev-grid 브랜치 목표, 발표 영상 생성(video_final.sh), 어려운 맵 구간 Gazebo 시험(gz_hard), 인지 long3 학습, 추적 기록 docs/mission1/추적, 판단부 DAgger 학습·REAL_ERR, green_sdf(), stopped_for()

### Community 33 - "Mission1 환경·평가"
Cohesion: 0.17
Nodes (8): drive(), main(), seg_dist(), Mission1Env, main(), run(), summary(), test_yawkick_flag()

### Community 34 - "촬영 셸 스크립트"
Cohesion: 0.14
Nodes (11): GAZEBO_MODEL_PATH, shoot_lightbk.sh script, shoot_slot(), SUN_AZ, SUN_EL, GAZEBO_MODEL_PATH, shoot_spots.sh script, 미션 2 (평행주차) (+3 more)

### Community 35 - "트랙 자료형"
Cohesion: 0.12
Nodes (5): normals(), Obstacle, resample(), StopLine, Track

### Community 36 - "배포 라이브러리 로더"
Cohesion: 0.16
Nodes (8): get_base_path(), get_data(), get_lib(), get_model(), get_path(), get_pkg(), load_model(), old_get_pyc()

### Community 37 - "트랙 무작위 설정"
Cohesion: 0.22
Nodes (18): random, cell, cells, corner_r, n, random, random, corner_r (+10 more)

### Community 38 - "2D 심판 Judge"
Cohesion: 0.16
Nodes (6): body_outline(), clearance(), inside(), Judge, seg_dist(), test_clearance()

### Community 39 - "시뮬 차량 동역학"
Cohesion: 0.16
Nodes (8): drive_speed(), floor_scale(), lat_force(), model_step(), motor_force(), mu_of(), traction(), wheel_positions()

### Community 40 - "장애물 종류 설정"
Cohesion: 0.12
Nodes (17): length, outline, width, length, outline, width, types, length (+9 more)

### Community 41 - "영상 증강·햇빛"
Cohesion: 0.17
Nodes (9): augment_image(), augment_sensors(), main(), venue_look(), glare(), knee(), sun_in_camera(), test_image() (+1 more)

### Community 42 - "Gazebo 사진 촬영기"
Cohesion: 0.21
Nodes (6): Capture, load_spots(), main(), sample_pose(), set_sun_fixed(), main()

### Community 43 - "인지 오류 흉내 설정"
Cohesion: 0.12
Nodes (17): perception, camera_noise, grid_false, grid_miss, light_delay, light_range, memory, obstacle_height (+9 more)

### Community 44 - "정답 운전사(ROS 스크립트)"
Cohesion: 0.15
Nodes (6): Expert, main(), steer_cmd(), lat_err(), Mon, unwrap_step()

### Community 45 - "동역학 보정 calibrate"
Cohesion: 0.23
Nodes (11): calibrate(), commands(), fit(), fit_lift(), load(), residual(), scale_of(), selftest() (+3 more)

### Community 46 - "다른 노트북 촬영 절차"
Cohesion: 0.19
Nodes (11): 다른 노트북에서 인지 학습용 사진 촬영 절차, 실선에 붙은 사람·기둥 촬영, rsync 읽기전용 데몬으로 사진 전달, shoot_light.sh 신호등 전용 촬영(시드 8000/10000), shoot_more.sh 촬영(시드 5000/6000, 3칸 병렬), GAZEBO_MODEL_PATH, shoot_light.sh script, shoot_slot() (+3 more)

### Community 47 - "차선 노드·점선 주행거리"
Cohesion: 0.18
Nodes (4): DashOdom, LaneDetector, LaneCvNode, main()

### Community 48 - "Gazebo launch 설정"
Cohesion: 0.19
Nodes (5): world_sun(), generate_launch_description(), launch_setup(), sun_params(), viewer()

### Community 49 - "트랙 배치 YAML"
Cohesion: 0.20
Nodes (13): bigobs, stop, hard, stop, redwait, stop, stop, crosswalk_len (+5 more)

### Community 50 - "인지 ROS 노드"
Cohesion: 0.22
Nodes (5): net_cells(), main(), PerceptionNode, to_bgr(), test_net_cells_thins_lines()

### Community 51 - "움직임 계획 노드"
Cohesion: 0.19
Nodes (5): cut_in(), main(), MotionPlanningNode, pure_pursuit_cmd(), roi_to_vehicle()

### Community 52 - "ROS 메시지 정의"
Cohesion: 0.14
Nodes (14): interfaces_pkg CMakeLists.txt, BoundingBox2D.msg, BoundingBox3D.msg, Detection.msg, KeyPoint2D.msg, KeyPoint2DArray.msg, KeyPoint3D.msg, KeyPoint3DArray.msg (+6 more)

### Community 53 - "설치·의존성"
Cohesion: 0.17
Nodes (11): add_alias(), install.sh script, numpy, opencv-python, pynput, pyserial, setuptools, torch (+3 more)

### Community 54 - "그물 보기 창"
Cohesion: 0.21
Nodes (4): keep_above(), to_bgr(), to_px(), View

### Community 55 - "주행 측정 실행"
Cohesion: 0.33
Nodes (8): baseline(), drain(), key(), main(), send(), obstacle(), selftest(), steer_cmd()

### Community 56 - "실측 절차·보정 계획"
Cohesion: 0.23
Nodes (11): CLE53 실측 절차, E3 원 선회, E4 스텝 조향, E5 커브 급가속·좌우 PWM 차, 보정 (calibrate.py), 실차 엔코더·IMU 브리지 (미구현), alpha_peak, mu_lat (+3 more)

### Community 57 - "인지 격자 선굵기 추적"
Cohesion: 0.24
Nodes (7): 인지 격자 선 채널 정밀도가 낮게 나온 원인, AUG_HARD 역광·반사광 배율 1.5배 학습, 자동 조정 기록(e60~e220, 재현-굵기 맞바뀜), pos_weight 선 10→3, 장애물 가중 조정, mission1/fake_perception.py::obstacle_points, mission1/labels.py::drop_lone_hits, evaluate()

### Community 58 - "빨간불 판단 추적"
Cohesion: 0.26
Nodes (7): explain_red r11 2D 40맵 결과, redwait 40맵: 정지 115번 중 기어 나감 38번, 입력 지우기 결과, ablate(), drive(), gz_stops(), load(), main()

### Community 59 - "장애물 배치 규칙"
Cohesion: 0.18
Nodes (12): obstacle, obstacle, count, curv_max, gap, keep_out, lateral, official_size (+4 more)

### Community 60 - "Gazebo 햇빛 설정"
Cohesion: 0.29
Nodes (7): apply_random_sun(), light_msg(), main(), random_sun(), set_light(), set_patch(), sun()

### Community 61 - "키 입력 측정 도구"
Cohesion: 0.33
Nodes (4): main(), measure(), selftest(), sweep()

### Community 62 - "학습 데이터셋"
Cohesion: 0.20
Nodes (5): main(), pass98(), Real, Shots, show()

### Community 63 - "Gazebo 신호 오판 시험"
Cohesion: 0.25
Nodes (9): Gazebo 합친 시험: 초록불을 빨강으로 읽음, Grad-CAM으로 켜진 초록 등 위를 보나 색을 빨강으로 판단, 실차에서 켜진 등이 하얗게 날아가면 같은 오판 위험, 시험 5: 신호등을 학습 모양으로 바꾸면 2바퀴 완주, 시험 6: 조명 1배·밝기 보정 없이도 완주, CAM_TOPIC, run_nets.sh script, WORLD (+1 more)

### Community 64 - "판단부 같은 자리 실패"
Cohesion: 0.29
Nodes (7): Gazebo 같은 자리 실패: 인지 탓인가 판단 탓인가, fail_spot: 실패 지점 앞에서 시작하는 구간 연습, 장애물은 라이다와 사진 둘 다 있어야 칠함, 배치 A/B 같은 자리 반복 실패(B s≈26.9 커브 이탈, A s≈32.8 장애물 근접), 정답 운전사가 흔들기(천천히 밀기)를 못 견디는 문제, 손해: 실패 지점에서 주행이 끝나 이후 자료 빠짐, 흔들기 off=0.9off+N(0,1cm)를 경로에 더해 계속되는 치우침

### Community 65 - "공식 배치 A/B"
Cohesion: 0.18
Nodes (11): A, B, official, center, layout_ratio, layouts, plain_xy, scale (+3 more)

### Community 66 - "재생·pyc 로더"
Cohesion: 0.25
Nodes (4): get_path(), get_pyc(), get_path(), get_pyc()

### Community 67 - "Gazebo 심판"
Cohesion: 0.29
Nodes (5): gazebo_track(), GzJudge, main(), feed(), test_gz_judge()

### Community 68 - "점선 끝 표식"
Cohesion: 0.24
Nodes (4): beside(), dash_ends(), _selftest(), visible_mask()

### Community 70 - "신호 오판 역추적"
Cohesion: 0.31
Nodes (6): Gazebo 시험의 신호 오판 역추적(인지 long1), 화면 위 끝에 잘린 초록불을 놓침, 청록색 물체를 초록 램프로 오판(없는데 초록), heat(), main(), cam()

### Community 71 - "뒤 카메라 차선"
Cohesion: 0.31
Nodes (4): line_mask(), _build_map(), rear_lane(), _selftest()

### Community 72 - "Gazebo 사람·기둥 배치"
Cohesion: 0.24
Nodes (4): model_xml(), official_scene(), add_people(), post_poly()

### Community 73 - "모터 제어 노드"
Cohesion: 0.24
Nodes (3): main(), MotorControlNode, sensors()

### Community 76 - "측정 원자료 안내"
Cohesion: 0.22
Nodes (8): measure README.txt, run_100_2 memo, hardware.py, measure_20261211 README, measure_drive.ino, measure.py, wheel2.py, 실차 측정 원자료 (2026-12-11)

### Community 77 - "미션1 작업 지시서"
Cohesion: 0.39
Nodes (7): Claude Code 작업 지시: 미션1 판단부·인지부 학습 파이프라인, 판단 모델 BC+DAgger, 가짜 인지부, 인지부 Gazebo 정답 생성 노드, 공용 인터페이스 PerceptionOutput/DecisionOutput, 강화학습 PPO, 2D 시뮬레이터 sim2d

### Community 78 - "미션1 설계 확정안"
Cohesion: 0.39
Nodes (7): 미션1 인지·판단 설계 확정안(2026-12-03), 판단부: BC+DAgger→PPO, 정답 운전사 expert, 합격 기준(완주 99%, 간격 10cm, 정지 오차 5cm), 인지부: Gazebo 정답 기반 멀티태스크 지도학습, 미션1 규칙 해석(실선 금지·점선 허용·빨간불 정지), 정지선 사라진 뒤 1초 짧은 추적

### Community 82 - "시뮬 설정 Config"
Cohesion: 0.22
Nodes (6): Config, LaneInfoExtractorSettings, MotionPlannerSettings, RecordingSettings, SimulationSenderSettings, Yolov8Settings

### Community 83 - "test_real_car.py"
Cohesion: 0.31
Nodes (5): drive(), test_curve(), test_limits_not_exceeded(), test_straight_brake(), test_straight_position_speed_accel()

### Community 84 - "2026-12-11 실차 보정 측정 캠페인(속도·조향별"
Cohesion: 0.29
Nodes (8): 2026-12-11 실차 보정 측정 캠페인(속도·조향별 주행거리), run_40_3: 배터리 부족으로 제외, run_40_4: 새 배터리 교체 후 첫 주행, run_40_s+0_1: 직진 시 오른쪽으로 휨, run_40_s+100_1: 40% 우회전 직선거리 1.44m 오측정으로 제외(재측정 1.82m), run_40_s-100_2: 좌 40% 2.5초, 주행 후 굴러가다 벽 감지 긴급제동, run_40_s+100_3: 스텝 조향 우 40%: 처음에 절은 느낌, 긴급제동으로 멈춤, run_60_s+0_1: 직진 시 왼쪽으로 휨, 가변저항 고정장치 유격

### Community 86 - "판단부 빨간불 기어 나감 추적"
Cohesion: 0.39
Nodes (5): 판단부 빨간불 기어 나감 추적, 빨간불 정지 뒤 기어 나감(115번 중 38번), REDWAIT=1 빨간불 많은 맵으로 모방학습, 정차구역 stop_hold 0.44m 안이면 초록까지 0, mission1_expert_yaml

### Community 88 - "README.md"
Cohesion: 0.25
Nodes (7): cle53_test.launch.py 시뮬 실행, CLE53 시뮬레이션 환경, graphify 지식 그래프, 모방학습 준비, 조명 대응 set_light.py, 차량 동역학 모델, 차선 인식 lane_cv

### Community 89 - "latency_cam.py"
Cohesion: 0.43
Nodes (4): analyze(), grab(), main(), selftest()

### Community 90 - "클로드에게 줄 글 (아래 전체를 복사하고, hardwa"
Cohesion: 0.29
Nodes (6): 노트북 쪽(hardware.py) 조건, 다 만든 뒤 확인 순서 (뒷바퀴를 든 채로), 모르면 나에게 물어볼 것, 아두이노 쪽 조건 (중요), 클로드에게 줄 글 (아래 전체를 복사하고, hardware.py · measure.py · 기존 코드 3가지를 함께 준다), 할 일

### Community 91 - "실차 측정 프로그램 합치기 지침"
Cohesion: 0.29
Nodes (6): hardware.py, measure.py, 실차 측정 프로그램 합치기 지침, 엔코더 신호 간격 속도 계산, 합치기_안내 (measure_20261211), 합치기_안내 (measure)

### Community 92 - "main()"
Cohesion: 0.29
Nodes (3): main(), test_copyright(), test_pep257()

### Community 94 - "sim_base.py"
Cohesion: 0.48
Nodes (5): 인지 그물을 실차 영상에 돌려 보기, 실차 렌즈 중심이 시뮬보다 38px 아래, 매트가 대회 트랙이 아님: 한계, 결과: 신호 오판 0, 선은 실차에서 절반만 그림(재현 30%), 실차 영상 37개 2,725장으로 시뮬 학습 인지 점검

### Community 95 - "이어서 작업하기 (2026-12-12 기준)"
Cohesion: 0.29
Nodes (7): Gazebo 시험 요령 (CLAUDE.md 규칙과 함께), 다음 할 일, 받기, 실차가 있어야 하는 일 (당분간 못 함), 이어서 작업하기 (2026-12-12 기준), 지금 상태, 코드 지도

### Community 98 - "클로드에게 줄 글 (아래 전체를 복사하고, hardwa"
Cohesion: 0.29
Nodes (6): 노트북 쪽(hardware.py) 조건, 다 만든 뒤 확인 순서 (뒷바퀴를 든 채로), 모르면 나에게 물어볼 것, 아두이노 쪽 조건 (중요), 클로드에게 줄 글 (아래 전체를 복사하고, hardware.py · measure.py · 기존 코드 3가지를 함께 준다), 할 일

### Community 99 - "make_scene()"
Cohesion: 0.38
Nodes (4): filter_hits(), make_scene(), test_filter_hits(), test_yellow_means_stop()

### Community 100 - "camera"
Cohesion: 0.29
Nodes (7): floor, hfov, pitch, x, yaw, z, camera

### Community 101 - "clutter"
Cohesion: 0.29
Nodes (7): every, gap, size, walker, walker_ahead, walker_gap, clutter

### Community 102 - "lidar"
Cohesion: 0.29
Nodes (7): fov, noise, pitch, range, x, z, lidar

### Community 106 - "HANDOFF.infra-old.md"
Cohesion: 0.40
Nodes (5): 100장 과적합 시험 A~D, mission1_model_py, mission1_train_py, train.py 학습 스크립트, 인지부 신경망 model.py

### Community 108 - "road"
Cohesion: 0.33
Nodes (6): road, ds, lane_pitch, line_width, r_min, road_gap_min

### Community 109 - "judge"
Cohesion: 0.33
Nodes (5): judge, clearance, stop_speed, stuck_time, time_limit

### Community 110 - "lane_noise"
Cohesion: 0.33
Nodes (6): drop_line, drop_point, line, point, type_error, lane_noise

### Community 113 - "E1 무부하"
Cohesion: 0.40
Nodes (5): E1 무부하, cmd_delay, motor_tau, speed_table_cmd, speed_table_mps

### Community 116 - "rear_camera"
Cohesion: 0.40
Nodes (5): rear_camera, hfov, pitch, x, z

### Community 118 - "cone"
Cohesion: 0.50
Nodes (4): length, outline, width, cone

### Community 119 - "hatchback"
Cohesion: 0.50
Nodes (4): length, outline, width, hatchback

### Community 120 - "microcar"
Cohesion: 0.50
Nodes (4): length, outline, width, microcar

### Community 121 - "sedan"
Cohesion: 0.50
Nodes (4): length, outline, width, sedan

### Community 122 - "sports"
Cohesion: 0.50
Nodes (4): length, outline, width, sports

### Community 123 - "suv"
Cohesion: 0.50
Nodes (4): length, outline, width, suv

### Community 124 - "van"
Cohesion: 0.50
Nodes (4): van, length, outline, width

### Community 129 - "gazebo"
Cohesion: 0.50
Nodes (3): gazebo, ros__parameters, publish_rate

### Community 134 - "신호오판_long1_2장 점수 기록"
Cohesion: 0.67
Nodes (3): 신호오판_long1_2장 점수 기록, long1_night_B_00240: 정답 초록 예측 없음, long1_night_A_00030: 정답 없음 예측 초록

## Knowledge Gaps
- **99 isolated node(s):** `BoundingBox2D.msg`, `BoundingBox3D.msg`, `Detection.msg`, `KeyPoint2D.msg`, `KeyPoint2DArray.msg` (+94 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 726 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **35 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `측정결과_20261211` connect `측정 캠페인 요약` to `ROS2 노드 의존성`, `interfaces.py`, `측정 원자료 안내`, `judge`, `카메라 시뮬 노드`, `조향 보정`, `README.md`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **What connects `BoundingBox2D.msg`, `BoundingBox3D.msg`, `Detection.msg` to the rest of the system?**
  _99 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `실차 측정 스크립트` be split into smaller, more focused modules?**
  _Cohesion score 0.09360126916975145 - nodes in this community are weakly interconnected._
- **Why does `perception` connect `인지 오류 흉내 설정` to `camera`, `clutter`, `lidar`, `judge`, `lane_noise`, `rear_camera`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Should `ROS2 노드 의존성` be split into smaller, more focused modules?**
  _Cohesion score 0.07390648567119155 - nodes in this community are weakly interconnected._
- **Why does `Yolov8VisualizerNode` connect `YOLOv8 검출 노드` to `ROS2 노드 의존성`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `트랙 생성·공식 맵` be split into smaller, more focused modules?**
  _Cohesion score 0.07510204081632653 - nodes in this community are weakly interconnected._