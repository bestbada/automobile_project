# 이어서 작업하기 (2026-12-12 기준)

다른 컴퓨터에서 이 브랜치를 받아 이어갈 때 먼저 읽는 문서입니다.

## 받기
```bash
git fetch origin && git checkout sim/real-car-measurements && git pull
source /opt/ros/humble/setup.bash
colcon build --packages-select simulation_pkg camera_perception_pkg decision_making_pkg interfaces_pkg
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests -q     # 57개 통과해야 정상(약 1분)
```
- 작업 브랜치는 `sim/real-car-measurements`입니다. main은 `01106c2`(판단부 모방학습)까지 같고, 그 뒤 측정 원자료 커밋은 브랜치에만 있습니다.
- 빌드한 뒤 `install/` 쪽 파일이 바뀌었는지 `cmp`로 확인합니다. 가끔 안 덮어씁니다.

## 지금 상태
| 분야 | 상태 |
|---|---|
| 실차 측정 | 끝. 결과 `common/calibration/측정결과_20261211.md`, 원자료·측정 프로그램·아두이노 코드 `common/calibration/measure_20261211/`(휴대폰 바퀴 영상만 없음) |
| 차량 모델 | 직진·제동·드리프트·조향·좌우 차이를 실측에 맞춤(`vehicle_dynamics.yaml`). 2D와 Gazebo가 같은 모델 사용 |
| 센서 | 실측 위치·각도·범위를 2D(`mission1/sim2d.yaml`)와 Gazebo(`models/cle53/model.sdf`)에 반영. 측정 문서 12·13절 |
| 2D 정답 운전사 | 무작위 맵 100개, 공식 배치 A·B 각 40번 모두 완주 |
| Gazebo 영상 주행 | `CV=1`로 2바퀴 완주 반복 확인(바퀴당 약 55초) |
| 후방 카메라 | 차선으로 위치·방향·회전 비율을 `rear_lane` 토픽으로 냄. **조향에는 안 씀**(확인용) |
| 미션 1 인지 신경망 | **미완성.** `mission1/model.py`, `train.py`. 과적합 시험이 끝나지 않음 |

## 다음 할 일
1. **미션 1 인지 신경망**: 사진 촬영(`mission1/capture.py`) → 정답 계산(`labels.py`) → 학습(`train.py`).
   12월 12일에 장애물 격자(앞 3.5m·좌우 2.5m)와 카메라 방향(왼쪽 4.4°)이 바뀌었으므로 **그 전에 찍은 사진·정답은 다시 만들어야 합니다.**
   - 정답 코드(`labels.py`의 카메라 yaw, 후방 카메라 몫 제외)와 `model.py`(새 격자 90×100, yaw 반영 차선 열 변환)는 이미 고쳐져 있습니다. 다시 만들 것은 **데이터(사진·정답)** 뿐입니다.
   - 학습 명령: `timeout 1500 python3 -m mission1.train <데이터폴더> <저장.pt> 300 --clean --all` (20에폭마다 손실·평가 줄 출력). GPU 8GB 중 약 2.3GB를 다른 프로그램이 써서 학습은 한 번에 하나만.
   - 100장 과적합 시험 계획(아직 한 번도 끝까지 못 돌림):
     - A: 변형 끔, `--clean --all`. 목표 차선 RMSE<1cm(어려우면 <2cm), vis·정지선·신호 ≥99%, 격자 재현·정밀 ≥95%(±1칸)
     - B: `--clean` 없이(변형 켬, ROS 환경 필요). 목표 차선<3cm, 신호≥99%. 평가는 변형 없는 사진 기준이라 변형 사진 기준 수치는 따로 잰다
     - C: 저장한 pt로 scan·us를 0 / img를 0으로 바꿔 `evaluate` → 센서별 기여 확인
     - D: `--all` 없이 → 8장면 학습 / 2장면(208, 209) 검증
   - 옛 카메라·격자로 40에폭 돌렸을 때 정지선 '있음'을 못 배움(69.5% = 전부 '없음' 수준). 계속 안 되면 `Model.stop_head`(평균 후 Linear) 구조나 학습률을 손본다.
   - 원래 설계에서 바꾼 점: 차선 열 CE 정답을 양옆 두 열에 나눠 줌(soft-argmax와 맞추려고), SmoothL1 beta 차선 0.05·정지선 거리 0.1, resnet18 BatchNorm을 `FrozenBatchNorm2d`로 고정.
   - 확인 안 된 것: 라이다 점(높이 4cm 초과) 561개 중 79개가 정답 격자 ±1칸 밖(옛 설정 기준, 원인 미상) / 변형 켠 학습은 불러오기만 확인 / 워커·에폭별 시드 변화는 코드로만 확인 / 시작 때 `lr_scheduler.step() before optimizer.step()` 경고 1회(AMP 첫 걸음 건너뜀으로 추정)
2. 그 뒤 판단부 모방학습 → 강화학습. 판단부를 세세하게 다듬는 일은 강화학습 단계에서 합니다.

## 실차가 있어야 하는 일 (당분간 못 함)
- 후방 카메라 장착 방향, 화각(지금은 전방과 같은 값으로 가정)
- 카메라가 장애물을 알아보는 최대 거리(지금 4.15m는 추정), 초음파 퍼짐·최대 거리
- 출발 때 절던 원인(전원선 접촉 의심), 실차 영상으로 후방 차선 인식 확인
- 카메라를 바로 달면 왼쪽 4.4° 값을 4곳에서 함께 고칠 것(측정 문서 12절)

## Gazebo 시험 요령 (CLAUDE.md 규칙과 함께)
- 기본 시험: `CV=1 MIN=60 OUT=<폴더> timeout 280 bash scripts/cle53_expert/run_world.sh track_real_noon.world 80 1.6 250`
  - 결과는 `<폴더>/summary.txt`. 정답 주행은 `EXPERT=1 ... run_world.sh track_real.world 120 80 300`
  - 3D 창은 기본으로 꺼짐. 보려면 `GUI=true`. 속도를 일부러 틀리게 주는 시험은 `SPEED_SCALE=0.8`
- **충전기를 꽂고 돌립니다.** 절전 모드에서는 화면이 초당 3장까지 떨어져 결과가 달라집니다.
- `run_world.sh`는 정리할 때 `pkill -f`로 노드 이름(`lane_cv_node`, `camera_sim_node`, `motion_planner_node` 등)을 찾습니다.
  **명령줄에 이 이름이 들어간 셸은 같이 꺼집니다.** 확인 명령에 노드 이름을 쓰지 마세요.
- 시험 스크립트는 `flock`으로 잠가 **두 개가 동시에 돌지 않게** 합니다. 겹치면 결과가 오염됩니다.

## 코드 지도
`graphify-out/graph.html`을 브라우저로 열면 됩니다. 이어서 쓰는 법은 README의 "코드 지도" 절에 있습니다.
