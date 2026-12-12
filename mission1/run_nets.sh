#!/bin/bash
# 미션1 인지·판단 그물을 ROS 노드로 띄워 Gazebo 물리로 실시간 주행한다(3D 창 켬). 2026-12-12
# 사용(저장소 루트): setsid -w bash mission1/run_nets.sh <인지 .pt> <판단 .pt> [월드=track_real_noon.world] [제한 초=300]
# 결과: 판정 JSON(표준 출력, mission1/gz_judge.py: 2D와 같은 심판, 두 차로 허용), 궤적 $OUT/nets.csv, 노드 로그 $OUT/*.log, 판단 기록 $OUT/decision_rec.npy (OUT 기본 /tmp/mission1_nets, 바퀴 수 LAPS=2)
# 정리: 이 스크립트의 프로세스 그룹 전체를 끈다(setsid -w로 실행할 것). 다른 Gazebo가 켜져 있으면 시작하지 않는다.
PERC=$1; DEC=$2; W=${3:-track_real_noon.world}; TO=${4:-300}; OUT=${OUT:-/tmp/mission1_nets}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; mkdir -p $OUT
pgrep -x gzserver > /dev/null && { echo "이미 Gazebo가 켜져 있음"; exit 1; }
trap 'killall -9 -q gzserver gzclient; kill -9 -- -$$' EXIT
source /opt/ros/humble/setup.bash; source install/setup.bash
# 초음파가 바닥을 맞히지 않는 차 모델(학습 사진을 찍을 때와 같음, capture.us_no_floor)
python3 -c "from mission1.capture import us_no_floor, PKG; import os; print(us_no_floor(open(os.path.join(PKG, 'models/cle53/model.sdf')).read()))" > $OUT/model.sdf
ros2 launch simulation_pkg cle53_test.launch.py world:=$W viewer:=false gui:=${GUI:-true} model:=$OUT/model.sdf > $OUT/launch.log 2>&1 &
for i in $(seq 60); do timeout 3 ros2 topic echo --once /ego_pose > /dev/null 2>&1 && break; sleep 1; done
python3 -u -m mission1.perception_node $PERC > $OUT/perception.log 2>&1 &
NETS_LOG=$OUT/decision_rec.npy python3 -u -m mission1.decision_node $DEC --ros-args -p use_sim_time:=true > $OUT/decision.log 2>&1 &
timeout $((TO + 120)) python3 -u -m mission1.gz_judge $OUT/nets.csv ${LAPS:-2} $TO
