#!/bin/bash
# 미션1 인지·판단 그물을 ROS 노드로 띄워 Gazebo 물리로 실시간 주행한다(3D 창 켬). 2026-12-12
# 사용(저장소 루트): setsid -w bash mission1/run_nets.sh <인지 .pt> <판단 .pt> [월드=track_real_noon.world] [제한 초=300]
# 결과: 판정 JSON(표준 출력, mission1/gz_judge.py: 2D와 같은 심판, 두 차로 허용), 궤적 $OUT/nets.csv, 노드 로그 $OUT/*.log, 판단 기록 $OUT/decision_rec.npy (OUT 기본 /tmp/mission1_nets, 바퀴 수 LAPS=2)
# 정리: 이 스크립트의 프로세스 그룹 전체를 끈다(setsid -w로 실행할 것). 다른 Gazebo가 켜져 있으면 시작하지 않는다.
PERC=$1; DEC=$2; W=${3:-track_real_noon.world}; export WORLD=$W; TO=${4:-300}; OUT=${OUT:-/tmp/mission1_nets}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"; mkdir -p $OUT
pgrep -x gzserver > /dev/null && { echo "이미 Gazebo가 켜져 있음"; exit 1; }
[ -z "$NETS_SETSID" ] && exec env NETS_SETSID=1 setsid -w bash "$0" "$@"   # 늘 새 세션에서(아래 정리가 부른 쪽 셸을 끄지 않게)
SID=$(ps -o sid= -p $$ | tr -d ' ')
trap 'killall -9 -q gzserver gzclient; pkill -9 -s $SID' EXIT
# [추가 2026-12-13] GZ_EXTRA에 -r(상태 기록)이 있으면 먼저 정상 종료 신호: 기록 파일은 SIGINT로 끌 때만 써짐(발표 영상)
case "${GZ_EXTRA:-}" in *-r*) trap 'killall -INT -q gzserver; for i in $(seq 30); do pgrep -x gzserver >/dev/null || break; sleep 0.5; done; killall -9 -q gzserver gzclient; pkill -9 -s $SID' EXIT;; esac
# ↑ [수정 2026-12-13] 이유: timeout 등이 프로세스 그룹을 따로 만들어 'kill -- -$$'가 노드(인지·판단·sender·camera_sim)에 안 닿고 고아로 남았다
#   → 같은 세션 전체를 끈다(setsid -w로 실행할 것)
source /opt/ros/humble/setup.bash; source install/setup.bash
# 초음파가 바닥을 맞히지 않는 차 모델(학습 사진을 찍을 때와 같음, capture.us_no_floor)
python3 -c "from mission1.capture import us_no_floor, PKG; import os; print(us_no_floor(open(os.path.join(PKG, 'models/cle53/model.sdf')).read()))" > $OUT/model.sdf
# [추가 2026-12-13] 월드 신호등을 학습 사진과 같은 모양으로(scene.test_world). LIGHT=old면 월드 그대로
if [ -n "$HARD_SPEC" ]; then
  # [추가 2026-12-14] 어려운 맵 구간 시험(mission1/gz_hard.py): 로비 가구·월드 신호등 빼고 구간 바닥 그림·장애물·정지선·신호등(test_light). 출발 위치는 명세
  python3 -m mission1.gz_hard world "$HARD_SPEC" install/simulation_pkg/share/simulation_pkg/worlds/$W $OUT > $OUT/world_hard.world || exit 1
  W=$OUT/world_hard.world
  export SPAWN_POSE=$(python3 -c "import json; print(*json.load(open('$HARD_SPEC'))['spawn'])")
elif [ "${LIGHT:-green}" != old ]; then
  python3 -c "from mission1.scene import test_world; import sys; sys.stdout.write(test_world(open('install/simulation_pkg/share/simulation_pkg/worlds/$W').read(), '${LIGHT:-green}'))" > $OUT/world.world || exit 1
  W=$OUT/world.world
fi
# [추가 2026-12-13] SUN_DIR="x y z": 해 방향 바꾸기(역광 시험, 사용자). camera_sim_node의 번짐도 이 월드 값을 읽는다
if [ -n "$SUN_DIR" ]; then
  [ -f "$W" ] || W=install/simulation_pkg/share/simulation_pkg/worlds/$W
  python3 -c "import re,sys; s=open('$W').read(); b=re.search(r'<light name=\"sun_light\".*?</light>', s, re.S).group(0); sys.stdout.write(s.replace(b, re.sub(r'<direction>[^<]*</direction>', '<direction>$SUN_DIR</direction>', b)))" > $OUT/world_sun.world || exit 1
  W=$OUT/world_sun.world
fi
# [추가 2026-12-13] OBST=A|B: 규정집 공식 장애물 배치 + 학습 사진 규칙의 관객·감독관·기둥(mission1/gz_scene.py). 심판도 같은 배치(gz_judge)
if [ -n "$OBST" ]; then
  [ -f "$W" ] || W=install/simulation_pkg/share/simulation_pkg/worlds/$W
  python3 -c "import sys; from mission1.gz_scene import model_xml; sys.stdout.write(open('$W').read().replace('</world>', model_xml('$OBST', ${OBST_SEED:-0}) + '</world>'))" > $OUT/world_obst.world || exit 1
  W=$OUT/world_obst.world
fi
# [추가 2026-12-13] WORLD_1X=1이면 월드 조명을 1배로(배경광·해·천장 조명·햇빛 조각 ÷0.35, 켜진 신호등은 색이 안 바뀌게 가장 큰 값이 1이 될 때까지). 사용자: 생 Gazebo 시험
if [ "${WORLD_1X:-0}" = 1 ]; then
  [ -f "$W" ] || W=install/simulation_pkg/share/simulation_pkg/worlds/$W
  python3 - "$W" > $OUT/world_1x.world <<'PYEOF' || exit 1
import re, sys
s, K = open(sys.argv[1]).read(), 0.35
def up(m, lamp=False):
    v = [float(x) for x in m.group(2).split()]
    k = min(1 / K, 1 / max(v[:3])) if lamp else 1 / K
    return m.group(1) + ' '.join(f'{min(x * k, 1.0):.4g}' for x in v[:3]) + f' {v[3]:g}' + m.group(3)
s = re.sub(r'(<scene>\s*<ambient>)([^<]*)(</ambient>)', up, s, count=1)
s = re.sub(r'<light .*?</light>', lambda b: re.sub(r'(<(?:diffuse|specular)>)([^<]*)(</(?:diffuse|specular)>)', up, b.group(0)), s, flags=re.S)
s = re.sub(r'(<emissive>)([^<]*)(</emissive>)', lambda m: up(m, lamp=True), s)
sys.stdout.write(s)
PYEOF
  W=$OUT/world_1x.world
fi
# [추가 2026-12-13] FULLSCREEN=1이면 3D 창을 전체 화면으로(녹화용, 사용자)
# [추가 2026-12-13] VIDEO=1이면 라이다 광선 표시만 끔(창 배치는 ~/.gazebo/gui.ini, 발표 영상)
[ "${VIDEO:-0}" = 1 ] && sed -i 's#<visualize>1</visualize>#<visualize>0</visualize>#' $OUT/model.sdf
if [ "${FULLSCREEN:-0}" = 1 ]; then
  sed -i 's#<visualize>1</visualize>#<visualize>0</visualize>#' $OUT/model.sdf   # 라이다 광선 표시가 화면을 가려서 끔
  [ -f "$W" ] || W=install/simulation_pkg/share/simulation_pkg/worlds/$W
  sed "s/<gui fullscreen='0'>/<gui fullscreen='1'>/" "$W" > $OUT/world_fs.world; W=$OUT/world_fs.world
fi
ros2 launch simulation_pkg cle53_test.launch.py world:=$W viewer:=false gui:=${GUI:-true} model:=$OUT/model.sdf > $OUT/launch.log 2>&1 &
for i in $(seq 60); do timeout 3 ros2 topic echo --once /ego_pose > /dev/null 2>&1 && break; sleep 1; done
export CAM_TOPIC=${CAM_TOPIC:-/camera/image_sim}
# [추가 2026-12-13] SAVE=1: 인지 노드가 그물 입력 사진을 $OUT/shots에 저장(학습 형식, mission1/gz_failures.py가 틀린 사진만 고름). 시험 설정은 config.json
[ "${SAVE:-0}" = 1 ] && export SAVE_DIR=$OUT/shots
python3 -c "import json,os; json.dump({k: os.environ.get(k) for k in ('WORLD','OBST','OBST_SEED','LIGHT','RED_THEN_GREEN','WORLD_1X','BRIGHTEN','CAM_TOPIC','SUN_DIR','HARD_SPEC')}, open('$OUT/config.json','w'))"   # 학습 사진과 같은 입력(perception_node.py 주석)
if [ "${GT_PERC:-0}" = 1 ]; then   # [추가 2026-12-14] 정답 인지(mission1/gt_perception_node.py): 인지 그물 탓인지 가르기. 인지 .pt는 무시
  python3 -u -m mission1.gt_perception_node $OUT > $OUT/perception.log 2>&1 &
else
  python3 -u -m mission1.perception_node $PERC --ros-args -p use_sim_time:=true > $OUT/perception.log 2>&1 &   # [바꿈 2026-12-14] 시뮬 시계: 사진 시각과 비교(격자 지난 초)
fi
[ "${GUI:-true}" = true ] && python3 -u -m mission1.nets_view > $OUT/view.log 2>&1 &   # 왼쪽 위 인지 격자, 왼쪽 아래 전방·후방 카메라
NETS_LOG=$OUT/decision_rec.npy NETS_GRID=$OUT/decision_grid.pkl python3 -u -m mission1.decision_node $DEC --ros-args -p use_sim_time:=true > $OUT/decision.log 2>&1 &
# [추가 2026-12-13] RED_THEN_GREEN=<초>: LIGHT=red로 시작해 차가 그만큼 멈춰 있으면 초록불로 바꿈(mission1/light_switch.py, 사용자)
[ -n "$RED_THEN_GREEN" ] && python3 -u -m mission1.light_switch $OUT $RED_THEN_GREEN > $OUT/light_switch.log 2>&1 &
timeout $((TO + 120)) python3 -u -m mission1.gz_judge $OUT/nets.csv ${LAPS:-2} $TO
