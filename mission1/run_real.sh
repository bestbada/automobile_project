#!/bin/bash
# 미션1 실차 주행(2026-12-28). 이 터미널에서 아무 키 = 출발 ↔ 정지, Ctrl+C = 끝(모터 끔)
# 사용(저장소 루트): CAM_FRONT=<장치> CAM_REAR=<장치> bash mission1/run_real.sh <전방 인지.pt> <후방 인지.pt> <판단.pt> [--go]
#   --go 없음: 모터에 0만 보냄(센서·인지 확인). 처음에는 꼭 이것부터, 그다음 바퀴를 들고 --go
#   CAM_*: 두 카메라가 같은 기종이라 번호가 바뀔 수 있다 → ls -l /dev/v4l/by-path 로 찾은 경로(…-video-index0)를 쓸 것
#   MAX_PWM(기본 102 = 40%), LIDAR(기본 /dev/ttyUSB0), WS(라이다 드라이버 작업 공간, 기본 ~/ros2_ws), OUT(기록 폴더)
[ $# -ge 3 ] && [ -n "$CAM_FRONT" ] && [ -n "$CAM_REAR" ] || { sed -n 2,7p "$0"; exit 1; }
cd "$(dirname "$0")/.." || exit 1
for f in "$1" "$2" "$3" "$CAM_FRONT" "$CAM_REAR"; do [ -e "$f" ] || { echo "없음: $f"; exit 1; }; done
export OUT=${OUT:-$HOME/cle53_real/$(date +%m%d_%H%M%S)}; mkdir -p "$OUT"
source /opt/ros/humble/setup.bash; [ -f "${WS:-$HOME/ros2_ws}/install/setup.bash" ] && source "${WS:-$HOME/ros2_ws}/install/setup.bash"
for d in . ../..; do [ -f $d/install/setup.bash ] && { source $d/install/setup.bash; break; }; done   # 저장소 안 또는 바깥 워크스페이스(ws/src/저장소)에서 빌드
python3 -c 'import interfaces_pkg.msg' 2>/dev/null || { echo "interfaces_pkg가 빌드되지 않음: colcon build --packages-select interfaces_pkg"; exit 1; }
pids=()
trap 'kill -INT "${pids[@]}" 2>/dev/null; sleep 1; kill -9 "${pids[@]}" 2>/dev/null' EXIT
bg() { local n=$1; shift; "$@" > "$OUT/$n.log" 2>&1 < /dev/null & pids+=($!); }
[ -n "$NO_LIDAR" ] || bg lidar /usr/bin/env "$(ros2 pkg prefix sllidar_ros2)/lib/sllidar_ros2/sllidar_node" --ros-args -r scan:=scan_raw -r /scan:=/scan_raw \
  -p serial_port:=${LIDAR:-/dev/ttyUSB0} -p serial_baudrate:=115200 -p frame_id:=laser -p angle_compensate:=true
bg car python3 -u -m mission1.real_car car $4
bg cam_front python3 -u -m mission1.real_car cam "$CAM_FRONT" /camera/image_raw
bg cam_rear python3 -u -m mission1.real_car cam "$CAM_REAR" /rear_camera/image_raw
REAR_NET=$2 bg perception python3 -u -m mission1.perception_node "$1"
tail -n +1 -qF "$OUT"/{car,cam_front,cam_rear,perception}.log & pids+=($!)
echo "기록: $OUT"
KEY_GATE=1 NETS_LOG=$OUT/decision_rec.npy python3 -u -m mission1.decision_node "$3"
