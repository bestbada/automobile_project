#!/bin/bash
# 인지 학습용 사진을 다른 컴퓨터에서 더 찍는 스크립트(2026-12-12 밤 사용자 결정: 다른 노트북에서 촬영, 학습은 이 컴퓨터).
# 찍는 것: 어려운 맵(--hard) × 월드 4개(한낮·아침·흐림·밤) × (보통·급커브·가림) × (사람 없음·있음) = 24묶음,
#          묶음마다 21장면 × 10장 = 5,040장. 사진 1024×576(실차 운용 해상도, 측정 문서 9절) + 라이다 + 초음파 + 차 위치
# 시드가 다른 컴퓨터와 겹치지 않게 첫 시드를 받는다(이 컴퓨터 shoot7은 3000~3503 사용).
#
# [2026-12-13 추가] 병렬 촬영: 두 번째 인자 JOBS(기본 1)만큼 Gazebo를 동시에 띄운다.
#   Gazebo끼리 서로 끄는 것은 같은 포트를 쓸 때뿐이라, 칸(slot)마다 GAZEBO_MASTER_URI 포트(11400+칸)와
#   ROS_DOMAIN_ID(90+칸)를 따로 준다. 시드·폴더 이름은 JOBS와 상관없이 같다(묶음 순서로 정해짐).
#   i7-1360P·16GB 노트북에서 시험한 값은 docs/mission1/촬영_속도_개선.md 참고.
#
# 사용(저장소 루트에서):
#   git pull && source /opt/ros/humble/setup.bash && colcon build --packages-select simulation_pkg
#   setsid bash mission1/shoot_more.sh 5000 3 > ~/shoot_more.out 2>&1 &
#   진행: cat ~/cle53_data/shoot_more.log   (묶음마다 한 줄, 장수 포함)
# 다 찍으면 ~/cle53_data/m1_shots_more_* 폴더들을 학습 컴퓨터의 ~/cle53_data/ 로 옮긴다(rsync -a 또는 외장 디스크).
# 중간에 멈췄다가 다시 실행하면 다 찍은 묶음(200장 이상)은 건너뛴다.
trap 'pkill -TERM -s $$ -f mission1.capture; sleep 5; pkill -9 -s $$' EXIT
# ↑ 끝나거나 멈출 때(kill -TERM <이 스크립트 PID>) 자식까지 모두 끈다. setsid로 실행해야 세션 번호 = $$
#   [수정 2026-12-13] 원래 kill -9 -- -$$(프로세스 그룹)였는데, timeout이 촬영을 다른 그룹으로 옮겨 촬영과 Gazebo가 남았다.
#   촬영(capture.py)에 TERM을 먼저 보내면 finally에서 자기 Gazebo(따로 세션)를 끄고, 그다음 세션 전체를 끈다
SEED=${1:?첫 시드를 주세요(예: 5000)}
JOBS=${2:-1}
D=$HOME/cle53_data; L=$D/shoot_more.log
mkdir -p $D
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash; source install/setup.bash
export GAZEBO_MODEL_PATH=$PWD/src/simulation_pkg/models:/usr/share/gazebo-11/models
# ↑ 맵 모델(race_track_real, lobby_floor) 경로. ~/.bashrc 경로가 틀리면 Gazebo가 월드를 불러오다 멈춰 0장으로 끝났다(2026-12-13)

# 묶음 목록(순서가 시드를 정함: k번째 묶음은 SEED + 21k ~ +20)
B=()
for w in noon morning cloudy night; do
  for f in normal curve occl; do
    for pp in no ppl; do B+=("$w $f $pp"); done
  done
done

# ■ 칸 하나: 묶음 목록 중 자기 차례(k % JOBS == 칸)만 차례로 찍는다
shoot_slot() {
  local slot=$1
  export GAZEBO_MASTER_URI=http://localhost:$((11400 + slot)) ROS_DOMAIN_ID=$((90 + slot))
  # ↑ 칸마다 Gazebo 포트와 ROS 도메인을 나눠 다른 칸의 /delete_entity, /camera 등과 섞이지 않게
  for k in "${!B[@]}"; do
    [ $((k % JOBS)) -eq $slot ] || continue
    read w f pp <<< "${B[$k]}"
    local seed=$((SEED + 21 * k))
    # ↑ [추가 2026-12-14] 환경 변수: SCENES(묶음당 장면 수, 기본 21), PREFIX(폴더 이름 앞, 기본 m1_shots_more), CAM_SIM(capture.py 카메라 토픽)
    local opt="--hard $([ $f = normal ] || echo --focus=$f) $([ $pp = ppl ] && echo --people)"
    local out=$D/${PREFIX:-m1_shots_more}_${SEED}_${w}_${f}_$pp
    if [ "$(wc -l < $out/samples.jsonl 2>/dev/null || echo 0)" -ge $((${SCENES:-21} * 95 / 10)) ]; then continue; fi
    # ↑ 다 찍은 묶음은 건너뛴다. 덜 찍은 묶음은 지우고 다시
    rm -rf $out
    timeout 2400 python3 -m mission1.capture $out ${SCENES:-21} 10 $seed track_real_$w $opt > $out.log 2>&1
    local rc=$?
    # ↑ 종료 코드를 바로 받아 둔다(원래는 echo 안 $(date) 뒤의 $?라 항상 0이 찍혔다, 2026-12-13)
    echo "$(date +%H:%M) 칸$slot $w $f $pp 시드 $seed~$((seed+20)) 끝 $rc 장수 $(wc -l < $out/samples.jsonl 2>/dev/null)" >> $L
    sleep 5
  done
}

for ((s = 0; s < JOBS; s++)); do
  shoot_slot $s &
  sleep 20
  # ↑ Gazebo를 한꺼번에 띄우면 시작이 몰려 서비스 대기(30초)를 넘길 수 있어 칸마다 20초씩 늦게 시작
done
wait
echo "$(date +%H:%M) 촬영 전부 끝" >> $L
