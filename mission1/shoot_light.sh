#!/bin/bash
# 신호등 전용 사진 촬영(2026-12-13 사용자 결정). 신호등 크기 무작위(1.0~2.15배, scene.lamp_size) 이후 코드로 찍는다.
# 이전 크기(1.0배 고정)로 찍은 신호등 사진은 학습에서 빼고(mix_shots.sh), 그 자리를 이 사진으로 채운다. 목표 신호등 사진 2,500장.
# 찍는 것: 공식 트랙 × 월드 4개 × (사람 없음·있음) × 2벌 = 8묶음, 묶음마다 36장면 × 10장 = 2,880장.
#   위치는 모두 신호등 있는 정지선 0.9~5m 앞(--focus=light). 시험에서 약 90%에 신호등이 찍혀(나머지는 화면 밖) 넉넉히 찍는다.
#   어려운 맵은 신호등이 촬영 범위(±6m) 밖에 놓이는 장면이 많아(시험 3장면 중 2장면) 뺐다.
# 시드: 첫 시드 + 36k (묶음 k). 다른 촬영과 겹치지 않게 8000번을 쓴다(이 컴퓨터 3000번대, 다른 노트북 5000·6000·7000번대).
# 병렬·정리 방식은 shoot_more.sh와 같다(그 스크립트는 다른 노트북에서 돌고 있어 고치지 않고 따로 만듦).
# 사용(저장소 루트): setsid bash mission1/shoot_light.sh 8000 3 > ~/shoot_light.out 2>&1 &
#   진행: cat ~/cle53_data/shoot_light.log
trap 'pkill -TERM -s $$ -f mission1.capture; sleep 5; pkill -9 -s $$' EXIT
SEED=${1:?첫 시드를 주세요(예: 8000)}
JOBS=${2:-1}
D=$HOME/cle53_data; L=$D/shoot_light.log
mkdir -p $D
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash; source install/setup.bash
export GAZEBO_MODEL_PATH=$PWD/src/simulation_pkg/models:/usr/share/gazebo-11/models

B=()
for m in a b; do
  for w in noon morning cloudy night; do
    for pp in no ppl; do B+=("$m $w $pp"); done
  done
done
# ↑ m: 같은 조합 두 벌(a, b). 시드만 다르다

shoot_slot() {
  local slot=$1
  export GAZEBO_MASTER_URI=http://localhost:$((11400 + slot)) ROS_DOMAIN_ID=$((90 + slot))
  for k in "${!B[@]}"; do
    [ $((k % JOBS)) -eq $slot ] || continue
    read m w pp <<< "${B[$k]}"
    local seed=$((SEED + 36 * k))
    local opt="--focus=light $([ $pp = ppl ] && echo --people)"
    local out=$D/m1_shots_light_${SEED}_${m}_${w}_$pp
    if [ "$(wc -l < $out/samples.jsonl 2>/dev/null || echo 0)" -ge 340 ]; then continue; fi
    # ↑ 다 찍은 묶음(360장 중 340장 이상)은 건너뛴다. 덜 찍은 묶음은 지우고 다시
    rm -rf $out
    timeout 2400 python3 -m mission1.capture $out 36 10 $seed track_real_$w $opt > $out.log 2>&1
    echo "$(date +%H:%M) 칸$slot $m $w $pp 시드 $seed~$((seed+35)) 끝 $? 장수 $(wc -l < $out/samples.jsonl 2>/dev/null)" >> $L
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
