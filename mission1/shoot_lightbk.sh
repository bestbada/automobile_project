#!/bin/bash
# [역광판 2026-12-13 사용자] 해 방위를 역광(180°)±25°, 고도 5~25° 무작위로(SUN_AZ/SUN_EL, capture.py) 한낮·아침·흐림 × 사람 없음·있음 6묶음×36장면×10장 = 2,160장, 시드 12000~. 저장 m1_shots_lightbk_<시드>_*. 다른 노트북에서 찍어 rsync로 보냄(docs/mission1/다른노트북_촬영.md)
# 사용(저장소 루트): setsid bash mission1/shoot_lightbk.sh 12000 2 > ~/shoot_lightbk.out 2>&1 &   진행: cat ~/cle53_data/shoot_lightbk.log
# --- 아래는 원본(shoot_light.sh) 설명 ---
# 신호등 전용 사진 촬영(2026-12-13 사용자 결정). 신호등 크기 무작위(1.0~2.15배, scene.lamp_size) 이후 코드로 찍는다.
# 이전 크기(1.0배 고정)로 찍은 신호등 사진은 학습에서 빼고(mix_shots.sh), 그 자리를 이 사진으로 채운다. 목표 신호등 사진 2,500장.
# 찍는 것: 공식 트랙 × 월드 4개 × (사람 없음·있음) × 2벌(a, b) = 16묶음, 묶음마다 36장면 × 10장 = 5,760장.
#   [수정 2026-12-13] 원래 8묶음·2,880장으로 적혀 있었으나 반복문은 16묶음을 찍는다(시드 8000~8575). 사용자: b벌까지 모두 찍음
#   위치는 모두 신호등 있는 정지선 0.9~5m 앞(--focus=light). 시험에서 약 90%에 신호등이 찍혀(나머지는 화면 밖) 넉넉히 찍는다.
#   어려운 맵은 신호등이 촬영 범위(±6m) 밖에 놓이는 장면이 많아(시험 3장면 중 2장면) 뺐다.
# 시드: 첫 시드 + 36k (묶음 k). 다른 촬영과 겹치지 않게 8000번을 쓴다(이 컴퓨터 3000번대, 다른 노트북 5000·6000·7000번대).
# 병렬·정리 방식은 shoot_more.sh와 같다(그 스크립트는 다른 노트북에서 돌고 있어 고치지 않고 따로 만듦).
# 사용(저장소 루트): setsid bash mission1/shoot_light.sh 8000 3 > ~/shoot_light.out 2>&1 &
#   진행: cat ~/cle53_data/shoot_light.log
#   끊긴 묶음은 같은 명령을 다시 실행하면 반씩(_h1, _h2) 다시 찍는다
trap 'pkill -TERM -s $$ -f mission1.capture; sleep 5; pkill -9 -s $$' EXIT
SEED=${1:?첫 시드를 주세요(예: 8000)}
JOBS=${2:-1}
D=$HOME/cle53_data; L=$D/shoot_lightbk.log
mkdir -p $D
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash; source install/setup.bash
export GAZEBO_MODEL_PATH=$PWD/src/simulation_pkg/models:/usr/share/gazebo-11/models

B=()
export SUN_AZ="155 205" SUN_EL="5 25"
for m in a; do
  for w in noon morning cloudy; do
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
    local out=$D/m1_shots_lightbk_${SEED}_${m}_${w}_$pp
    if [ "$(wc -l < $out/samples.jsonl 2>/dev/null || echo 0)" -ge 340 ]; then continue; fi
    # ↑ 한 번에 다 찍은 묶음(360장 중 340장 이상, 고치기 전 방식)은 건너뛴다. 덜 찍은 묶음은 지우고 반씩 다시
    rm -rf $out $out.log
    # [수정 2026-12-13] 한 Gazebo로 36장면을 찍으면 장면 시간이 7초 → 20초 넘게 점점 늘다가(지운 모델 흔적이 쌓이는 듯)
    #   순간이동·차 생성 요청이 20초 제한을 넘어 묶음이 중간에 끊겼다(16묶음 중 3개). 18장면씩 Gazebo를 새로 띄워 찍는다.
    #   폴더는 <묶음>_h1, <묶음>_h2(시드 앞 18개, 뒤 18개). 장면·시드·장수는 한 번에 찍을 때와 같다
    for h in 1 2; do
      local hs=$((seed + 18 * (h - 1))) ho=${out}_h$h
      if [ "$(wc -l < $ho/samples.jsonl 2>/dev/null || echo 0)" -ge 170 ]; then continue; fi
      rm -rf $ho
      timeout 1800 python3 -m mission1.capture $ho 18 10 $hs track_real_$w $opt > $ho.log 2>&1
      local rc=$?
      # ↑ 종료 코드를 바로 받아 둔다(원래는 echo 안 $(date) 뒤의 $?라 항상 0이 찍혔다)
      echo "$(date +%H:%M) 칸$slot $m $w $pp h$h 시드 $hs~$((hs+17)) 끝 $rc 장수 $(wc -l < $ho/samples.jsonl 2>/dev/null)" >> $L
      sleep 5
    done
  done
}

for ((s = 0; s < JOBS; s++)); do
  shoot_slot $s &
  sleep 20
  # ↑ Gazebo를 한꺼번에 띄우면 시작이 몰려 서비스 대기(30초)를 넘길 수 있어 칸마다 20초씩 늦게 시작
done
wait
echo "$(date +%H:%M) 촬영 전부 끝" >> $L
