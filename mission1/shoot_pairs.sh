#!/bin/bash
# 인지부 처음부터 학습용 새 사진: 전방·후방을 같은 순간에(2026-12-14 사용자 결정). 노트북과 이 컴퓨터가 나눠 찍는다.
# 구성(76묶음, 약 19,360장, 시드 70000 + 100k):
#   보통 맵   24묶음 × 25장면 × 10장 = 6,000  (월드 4 × 보통·급커브·가림 × 사람 없음·있음)
#   어려운 맵 24묶음 × 25장면 × 10장 = 6,000  (같은 조합, --hard)
#   신호등 앞 16묶음 × 31장면 × 10장 = 4,960  (월드 4 × 사람 2 × 두 벌, --focus=light, 공식 트랙: 어려운 맵은 신호등이 범위 밖인 장면이 많음)
#   역광      12묶음 × 20장면 × 10장 = 2,400  (한낮·아침·흐림 × 사람 2 × 보통·신호등 앞, 해 방위 180±25°·고도 5~25°)
# 평가용은 따로 찍지 않는다: 장면 번호 5개마다 하나를 평가로 뗀다(학습 코드 규칙).
# 사진은 전·후방 모두 자동노출 전 원본(img/, img_rear/), 기록 samples.jsonl의 rear·rear_dt(후방-전방 시각차).
#
# 사용(저장소 루트): setsid bash mission1/shoot_pairs.sh <몫> <칸 수> > ~/shoot_pairs.out 2>&1 &
#   몫: laptop = 묶음 번호 % 4 가 0·1·2(57묶음, 약 14,500장), here = 3(19묶음, 약 4,850장). 칸 수: 노트북 3, 학습 컴퓨터 1(CLAUDE.md: 이 컴퓨터는 Gazebo 1개)
#   진행: cat ~/cle53_data/shoot_pairs.log  (묶음마다 한 줄). 멈췄다가 다시 실행하면 다 찍은 묶음(95% 이상)은 건너뛴다.
# 다 찍으면 노트북의 ~/cle53_data/m1_shots_pair_70000_* 폴더를 학습 컴퓨터 ~/cle53_data/로 rsync.
trap 'pkill -TERM -s $$ -f mission1.capture; sleep 5; pkill -9 -s $$' EXIT
PART=${1:?몫(laptop 또는 here)을 주세요}
JOBS=${2:-1}
SEED=70000
D=$HOME/cle53_data; L=$D/shoot_pairs.log
mkdir -p $D
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash; source install/setup.bash
export GAZEBO_MODEL_PATH=$PWD/src/simulation_pkg/models:/usr/share/gazebo-11/models REAR=1

# 묶음: "이름 월드 장면수 역광(0/1) 옵션..."
B=()
for w in noon morning cloudy night; do for f in normal curve occl; do for pp in no ppl; do
  B+=("map_${w}_${f}_$pp $w 25 0 $([ $f = normal ] || echo --focus=$f) $([ $pp = ppl ] && echo --people)")
done; done; done
for w in noon morning cloudy night; do for f in normal curve occl; do for pp in no ppl; do
  B+=("hard_${w}_${f}_$pp $w 25 0 --hard $([ $f = normal ] || echo --focus=$f) $([ $pp = ppl ] && echo --people)")
done; done; done
for v in a b; do for w in noon morning cloudy night; do for pp in no ppl; do
  B+=("light${v}_${w}_$pp $w 31 0 --focus=light $([ $pp = ppl ] && echo --people)")
done; done; done
for f in normal light; do for w in noon morning cloudy; do for pp in no ppl; do
  B+=("back${f}_${w}_$pp $w 20 1 $([ $f = light ] && echo --focus=light) $([ $pp = ppl ] && echo --people)")
done; done; done

mine=()
for k in "${!B[@]}"; do
  if [ $PART = here ]; then [ $((k % 4)) -eq 3 ] && mine+=($k); else [ $((k % 4)) -ne 3 ] && mine+=($k); fi
done
echo "$(date +%H:%M) $PART 시작: ${#mine[@]}묶음, 칸 $JOBS" >> $L

shoot_slot() {
  local slot=$1 i=0
  export GAZEBO_MASTER_URI=http://localhost:$((11400 + slot)) ROS_DOMAIN_ID=$((90 + slot))
  for k in "${mine[@]}"; do
    i=$((i + 1)); [ $(((i - 1) % JOBS)) -eq $slot ] || continue
    read name w n back opt <<< "${B[$k]}"
    local seed=$((SEED + 100 * k)) out=$D/m1_shots_pair_${SEED}_$name
    if [ "$(wc -l < $out/samples.jsonl 2>/dev/null || echo 0)" -ge $((n * 95 / 10)) ]; then continue; fi
    rm -rf $out
    if [ $back = 1 ]; then export SUN_AZ="155 205" SUN_EL="5 25"; else unset SUN_AZ SUN_EL; fi
    timeout 3600 python3 -m mission1.capture $out $n 10 $seed track_real_$w $opt > $out.log 2>&1
    local rc=$?
    echo "$(date +%H:%M) $PART 칸$slot $name 시드 $seed 끝 $rc 장수 $(wc -l < $out/samples.jsonl 2>/dev/null) 후방 $(ls $out/img_rear 2>/dev/null | wc -l)" >> $L
    sleep 5
  done
}

for ((s = 0; s < JOBS; s++)); do
  shoot_slot $s &
  sleep 20
done
wait
echo "$(date +%H:%M) $PART 촬영 전부 끝" >> $L
