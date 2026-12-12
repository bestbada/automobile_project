#!/bin/bash
# 인지 학습용 사진을 다른 컴퓨터에서 더 찍는 스크립트(2026-12-12 밤 사용자 결정: 다른 노트북에서 촬영, 학습은 이 컴퓨터).
# 찍는 것: 어려운 맵(--hard) × 월드 4개(한낮·아침·흐림·밤) × (보통·급커브·가림) × (사람 없음·있음) = 24묶음,
#          묶음마다 21장면 × 10장 = 5,040장. 사진 1024×576(실차 운용 해상도, 측정 문서 9절) + 라이다 + 초음파 + 차 위치
# 시드가 다른 컴퓨터와 겹치지 않게 첫 시드를 받는다(이 컴퓨터 shoot7은 3000~3503 사용).
#
# 사용(저장소 루트에서):
#   git pull && source /opt/ros/humble/setup.bash && colcon build --packages-select simulation_pkg
#   setsid bash mission1/shoot_more.sh 5000 > ~/shoot_more.out 2>&1 &
#   진행: cat ~/cle53_data/shoot_more.log   (묶음마다 한 줄, 장수 포함)
# 다 찍으면 ~/cle53_data/m1_shots_more_* 폴더들을 학습 컴퓨터의 ~/cle53_data/ 로 옮긴다(rsync -a 또는 외장 디스크).
# 중간에 멈췄다가 다시 실행하면 다 찍은 묶음(200장 이상)은 건너뛴다.
trap 'kill -9 -- -$$' EXIT
# ↑ 끝나거나 멈출 때 Gazebo 등 자식 프로세스까지 모두 끈다(고아 프로세스가 남지 않게)
SEED=${1:?첫 시드를 주세요(예: 5000)}
D=$HOME/cle53_data; L=$D/shoot_more.log
mkdir -p $D
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash; source install/setup.bash
seed=$SEED
for w in noon morning cloudy night; do
  for f in normal curve occl; do
    for pp in no ppl; do
      opt="--hard $([ $f = normal ] || echo --focus=$f) $([ $pp = ppl ] && echo --people)"
      out=$D/m1_shots_more_${SEED}_${w}_${f}_$pp
      if [ "$(wc -l < $out/samples.jsonl 2>/dev/null || echo 0)" -ge 200 ]; then seed=$((seed+21)); continue; fi
      # ↑ 다 찍은 묶음은 건너뛴다. 덜 찍은 묶음은 지우고 다시
      rm -rf $out
      timeout 2400 python3 -m mission1.capture $out 21 10 $seed track_real_$w $opt > $out.log 2>&1
      echo "$(date +%H:%M) $w $f $pp 시드 $seed~$((seed+20)) 끝 $? 장수 $(wc -l < $out/samples.jsonl 2>/dev/null)" >> $L
      seed=$((seed+21)); sleep 5
    done
  done
done
echo "$(date +%H:%M) 촬영 전부 끝" >> $L
