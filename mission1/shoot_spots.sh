#!/bin/bash
# Gazebo 시험에서 인지가 틀린 장면 주변 촬영(사용자 2026-12-13: 다른 노트북에서). 목록은 mission1/spots_export.py로 만든 .jsonl
# 월드마다 Gazebo를 따로 띄워(장면 기록의 월드) 실패 사진마다 [장당 촬영 수]장, 위치 앞뒤 ±1m·좌우 ±10cm·방향 ±5° 흔들기(capture.py --spots)
# 사용(저장소 루트): setsid bash mission1/shoot_spots.sh docs/mission1/촬영목록/<이름>.jsonl 40000 10 > ~/shoot_spots.out 2>&1 &
#   저장: ~/cle53_data/m1_shots_spots_<첫 시드>_<월드>, 진행: cat ~/cle53_data/shoot_spots.log. 끝나면 rsync로 보냄(docs/mission1/다른노트북_촬영.md)
trap 'pkill -TERM -s $$ -f mission1.capture; sleep 5; pkill -9 -s $$' EXIT
LIST=${1:?목록 파일}; SEED=${2:?첫 시드}; N=${3:-10}
D=$HOME/cle53_data; L=$D/shoot_spots.log
cd "$(dirname "$0")/.."; source /opt/ros/humble/setup.bash; source install/setup.bash
export GAZEBO_MODEL_PATH=$PWD/src/simulation_pkg/models:/usr/share/gazebo-11/models
k=0
for w in $(python3 -c "import json,sys; print(' '.join(sorted({json.loads(l)['scene']['world'] for l in open(sys.argv[1])})))" $LIST); do
  out=$D/m1_shots_spots_${SEED}_$w; s=$((SEED + 1000 * k)); k=$((k + 1))
  [ -s $out/samples.jsonl ] && { echo "$(date +%H:%M) $w 이미 있음, 건너뜀" >> $L; continue; }
  rm -rf $out
  timeout 3600 python3 -m mission1.capture $out 0 $N $s $w --spots=$LIST > $out.log 2>&1
  echo "$(date +%H:%M) $w 시드 $s~ 끝 $? 장수 $(wc -l < $out/samples.jsonl 2>/dev/null)" >> $L
  sleep 5
done
echo "$(date +%H:%M) 주변 촬영 끝" >> $L
