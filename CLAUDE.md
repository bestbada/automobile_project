# 프로젝트 작업 규칙 (CLE53 자율주행)

**다른 컴퓨터에서 이어받았다면 `HANDOFF.md`부터 읽는다**(현재 상태, 다음 할 일, 실차가 필요한 일).

## Gazebo 작업 (셸에서 시험·영상할 때 필수)
Gazebo가 시작 중이나 주행 중에 꺼지는 경우가 있다. 셸(특히 백그라운드)로 시뮬을 띄워 두면 그냥 기다리지 말고 아래를 지킨다.

- **일정 주기로 확인**: 실행 후 1분 안에 한 번, 그 뒤 2~3분마다 다음을 확인하고 사용자에게 상태를 한 줄로 알린다.
  - `pgrep -x gzserver` 가 살아 있는지
  - launch 로그에 `process has died`, `[Err]`, `Traceback`, `Service /spawn_entity unavailable` 이 없는지
  - 결과 파일(판별 결과·기록 CSV·사진 목록)이 늘어나고 있는지
  하나라도 이상하면 즉시 원인을 보고하고, 멈춘 실행은 끈다. "기다리는 중"으로 오래 두지 않는다.
- **모든 대기에 시간 제한**: launch·시험 스크립트·`ros2 topic echo` 등은 `timeout` 으로 감싼다. 무한 대기 루프 금지.
- **`pgrep -f`/`pkill -f` 패턴 주의**: 패턴이 자기 명령줄에도 걸린다. 대기 조건에 쓰면 영원히 안 끝나고, `pkill -f`는 그 명령을 실행한 셸까지 죽인다. 대기는 PID(`kill -0 $PID`)나 결과 파일로, 끄기는 PID나 세션(`pkill -s <sid>`)으로 한다.
- **정리는 프로세스 그룹 전체**: launch만 죽이면 자식 노드(sender, camera_sim 등)가 고아로 남아 `/cmd_vel` 에 0을 섞는다.
  스크립트는 `setsid -w` 로 실행하고 `trap "...; kill -9 -- -\$\$" EXIT` 로 그룹 전체를 끈다.
  시작 전·후에 `ps -eo pid,cmd | grep -E "simulation_sender|camera_sim|gzserver"` 로 남은 것이 없는지 확인한다.
- **사진 촬영은 1000장 이상이면 다른 노트북, 미만이면 이 컴퓨터**(2026-12-13 사용자): 적은 양에 노트북을 켜는 건 비효율. 찍을 장면은 목록에 모아 한 번에 찍는다(실패 장면 주변 촬영도 장수에 셈).
  노트북: 촬영 스크립트를 브랜치에 올리고 노트북에서 찍어 rsync로 받는다(`docs/mission1/다른노트북_촬영.md`).
  이 컴퓨터: 학습과 메모리·CPU를 나눠 쓰니 남은 램을 보고(인지 학습 중엔 1GB까지 떨어짐) Gazebo 1개로, Gazebo 시험·영상과 겹치지 않게.
  Gazebo 시험·실패 사진 저장·원인 분석(실패 사진 고르기, Grad-CAM)은 이 컴퓨터에서, 틀린 장면과 비슷한 장면 추가 촬영은 위 장수 기준대로(`mission1/spots_export.py` → `mission1/shoot_spots.sh`).
- **Gazebo 시험(검토 주행·영상 포함) 중에는 판단·인지 학습을 둘 다 일시정지**: 학습이 같이 돌면 인지 노드가 초당 2장까지 떨어져 결과가 무의미해지고, 메모리가 모자라 메모리 지킴이가 판단부를 멈춘다(2026-12-13).
  `pkill -STOP -s <sid>` 로 멈추고 `trap "pkill -CONT -s <sid>" EXIT` 로 반드시 이어가게 한다. 끄지 말 것(판단부는 메모리 지킴이가 '연속 사라짐'으로 보고 포기함).
  sid는 판마다 다시 찾는다(판단부가 다시 켜지면 sid가 바뀌어 첫 sid로는 안 멈춤). 멈춰도 메모리는 그대로라, 병렬 칸 수는 남은 램을 보고 정한다.
  시험 결과에 인지 노드 초당 장수(8장 이상)를 함께 적는다.
- **동시에 두 시뮬 실행 금지**: 서로 Gazebo를 꺼서 결과가 오염된다. 예외: `GAZEBO_MASTER_URI` 포트와 `ROS_DOMAIN_ID`를 칸마다 나눈 병렬 촬영.
- `gazebo`/`gzserver`의 `-p` 는 로그 재생 옵션이다. ROS 파라미터는 `--ros-args --params-file` 로 넘긴다.
  상태 기록은 시작 옵션 `-r --record_period 0.01 --record_path <폴더>`로 하고(기본은 물리 한 걸음마다 기록해 너무 커서 재생이 멈춤), 기록 파일은 SIGINT로 끌 때만 써진다.
- 모델·월드·YAML·launch 수정 후 `colcon build --packages-select simulation_pkg` 하고, `install/` 쪽 파일이 바뀌었는지 `cmp` 로 확인한다(가끔 안 덮어씀).
