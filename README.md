# 2027 경기도 대학생 자율주행 경진대회 준비 (팀 프로젝트)

대회에 나갈 자율주행 차량(CLE53)의 인지·판단·제어를 ROS2와 Gazebo 시뮬레이터로 개발하는 팀 프로젝트입니다. 현재 대회를 준비하고 있습니다.

대회 측이 제공한 온라인 교육용 ROS2 템플릿에서 시작했고, 대회장 정보를 제외한 대부분을 우리 차량과 실제 트랙에 맞게 바꿨습니다. 원본 출처는 아래 [원본 출처](#원본-출처)에 적어두었습니다.

## 지금까지 한 일 (이주현 커밋 기준)

| 분야 | 내용 |
|---|---|
| 시뮬레이션 환경 | CLE53 차량 모델과 실제 트랙 월드 추가, 쓰지 않는 Prius 차량 실행 경로 삭제 |
| 차량 동역학 | 시뮬 구동을 실차의 슬립·지연 모델로 교체, 커브 횡 슬립(동적 자전거 모델)과 좌우 PWM 평균 반영, 좌우 바퀴·하중 이동·제동·바닥 마찰 보강, 실측 기록·보정 도구 추가 |
| 인지 (영상처리) | 차선 인식 파이프라인(`lane_cv`)과 평가 도구, 햇빛 포화 구간 대비 차선 인식 보강 |
| 조명 대응 | 실행 중 Gazebo 조명 조절 도구(`set_light.py`), 창문 햇빛 조각 랜덤화(월드 5종), 시뮬 카메라 자동노출·역광 후처리 |
| 모방학습 준비 | 정답 시연 데이터 수집 파이프라인 (실제 수집은 센서 확정 후) |
| 협업 환경 | 하드코딩된 PC 경로를 상대경로로 변경, 팀 기준 파이썬 패키지 버전 고정(`requirements.txt`) |

## 앞으로 할 일

- 인지와 판단을 각각 부분적으로 End-to-End 모델로 바꿀 예정입니다.
- 모방학습으로 먼저 학습한 뒤, 강화학습으로 다듬을 계획입니다.

## 원본 출처

- 대회 온라인 교육 템플릿: [Jinsun-Lee/simulation_ws](https://github.com/Jinsun-Lee/simulation_ws)
- `LICENSE`와 `CITATION.cff`는 원본 템플릿의 것을 그대로 유지합니다.

---

# 실행 방법
2027 경기도 대학생 자율주행 경진대회 온라인 교육

## 1. 초기 환경설정
```
git clone https://github.com/bestbada/automobile_project.git
cd automobile_project/
sh install.sh
source ~/.bashrc
```


## 2. 의존성 설치 (rosdep)
```
cd automobile_project/
export AMENT_PREFIX_PATH=''
export CMAKE_PREFIX_PATH=''
source /opt/ros/humble/setup.bash
rosdep install -i --from-path src --rosdistro humble -y
```

## 3. 패키지 빌드
```
cd automobile_project/
source /opt/ros/humble/setup.bash
colcon build --packages-select interfaces_pkg --allow-overriding interfaces_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select camera_perception_pkg --allow-overriding camera_perception_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select decision_making_pkg --allow-overriding decision_making_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select debug_pkg --allow-overriding debug_pkg 
source install/local_setup.bash

colcon build --symlink-install --packages-select simulation_pkg --allow-overriding simulation_pkg
source install/local_setup.bash
```

## 4. 시뮬레이터 실행
```
cd automobile_project/
sudo killall -9 gazebo gzserver gzclient; ros2 launch simulation_pkg cle53_test.launch.py world:=track_real_noon.world
```

환경 확인(실차 측정값 반영 뒤 기준. PASS면 정상):
```
CV=1 MIN=60 scripts/cle53_expert/run_world.sh track_real_noon.world 80 1.6 200
tail -1 scripts/cle53_expert/results/summary.txt
```
기준 버전은 requirements.txt 머리말 참고. git pull 뒤 setup.py·모델이 바뀌었으면 colcon build와 sh install.sh(~/.gazebo/models 갱신)를 다시 한다.


## 5. 과제 제출
시뮬레이션을 실행해서 차량이 한바퀴 주행하는 영상 촬영해서 eX-campus 과제 및 평가 탭에서 [온라인 과제 제출] 항목에 제출해주세요.

## 코드 지도 (graphify)

`graphify-out/`에 코드와 문서의 관계를 정리한 지식 그래프가 들어 있습니다.

- 보기: `graphify-out/graph.html`을 브라우저로 열기(설치 필요 없음), 요약은 `graphify-out/GRAPH_REPORT.md`
- 이어서 쓰기: `uv tool install graphifyy` 후 이 폴더에서 `graphify query "질문"`
- 코드를 고친 뒤 갱신: `graphify update .`(코드만, 무료). 문서까지 갱신하려면 Claude Code에서 `/graphify . --update`
- 이미지 43개와 영상 1개는 그래프에서 뺐습니다.
