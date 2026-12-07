# Echo Trash (가제)

NVIDIA Isaac Sim + ROS 2 기반 **아파트 방문 쓰레기 수거 2대 협업 로봇(`Arm AMR` + `Tray AMR`)** 프로젝트입니다.
주민이 호출 버튼(101~103호)을 누르면 두 로봇이 복도를 주행해 봉투를 인식·파지·적재하고, 엘리베이터 버튼을 팔로 눌러 B1 집하장에서 바구니를 기울여 배출한 뒤 돌아옵니다.

- 기준 버전: **Isaac Sim 5.1 · ROS 2 Jazzy (Ubuntu 24.04) · Nav2 · RF-DETR nano**
- 전체 구조: `docs/architecture/01_SYSTEM_ARCHITECTURE.md`
- 자세한 실행 가이드(파트별): [`docs/run_guide/README.md`](docs/run_guide/README.md) · **한 부분만 시험**(팔만 / 주행만 / UI만 / 엘리베이터만 …): [`docs/module_tests/README.md`](docs/module_tests/README.md)

| 목차 | |
|---|---|
| 프로젝트 소개 | [주요 기능](#주요-기능) · [시스템 설계](#시스템-설계) · [알고리즘 플로우차트](#알고리즘-플로우차트) · [개발 환경](#개발-환경) · [사용 장비](#사용-장비) |
| 설치·실행 | [1. 필요한 것](#1-필요한-것) · [2. 설치 + 빌드 (의존성)](#2-처음-한-번-설치--빌드) · [3. 실행 순서](#3-실행-순서-터미널-2개) · [3-1. 모듈별 시험](#3-1-모듈별로-한-부분만-시험하기) · [3-2. 개별 노드 실행](#3-2-전체-패키지별-개별-노드런치-실행-치트시트) · [4. 안 될 때](#4-안-될-때) |

---

## 주요 기능

**1. 호출 → 2대 협업 출동**
- 주민이 호출 버튼(101~103호)을 누르면 `Arm AMR`(선두)과 `Tray AMR`(후속)이 함께 출동합니다.
- 수거 중 들어온 호출은 작업 큐에 바로 합쳐지고, 엘리베이터에 가까운 순(3 → 2 → 1호)으로 방문합니다.
- Tray는 Arm과의 중심 간격이 1.30 m보다 벌어지면 출발하고 1.00 m보다 가까우면 멈춥니다. 문 앞에서는 Arm 옆에 0.85 m 간격으로 일렬 정렬합니다.

**2. 문 앞 봉투 인식 (RF-DETR 세그멘테이션)**
- 문 약 1.4 m 앞에 정차한 뒤 손목 카메라(RealSense D455)로 문 앞 구역을 촬영합니다.
- 4개 클래스(`trash_bag`, `parcel_box`, `fire_extinguisher`, `bicycle`)를 구분해 택배·소화기·자전거는 건드리지 않습니다.
- 봉투 마스크와 깊이 영상을 합쳐 봉투의 3D 위치를 계산합니다. 모델은 `v3_rfdetr_nano`(FP16, 64 MB)이고 신뢰도 기준은 0.70입니다.

**3. 자율 파지 · 적재 (vision_pick)**
- 봉투 마스크를 2D PCA로 분석해 짧은 축 방향으로 그리퍼를 돌려 집습니다.
- M0609 역기구학(IK)과 충돌 검사를 통과한 자세만 씁니다. 수직 접근이 안 되면 접근 각도를 90° → 75° → 60°로 낮춥니다.
- 들어 올리는 동안 그리퍼 힘을 유지하고, Tray 바구니의 빈 칸에 내려놓습니다.
- 집기 어려운 자리면 차체를 옮길 위치(`suggested_base_pose`)를 계산해 최대 3회 다시 시도합니다.

**4. 좁은 복도 자율주행 (Dual Nav2)**
- 로봇마다 Nav2를 한 벌씩 돌립니다 (AMCL 위치 추정 + MPPI 제어기).
- 4륜 독립 조향 차체라 옆 이동(Omni 모델)과 후진을 씁니다.
- 직사각형 차체 전체로 충돌을 검사해 문·상자 옆을 닿지 않고 지나갑니다.

**5. 만차 배출 · 예외 처리**
- 바구니 무게가 14 kg이 되면 엘리베이터 버튼을 팔로 눌러 B1 집하장으로 가서 바구니를 기울여 비웁니다. 남은 호출은 기억했다가 이어서 방문합니다.
- 봉투가 없거나 끝내 집지 못하면 팔을 접고 관리자 알림(`[ADMIN_ALERT]`)을 남긴 뒤 다음 호수로 갑니다.

## 시스템 설계

시스템은 **인지 · 조작 · 주행 · 미션 · 시뮬레이션** 다섯 모듈로 나뉩니다. 모듈끼리는 서로의 코드를 직접 부르지 않고 ROS 2 토픽 · 서비스 · 액션으로만 통신합니다.

| 모듈 | 위치 | 하는 일 |
|---|---|---|
| 미션 (Decision) | `src/echo_trash_mission/` | `mission_runner`: 호출 큐, 상태 머신(FSM), 두 로봇에 주행·파지 지시, 만차 판단 |
| 인지 (Perception) | `src/echo_trash_perception/` | `echo_trash_perception_node`: 모델을 한 번만 올려 두고 요청마다 추론, 봉투 3D 위치 계산 |
| 조작 (Manipulation) | `src/echo_trash_manipulation/` | `isaac_sim_adapter` + `vision_pick`: 파지 자세 계산, IK·충돌 검사, 팔·그리퍼 제어, 엘리베이터 버튼 |
| 주행 (Navigation) | `src/echo_trash_navigation/` | Arm·Tray Nav2 두 벌(`nav2_dual.launch.py`), 파라미터(`nav2_params_omni.yaml`), 복도 지도 |
| 공용 인터페이스 | `src/common_interfaces/` | `DetectTrash.srv`, `PickTrash.srv`, `InferPerception.srv`, `PressButton.action` |
| 시뮬레이션 · UI · 도구 | `assets/`, `isaac_sim/`, `src/echo_trash_ui/`, `src/echo_trash_tools/` | 로봇·복도 USD, 장면 준비·Standalone 런처, 호출 버튼 창, 웹캠 테스트 노드 |

**전체 구조** (화살표: `-->` 토픽 · `<-->` 서비스 · `<==>` 액션)

```mermaid
flowchart LR
    subgraph UI["사용자"]
        CALL["call_button_ui<br/>호출 버튼"]
        RQT["rqt_image_view<br/>인식 화면"]
    end
    subgraph MIS_L["미션"]
        MIS["mission_runner<br/>호출 큐 · FSM"]
    end
    subgraph NAV_L["주행"]
        NAV_A["/arm_robot Nav2<br/>AMCL + MPPI"]
        NAV_T["/tray_robot Nav2<br/>AMCL + MPPI"]
    end
    subgraph PER_L["인지"]
        PER["perception_node<br/>RF-DETR 상주 추론"]
    end
    subgraph MAN_L["조작"]
        ADP["isaac_sim_adapter<br/>vision_pick"]
    end
    subgraph SIM_L["시뮬레이션"]
        ISAAC["Isaac Sim 5.1<br/>Arm AMR · Tray AMR · 복도"]
    end

    CALL -->|"/echo_trash/call_room"| MIS
    MIS <==>|"navigate_to_pose"| NAV_A
    MIS <==>|"navigate_to_pose"| NAV_T
    MIS <-->|"detect_trash · pick_and_load"| ADP
    MIS <==>|"press_button"| ADP
    ADP <-->|"perception/infer"| PER
    PER -->|"image_annotated"| RQT
    ISAAC -->|"손목 RGB-D"| PER
    ISAAC -->|"LiDAR · odom · TF"| NAV_A
    ISAAC -->|"LiDAR · odom · TF"| NAV_T
    NAV_A -->|"cmd_vel"| ISAAC
    NAV_T -->|"cmd_vel"| ISAAC
    ADP <-->|"관절 · 그리퍼"| ISAAC
    ISAAC -->|"bin_weight"| MIS
```

주요 인터페이스

| 송신 → 수신 | 방식 | 이름 | 타입 |
|---|---|---|---|
| 호출 버튼 → 미션 | Topic | `/echo_trash/call_room` | `std_msgs/Int32` |
| 미션 ↔ Nav2 | Action | `/arm_robot/navigate_to_pose`, `/tray_robot/navigate_to_pose` | `nav2_msgs/NavigateToPose` |
| 미션 ↔ 조작 | Service | `/echo_trash/detect_trash`, `/echo_trash/pick_and_load` | `DetectTrash`, `PickTrash` |
| 미션 ↔ 조작 | Action | `/echo_trash/press_button` | `PressButton` |
| 조작 ↔ 인지 | Service | `/echo_trash/perception/infer` | `InferPerception` |
| Isaac → 인지 | Topic | `/arm_robot/wrist_camera/{rgb,depth,camera_info}` | `sensor_msgs/Image`, `CameraInfo` |
| Isaac → 미션 | Topic | `/tray_robot/bin_weight`, `/tray_robot/bin_full` | `Float32`, `Bool` |

자세한 설계와 의사결정: [`docs/architecture/01_SYSTEM_ARCHITECTURE.md`](docs/architecture/01_SYSTEM_ARCHITECTURE.md) · [`03_DESIGN_DECISIONS.md`](docs/architecture/03_DESIGN_DECISIONS.md) · 모듈별 [`docs/architecture/modules/`](docs/architecture/modules/)

## 알고리즘 플로우차트

**미션 전체 흐름 (`mission_runner` 상태 머신)**

```mermaid
flowchart TD
    IDLE(["IDLE<br/>엘리베이터 앞 대기"]) -->|"호출 수신"| QUEUE["작업 큐 정렬 3 → 2 → 1<br/>이동 중 새 호출은 합침"]
    QUEUE --> NAV["NAV_PRE_STOP<br/>Arm 앞장 · Tray 따라감<br/>문 1.4 m 앞 정차 + 일렬 정렬"]
    NAV --> DET["DETECT_SCAN<br/>손목 D455 촬영 → RF-DETR"]
    DET -->|"봉투 없음"| SKIP["팔 접기 + ADMIN_ALERT<br/>→ 다음 호수"]
    DET -->|"봉투 있음"| PICK["PICK_AND_LOAD<br/>파지 → Tray 바구니 적재"]
    PICK -->|"실패 + 옮길 자리 있음"| REPOS["REPOSITION<br/>팔 접고 차체 이동<br/>(최대 3회)"]
    REPOS --> PICK
    PICK -->|"최종 실패"| SKIP
    PICK -->|"성공"| FULL{"바구니 ≥ 14 kg?"}
    FULL -->|"아니오"| DET
    FULL -->|"예"| DUMP["RETURN_AND_DUMP<br/>엘리베이터 버튼 → B1 집하장<br/>바구니 기울여 배출"]
    SKIP --> NEXT{"남은 호출?"}
    NEXT -->|"있음"| QUEUE
    NEXT -->|"없음"| DUMP
    DUMP -->|"남은 호출 있음"| QUEUE
    DUMP -->|"완료"| IDLE
```

**파지 알고리즘 (`vision_pick`)**

```mermaid
flowchart TD
    REQ["PickTrash 요청<br/>봉투 위치 · 적재 칸"] --> OBS["손목 D455로 봉투 촬영"]
    OBS --> SEG["인지 노드: 봉투 마스크 + 깊이 → 3D 점군"]
    SEG --> PCA["2D PCA<br/>파지 중심 · 짧은 축 폭 · 그리퍼 회전각"]
    PCA --> IK{"M0609 IK + 충돌 검사<br/>접근각 90° → 75° → 60°"}
    IK -->|"통과"| GRASP["내려가기 → 집기(힘 유지)<br/>→ 들어 올리기 → 바구니 빈 칸에 놓기"]
    IK -->|"모든 각도 실패"| M4["차체 옮길 자리 계산<br/>suggested_base_pose"]
    M4 --> BACK["미션에 재배치 요청"]
    GRASP --> DONE["결과 반환<br/>성공 여부 · 힘 · 위치 오차"]
```

서비스 관점 시나리오와 시연 스토리보드: [`docs/architecture/02_SCENARIO_FLOWCHART.md`](docs/architecture/02_SCENARIO_FLOWCHART.md)

## 개발 환경

| 항목 | 내용 |
|---|---|
| OS | Ubuntu 24.04 LTS (Noble Numbat) |
| Middleware | ROS 2 Jazzy Jalisco (DDS: FastDDS `rmw_fastrtps_cpp`) |
| Simulator | NVIDIA Isaac Sim 5.1 (물리 엔진 PhysX, 120 Hz) |
| Language | Python 3.12 (ROS 2 노드) · Python 3.11 (Isaac Sim 내장) |
| 주행 | Nav2 (AMCL, MPPI Controller, Omni 모델) |
| 인식 | RF-DETR 1.12.1 (`v3_rfdetr_nano`), Ultralytics 8.4.222 (YOLO 비교·학습), PyTorch |
| 주요 라이브러리 | `rclpy`, `cv_bridge`, `numpy`, `scipy`, `opencv`, `matplotlib`, `tkinter` (호출 버튼 창) |
| 로봇 모델 | USD (Isaac Sim Articulation), Doosan M0609 · AgileX Ranger Mini 원본 에셋 기반 |

## 사용 장비

**개발 · 실행 PC**

| 장비 | 사양 | 역할 |
|---|---|---|
| MSI 노트북 × 2 | RTX 5080 Laptop 12 GB · RAM 64 GB · SSD 1 TB | Isaac Sim 실행 (물리·센서·로봇), 인식 추론 |
| 데스크탑 | RTX 5070 12 GB | 재택 개발 시 Isaac Sim 실행 |
| 개인 노트북 × 2+ | — | ROS 2 노드 개발·실행, 원격 제어 |
| 유선 스위치 | `10.10.0.0/24` | 여러 PC 사이 ROS 2 통신 (FastDDS를 유선으로 고정) |

한 PC에서도 전체 시나리오가 돌아갑니다. 여러 PC로 나눠 돌릴 때는 [`docs/05_DEV_ENV_AND_NETWORK.md`](docs/05_DEV_ENV_AND_NETWORK.md)를 참고하세요.

**로봇 (Isaac Sim 안의 모델)**

| 로봇 | 구성 요소 | 모델 | 주요 토픽 |
|---|---|---|---|
| Arm AMR (`/arm_robot`) | 이동 차체 | AgileX Ranger Mini (4륜 독립 조향) | `/arm_robot/cmd_vel`, `/arm_robot/odom` |
| | 로봇팔 | Doosan M0609 (6축) | `joint_states`, 관절 명령 |
| | 그리퍼 | OnRobot 2FGP20 (2지, 곡면 패드 핑거) | 그리퍼 힘·위치 |
| | 손목 카메라 | Intel RealSense D455 (RGB-D) | `/arm_robot/wrist_camera/{rgb,depth,camera_info}` |
| | 2D LiDAR | Slamtec RPLIDAR S2E | `/arm_robot/scan` |
| Tray AMR (`/tray_robot`) | 이동 차체 | AgileX Ranger Mini (4륜 독립 조향) | `/tray_robot/cmd_vel`, `/tray_robot/odom` |
| | 적재 바구니 | 다중 적재 (최대 14 kg), 후방 틸팅 배출 | 바구니 관절 명령 |
| | 무게 센서 | 바구니 적재 무게 | `/tray_robot/bin_weight`, `/tray_robot/bin_full` |
| | 2D LiDAR | Slamtec RPLIDAR S2E | `/tray_robot/scan` |

---

## 1. 필요한 것

| 항목 | 내용 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX (Isaac Sim 5.1 요구 사양) |
| Isaac Sim 5.1 | `~/isaacsim` (또는 `~/isaac-sim`, `/isaac-sim`)에 설치. 다른 경로면 `export ISAAC_PATH=<경로>` — 없으면 아래 1-1 |
| ROS 2 Jazzy | Desktop 설치 (`/opt/ros/jazzy`) — 없으면 아래 1-1 |
| 나머지 | 아래 `scripts/setup_deps.sh` 한 줄이 설치 (Nav2, cv_bridge, rqt, tkinter, 인식용 가상환경, 빌드) |

> 인터넷 없이 실행되도록 정리했습니다: 로봇 LiDAR·바닥 격자 텍스처 등 NVIDIA 에셋은 `assets/third_party/` 에 사본을 두었고, 인식 모델 가중치는 `models/` 에 있습니다 (설치 단계에는 인터넷 필요).

### 1-1. 기본 프로그램 설치 (빈 PC 일 때만 — 이미 있으면 2장으로)

**ROS 2 Jazzy** (공식 문서 `docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html` 순서 그대로)
```bash
# ① UTF-8 언어 설정
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# ② ROS 2 apt 저장소 등록
sudo apt install -y software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
export ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb

# ③ 시스템 업데이트 후 ROS 2 Jazzy Desktop 설치 (업데이트를 먼저 해야 의존성 충돌이 안 남)
sudo apt update && sudo apt upgrade -y
sudo apt install -y ros-jazzy-desktop
```

**Isaac Sim 5.1** (공식 문서 `docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html`)
1. NVIDIA 그래픽 드라이버 설치 (공식 시험 버전 580.65.06 이상 권장, `nvidia-smi` 로 확인)
2. 다운로드 페이지 `docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html` 에서 **Linux x86_64 zip** 받기
   (`isaac-sim-standalone-5.1.0-linux-x86_64.zip`, 약 수 GB — 에셋 팩은 받지 않아도 됨)
3. `~/isaacsim` 에 압축 풀기
```bash
mkdir ~/isaacsim
cd ~/Downloads
unzip "isaac-sim-standalone-5.1.0-linux-x86_64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.selector.sh      # 첫 실행 확인용: 'Isaac Sim Full' → START (처음엔 화면이 뜨기까지 5~10분 걸릴 수 있음)
```
첫 실행이 정상으로 뜨면 창을 닫고 2장으로 갑니다 (이후에는 3장의 `isaac` 명령으로 켬).

> 공식 최소 사양: Ubuntu 22.04/24.04, RAM 32 GB, SSD 50 GB, RTX GPU (RT 코어 필요 — A100/H100 불가). 우리 팀은 RTX 5080·5070 (12 GB) 노트북·데스크탑에서 실행했습니다.

## 2. 처음 한 번: 설치 + 빌드

> **git 을 몰라도 됩니다**: GitHub 저장소 페이지에서 초록색 **Code → Download ZIP** 으로 받아 압축을 풀고, 그 폴더에서 터미널을 열어 아래 순서대로 하면 됩니다 (폴더 이름은 그대로 둬도 됨).

> 📁 **새 터미널을 열 때마다 먼저 저장소 폴더로 이동하세요.** 아래 명령들은 `scripts/…`, `src/…` 처럼 이 폴더 기준 경로를 쓰므로, 다른 폴더에서 치면 "파일 없음" 오류가 납니다.
> - 예: `~/Downloads` 에 ZIP 을 풀었다면 `cd ~/Downloads/echo_trash-main` (내가 푼 위치·폴더 이름으로 바꾸기)
> - 또는 파일 탐색기에서 그 폴더를 열고 빈 곳 **오른쪽 클릭 → 터미널에서 열기**
> - 맞는 폴더인지 확인: `ls` 했을 때 `README.md`, `scripts`, `src` 가 보이면 OK

```bash
cd ~/Downloads/echo_trash-main   # ← 저장소(압축 푼) 폴더. 내 경로로 바꾸기
bash scripts/setup_deps.sh       # apt 패키지 → ~/venvs/yolo 가상환경(RF-DETR) → colcon build
```

- **일반 새 터미널에서 실행하세요.** `isaac_sim_env.sh` 를 source 한 Isaac 터미널(3장 ①)에서는 Python·ROS 설정이 Isaac 용으로 바뀌어 있어 빌드가 꼬입니다.
- 마지막에 **"설치 완료"** 가 나오고 폴더 안에 `install/` 이 생기면 성공. 중간에 오류로 멈추면(sudo 비밀번호·인터넷 등) 빌드까지 안 된 것이니 원인을 고치고 다시 실행하세요.
- **빌드는 처음 한 번만** 하면 됩니다. 실행할 때마다 다시 할 필요 없고, 새 터미널마다 `source install/setup.bash` 만 하면 됩니다.
  다시 빌드가 필요한 경우: 저장소를 다른 폴더에 새로 받았을 때, `src/common_interfaces` 의 메시지 정의나 `package.xml`·`setup.py` 를 바꿨을 때 (파이썬 코드만 고친 건 빌드 없이 바로 반영).

| `setup_deps.sh` 단계 | 설치 위치 | 다른 폴더에서 또? |
|:---|:---|:---:|
| [1/3] apt 패키지 (Nav2 등) | PC 전체 | ✕ |
| [2/3] 인식용 가상환경 | PC 전체 (`~/venvs/yolo`) | ✕ |
| [3/3] `colcon build` | **이 폴더 안** (`build/` `install/` `log/`) | ⭕ |

수동으로 하려면 `scripts/setup_deps.sh` 안의 세 단계를 그대로 따라 하면 됩니다.

### 2-1. 의존성 목록

`setup_deps.sh` 가 설치하는 내용입니다. 손으로 설치할 때는 아래를 그대로 실행하세요.

**① ROS 2 패키지 (apt)**
```bash
sudo apt update
sudo apt install -y \
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-mppi-controller \
    ros-jazzy-cv-bridge ros-jazzy-vision-msgs ros-jazzy-rqt-image-view ros-jazzy-rmw-fastrtps-cpp \
    python3-colcon-common-extensions python3-venv python3-pip \
    python3-numpy python3-scipy python3-opencv python3-yaml python3-pil python3-matplotlib python3-tk
```

**② Python 라이브러리 (`requirements-perception.txt`)**: 인식 노드(RF-DETR)용 가상환경 `~/venvs/yolo`
```bash
python3 -m venv --system-site-packages ~/venvs/yolo     # 시스템 ROS 2 의 rclpy·cv_bridge 를 같이 씀
~/venvs/yolo/bin/pip install -r requirements-perception.txt   # rfdetr==1.12.1, ultralytics==8.4.222 (torch 등 함께 설치)
```

**③ ROS 2 워크스페이스 빌드 (저장소 루트)**
```bash
source /opt/ros/jazzy/setup.bash
source ~/venvs/yolo/bin/activate
python3 /usr/bin/colcon build --symlink-install   # /usr/bin/colcon 이 시스템 Python 으로 고정되는 것을 방지하고 venv Python 으로 빌드
```

Isaac Sim 쪽 Python 패키지는 Isaac Sim 5.1 에 들어 있는 것만 씁니다 (따로 설치 없음).
빌드는 **반드시 저장소 루트에서** `colcon build --symlink-install` 로 합니다.

## 3. 실행 순서 (터미널 2개)

> ⚠️ **실행 전에 꼭 확인**
> 1. **이미 켜 둔 Isaac Sim·시나리오가 있으면 먼저 끄세요.** (Isaac 창 닫기, 실행 중인 터미널은 `Ctrl+C`) 두 개가 동시에 돌면 포트(8226)와 ROS 토픽이 겹쳐 엉뚱하게 동작합니다.
> 2. **터미널은 새로 여세요.** 다른 폴더(예: 예전에 받은 저장소)에서 `source install/setup.bash` 를 한 터미널을 그대로 쓰면 그 폴더의 코드가 실행됩니다.
> 3. **저장소를 새로 받았거나 다른 폴더로 옮겼다면 2장의 `bash scripts/setup_deps.sh` 를 그 폴더에서 한 번 실행**하세요 (빌드 결과 `install/` 은 폴더마다 따로). 이미 설치된 프로그램은 다시 설치하지 않고 넘어갑니다.
> 4. **Isaac 첫 실행은 느립니다** (수 분). 창이 다 뜨기 전에 터미널 ② 를 실행하면 "Isaac 연결 실패" 가 나니, 창이 완전히 뜬 뒤 실행하세요.

두 터미널의 **도메인 번호(아래 예: `123`)를 같게** 맞춥니다.

**터미널 ① — Isaac Sim 켜기**
```bash
cd ~/Downloads/echo_trash-main   # ← 저장소 폴더 (새 터미널마다)
source scripts/isaac_sim_env.sh 123     # Isaac 전용 환경 (이 창에서는 ros2 명령을 쓰지 않음)
isaac                                   # Isaac Sim GUI 실행 (코드 소켓 127.0.0.1:8226 자동 활성)
```
Isaac 창이 완전히 뜰 때까지 기다립니다 (빈 화면이어도 됨 — 장면은 다음 단계가 자동으로 엽니다).

**터미널 ② — 전체 시나리오 실행**
```bash
cd ~/Downloads/echo_trash-main   # ← 저장소 폴더 (새 터미널마다)
source scripts/ros_net_env.sh 123       # ROS 2 Jazzy + 같은 도메인
source install/setup.bash
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true
```

launch 한 번으로 아래 순서대로 자동 실행됩니다:
1. Isaac 에 복도 맵·로봇 2대·봉투를 올리고 **Play**
2. Nav2 두 벌(Arm·Tray), 조작 노드(`isaac_sim_adapter`), 인식 노드(RF-DETR), `mission_runner` 시작
3. **호출 버튼 창**과 인식 화면(rqt)이 뜸 → 터미널에 Nav2 준비 완료가 보이면 **101 / 102 / 103호 버튼 클릭**
4. 수거 → 엘리베이터 → B1 배출 → 2층 복귀. 끝나면 다음 호출을 기다림 (종료는 터미널 ②에서 `Ctrl+C`)

**옵션 붙이는 법**: 실행 명령 **뒤에 띄어쓰기하고 `이름:=값`** 형식으로 붙입니다 (`=` 가 아니라 `:=`). 여러 개를 같이 붙여도 됩니다.

| 옵션 | 뜻 (기본값) |
|:---|:---|
| `ui:=true` | 호출 버튼 창 띄우기 — 101~103호 버튼으로 출동 (기본 `false` = 버튼 없이 3 → 2 → 1호 자동) |
| `rviz:=combined` | RViz 로 두 로봇의 지도·위치·경로 보기. `arm` / `tray` = 한 대만, `both` = 창 2개 (기본 `none` = 안 띄움) |
| `elevator:=false` | B1 배출 없이 2층에서만 (기본 `true`) |
| `doors:="3"` | 수거할 문 순서 — 예 `"3"` = 103호만, `"2 1"` = 102 → 101호 (`ui:=true` 면 버튼으로 정함) |
| `setup:=false` | Isaac 장면이 이미 떠 있을 때 다시 열지 않기 (기본 `true`) |

자주 쓰는 조합:
```bash
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py                    # 버튼 없이 3 → 2 → 1호 자동 한 바퀴
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true elevator:=false   # B1 배출 없이 2층에서만
ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true rviz:=combined    # RViz 로 두 로봇 경로 보기
```
전체 인자 목록: `ros2 launch isaac_sim/nav2_test/echo_trash.launch.py --show-args` 또는 `src/echo_trash_mission/launch/echo_trash.launch.py` 맨 위 설명.

## 3-1. 모듈별로 한 부분만 시험하기

전체 시나리오 말고 **팔만 / 주행만 / UI만 …** 따로 확인하는 방법입니다. 자세한 단계와 확인할 것은 [`docs/module_tests/`](docs/module_tests/README.md) 에 있고, 여기는 바로 쳐 볼 대표 명령만 모았습니다.

**터미널 준비** — 새 터미널마다 먼저 저장소 폴더로 이동 (`cd ~/Downloads/echo_trash-main` 처럼, 2장 📁 참고)
- 🅘 Isaac 터미널: `source scripts/isaac_sim_env.sh 123` (여기서는 `ros2` 명령 안 됨)
- 🅡 ROS 터미널: `source scripts/ros_net_env.sh 123 && source install/setup.bash` (여러 개 열어도 됨)

**① Isaac 없이 되는 것** (노트북만 있어도 됨, 🅡 에서)
| 모듈 | 명령 | 결과 |
|:---|:---|:---|
| 미션 두뇌(FSM) | `python3 src/echo_trash_mission/echo_trash_mission/tools/test_mission_fsm.py --out-dir captures/mission_test` | `[PASS]` + 상태 타임라인 그림 |
| 파지 계산(IK·PCA) | `python3 src/echo_trash_manipulation/echo_trash_manipulation/tools/test_manipulation_viz.py` | `[PASS]` + `docs/evidence/manipulation/` 그림 |
| 인식 | [`05_PERCEPTION.md`](docs/module_tests/05_PERCEPTION.md) A (인식 노드 켜고 → 저장된 사진으로 시험) | `[PASS]` + 마스크 그림 |
| 호출 UI | 🅡-1 `ros2 topic echo /echo_trash/call_room` / 🅡-2 `ros2 run echo_trash_ui call_button_ui` | 버튼 누르면 101~103 출력 |

**② Isaac 이 작은 시험 장면을 직접 띄우는 것** (Isaac GUI 는 끄고, 🅘 에서 — `--gui` 빼면 화면 없이)
| 모듈 | 명령 | 결과 |
|:---|:---|:---|
| 팔 (6축·IK·그리퍼) | `isaac_python assets/robot/mobile_manipulator/test_arm.py --gui` | `test_results/test_arm.json` PASS/FAIL |
| 주행 (전후좌우·회전·odom) | `isaac_python assets/robot/mobile_manipulator/test_drive.py --gui` | `test_results/` JSON |
| 센서 (LiDAR·카메라·TF) | `isaac_python assets/robot/mobile_manipulator/test_sensors.py --gui` | `test_results/` JSON |
| Tray 무게 센서 | `isaac_python assets/robot/tray_amr/test_weight.py --gui` | `test_results/` JSON |

**③ 복도 장면에서 시험** — 🅘 `isaac` 로 Isaac 을 켠 뒤, 🅡 에서 장면만 먼저 띄움:
```bash
python3 isaac_sim/nav2_test/scene_prepare.py --pick vision_pick --detect truth   # 복도 + 로봇 2대 + 봉투 + Play
```
| 모듈 | 명령 (🅡) |
|:---|:---|
| 직접 몰기 | `ros2 topic pub -r 20 /arm_robot/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"` (Ctrl+C 로 멈춤) |
| Nav2 목표 | 🅡-1 `ros2 launch echo_trash_navigation nav2_dual.launch.py` / 🅡-2 `python3 scripts/nav_goal_cmd.py arm door3 --send` (지점 목록: `--list`) |
| 엘리베이터 카만 | `python3 isaac_sim/send_isaac.py assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py` 후 [`04_ELEVATOR.md`](docs/module_tests/04_ELEVATOR.md) A |
| 엘리베이터 승하차만 (수거 없이) | Nav2 켠 상태에서 `python3 src/echo_trash_mission/echo_trash_mission/mission_runner.py --detect truth --elevator-only` |
| 센서 토픽 | `ros2 topic hz /arm_robot/scan` · `ros2 topic hz /tray_robot/scan` · `ros2 topic echo /tray_robot/bin_weight` |

**④ 미션을 짧게** (3장 런치에 인자만 추가)
| 하고 싶은 것 | 인자 |
|:---|:---|
| 문 하나만, 엘리베이터 없이 | `doors:="3" elevator:=false` |
| 문 하나 + B1 배출까지 | `doors:="3"` |
| 장면이 이미 떠 있음 | `setup:=false` |

모듈별 전체 목록(팔 자세 바꾸기, 버튼 누르기, 덤프 배출, 파지만 등): [`docs/module_tests/README.md`](docs/module_tests/README.md)

## 3-2. 전체 패키지별 개별 노드·런치 실행 치트시트

**모든 ROS 2 터미널 공통 준비 (실행 전 필수):**
```bash
cd ~/workspace/echo_trash            # 저장소 루트 (PC 경로에 맞게)
source scripts/echo_env.sh           # ROS_DOMAIN_ID, ISAAC_PATH, ECHO_YOLO_PY
# 멀티 PC 유선 스위치망(10.10.0.x): source scripts/ros_net_env.sh
# 단일 PC / 같은 Wi-Fi LAN: unset FASTRTPS_DEFAULT_PROFILES_FILE && export ROS_DOMAIN_ID=87
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

| 패키지 / 구분 | 실행 명령어 | 사전 조건 / 주요 옵션 |
|---|---|---|
| **시뮬레이터 (표준 브리지)** | `~/isaacsim/python.sh isaac_sim/run_echo_trash_sim.py` | 내장 Python 3.11 ROS 2 브리지 자동 격리 (`--headless` 지원, `/sim/reset_scene` 제공, TCP `8226` 없음) |
| **통합 런치** (`echo_trash_mission`) | `ros2 launch echo_trash_mission echo_trash.launch.py backend:=ros2` | 순수 ROS 2 모드 (`ui:=true`, `vision_model:=prod` *(기본 RF-DETR, YOLO 변경 시 `v3_yolo26n`)*, `doors:="2"`, `elevator:=false`; 기존 소켓/엘리베이터 포함은 `backend:=legacy`) |
| **미션** (`echo_trash_mission`) | `ros2 run echo_trash_mission mission_runner` | Nav2 + 조작 + 인지 연동 (`--detect yolo --doors 2 --no-elevator`) |
| **주행** (`echo_trash_navigation`) | `ros2 launch echo_trash_navigation nav2_dual.launch.py` | Isaac `/scan`, `/odom`, `/tf`, `/clock` 발행 중 (`rviz:=combined`) |
| **주행 유틸** (`echo_trash_navigation`) | `ros2 run echo_trash_navigation go_to_bag` / `tray_follower` / `viz_nav_trajectory` | 단건 목표 이동 / 편대 추종 / 궤적 시각화 |
| **인지** (`echo_trash_perception`) | `ros2 run echo_trash_perception perception_node --ros-args -p model:=prod` | `v3_yolo26n` 지정 가능, GPU 없으면 자동 CPU 폴백, 압축 구독 `-p use_compressed_rgb:=true`, 시뮬 시 `-p use_sim_time:=true` |
| **조작** (`echo_trash_manipulation`) | `ros2 run echo_trash_manipulation manipulation_node --ros-args -p use_sim_time:=true` | 외부 표준 ROS 2 조작 노드 (TCP `8226` 없음; 레거시 `isaac_sim_adapter` 병존) |
| **호출 UI** (`echo_trash_ui`) | `ros2 run echo_trash_ui call_button_ui` | GUI 환경(`python3-tk` 필요, `--raw` 옵션) |
| **테스트 도구** (`echo_trash_tools`) | `ros2 run echo_trash_tools webcam_publisher --ros-args -r __ns:=/arm_robot/wrist_camera` | 웹캠(`/dev/video0`) 또는 `-p image_path:=<경로>`로 Raw·Compressed·Depth·CameraInfo·TF 동시 발행 |
| **오프라인 검증** (`pytest`) | `unset FASTRTPS_DEFAULT_PROFILES_FILE && pytest -v $(find src -path '*/test/test_*.py' ! -name 'test_copyright.py' ! -name 'test_flake8.py' ! -name 'test_pep257.py' \| sort)` | Isaac Sim·GPU 없이 7개 패키지 전체 23개 단위·`rclpy` Mock E2E 테스트 검증 |

**자주 쓰는 수동 확인 서비스/토픽:**
```bash
ros2 service call /echo_trash/perception/trigger std_srvs/srv/Trigger "{}"     # 인지 1회 추론 트리거
ros2 topic echo /echo_trash/detections_3d --once                                # 3D 탐지 결과 1건 확인
ros2 service call /echo_trash/detect_trash common_interfaces/srv/DetectTrash "{room_number: 2, target_frame: map}"
ros2 service call /echo_trash/stow_arm std_srvs/srv/Trigger "{}"               # 로봇팔 홈 자세 복귀
ros2 service call /sim/reset_scene std_srvs/srv/Trigger "{}"                   # Isaac Sim 씬 리셋
```

## 4. 안 될 때

| 증상 | 확인 |
|---|---|
| `Isaac 코드 소켓 127.0.0.1:8226 연결 실패` | 터미널 ①에서 `isaac` 으로 켰는지 (직접 켰다면 *Window > Extensions* 에서 `isaacsim.code_editor.vscode` 활성화). 포트를 바꾸려면 두 터미널 모두 `export ECHO_ISAAC_PORT=<포트>` |
| `ROS_DOMAIN_ID 가 다름` | 두 터미널의 `source … 123` 번호를 같게 |
| Nav2 가 `map 없음` / 활성 안 됨 | 위 도메인 확인, 이전 실행이 남았으면 `Ctrl+C` 후 다시 (런치가 남은 Nav2 를 알려줌) |
| `인지 venv 파이썬 없음` | `scripts/setup_deps.sh` 2단계 (가상환경) 확인. 다른 경로면 `export ECHO_YOLO_PY=<venv>/bin/python` |
| 토픽이 다른 PC 에서 안 보임 (2대 PC 운용) | `docs/05_DEV_ENV_AND_NETWORK.md` — 유선 스위치 `10.10.0.x` 에 있으면 `ros_net_env.sh` 가 FastDDS 를 유선으로 고정 (한 PC 에서는 신경 쓸 필요 없음) |
| 로봇 USD 를 `build_robot.py` 등으로 다시 만들었음 | `~/isaacsim/python.sh scripts/localize_isaac_assets.py` 로 NVIDIA 에셋 참조를 다시 로컬로 |

## 5. 디렉터리 구조

```text
echo_trash/
├── README.md · AGENTS.md            # 실행 안내 · AI 에이전트 공통 규칙
├── requirements-perception.txt      # 인식 노드 가상환경 패키지
├── scripts/                         # setup_deps.sh(설치) · isaac_sim_env.sh · ros_net_env.sh · localize_isaac_assets.py
├── assets/                          # 로봇(USD) · 복도 씬 · 봉투 · third_party(NVIDIA 센서·텍스처 사본)
├── isaac_sim/                       # Standalone 런처(run_echo_trash_sim.py) · 표준 브리지(ros2_arm_bridge.py) · nav2_test/
├── models/                          # 인식 모델 가중치 (기본 prod = wrist_v3/rfdetr_nano.pth)
├── src/                             # ROS 2 표준 패키지 7종 (colcon build 대상)
│   ├── common_interfaces/           # DetectTrash · PickTrash · InferPerception (srv), PressButton (action)
│   ├── echo_trash_mission/          # mission_runner (FSM · 호출 큐) + 전체 런치
│   ├── echo_trash_navigation/       # Nav2 두 벌 런치 · 파라미터 · 복도 지도 · coords · go_to_bag
│   ├── echo_trash_perception/       # 인식 노드 (RF-DETR / YOLO, ApproximateTimeSynchronizer · TF2 · 3D)
│   ├── echo_trash_manipulation/     # manipulation_node + isaac_sim_adapter + vision_pick (PCA · IK · 충돌 · 재배치)
│   ├── echo_trash_ui/               # 주민 호출 버튼 창 (call_button_ui)
│   └── echo_trash_tools/            # 범용 웹캠/이미지 테스트 퍼블리셔 (webcam_publisher)
└── docs/                            # 기획 · ICD · 아키텍처(docs/architecture) · 트러블슈팅 · 근거 자료
```

## 6. 문서

- 파트별 실행 가이드: `docs/run_guide/` (환경 → 맵 → 로봇 → 주행 → 인식 → 모델 → 파지 → 미션 → 전체 실행 → 문제 해결 → 원격·설정)
- 모듈별 단독 테스트: `docs/module_tests/` (팔 · 주행 · UI · 엘리베이터 · 인식 · 파지 · Tray · 센서 · 미션, Isaac 없이 되는 것 표시)
- 시스템·노드 아키텍처: `docs/architecture/01_SYSTEM_ARCHITECTURE.md`, 모듈별 `docs/architecture/modules/`
- 멀티 PC 네트워크: `docs/05_DEV_ENV_AND_NETWORK.md`
- 개발 기록(문제 → 원인 → 해결 → 수치): `assets/robot/mobile_manipulator/WORKLOG.md`

## 7. 팀 개발 규칙

### 7-1. AI 에이전트와 함께 작업 시작하기 (팀원 온보딩)

이 저장소를 클론한 뒤 AI 에이전트(Antigravity 등)로 폴더를 열면 루트의 `AGENTS.md`가 자동으로 적용됩니다. 첫 대화에서 아래와 같이 입력해 시작하세요:

> "나는 Part [번호] 담당이야. `AGENTS.md`와 `docs/` 문서를 읽고, 오늘 내가 해야 할 작업과 개념을 쉽게 설명해 주면서 내 작업 브랜치 세팅부터 도와줘."

### 7-2. Git 초보자를 위한 안전 수칙 3가지

1. **`main` 브랜치에서 직접 수정하지 않기**: 에이전트에게 *"내 파트용 작업 브랜치(`feat/part번호-기능명`) 먼저 만들어줘"*라고 요청하세요.
2. **내 파트 폴더만 수정하기**: 다른 팀원 폴더나 `common_interfaces`, `docs/04_ICD_TEMPLATE.md` 수정이 필요하면 먼저 팀장에게 공유해 주세요.
3. **강제 푸시 금지**: 충돌(Conflict) 메시지가 뜨면 당황해서 덮어쓰지 말고 AI 에이전트에게 현상을 물어보거나 팀장에게 화면을 공유해 주세요.
