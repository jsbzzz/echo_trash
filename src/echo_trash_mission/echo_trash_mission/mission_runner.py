"""전체 수거 미션 (Part 2 코디네이터 역할을 흉내 내는 검증용, 11-30 jhk).

  0 대기(엘리베이터 앞) → 호출(/echo_trash/call_room) → 1 출동(Arm·Tray 둘 다 Nav2, 동시 출발)
  → 2 문 앞 일렬 정차 → 4 파지·적재 → 5 무게 확인 → (14 kg 미만 + 남은 호출) 2 로 반복
  → 6 복귀: 만차 또는 호출 끝 → 둘 다 Nav2 로 각자 시작 자리 (엘리베이터에 가까운 쪽이 앞장) → 7 끝

12-01 변경 (사용자 결정): Tray 따라가기·복귀를 cmd_vel 직접 주행 → Nav2 로.
  - Tray 목표 = Arm 목표 자세 옆 일렬 자리(0.85 m). Arm 과 '동시 출발'하되 간격이 FOLLOW_START_GAP_M 넘을 때 목표 전송,
    Arm 이 아직 가는 중인데 FOLLOW_MIN_GAP_M 보다 가까워지면 Tray 목표 취소(정지) → 벌어지면 다시 전송.
  - 재배치(수 cm 이동)만 예전처럼 Arm cmd_vel 직접 (Nav2 는 목표 허용 오차 8 cm 안이면 안 움직임).

방문 순서 = 문 번호 내림차순 (3 → 2 → 1 = 엘리베이터에서 가까운 순). 새 호출이 오면 남은 큐를 다시 정렬하고,
이동 중인 문보다 번호가 큰 문이 호출되면 Nav2 목표를 바꿔 그 문부터 감 (정차해서 집는 중이면 끝까지 마침).

필요한 것 (모두 같은 ROS_DOMAIN_ID):
  Isaac(8226): setup_scene.py → nav_spawn_bag.py (봉투 3개) → Play
  ros2 launch isaac_sim/nav2_test/nav2_dual.launch.py map:=maps/corridor.yaml   (Nav2 두 벌: /arm_robot, /tray_robot)
  ⚠ tray_follower.py 는 켜지 않음 (Tray 를 Nav2 가 몲)
  복귀 후 엘리베이터 → B1 쓰레기실 배출 → 2층 시작 자리 (12-01, 끄려면 --no-elevator, 이것만 시험: --elevator-only):
    Isaac 에 맵 changro_map(엘리베이터 포함, add_elevator.py) + 팀원 second_floor/ 필요. 엘리베이터는 elevator_robot.py(로봇 전용 운행)
실행:
  python3 isaac_sim/nav2_test/mission_runner.py            # 호출 대기
  ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"   # 1 / 101 → 문1
  python3 isaac_sim/nav2_test/mission_runner.py --doors 1 3 2   # 시작하자마자 호출 3개 (순서는 자동 정렬)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Int32, String
from std_srvs.srv import Trigger
try:   # 저장소 루트에서 colcon build 후 source install/setup.bash 해야 보임
    from common_interfaces.action import PressButton
    from common_interfaces.srv import DetectTrash, PickTrash
except ImportError:
    PressButton = DetectTrash = PickTrash = None

from ament_index_python.packages import get_package_share_directory
from echo_trash_navigation.coords import (
    DOCK_GAP_M, DOCK_GAP_TOL_M, DOCK_STILL_S, DOCK_STILL_V, ISAAC_HOST, ISAAC_PORT, MAP_FRAME,
    PICK_SCRIPT, TARGET_JSON, _spawn, find_repo_root, world_to_map,
)
REPO_ROOT = find_repo_root(Path(__file__).resolve())
import socket  # noqa: E402

# ---------------------------------------------------------------------------
# 설정 상수 (m, s, kg) — 토픽 이름은 ICD 기준
# ---------------------------------------------------------------------------
TOPIC_CALL_ROOM = "/echo_trash/call_room"          # ICD: std_msgs/Int32 (호수). 1~3 또는 101~103 → 문 번호
TOPIC_FOLLOW_MODE = "/echo_trash/follow_mode"      # 검증용 내부 토픽 (tray_follower 역할 전환)
TOPIC_BIN_WEIGHT = "/tray_robot/bin_weight"        # ⚠ ICD 미기재 (tray_config 임시 이름)
TOPIC_BIN_FULL = "/tray_robot/bin_full"            # ⚠ ICD 미기재
DOOR_NAMES = {1: "Door_1_North", 2: "Door_2_South", 3: "Door_3_West"}
FULL_KG = 14.0                 # tray_config.FULL_THRESHOLD_KG 와 같음 (bin_full 토픽이 없을 때 대비)
LOAD_OK_DELTA_KG = 2.0         # 파지 전보다 이만큼 늘면 적재 성공으로 판단
# 12-02 (WORKLOG 65): 한 구역에 봉투 여러 개 → 파지 성공 뒤 같은 구역을 다시 인식, 남았으면 또 집음 (한 번 방문에 최대 개수)
#   만재가 되면 다시 인식만 해서 남았으면 그 문을 큐에 되돌려 넣고 배출하러 감 (배출 후 다시 옴)
MAX_BAGS_PER_VISIT = 4
QUEUE_IDLE_S = 5.0             # 큐가 비면 이만큼 새 호출을 기다렸다가 복귀 (시뮬 시간)
PICK_POLL_S = 2.0              # 파지 진행 확인 주기
PICK_TIMEOUT_S = 240.0         # 파지 한 번 최대 시간 (시뮬)
DOCK_TIMEOUT_S = 120.0
# Nav2 두 벌 (nav2_dual.launch.py, 로봇별 네임스페이스)
NAV_ACTION = {"arm": "/arm_robot/navigate_to_pose", "tray": "/tray_robot/navigate_to_pose"}
MAP_YAML = Path(get_package_share_directory("echo_trash_navigation")) / "maps/corridor.yaml"   # 일렬 자리가 벽 안인지 확인용 (Nav2 와 같은 지도)
# 동시 출발 간격 유지 (12-01 사용자 결정 2-B). 중심-중심 직선 거리
FOLLOW_START_GAP_M = 1.30      # 앞장과 이보다 멀어지면 따라오는 로봇 목표 전송 (출발)
FOLLOW_MIN_GAP_M = 1.00        # 앞장이 아직 가는 중인데 이보다 가까우면 따라오는 로봇 목표 취소 (정지)
FOLLOW_RESEND_M = 0.05         # 일렬 자리가 이만큼 바뀌면 목표 다시 전송 (Arm 실제 정차 위치 반영)
NAV_RETRY_MAX = 2              # Nav2 실패 시 같은 목표 재시도 횟수
NAV_RETRY_WAIT_S = 2.0
ARM_RETURN_Y_OFFSET_M = -0.25  # Tray 반대편에 복귀해 Arm 이 마지막 방향을 맞출 공간 확보
# Nav2 + cmd_vel 섞어 쓰기 (12-01 사용자 제안): 먼 길은 Nav2, Arm 옆 마지막 정렬만 cmd_vel 직접
#   Nav2 는 장애물(Arm) 바로 옆으로 붙을 때 팽창 구역 때문에 머뭇거림 (순수 Nav2 시험: 정렬 20~38 s, 오차 최대 6.5 cm)
STAGE_BACK_M = 0.40            # Tray Nav2 목표 = 일렬 자리에서 Arm 반대쪽으로 이만큼 뒤 (대기점)
DIRECT_DOCK_M = 0.60           # Arm 이 섰을 때 Tray 가 일렬 자리에서 이 안이면 Nav2 없이 바로 cmd_vel 정렬 (재배치 후 등)
FINE_FALLBACK_M = 1.20         # 대기점 Nav2 가 실패해도 이 안이면 cmd_vel 정렬 시도
FINE_POS_TOL_M = 0.02
FINE_YAW_TOL_RAD = math.radians(2.0)
FINE_V_MAX = 0.20              # 명령 속도 (Tray 실제 속도는 명령의 ~절반, 11-27 미해결)
FINE_V_MIN = 0.05              # 조향 스크립트가 0.03 m/s 미만 반전은 무시 → 최소 속도
FINE_W_MAX = 0.40
FINE_MIN_GAP_M = 0.78          # Arm 과 중심 거리 이보다 가까우면 물러남 (차체 길이 0.80 기준)
FINE_TIMEOUT_S = 40.0
# 엘리베이터 → B1 배출 (12-01 사용자): 탑승·하차·B1 이동은 cmd_vel (문 폭 0.9 m vs 차체 0.54 m, 지도에 엘리베이터 없음, 경로 고정)
ELEV_SCRIPT = REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py"
ELEV_X = -5.967                # 엘리베이터 문·카 가운데 x (팀원 second_floor 와 같음)
ARM_IN_CAR_Y, TRAY_IN_CAR_Y = 4.56, 5.30   # 카 안 자리 (yaw 180, 팀원 nov_30 과 같음). Tray 가 안쪽 → 먼저 타고 나중에 내림
CAR_EXIT_Y = 3.40              # B1: 카에서 나와 이만큼까지 직진 후 쓰레기통 쪽으로
ARM_B1_FINAL = (-3.785, 1.850, 90.0)       # B1 초록 쓰레기통 앞 (팀원 nov_30 ARM_FINAL / TRAY_FINAL)
TRAY_B1_FINAL = (-3.855, 2.780, 90.0)
# 12-01 C안 (덤프트럭식 배출, 기본): 팔이 바구니 봉투에 안 닿음 (0.85~1.14 m) → Tray 가 쓰레기통 서쪽 벽에 뒤를 붙이고 바구니를 기울여 쏟음
#   Tray 뒤 끝 = 중심 + 0.394 m (방향 180° 라 뒤가 +x). 쓰레기통 서쪽 벽 바깥 x -3.375 → 3 cm 띄움
#   Arm 은 할 일 없음 → Tray 지나가는 길(엘리베이터 → 쓰레기통 대각선)에서 비켜 북쪽에 대기 (방향 180 그대로 = 제자리 회전 없음)
TRAY_B1_DUMP = (-3.800, 1.850, 180.0)
ARM_B1_PARK = (-3.800, 3.050, 180.0)
ARM_DUMP = "--arm-dump" in sys.argv      # 예전 방식(팀원 팔 투입)으로 시험할 때만
# 12-01: 덤프 배출은 ROS 서비스로 요청 (ICD /echo_trash/unload_tray, std_srvs/Trigger). 서버 = Isaac 안 elevator_robot.RosServices
SRV_UNLOAD_TRAY = "/echo_trash/unload_tray"
UNLOAD_SRV_WAIT_S = 15.0       # 서비스 서버가 안 보이면 이만큼 기다린 뒤 정지
DUMP_SOCKET = "--dump-socket" in sys.argv
# 12-01: 엘리베이터 도착 = Arm 라이다(/arm_robot/scan)로 '문이 열렸는지' 직접 봄 (엘리베이터 내부 상태를 소켓으로 읽지 않음)
#   실제 건물처럼 엘리베이터와 통신 없이 버튼만 누르고, 로봇이 자기 센서로 판단.
#   문 면(y DOOR_Y) 위 안쪽 구간 [DOOR_X0, DOOR_X1] 을 향하는 빔이 문 면보다 DOOR_PASS_M 넘게 멀리 가면 '뚫림'
#   (문 0.90 m 중 안쪽 0.78 m: 차체 길이 0.80 m 가 지나가려면 거의 다 열려야 함)
DOOR_Y = 3.995                 # 2층·B1 승강장 문 면 (두께 3.977~4.013)
DOOR_X0, DOOR_X1 = -6.357, -5.577
DOOR_PASS_M = 0.15
DOOR_OPEN_RATIO = 0.90
DOOR_CLOSED_RATIO = 0.20
DOOR_MIN_BEAMS = 20
DOOR_OPEN_HOLD_S = 1.0         # 열림이 이만큼 유지돼야 도착 (열리는 중 반쯤 열린 문으로 출발 방지)
ELEV_SOCKET = "--elev-socket" in sys.argv
# 12-01: 인식·파지·버튼 누르기 = ICD ROS 인터페이스 (common_interfaces). 서버 = isaac_sim_adapter.py (Isaac PC 에서 실행)
#   → 미션은 Isaac 소켓 없이 ROS 만으로 일을 시킴 (다른 PC 에서도 동작). 예전 소켓 방식은 --socket-cmd
SRV_DETECT = "/echo_trash/detect_trash"
SRV_PICK = "/echo_trash/pick_and_load"
ACT_PRESS = "/echo_trash/press_button"
SOCKET_CMD = "--socket-cmd" in sys.argv or DetectTrash is None
ROS_SRV_WAIT_S = 15.0          # 서버가 안 보이면 이만큼 기다린 뒤 실패 처리
# 12-02 (WORKLOG 62): 봉투 위치를 YOLO(손목 D455)로 찾음. 봉투는 점선 구역 안 어디든 있을 수 있음
#   → ① 구역 중심 기준 접근 자리로 이동 ② Tray 붙으면 detect_trash (YOLO + 지금 자리에서 잡히는지 계획)
#   ③ 안 잡히면 어댑터가 준 자리로 짧게 이동(재배치 이동 재사용, 재배치 횟수엔 안 셈) ④ 파지
#   truth = 예전처럼 출발 전에 정답 위치를 물어 바로 봉투 앞으로. (run_full_scenario --detect, 환경변수 ECHO_DETECT)
# 12-02: 호출 버튼 UI(call_button_ui.py) 운영 — 한 바퀴(수거 → B1 배출 → 2층) 끝나도 종료하지 않고 다음 호출 대기.
#   복귀·엘리베이터 중 들어온 호출은 모아 뒀다가 2층 시작 자리에 오면 바로 출동 (run_full_scenario --ui 가 붙임)
WAIT_CALLS = "--wait-calls" in sys.argv
# 12-02 (WORKLOG 64, ros2 launch): Nav2 가 '정말 활성' 인지 미션이 직접 확인한 뒤 출동 (예전엔 run_full_scenario 가 확인).
#   액션 서버만 보면 안 됨 — 12-01: Tray 플래너 기동 실패로 비활성인데 액션 서버는 보여서 목표가 전부 즉시 실패
NAV2_LIFECYCLE = ("lifecycle_manager_localization", "lifecycle_manager_navigation")
NAV2_CHECK_S = 1.0             # 확인 주기 (시뮬)
NAV2_SETTLE_S = 3.0            # 둘 다 활성 뒤 플래너·컨트롤러 여유
DETECT_MODE = sys.argv[sys.argv.index("--detect") + 1] if "--detect" in sys.argv else os.environ.get("ECHO_DETECT", "yolo")
# Arm 접근 자세 = 봉투에서 복도 쪽으로 APPROACH_DIST_M (nav_spawn_bag 과 같은 규칙). 방향 = 문마다 복도 쪽 → 봉투 (월드 yaw)
APPROACH_DIST_M = 0.765
DOOR_APPROACH_YAW_DEG = {1: 90.0, 2: -90.0, 3: 180.0}   # 예비: 예전처럼 엘리베이터 상태를 소켓으로 읽음   # 예비: 예전처럼 소켓으로 덤프 (ROS 안 될 때)
GOTO_V_MAX = 0.25              # cmd_vel 이동 명령 최대 (Tray 실제는 ~절반)
GOTO_W_MAX = 0.40
GOTO_WP_TOL_M = 0.04           # 중간 점
GOTO_END_TOL_M = 0.02          # 마지막 점 (문 양옆 여유 5 cm)
GOTO_END_YAW_TOL = math.radians(2.0)
# 12-01 시험: Tray 가 문 통과 중 18° 틀어져 문짝에 끼임 (틀어지면 차 폭이 0.93 m > 문 0.88 m)
#   → 점마다 멈춰 2 cm / 2° 로 맞추고, 방향이 3° 넘게 틀어지면 이동 멈추고 회전부터
# 12-01 시험 6: Tray 가 10° 근처에서 '이동+회전 동시' 명령 → 오히려 멀어짐 (2.23 → 2.32 m, 방향 -9.8° 그대로).
#   4륜 조향(Ranger)은 옆걸음과 회전을 한 명령에 섞으면 원하는 대로 안 감 → 회전과 이동을 '따로' (히스테리시스):
#   방향 오차 > GOTO_ROT_ENTER 면 제자리 회전만, < GOTO_ROT_EXIT 까지 돌면 다시 이동만 (이동 중 회전 명령 0)
GOTO_ROT_ENTER = math.radians(4.0)
GOTO_ROT_EXIT = math.radians(1.5)
GOTO_YAW_GATE = GOTO_ROT_ENTER    # (예전 이름, 다른 곳에서 안 씀)
# 12-01 시험 4: 버튼 누른 뒤 차체가 3° 틀어짐 → 이동 막힘(3° 문턱) + 회전 명령 1.0 x 0.05 rad = 0.05 rad/s 는 Ranger 가 못 따라 안 돎
#   → 230 s 제자리 (남은 0.74 m, 3° 그대로) → 시간 초과. 회전 최소 속도 0.15 rad/s (제자리 회전일 때만)
# 12-01 시험 5: B1 에서 Arm 이 5° 문턱에 걸려 '조금 가다(옆걸음 중 방향이 밀림) → 멈춰 회전 → 다시' 반복, 40 s 에 2 cm.
#   → 문턱 10° (그 안에서는 이동하면서 비례 회전으로 계속 보정), 비례 게인 1.5. 10° 틀어진 차 폭 0.88 m (문 0.90 m, 문 통과는 중간 점마다 2° 로 맞춘 뒤라 실제론 작음)
GOTO_W_MIN = 0.15
# 이동 중 방향 보정 (12-01): 예전엔 이동 중 wz=0 → 방향이 4° 벗어나면 제자리 회전 ↔ 이동을 오감.
#   4륜 조향은 모드가 바뀔 때마다 바퀴 각도를 크게 다시 돌리고(제자리 회전 ±54°/±127° ↔ 대각선 146°) 정렬 전엔 안 굴러감
#   → B1 대각선 구간(쓰레기통 앞)에서 Tray 가 90 s 동안 2.7 m 를 못 가고 시간 초과. 이동하면서 작은 wz 로 방향을 붙잡아 모드 전환 자체를 막음
GOTO_W_TRIM = 0.10             # 이동 중 방향 보정 최대 (rad/s)
GOTO_K_YAW = 1.5
GOTO_TIMEOUT_S = 90.0          # 이동 한 단계 최대 (시뮬)
ELEV_TIMEOUT_S = 120.0
# 버튼은 Arm 팔로 직접 누름 (12-01 사용자): 2층 호출 버튼 앞 자리 — 차 방향 180 그대로, Tray(시작 자리)와 x 10 cm 떨어짐
#   어깨→버튼 0.67 m (IK 시험: 접근·면·누르기 모두 풀림). 누른 뒤 ARM_HALL_X 에서 시작 y 로 물러나 Tray 탑승 길을 비움
ARM_HALL_X, ARM_HALL_Y = -6.60, 3.06
PRESS_TIMEOUT_S = 40.0
ARM_TRAVEL_POSE_TIMEOUT_S = 20.0
# 카 안 버튼 (12-01 사용자): 문 앞 자리(x -5.967)에서 누르면 팔이 문틀에 걸림 → 탄 뒤 차체를 앞(차체 카메라 쪽 = 카 서쪽 벽)으로
#   18 cm 옮긴 뒤 누름. 어깨→버튼 0.69 → 0.82 m (IK 풀림, 팔꿈치·손목이 카 안쪽 y ≥ 4.33 — 문틀 y 4.155 에서 떨어짐).
#   앞 끝 x -6.52 (+카메라 -6.54) vs 카 서쪽 벽 -6.59. 내릴 때는 문 앞 x 로 먼저 돌아온 뒤 나감
ARM_PRESS_X = -6.12
ELEV_POLL_S = 1.0
DUMP_WAIT_S = 3.0
DUMP_TIMEOUT_S = 420.0         # 팔 투입 전체 (봉투 3개 x 재시도 포함, 시뮬 시간)
TELEPORT_DUMP = "--teleport-dump" in sys.argv   # 예비: 예전 임시 배출(순간이동)
DUMP_CONTINUE = "--dump-continue" in sys.argv   # 못 넣은 봉투가 있어도 2층으로 (기본: 쓰레기통 앞에서 정지)
RESUME_DUMP = "--resume-dump" in sys.argv       # B1 쓰레기통 앞에서 멈춘 뒤 이어서 (투입 → 재탑승 → 2층)
# --elev-from N : 엘리베이터 순서 N 번(로그의 [엘리베이터 N/21])부터 이어서 (멈춘 단계 다시 하기). 엘리베이터 제어기가 붙어 있어야 함
ELEV_FROM = int(sys.argv[sys.argv.index("--elev-from") + 1]) if "--elev-from" in sys.argv else 0
FOOT_HALF_L, FOOT_HALF_W = 0.40, 0.27   # 차체 발자국 반길이/반폭 (nav2_params footprint 와 같음)
FOOT_MARGIN_M = 0.03
# 재배치 (11-30 사용자 승인): 못 잡거나 문·벽에 닿으면 파지 스크립트가 팔을 풀고 접은 뒤 '옮길 자리'를 줌
#   → Arm 을 회전 없이 옮김 (Tray 따라가기 켬 → 다시 일렬) → Tray 붙은 것 확인 → 같은 문 재파지
MAX_REPOS = 3                  # 문 하나당 재배치 최대 횟수 (넘으면 관리자 알림 → 다음 문)
REPOS_V = 0.10                 # 재배치 이동 속도 (m/s)
REPOS_TOL_M = 0.02
REPOS_TIMEOUT_S = 40.0
REPOS_FRONT_STOP_M = 0.25      # Arm 라이다: 진행 방향 이 거리 안 장애물이면 정지
INTERLOCK_ATTR = "/World/tray_amr/steering_wheel_controller/load_interlock.inputs:enabled"
CTRL_HZ = 10.0


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def send_code(code: str, host: str, port: int, timeout: float = 120.0) -> str:
    """Isaac 코드 소켓으로 파이썬 코드 실행 → 출력 문자열."""
    with socket.create_connection((host, port), timeout=timeout) as sk:
        # 주의 (11-30): 보낸 뒤 shutdown(SHUT_WR) 하면 Isaac 이 코드는 실행하면서 답장을 안 줌 → send_isaac.py 와 똑같이 닫지 않음
        sk.sendall(code.encode("utf-8"))
        buf = b""
        while True:
            ch = sk.recv(65536)
            if not ch:
                break
            buf += ch
    try:
        r = json.loads(buf.decode("utf-8"))
        return f"{r.get('status')}\n{r.get('output', '')}"
    except Exception:
        return buf.decode("utf-8", "replace")


class NavGoal:
    """로봇 한 대의 Nav2 NavigateToPose 목표 관리 (보냄/취소/상태). 좌표는 월드 (x, y, yaw rad) → map 으로 변환해 보냄.
    status: None | pending | active | succeeded | failed | canceled"""

    def __init__(self, node: Node, action: str, name: str, map_spawn):
        self.node, self.name, self.map_spawn = node, name, map_spawn
        self.cli = ActionClient(node, NavigateToPose, action)
        self.handle = self.goal_fut = self.res_fut = None
        self.status, self.why, self.target, self.t_status = None, "", None, 0.0

    def ready(self) -> bool:
        return self.cli.server_is_ready()

    def busy(self) -> bool:
        return self.status in ("pending", "active")

    def _set(self, st, why=""):
        self.status, self.why = st, why
        self.t_status = self.node.get_clock().now().nanoseconds * 1e-9

    def send(self, x, y, yaw):
        # 진행 중 목표는 Nav2 가 새 목표로 바꿔 받음 (preempt) → 따로 취소 안 함
        mx, my, myaw = world_to_map(x, y, math.degrees(yaw), self.map_spawn)
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = mx, my
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
        self.target = (x, y, yaw)
        self.handle, self.res_fut = None, None
        self.goal_fut = self.cli.send_goal_async(goal)
        self._set("pending")

    def cancel(self):
        if self.handle is not None:
            self.handle.cancel_goal_async()
        elif self.goal_fut is not None:      # 아직 접수 전 → 접수되는 즉시 취소 (안 그러면 버린 목표로 계속 감)
            self.goal_fut.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
        if self.busy():
            self._set("canceled")
        self.handle = self.goal_fut = self.res_fut = None

    def poll(self):
        if self.goal_fut is not None and self.goal_fut.done() and self.handle is None:
            h = self.goal_fut.result()
            self.goal_fut = None
            if not h.accepted:
                self._set("failed", "rejected"); return self.status
            self.handle, self.res_fut = h, h.get_result_async()
            self._set("active")
        if self.res_fut is not None and self.res_fut.done():
            code = self.res_fut.result().status
            self.handle = self.res_fut = None
            if code == 4:
                self._set("succeeded")
            elif code == 5:
                self._set("canceled")
            else:
                self._set("failed", f"status_{code}")
        return self.status


def _load_map(yaml_path: Path):
    """Nav2 지도(yaml + P5 pgm) → 일렬 자리가 벽 안인지 확인용. 실패하면 None (확인 생략)."""
    try:
        meta = {}
        for line in yaml_path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        raw = (yaml_path.parent / meta["image"]).read_bytes()
        tok, i = [], 0
        while len(tok) < 4:                       # P5, 폭, 높이, 최대값 (주석 # 건너뜀)
            while raw[i:i + 1].isspace():
                i += 1
            if raw[i:i + 1] == b"#":
                i = raw.index(b"\n", i) + 1; continue
            j = i
            while not raw[j:j + 1].isspace():
                j += 1
            tok.append(raw[i:j]); i = j
        w, h = int(tok[1]), int(tok[2])
        img = list(raw[i + 1:i + 1 + w * h])
        org = [float(x) for x in meta["origin"].strip("[]").split(",")[:2]]
        return {"w": w, "h": h, "img": img, "res": float(meta["resolution"]), "ox": org[0], "oy": org[1]}
    except Exception:  # noqa: BLE001
        return None


def _footprint_free(grid, mx, my, myaw) -> bool:
    """map 좌표 자세에서 차체(+여유)가 지도상 빈 칸(흰색)에만 있는지. 지도가 없으면 True."""
    if grid is None:
        return True
    c, s = math.cos(myaw), math.sin(myaw)
    hl, hw, st = FOOT_HALF_L + FOOT_MARGIN_M, FOOT_HALF_W + FOOT_MARGIN_M, 0.05
    nx, ny = int(2 * hl / st) + 1, int(2 * hw / st) + 1
    for ix in range(nx):
        for iy in range(ny):
            bx, by = -hl + ix * st, -hw + iy * st
            px, py = mx + c * bx - s * by, my + s * bx + c * by
            u, v = int((px - grid["ox"]) / grid["res"]), int((py - grid["oy"]) / grid["res"])
            if not (0 <= u < grid["w"] and 0 <= v < grid["h"]):
                return False
            if grid["img"][(grid["h"] - 1 - v) * grid["w"] + u] < 230:   # 254 = 빈 칸, 205 = 미확인, 0 = 벽
                return False
    return True


class Mission(Node):
    def __init__(self, initial_doors, use_elevator=True, elevator_only=False):
        super().__init__("mission_runner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.host = self.declare_parameter("isaac_host", ISAAC_HOST).value
        self.port = int(self.declare_parameter("isaac_port", ISAAC_PORT).value)
        self.arm_sp = _spawn("assets/robot/mobile_manipulator/mm_config.py")
        self.tray_sp = _spawn("assets/robot/tray_amr/tray_config.py")
        # 시작 좌표는 지도 원점이므로 복귀 목표만 별도로 옮긴다.
        self.arm_return = (self.arm_sp[0], self.arm_sp[1] + ARM_RETURN_Y_OFFSET_M, self.arm_sp[2])
        self.targets = {}
        self._load_targets()

        self.navs = {k: NavGoal(self, NAV_ACTION[k], k, self.arm_sp) for k in ("arm", "tray")}
        self.grid = _load_map(MAP_YAML)
        self.pub_mode = self.create_publisher(String, TOPIC_FOLLOW_MODE, 10)
        self.pub_tray = self.create_publisher(Twist, "/tray_robot/cmd_vel", 10)
        self.create_subscription(Int32, TOPIC_CALL_ROOM, self._on_call, 10)
        self.create_subscription(Odometry, "/arm_robot/odom", lambda m: self._on_odom("arm", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/tray_robot/odom", lambda m: self._on_odom("tray", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/arm_robot/scan", lambda m: setattr(self, "arm_scan", m), qos_profile_sensor_data)
        self.arm_scan = None
        self.pub_arm = self.create_publisher(Twist, "/arm_robot/cmd_vel", 10)
        self.create_subscription(Float32, TOPIC_BIN_WEIGHT, lambda m: setattr(self, "weight", float(m.data)), 10)
        self.create_subscription(Bool, TOPIC_BIN_FULL, lambda m: setattr(self, "full", bool(m.data)), 10)

        self.pose = {"arm": None, "tray": None}     # (x, y, yaw, v)
        self.weight, self.full, self.arm_scan = 0.0, False, None
        self.repos_n, self.repos_goal = 0, None
        self.detect_after_dock = False              # YOLO: 구역 앞 도착·도킹 뒤 인식
        self.recheck = None                         # 파지 뒤 같은 구역 다시 인식: "more"(더 집음) / "full"(만재 — 남았는지만)
        self.door_picks = 0                         # 이번 방문에서 이 문에서 실은 봉투 수
        self.deferred: list[int] = []               # --wait-calls: 복귀·엘리베이터 중 들어온 호출 (다음 출동)
        self.nav2_cli = {(ns, lm): self.create_client(Trigger, f"/{ns}_robot/{lm}/is_active") for ns in ("arm", "tray") for lm in NAV2_LIFECYCLE}
        self.nav2_mgr_cli = {(ns, lm): self.create_client(ManageLifecycleNodes, f"/{ns}_robot/{lm}/manage_nodes") for ns in ("arm", "tray") for lm in NAV2_LIFECYCLE}
        self.nav2_active = {k: False for k in self.nav2_cli}
        self.nav2_fut, self.nav2_t, self.nav2_ok_t = {}, -1e9, None
        self.nav2_wait_wall_t0 = time.monotonic()
        self.nav2_recover_t = {k: 0.0 for k in self.nav2_cli}
        self.nav2_recover_n = {k: 0 for k in self.nav2_cli}
        self.nav2_recover_step = {k: "idle" for k in self.nav2_cli}   # "idle" -> "reset_sent" -> "idle"
        # 따라가기: leader 가 가는 동안 follower 는 간격 유지하며 goal 로 (Nav2). goal=None 이면 follower 는 가만히
        self.follow = {"leader": "arm", "goal": None, "leader_done": False}
        self.nav_retry = {"arm": 0, "tray": 0}
        self.queue: list[int] = []                  # 남은 문 번호 (항상 내림차순)
        self.cur = None                             # 지금 처리 중인 문 번호
        self.state, self.t_state = "IDLE", 0.0
        self.ret_leader = "tray"
        self.loaded = 0                             # 적재 성공 수 (= 다음 투입 자리 번호)
        self.w_before = 0.0
        self.history = []
        self.idle_since = None
        self.still_since = None
        self._last_log = 0.0
        self.pending = list(initial_doors)
        self.use_elevator = use_elevator
        self.elevator_only = elevator_only     # 수거 없이 엘리베이터 → B1 → 2층만 시험 (로봇이 2층 시작 자리에 있을 때)
        self.eseq, self.ei, self.e_t0, self.e_wp, self._e_poll = [], 0, 0.0, 0, 0.0
        self._goto_rot = {}
        self.cli_unload = self.create_client(Trigger, SRV_UNLOAD_TRAY)
        if not SOCKET_CMD:
            self.cli_detect = self.create_client(DetectTrash, SRV_DETECT)
            self.cli_pick = self.create_client(PickTrash, SRV_PICK)
            self.act_press = ActionClient(self, PressButton, ACT_PRESS)
        self.pub_init = {k: self.create_publisher(PoseWithCovarianceStamped, f"/{k}_robot/initialpose", 10) for k in ("arm", "tray")}
        self.create_timer(1.0 / CTRL_HZ, self._tick)
        self.pub_mode.publish(String(data="off"))     # 혹시 켜져 있는 tray_follower 가 cmd_vel 을 못 보내게
        self.get_logger().info(f"미션 대기: 호출 {TOPIC_CALL_ROOM} (봉투 있는 문: {sorted(self.targets)})")

    # --- 입력 ----------------------------------------------------------------
    def _load_targets(self):
        if TARGET_JSON.is_file():
            t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
            for name, v in t.get("doors", {t["door"]: t}).items():
                n = int(v.get("door_num", name.split("_")[1]))
                if n == getattr(self, "cur", None) and n in self.targets:
                    continue      # 12-02: 처리 중인 문은 덮어쓰지 않음 (인식한 봉투 위치·접근 자리 유지, 이동 중 새 호출 때)
                self.targets[n] = v

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, who, m):
        sp = self.arm_sp if who == "arm" else self.tray_sp
        c, s = math.cos(math.radians(sp[2])), math.sin(math.radians(sp[2]))
        px, py = m.pose.pose.position.x, m.pose.pose.position.y
        x, y = sp[0] + c * px - s * py, sp[1] + s * px + c * py
        self.pose[who] = (x, y, _wrap(math.radians(sp[2]) + _yaw(m.pose.pose.orientation)),
                          math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y))

    def _on_call(self, msg: Int32):
        self._add_call(int(msg.data))

    def _add_call(self, raw: int):
        door = raw % 100 if raw >= 100 else raw
        if door not in DOOR_NAMES:
            self.get_logger().warn(f"호출 {raw}: 모르는 문"); return
        self._load_targets()
        if SOCKET_CMD and door not in self.targets:     # ROS 방식은 봉투 유무를 detect_trash 로 현장에서 확인
            self.get_logger().warn(f"호출 문{door}: 봉투 없음 (nav_spawn_bag 로 놓은 문 {sorted(self.targets)})"); return
        if door == self.cur or door in self.queue:
            return
        if self.state in ("RETURN", "ELEVATOR", "DONE"):
            if WAIT_CALLS or self.state != "DONE":      # 12-02: 만재 배출 중 호출도 버리지 않고 배출 뒤 출동
                if door not in self.deferred:
                    self.deferred.append(door)
                self.get_logger().info(f"호출 문{door}: 복귀·배출 중 → 2층 시작 자리에 오면 출동 (대기 {sorted(self.deferred, reverse=True)})")
            else:
                self.get_logger().warn(f"호출 문{door}: 복귀 중이라 이번엔 처리 안 함 (계속 받으려면 --wait-calls)")
            return
        self.queue = sorted(set(self.queue + [door]), reverse=True)     # 내림차순 = 엘리베이터에서 가까운 순
        self.get_logger().info(f"호출 문{door} → 큐 {self.queue} (지금 {self.cur})")
        # 이동 중인데 더 큰 번호(= 먼저 가야 할 문)가 들어오면 목표 변경
        if self.state == "DRIVING" and self.cur is not None and door > self.cur:
            self.get_logger().info(f"  문{door} 이 먼저 → 문{self.cur} 목표 취소, 문{door} 로 변경")
            self.queue = sorted(set(self.queue + [self.cur]), reverse=True)
            self._cancel_nav()
            self._start_next()

    # --- 상태 ----------------------------------------------------------------
    def _set(self, st):
        self.state, self.t_state = st, self._now()
        self.get_logger().info(f"[{st}] 문 {self.cur} / 큐 {self.queue} / 적재 {self.weight:.2f} kg")

    def _mode(self, m):
        self.pub_mode.publish(String(data=m))

    def _cancel_nav(self):
        self.navs["arm"].cancel()

    def _start_next(self):
        if not self.queue:
            return False
        self.cur = self.queue.pop(0)
        self.repos_n = 0
        self.detect_after_dock = False
        self.recheck, self.door_picks = None, 0
        zone = (self.targets.get(self.cur) or {}).get("zone_center")
        if not SOCKET_CMD and DETECT_MODE == "yolo" and zone:
            # 구역 중심을 봉투 자리로 보고 같은 규칙(APPROACH_DIST_M, 문 방향)으로 접근 자리 → 도착 후 손목 카메라로 실제 위치
            yaw = DOOR_APPROACH_YAW_DEG[self.cur]
            gx, gy = zone[0] - APPROACH_DIST_M * math.cos(math.radians(yaw)), zone[1] - APPROACH_DIST_M * math.sin(math.radians(yaw))
            self.targets[self.cur] = dict(self.targets[self.cur], arm_goal_world={"x": gx, "y": gy, "yaw_deg": yaw})
            self.targets[self.cur].pop("bag_map", None)
            self.detect_after_dock = True
            self.get_logger().info(f"문{self.cur}: 점선 구역 중심 ({zone[0]:.3f}, {zone[1]:.3f}) 앞 ({gx:.3f}, {gy:.3f}, {yaw:.0f}°) 로 → 도착 후 YOLO 인식")
            self._drive_to_bag()
            return True
        if not SOCKET_CMD:                    # 봉투 위치를 ROS 로 물어봄 (ICD detect_trash) → 답 오면 _drive_to_bag
            self._detect_fut, self._detect_t0 = None, self._now()
            self._set("DETECTING")
            return True
        self._drive_to_bag()
        return True

    def _drive_to_bag(self):
        g = self.targets[self.cur]["arm_goal_world"]
        self.nav_retry["arm"] = 0
        self.navs["arm"].send(g["x"], g["y"], math.radians(g["yaw_deg"]))
        # Tray 목표 = Arm '목표' 자세 옆 일렬 자리. 동시 출발, 간격 유지는 _follow_tick
        self._follow_set("arm", self._dock_pose((g["x"], g["y"], math.radians(g["yaw_deg"]))))
        self._set("DRIVING")

    def _detect_tick(self, now):
        """/echo_trash/detect_trash (map) → 봉투 월드 좌표 → Arm 접근 자세 계산 → 출발"""
        if self._detect_fut is None:
            if not self.cli_detect.service_is_ready():
                if now - self._detect_t0 > ROS_SRV_WAIT_S:
                    self.get_logger().error(f"[ADMIN_ALERT] {SRV_DETECT} 서비스가 안 보임 (isaac_sim_adapter.py 확인) → 정지")
                    self._set("HALT")
                else:
                    self._log(f"{SRV_DETECT} 서비스 대기 중")
                return
            self._detect_fut = self.cli_detect.call_async(DetectTrash.Request(room_number=int(self.cur), target_frame=MAP_FRAME))
            return
        if not self._detect_fut.done():
            return
        r = self._detect_fut.result()
        rc, self.recheck = self.recheck, None
        if not r.detected:
            if '"arm_not_stowed": true' in (r.message or ""):     # 12-02: 스캔 자세로 내민 팔을 못 접음 → 주행하면 부딪힘
                self.get_logger().error(f"[ADMIN_ALERT] 문{self.cur}: 봉투 없음 판단 뒤 팔이 안 접힘 ({r.message}) → 미션 정지, 확인 필요")
                self._set("HALT"); return
            if rc:
                self.get_logger().info(f"문{self.cur}: 구역 다시 봄 → 봉투 없음, 이 문 끝 (이번에 {self.door_picks}개 실음)")
                self._leave_door(); return
            self.get_logger().warn(f"문{self.cur}: 봉투 감지 안 됨 ({r.message})")
            self._after_door(False, "no_bag"); return
        if rc == "full":
            self.queue = sorted(set(self.queue + [self.cur]), reverse=True)
            self.get_logger().warn(f"문{self.cur}: 만재({self.weight:.2f} kg)인데 구역에 봉투가 더 있음 → 배출 뒤 다시 옴 (큐 {self.queue})")
            self._leave_door(); return
        if rc:
            self.get_logger().info(f"문{self.cur}: 구역에 봉투가 더 있음 → {self.door_picks + 1}번째 봉투 집으러")
        try:
            info = json.loads(r.message)
        except ValueError:
            info = {}
        if info.get("source") == "yolo":
            self._yolo_detected(r, info); return
        mx, my, mz = r.target.point.x, r.target.point.y, r.target.point.z
        sx, sy, syaw = self.arm_sp
        c, s_ = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
        wx, wy = sx + c * mx - s_ * my, sy + s_ * mx + c * my          # map → 월드
        yaw = DOOR_APPROACH_YAW_DEG[self.cur]
        gx, gy = wx - APPROACH_DIST_M * math.cos(math.radians(yaw)), wy - APPROACH_DIST_M * math.sin(math.radians(yaw))
        self.targets[self.cur] = {"bag": {"center": [wx, wy, mz]}, "bag_map": (mx, my, mz),
                                  "arm_goal_world": {"x": gx, "y": gy, "yaw_deg": yaw}}
        self.get_logger().info(f"문{self.cur}: 봉투 감지 map ({mx:.3f}, {my:.3f}) = 월드 ({wx:.3f}, {wy:.3f}) [{r.message}] "
                               f"→ Arm 접근 ({gx:.3f}, {gy:.3f}, {yaw:.0f}°)")
        self._drive_to_bag()

    def _yolo_detected(self, r, info):
        """YOLO 결과: 봉투 위치 기록 → 지금 자리에서 잡히면 바로 파지, 아니면 제안 자리로 짧게 이동 뒤 파지 (12-02)"""
        mx, my, mz = r.target.point.x, r.target.point.y, r.target.point.z
        sx, sy, syaw = self.arm_sp
        c, s_ = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
        wx, wy = sx + c * mx - s_ * my, sy + s_ * mx + c * my
        self.targets[self.cur] = dict(self.targets[self.cur], bag_map=(mx, my, mz))
        self.targets[self.cur]["bag"] = dict(self.targets[self.cur].get("bag") or {}, center=[wx, wy, mz])
        self.get_logger().info(f"문{self.cur}: YOLO 봉투 월드 ({wx:.3f}, {wy:.3f}) 신뢰도 {info.get('conf')}, 구역 중심에서 {info.get('from_zone_cm')} cm "
                               f"(정답 대비 {info.get('err_cm')} cm, 화면 {info.get('image')})")
        sp, plan = info.get("suggested_base_pose"), info.get("plan")
        a = self.pose["arm"]
        if plan == "reposition" and sp and a:
            self.repos_goal = (float(sp["x"]), float(sp["y"]), None)       # 차 방향 유지 (Tray 가 회전 없이 다시 붙게)
            self.get_logger().info(f"문{self.cur}: 이 자리에선 잡기 어려움 ({info.get('plan_message')}) → Arm ({a[0]:.3f}, {a[1]:.3f}) → "
                                   f"({sp['x']:.3f}, {sp['y']:.3f}) 로 옮긴 뒤 파지 (예상 {info.get('expected')})")
            self._follow_set("arm", None)
            self._set("REPOSITION"); return
        if plan != "ok_here":
            self.get_logger().warn(f"문{self.cur}: 자리 미리 고르기 결과 {plan} ({info.get('plan_message')}) → 이 자리에서 파지 시도 (실패하면 기존 재배치)")
        t = self.pose["tray"]
        self._start_pick(math.hypot(a[0] - t[0], a[1] - t[1]) if a and t else -1.0)

    # --- 따라가기 (Nav2) -------------------------------------------------------
    def _follow_set(self, leader, goal, fine=None):
        # fine: Arm 옆 일렬 정렬처럼 마지막을 cmd_vel 로 맞출지 (goal = (일렬 x, y, yaw, 대기점 x, y)). 복귀는 Nav2 만
        fine = (leader == "arm") if fine is None else fine
        self.follow = {"leader": leader, "goal": goal, "leader_done": False, "fine": fine and goal is not None and len(goal) == 5,
                       "phase": "nav", "t_fine": 0.0}
        self.nav_retry["tray" if leader == "arm" else "arm"] = 0
        if goal is not None:
            self.get_logger().info(f"  따라가기: {leader} 앞장 → {'tray' if leader == 'arm' else 'arm'} 목표 "
                                   f"({goal[0]:.3f}, {goal[1]:.3f}, {math.degrees(goal[2]):.0f}°)")

    def _follow_tick(self, now):
        f = self.follow
        if f["goal"] is None:
            return
        fol = "tray" if f["leader"] == "arm" else "arm"
        nav, a, t = self.navs[fol], self.pose["arm"], self.pose["tray"]
        if a is None or t is None:
            return
        gap = math.hypot(a[0] - t[0], a[1] - t[1])
        moving = not f["leader_done"]
        st = nav.poll()
        if f["fine"]:
            # 일렬 정렬: Arm 가는 동안·멀 때는 Nav2 로 대기점까지 → Arm 이 서고 가까우면 cmd_vel 로 마지막 정렬
            dock, g_nav = f["goal"][:3], (f["goal"][3], f["goal"][4], f["goal"][2])
            if f["phase"] == "done":
                return
            d_dock = math.hypot(dock[0] - t[0], dock[1] - t[1])
            at_stage = st == "succeeded" and nav.target is not None and math.hypot(nav.target[0] - g_nav[0], nav.target[1] - g_nav[1]) <= FOLLOW_RESEND_M
            if f["phase"] == "fine" or (not moving and (d_dock < DIRECT_DOCK_M or at_stage
                                                         or (st == "failed" and d_dock < FINE_FALLBACK_M))):
                if f["phase"] != "fine":
                    nav.cancel()                      # Nav2 와 cmd_vel 이 동시에 바퀴를 몰지 않게
                    f["phase"], f["t_fine"] = "fine", now
                    self.get_logger().info(f"  tray: cmd_vel 정렬 시작 (일렬 자리까지 {d_dock:.2f} m)")
                self._fine_dock(dock, now)
                return
            f = dict(f, goal=g_nav)                   # 아래 Nav2 따라가기 로직은 대기점을 목표로
        if nav.busy():
            if moving and gap < FOLLOW_MIN_GAP_M:
                nav.cancel(); self.get_logger().info(f"  {fol}: 앞장과 {gap:.2f} m (< {FOLLOW_MIN_GAP_M}) → 정지 대기")
            elif nav.target is not None and math.hypot(nav.target[0] - f["goal"][0], nav.target[1] - f["goal"][1]) > FOLLOW_RESEND_M:
                nav.send(*f["goal"])          # 목표 자리 바뀜 (Arm 실제 정차 위치 반영)
            return
        reached = st == "succeeded" and nav.target is not None and \
            math.hypot(nav.target[0] - f["goal"][0], nav.target[1] - f["goal"][1]) <= FOLLOW_RESEND_M
        if reached:
            return
        if st == "failed":
            if self.nav_retry[fol] >= NAV_RETRY_MAX:
                self._log(f"{fol}: Nav2 목표 실패 {NAV_RETRY_MAX}회 → 대기 (확인 필요)"); return
            if now - nav.t_status < NAV_RETRY_WAIT_S:
                return
            self.nav_retry[fol] += 1
            self.get_logger().warn(f"  {fol}: Nav2 실패 → 재시도 {self.nav_retry[fol]}/{NAV_RETRY_MAX}")
        if not moving or gap > FOLLOW_START_GAP_M:
            nav.send(*f["goal"])
        else:
            self._log(f"{fol}: 앞장과 {gap:.2f} m → {FOLLOW_START_GAP_M} m 벌어지면 출발")

    def _fine_dock(self, dock, now):
        """Arm 옆 일렬 자리로 cmd_vel 홀로노믹 이동 (4륜 조향: 옆으로도 감) → 방향 맞춤 (예전 tray_follower._dock 방식)."""
        t, a = self.pose["tray"], self.pose["arm"]
        ex, ey = dock[0] - t[0], dock[1] - t[1]
        dist, yerr = math.hypot(ex, ey), _wrap(dock[2] - t[2])
        cmd = Twist()
        if (dist < FINE_POS_TOL_M and abs(yerr) < FINE_YAW_TOL_RAD) or now - self.follow["t_fine"] > FINE_TIMEOUT_S:
            self.pub_tray.publish(cmd)
            self.follow["phase"] = "done"
            gap = math.hypot(a[0] - t[0], a[1] - t[1])
            msg = "시간 초과 → 이 자리 사용" if dist >= FINE_POS_TOL_M or abs(yerr) >= FINE_YAW_TOL_RAD else "완료"
            self.get_logger().info(f"  tray: cmd_vel 정렬 {msg} ({now - self.follow['t_fine']:.1f} s, 오차 {dist * 100:.1f} cm / "
                                   f"{math.degrees(yerr):.1f}°, Arm 간격 {gap:.3f} m)")
            return
        c, s = math.cos(t[2]), math.sin(t[2])
        gap = math.hypot(a[0] - t[0], a[1] - t[1])
        if gap < FINE_MIN_GAP_M and dist > FINE_POS_TOL_M:     # Arm 에 너무 붙음 → Arm 반대쪽으로 물러나 간격부터
            ux, uy = (t[0] - a[0]) / max(gap, 1e-6), (t[1] - a[1]) / max(gap, 1e-6)
            cmd.linear.x, cmd.linear.y = 0.08 * (c * ux + s * uy), 0.08 * (-s * ux + c * uy)
            self.pub_tray.publish(cmd); self._log("tray: Arm 너무 가까움 → 물러남"); return
        if dist >= FINE_POS_TOL_M:
            bx, by = c * ex + s * ey, -s * ex + c * ey          # 몸 기준 오차
            sp = max(FINE_V_MIN, min(FINE_V_MAX, 0.8 * dist))
            cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
            cmd.angular.z = max(-FINE_W_MAX, min(FINE_W_MAX, 0.8 * yerr))
        else:
            cmd.angular.z = max(-FINE_W_MAX, min(FINE_W_MAX, 1.2 * yerr))
        self.pub_tray.publish(cmd)
        self._log(f"tray: cmd_vel 정렬 중 (남은 {dist * 100:.1f} cm, {math.degrees(yerr):.1f}°)")

    def _dock_pose(self, arm_pose):
        """Arm 자세 (x, y, yaw) 옆 일렬 자리 (월드). Arm 앞·뒤·왼·오른쪽 중
        봉투 쪽·그 반대쪽(벽)은 빼고, 지도에서 차체가 들어가는 곳 중 지금 Tray 가 있는 쪽. Tray 방향은 회전 최소."""
        ax, ay, ayaw = arm_pose
        t = self.pose["tray"] or (*self.tray_sp[:2], math.radians(self.tray_sp[2]), 0.0)
        bag = self.targets.get(self.cur, {}).get("bag", {}).get("center") if self.cur is not None else None
        q = math.pi / 2
        bag_dir = math.atan2(bag[1] - ay, bag[0] - ax) if bag is not None else None
        tray_dir = math.atan2(t[1] - ay, t[0] - ax)
        cands = []
        for k in range(4):
            d = _wrap(ayaw + k * q)
            if bag_dir is not None and min(abs(_wrap(d - bag_dir)), abs(_wrap(d - bag_dir - math.pi))) < math.radians(45):
                continue
            gx, gy = ax + math.cos(d) * DOCK_GAP_M, ay + math.sin(d) * DOCK_GAP_M
            # Tray 방향 = Arm 쪽을 보거나 등진 '일렬' (재배치 데모·어제 미션에서 검증한 배치). 지금 방향에 가까운 쪽, 같으면 Arm 쪽 보기
            tyaw = min((_wrap(d + math.pi), _wrap(d)), key=lambda y_: abs(_wrap(y_ - t[2])) + (0.01 if y_ == _wrap(d) else 0.0))
            free = _footprint_free(self.grid, *world_to_map(gx, gy, math.degrees(tyaw), self.arm_sp))
            cands.append((not free, abs(_wrap(d - tray_dir)), gx, gy, tyaw))
        if not cands:
            return None
        cands.sort()
        if cands[0][0]:
            self.get_logger().warn("  일렬 자리 후보가 모두 지도상 벽/미확인 → 가장 가까운 쪽 사용")
        gx, gy, tyaw = cands[0][2], cands[0][3], cands[0][4]
        ux, uy = (gx - ax) / DOCK_GAP_M, (gy - ay) / DOCK_GAP_M
        sx, sy = gx + ux * STAGE_BACK_M, gy + uy * STAGE_BACK_M      # 대기점 (Arm 반대쪽으로 더 뒤)
        if not _footprint_free(self.grid, *world_to_map(sx, sy, math.degrees(tyaw), self.arm_sp)):
            sx, sy = gx, gy                                           # 대기점이 벽이면 일렬 자리 그대로
        return (gx, gy, tyaw, sx, sy)

    def _tick(self):
        now = self._now()
        for d in self.pending:
            self._add_call(d)
        self.pending = []
        st = self.state
        if st not in ("PICKING", "HALT", "DONE"):
            self._follow_tick(now)

        if st == "IDLE" and not self._nav2_ready(now):
            return

        if st == "IDLE" and self.elevator_only:
            if self.pose["arm"] and self.pose["tray"]:
                self.get_logger().info("엘리베이터만 시험 (--elevator-only)")
                self._start_elevator()
            return

        if st == "IDLE":
            if self.queue and all(n.ready() for n in self.navs.values()):
                self._start_next()
            elif self.queue:
                self._log("Nav2 액션 서버 대기 중 (/arm_robot, /tray_robot navigate_to_pose) — nav2_dual.launch.py 켜졌는지 확인")

        elif st == "DETECTING":
            self._detect_tick(now)

        elif st == "DRIVING":
            nav = self.navs["arm"]
            s_ = nav.poll()
            if s_ == "succeeded":
                self.still_since = None
                self._dock_follow_from_actual()
                self._set("DOCKING")
            elif s_ == "failed":
                if self.nav_retry["arm"] < NAV_RETRY_MAX:
                    if now - nav.t_status >= NAV_RETRY_WAIT_S:
                        self.nav_retry["arm"] += 1
                        self.get_logger().warn(f"Arm Nav2 실패 ({nav.why}) → 재시도 {self.nav_retry['arm']}/{NAV_RETRY_MAX}")
                        nav.send(*nav.target)
                else:
                    self._after_door(False, f"nav_{nav.why}")

        elif st == "DOCKING":
            a, t = self.pose["arm"], self.pose["tray"]
            if a and t:
                gap = math.hypot(a[0] - t[0], a[1] - t[1])
                if self.follow.get("fine"):
                    ok = self.follow["phase"] == "done" and t[3] < DOCK_STILL_V
                else:
                    ok = abs(gap - DOCK_GAP_M) < DOCK_GAP_TOL_M and t[3] < DOCK_STILL_V and not self.navs["tray"].busy()
                self.still_since = (self.still_since or now) if ok else None
                if self.still_since is not None and now - self.still_since >= DOCK_STILL_S:
                    self._docked(gap); return
            if now - self.t_state > DOCK_TIMEOUT_S:
                self.get_logger().error("Tray 정렬 시간 초과 → 그대로 다음 단계")
                self._docked(-1.0)

        elif st == "PICKING" and not SOCKET_CMD:
            if self._pick_fut.done():
                r = self._pick_fut.result()
                try:
                    res = json.loads(r.message)
                except ValueError:
                    res = {"success": r.success, "message": r.message}
                self._pick_done(res)
            elif now - self.t_state > PICK_TIMEOUT_S * 6:     # 어댑터가 자체 시간 초과(점군 1200 s)로 먼저 대답함. 이건 마지막 안전장치
                self._after_door(False, "pick_no_response")
            else:
                self._log(f"문{self.cur} 파지 중 ({SRV_PICK} 응답 대기)")

        elif st == "PICKING":
            if now - getattr(self, "_last_poll", 0.0) < PICK_POLL_S:
                return
            self._last_poll = now
            try:
                out = send_code("import builtins, json\nS = getattr(builtins, '_m13_state', None) or {}\n"
                                "print('@@' + json.dumps({'done': bool(S.get('done')), 'phase': S.get('phase'), "
                                "'result': S.get('result')}, default=str))\n", self.host, self.port, timeout=10)
                info = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"파지 상태 확인 실패 ({e})"); return
            if info["done"]:
                self._pick_done(info.get("result") or {})
            elif now - self.t_state > PICK_TIMEOUT_S:
                self._stop_pick()   # 팔이 움직이는 중에 로봇을 출발시키지 않게 먼저 파지 정지
                self._after_door(False, f"pick_timeout (phase {info.get('phase')})")
            else:
                self._log(f"문{self.cur} 파지 중: {info.get('phase')}")

        elif st == "REPOSITION":
            self._drive_reposition(now)

        elif st == "WAIT_CALL":
            if self.queue:
                self._start_next()
            elif now - self.t_state > QUEUE_IDLE_S:
                self._start_return("호출 끝")

        elif st == "RETURN":
            self._drive_return(now)

        elif st == "ELEVATOR":
            self._elev_tick(now)

    def _nav2_ready(self, now) -> bool:
        """두 로봇 Nav2 lifecycle(위치 추정·주행) 모두 활성 + 여유 시간 → True. 한 번 되면 계속 True"""
        if self.nav2_ok_t is not None:
            return now - self.nav2_ok_t >= NAV2_SETTLE_S
        for k, f in list(self.nav2_fut.items()):
            if f.done():
                self.nav2_active[k] = bool(f.result() and f.result().success)
                del self.nav2_fut[k]
        if all(self.nav2_active.values()):
            self.nav2_ok_t = now
            self.get_logger().info(f"Nav2 준비 완료 (두 로봇 위치 추정·주행 활성) → {NAV2_SETTLE_S:.0f} s 뒤 출동 가능")
            return False
        if now - self.nav2_t >= NAV2_CHECK_S:
            self.nav2_t = now
            wall_now = time.monotonic()
            for k, c in self.nav2_cli.items():
                if not self.nav2_active[k] and k not in self.nav2_fut and c.service_is_ready():
                    self.nav2_fut[k] = c.call_async(Trigger.Request())
            # 25초 이상 비활성 상태가 지속될 때만 자동 복구 (정상 autostart 진행 중 간섭 방지)
            # 일부 노드만 active인 상태에서 바로 STARTUP(0)을 보내면 'transition 1 from active' 오류가 나므로
            # 반드시 RESET(3) → 3초 대기 → STARTUP(0) 순서로 복구한다.
            if wall_now - self.nav2_wait_wall_t0 >= 25.0:
                for k, mgr in self.nav2_mgr_cli.items():
                    if self.nav2_active[k] or self.nav2_recover_n[k] >= 3 or not mgr.service_is_ready():
                        continue
                    step = self.nav2_recover_step[k]
                    if step == "idle" and (wall_now - self.nav2_recover_t[k]) >= 12.0:
                        self.nav2_recover_t[k] = wall_now
                        self.nav2_recover_step[k] = "reset_sent"
                        req = ManageLifecycleNodes.Request()
                        req.command = ManageLifecycleNodes.Request.RESET
                        mgr.call_async(req)
                        self.get_logger().warn(
                            f"[Nav2 자동복구] /{k[0]}_robot/{k[1]} RESET 전송 ({self.nav2_recover_n[k] + 1}/3)"
                        )
                    elif step == "reset_sent" and (wall_now - self.nav2_recover_t[k]) >= 3.0:
                        self.nav2_recover_t[k] = wall_now
                        self.nav2_recover_step[k] = "idle"
                        self.nav2_recover_n[k] += 1
                        req = ManageLifecycleNodes.Request()
                        req.command = ManageLifecycleNodes.Request.STARTUP
                        mgr.call_async(req)
                        self.get_logger().warn(
                            f"[Nav2 자동복구] /{k[0]}_robot/{k[1]} STARTUP 재요청 ({self.nav2_recover_n[k]}/3)"
                        )
            self._log(f"Nav2 준비 대기 — 활성 {sum(self.nav2_active.values())}/{len(self.nav2_active)}")
        return False

    def _pick_done(self, res):
        """파지 결과 처리 (ROS 응답 / 소켓 상태 공통). res = PickTrash 응답 확장안 dict"""
        if res.get("arm_not_stowed"):
            # 팔을 못 접은 채 멈춤 → 주행하면 팔이 부딪힘. 미션 정지, 사람 확인 필요
            self.get_logger().error(f"[ADMIN_ALERT] 문{self.cur}: 팔이 접히지 않은 채 정지 ({res.get('message')}) → 미션 정지, 확인 필요")
            self._set("HALT"); return
        sp = res.get("suggested_base_pose")
        if res.get("need_reposition") and sp and self.repos_n < MAX_REPOS:
            self.repos_n += 1
            # yaw_deg 가 오면 방향도 되돌림 (12-01: pick_guard 정지 시 팔이 차체를 돌려 놓았을 수 있음 → 처음 방향으로)
            #   예전 파지(classic) 재배치는 그대로 '회전 없이' (guard 응답에만 방향 복귀)
            self.repos_goal = (float(sp["x"]), float(sp["y"]),
                               math.radians(float(sp["yaw_deg"])) if (res.get("guard") or res.get("use_yaw")) and sp.get("yaw_deg") is not None
                               else None)    # use_yaw: vision_pick M4 제안은 봉투를 정면으로 보는 방향까지 맞춤 (12-02)
            a = self.pose["arm"]
            self.get_logger().warn(f"문{self.cur} 재배치 {self.repos_n}/{MAX_REPOS} ({res.get('reposition_reason')}): "
                                   f"Arm ({a[0]:.3f}, {a[1]:.3f}, {math.degrees(a[2]):.1f}°) → ({sp['x']:.3f}, {sp['y']:.3f}"
                                   + (", 회전 없이 이동)" if self.repos_goal[2] is None else f", {math.degrees(self.repos_goal[2]):.1f}° 방향 복귀)"))
            self._follow_set("arm", None)       # 옮기는 동안 Tray 는 그대로, 도착 후 새 일렬 자리로 (Nav2)
            self._set("REPOSITION"); return
        if res.get("need_reposition"):
            self.get_logger().error(f"문{self.cur} 재배치 {MAX_REPOS}회 넘음")
        gained = self.weight - self.w_before
        ok = gained > LOAD_OK_DELTA_KG
        msg = res.get("message", "")
        self.get_logger().info(f"문{self.cur} 파지 끝: 무게 {self.w_before:.2f} → {self.weight:.2f} kg ({'성공' if ok else '실패'}) {msg}")
        self._after_door(ok, msg)

    def _drive_reposition(self, now):
        a = self.pose["arm"]
        if a is None:
            return
        ex, ey = self.repos_goal[0] - a[0], self.repos_goal[1] - a[1]
        dist = math.hypot(ex, ey)
        gyaw = self.repos_goal[2] if len(self.repos_goal) > 2 else None
        yaw_ok = gyaw is None or abs(_wrap(gyaw - a[2])) < GOTO_END_YAW_TOL
        if (dist < REPOS_TOL_M and yaw_ok) or now - self.t_state > REPOS_TIMEOUT_S:
            self.pub_arm.publish(Twist())
            if dist >= REPOS_TOL_M:
                self.get_logger().warn(f"재배치 이동 시간 초과 (남은 {dist:.3f} m) → 이 자리에서 재파지")
            self.get_logger().info(f"재배치 도착 (오차 {dist * 100:.1f} cm) → Tray 다시 붙기 대기")
            self.still_since = None
            self._dock_follow_from_actual()
            self._set("DOCKING"); return
        c, s = math.cos(a[2]), math.sin(a[2])
        bx, by = c * ex + s * ey, -s * ex + c * ey        # 몸 기준 (차 방향은 안 바꿈)
        dir_body = math.atan2(by, bx)
        if dist >= REPOS_TOL_M and self._clear(dir_body, self.arm_scan) < REPOS_FRONT_STOP_M:
            self.pub_arm.publish(Twist()); self._log("재배치: 진행 방향 장애물 → 정지"); return
        if gyaw is not None:                              # 자리 + 방향 (홀로노믹, 이동 중 방향 보정)
            self._goto("arm", self.repos_goal[0], self.repos_goal[1], gyaw, True)
            return
        sp = max(0.03, min(REPOS_V, 0.8 * dist))
        cmd = Twist()
        cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
        self.pub_arm.publish(cmd)

    def _dock_follow_from_actual(self):
        """Arm 이 실제로 선 자세 기준으로 Tray 일렬 자리 다시 계산 (Nav2 오차·재배치 반영) → 앞장 도착 처리."""
        if self.pose["arm"] is not None:
            a = self.pose["arm"]
            self._follow_set("arm", self._dock_pose(a[:3]))
            self.follow["leader_done"] = True

    def _docked(self, gap):
        """도킹 끝: YOLO 모드 첫 도착이면 인식부터 (Tray 위치가 정해져야 투입 경로까지 계획 가능), 아니면 파지"""
        if self.detect_after_dock:
            self.detect_after_dock = False
            self._detect_fut, self._detect_t0 = None, self._now()
            self._set("DETECTING"); return
        self._start_pick(gap)

    def _start_pick(self, gap):
        # 파지·운반·투입 동안 Tray 고정 (바구니가 움직이면 봉투가 떨어짐)
        self.navs["tray"].cancel()
        self.follow["goal"] = None
        self.pub_tray.publish(Twist())
        self.w_before = self.weight
        door = DOOR_NAMES[self.cur]
        self.get_logger().info(f"문{self.cur} 싣기 시작 (Tray 간격 {gap:.3f} m, 투입 자리 {self.loaded})")
        if not SOCKET_CMD:                    # ICD pick_and_load (끝날 때 대답, 수 분)
            if not self.cli_pick.wait_for_service(timeout_sec=ROS_SRV_WAIT_S):
                self.get_logger().error(f"{SRV_PICK} 서비스가 안 보임 (isaac_sim_adapter.py 확인)")
                self._after_door(False, "pick_service_missing"); return
            req = PickTrash.Request(current_load_count=int(self.loaded))
            mx, my, mz = self.targets[self.cur].get("bag_map") or world_to_map(*self.targets[self.cur]["bag"]["center"][:2], 0.0, self.arm_sp)[:2] + (0.0,)
            req.target.header.frame_id = MAP_FRAME
            req.target.header.stamp = self.get_clock().now().to_msg()
            req.target.point.x, req.target.point.y, req.target.point.z = float(mx), float(my), float(mz)
            self._pick_fut = self.cli_pick.call_async(req)
            self.get_logger().info(f"  {SRV_PICK} 요청 (map {mx:.3f}, {my:.3f}, 적재 {self.loaded}개)")
            self._set("PICKING"); return
        fp = str(PICK_SCRIPT.resolve())
        code = (f"import builtins\nbuiltins._nav_pick_door = {door!r}\nbuiltins._nav_drop_slot = {self.loaded}\n"
                f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n")
        try:
            out = send_code(code, self.host, self.port)
        except OSError as e:
            self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._after_door(False, "isaac_socket"); return
        # 에러가 분명할 때만 실패. 답장이 비어도 Isaac 이 실행했을 수 있으므로 파지 상태를 확인하며 기다림 (로봇 출발 금지)
        if "Traceback" in out or out.startswith("error"):
            self.get_logger().error("싣기 시작 실패:\n" + out[-800:]); self._after_door(False, "pick_start_failed"); return
        if "[nav_pick] 접수됨" not in out:
            self.get_logger().warn(f"Isaac 답장 확인 안 됨 → 파지 상태를 보며 대기 (답장: {out[-200:]!r})")
        self._last_poll = self._now()
        self._set("PICKING")

    def _stop_pick(self):
        try:
            send_code("import builtins\nfor k in ('_pick_sub', '_nav_reset_sub', '_nav_reset_upd', '_look_sub'):\n"
                      "    s = getattr(builtins, k, None)\n    if s is not None: s.unsubscribe(); setattr(builtins, k, None)\n"
                      "print('@@stopped')\n", self.host, self.port, timeout=10)
            self.get_logger().warn("파지 시간 초과 → Isaac 파지 정지")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"파지 정지 실패 ({e})")

    def _after_door(self, ok, why):
        self.history.append({"door": self.cur, "ok": ok, "why": why, "kg": round(self.weight, 2)})
        if ok:
            self.loaded += 1
            self.door_picks += 1
        else:
            # 재배치 루프는 아직 이 흐름에 안 붙임 → 관리자 알림 문구만 (ICD 합의 후 토픽)
            self.get_logger().error(f"[ADMIN_ALERT] 문{self.cur} 수거 실패 ({why}) → 다음 문으로")
        full = self.full or self.weight >= FULL_KG
        # 12-02: 실었으면 같은 구역을 다시 봄 (봉투가 여러 개일 수 있음). 만재면 남았는지만 확인
        if ok and not SOCKET_CMD and self.cur is not None and (full or self.door_picks < MAX_BAGS_PER_VISIT):
            self.recheck = "full" if full else "more"
            self.repos_n = 0
            self.get_logger().info(f"문{self.cur}: {self.door_picks}개 실음 (적재 {self.weight:.2f} kg{', 만재' if full else ''}) → 구역 다시 인식")
            self._detect_fut, self._detect_t0 = None, self._now()
            self._set("DETECTING"); return
        if ok and self.door_picks >= MAX_BAGS_PER_VISIT:
            self.get_logger().warn(f"문{self.cur}: 한 번에 {MAX_BAGS_PER_VISIT}개 실음 → 팔 접고 다음 문으로 (남았으면 다시 호출)")
            self._stow_arm_before_move()
        self._leave_door()

    def _stow_arm_before_move(self):
        """재스캔 없이 문 출발 시 팔을 안전 홈 자세로 1회 복귀 (/echo_trash/stow_arm)."""
        try:
            cli = getattr(self, "_cli_stow", None)
            if cli is None:
                cli = self.create_client(Trigger, "/echo_trash/stow_arm")
                self._cli_stow = cli
            if cli.wait_for_service(timeout_sec=1.0):
                fut = cli.call_async(Trigger.Request())
                t0 = time.time()
                while not fut.done() and (time.time() - t0) < 15.0:
                    rclpy.spin_once(self, timeout_sec=0.05)
                if fut.done():
                    r = fut.result()
                    self.get_logger().info(f"[stow] 출발 전 홈 복귀: success={r.success} ({r.message})")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"[stow] 홈 복귀 요청 실패: {e}")

    def _leave_door(self):
        """이 문 끝 → 만재면 복귀·배출, 아니면 다음 문 / 호출 대기"""
        self.cur, self.recheck = None, None
        if self.full or self.weight >= FULL_KG:
            self._start_return(f"만재 {self.weight:.2f} kg (남은 큐 {self.queue} 는 배출 뒤)"); return
        if self.queue:
            self._start_next()
        else:
            self._set("WAIT_CALL")

    # --- 복귀: 둘 다 Nav2 로 정차 지점에 이동. 엘리베이터에 가까운 쪽이 앞장서고 뒤 로봇은 간격을 유지한다. ----
    def _start_return(self, why):
        self._cancel_nav()
        self.navs["tray"].cancel()
        if self._call_sim_trigger("/sim/tray/disable_interlock", timeout_s=3.0):
            self.get_logger().info("적재 인터록 끔 (ROS 서비스 /sim/tray/disable_interlock)")
        elif not self._is_ros_only():
            try:   # 만재 인터록이 Tray cmd_vel 을 막고 있으므로 복귀 동안 끔 (레거시 소켓 폴백)
                out = send_code("import omni.graph.core as og\n"
                                f"og.Controller.attribute({INTERLOCK_ATTR!r}).set(False)\n"
                                f"print('@@interlock', og.Controller.attribute({INTERLOCK_ATTR!r}).get())\n", self.host, self.port, timeout=10)
                self.get_logger().info("적재 인터록 끔: " + next((l for l in out.splitlines() if l.startswith("@@")), out[-200:]))
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f"인터록 끄기 실패 ({e}) → 만재면 Tray 가 안 움직일 수 있음")
        a, t = self.pose["arm"], self.pose["tray"]
        home = {"arm": (self.arm_return[0], self.arm_return[1], math.radians(self.arm_return[2])),
                "tray": (self.tray_sp[0], self.tray_sp[1], math.radians(self.tray_sp[2]))}
        lobby = ((self.arm_sp[0] + self.tray_sp[0]) / 2, (self.arm_sp[1] + self.tray_sp[1]) / 2)
        # 기본 Tray 앞장 (Tray 자리가 엘리베이터 안쪽). Arm 이 확실히 더 가까우면 Arm 앞장 (복도에서 추월 불가)
        leader = "tray"
        if a and t and math.hypot(a[0] - lobby[0], a[1] - lobby[1]) + 0.3 < math.hypot(t[0] - lobby[0], t[1] - lobby[1]):
            leader = "arm"
            self.get_logger().warn("복귀: Arm 이 엘리베이터에 더 가까움 → Arm 앞장 (Tray 는 Arm 이 도착한 뒤 안쪽 자리로)")
        fol = "tray" if leader == "arm" else "arm"
        self.ret_leader = leader
        self.nav_retry = {"arm": 0, "tray": 0}
        self.navs[leader].send(*home[leader])
        self._follow_set(leader, home[fol])
        self.get_logger().info(f"복귀 시작 ({why}) — {leader} 앞장, {fol} 따라옴 (둘 다 Nav2). 기록: {self.history}")
        self._set("RETURN")

    def _drive_return(self, now):
        ld = self.ret_leader
        nav = self.navs[ld]
        s_ = nav.poll()
        if s_ == "succeeded" and not self.follow["leader_done"]:
            self.follow["leader_done"] = True
            self.get_logger().info(f"복귀: {ld} 시작 자리 도착 → 따라오는 쪽 자유 주행")
        elif s_ == "failed" and not self.follow["leader_done"]:
            if self.nav_retry[ld] >= NAV_RETRY_MAX:
                self.get_logger().error(f"[ADMIN_ALERT] 복귀: {ld} Nav2 실패 {NAV_RETRY_MAX}회 → 정지, 확인 필요")
                self._set("HALT"); return
            if now - nav.t_status >= NAV_RETRY_WAIT_S:
                self.nav_retry[ld] += 1
                nav.send(*nav.target)
        fol = self.navs["tray" if ld == "arm" else "arm"]
        if self.follow["leader_done"] and fol.poll() == "succeeded" and not fol.busy():
            if self.use_elevator:
                self.get_logger().info(f"시작 위치 도착 (둘 다) → 엘리베이터로 B1 배출. 적재 {self.weight:.2f} kg, 기록 {self.history}")
                self._start_elevator()
            else:
                self.get_logger().info(f"시작 위치 도착 (둘 다) → 미션 끝. 적재 {self.weight:.2f} kg, 기록 {self.history}")
                self._trip_done()
        else:
            self._log(f"복귀 중: 앞장 {ld} {nav.status}, 따라옴 {fol.name} {fol.status}")

    def _trip_done(self):
        """한 바퀴 끝. --wait-calls 면 바구니 비운 상태로 다음 호출 대기 (모아 둔 호출이 있으면 바로 출동), 아니면 종료"""
        if not WAIT_CALLS and not (self.queue or self.deferred):
            self._set("DONE"); return
        # 12-02: 만재로 배출하러 갔던 경우 남은 큐·배출 중 호출을 이어서 처리 (--wait-calls 가 아니어도)
        self.loaded, self.cur, self.elevator_only = 0, None, False
        self.queue = sorted(set(self.queue + self.deferred), reverse=True)
        self.deferred = []
        self.get_logger().info(f"한 바퀴 끝 (바구니 비움, 적재 {self.weight:.2f} kg) → " + (f"남은 호출 {self.queue} 출동" if self.queue else "호출 대기"))
        self._set("IDLE")

    def _is_ros_only(self) -> bool:
        """표준 ROS 2 백엔드(run_echo_trash_sim.py)가 활성화돼 TCP 8226 소켓을 쓰지 않아야 하는지 판별."""
        if os.environ.get("ECHO_BACKEND", "").strip().lower() == "ros2":
            return True
        cli = getattr(self, "_cli_sim_release", None)
        if cli is None:
            cli = self.create_client(Trigger, "/sim/elevator/release")
            self._cli_sim_release = cli
        return cli.service_is_ready()

    def _call_sim_trigger(self, srv_name: str, timeout_s: float = 15.0) -> bool:
        """표준 시뮬레이션 Trigger 서비스 호출 (성공 시 True, 미존재/실패 시 False)."""
        clients = getattr(self, "_sim_trigger_clis", None)
        if clients is None:
            clients = {}
            self._sim_trigger_clis = clients
        cli = clients.get(srv_name)
        if cli is None:
            cli = self.create_client(Trigger, srv_name)
            clients[srv_name] = cli
        if not cli.wait_for_service(timeout_sec=min(1.5, timeout_s)):
            return False
        fut = cli.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and (time.time() - t0) < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not fut.done():
            return False
        res = fut.result()
        return bool(res.success)

    # --- 엘리베이터 → B1 배출 → 2층 (12-01) ------------------------------------------
    def _start_elevator(self):
        """순서표: ('isaac', 코드) / ('elev', 층) 문 열림 대기 / ('drive', 로봇, [(x, y, yaw_deg) ...]) / ('wait', s) / ('amcl',)"""
        self.follow = {"leader": "arm", "goal": None, "leader_done": True, "fine": False, "phase": "nav", "t_fine": 0.0}
        for nv in self.navs.values():
            nv.cancel()
        a2, t2 = self.arm_sp, self.tray_sp                       # 2층 시작 자리 (엘리베이터 앞, yaw 180)
        # 단독 엘리베이터 시험은 시작 자리에서, 수거 미션은 간격을 띄운 복귀 자리에서 출발한다.
        arm_approach_y = a2[1] if self.elevator_only else self.arm_return[1]
        fp = str(ELEV_SCRIPT.resolve())
        ros_only = self._is_ros_only()
        self.eseq = [
            *([] if ros_only else [
                ("isaac", f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n"),
            ]),
            # 12-02: 복귀는 Nav2 도착 허용 오차로 끝나 Tray 가 6° 틀어져 섬 → 뒤 모서리가 Arm 버튼 앞 옆걸음 줄에 튀어나와
            #   Arm 이 0.30 m 남기고 걸려 시간 초과 (여유 몇 cm). → 버튼 가기 전에 Tray 를 시작 자리에 cmd_vel 정렬 (2 cm / 2°)
            ("drive", "tray", [(t2[0], t2[1], t2[2])]),
            # Arm 이 2층 호출 버튼 앞으로 → 팔로 누름 → 물러남 (엘리베이터는 버튼 눌림을 보고 로봇 전용으로 올라옴)
            ("drive", "arm", [(ARM_HALL_X, arm_approach_y, 180.0), (ARM_HALL_X, ARM_HALL_Y, 180.0)]),
            ("press", "hall_upper"),
            ("drive", "arm", [(ARM_HALL_X, a2[1], 180.0)]),
            # 승강장 호출: 카가 이미 2층에 있으면 버튼 누르는 동안 문이 열려 버림 → '닫힘 먼저' 없이 열림만 봄 (12-01)
            ("elev", "upper", False),
            # 탑승: Tray(안쪽 자리) 먼저 → Arm. 차 방향 180 그대로 옆으로 들어감 (4륜 조향, 차체 0.80 m 가 문 0.90 m 폭 방향)
            ("drive", "tray", [(ELEV_X, t2[1], 180.0), (ELEV_X, TRAY_IN_CAR_Y, 180.0)]),
            ("arm_pose", True),   # 2층 탑승 전 팔을 수직으로 세움
            ("drive", "arm", [(ELEV_X, a2[1], 180.0), (ELEV_X, ARM_IN_CAR_Y, 180.0), (ARM_PRESS_X, ARM_IN_CAR_Y, 180.0)]),
            ("press", "car"),                                  # 카 안 '내려가는' 버튼 → 문 닫히고 B1 로
            ("elev", "lower", True),                           # 카 안 버튼 직후엔 문이 아직 열림 → 닫힘을 본 뒤 다시 열림 = 도착
            # 하차: 문 쪽(Arm) 먼저 → 쓰레기통 앞, 그다음 Tray 가 Arm 북쪽에
            ("arm_pose", True),   # B1 하차 전, 카 안 버튼 동작이 끝난 뒤 자세 재확인
            ("drive", "arm", [(ELEV_X, ARM_IN_CAR_Y, 180.0), (ELEV_X, CAR_EXIT_Y, 180.0), ARM_B1_FINAL if ARM_DUMP else ARM_B1_PARK]),
            ("arm_pose", False),  # 문을 완전히 지난 뒤 주행·배출 자세로 복귀
            ("drive", "tray", [(ELEV_X, CAR_EXIT_Y, 180.0), TRAY_B1_FINAL if ARM_DUMP else TRAY_B1_DUMP]),
            # 배출: Arm 팔로 바구니 봉투를 하나씩 쓰레기통에 (팀원 nov_30 ArmPickPlace). 봉투가 멀면 Tray 180° 회전 요청이 옴
            *([("isaac", "import builtins\nbuiltins._elev_robot.dump_basket_to_bin()\n"), ("wait", DUMP_WAIT_S)]
              if TELEPORT_DUMP else [("armdump",)] if ARM_DUMP else [("traydump",)] if DUMP_SOCKET else [("unload",)]),
            # 다시 탑승: Tray(안쪽) 먼저 → Arm
            ("drive", "tray", [(ELEV_X, CAR_EXIT_Y, 180.0), (ELEV_X, TRAY_IN_CAR_Y, 180.0)]),
            ("arm_pose", True),   # B1 재탑승 전 팔을 수직으로 세움
            ("drive", "arm", [(ELEV_X, CAR_EXIT_Y, 180.0), (ELEV_X, ARM_IN_CAR_Y, 180.0), (ARM_PRESS_X, ARM_IN_CAR_Y, 180.0)]),
            ("press", "car"),                                  # 카 안 버튼 → 문 닫히고 2층으로
            ("elev", "upper", True),
            # 2층 하차: 문 쪽(Arm) 먼저 → 시작 자리, 그다음 Tray
            ("arm_pose", True),   # 2층 하차 전 자세 재확인
            ("drive", "arm", [(ELEV_X, ARM_IN_CAR_Y, 180.0), (ELEV_X, a2[1], 180.0), (a2[0], a2[1], a2[2])]),
            ("arm_pose", False),  # 2층 주차가 끝나면 다음 수거를 할 주행 자세로 복귀
            ("drive", "tray", [(ELEV_X, t2[1], 180.0), (t2[0], t2[1], t2[2])]),
            ("elev_release",) if ros_only else ("isaac", "import builtins\nbuiltins._elev_robot.release()\n"),
            ("amcl",),
        ]
        self.ei, self.e_t0, self.e_wp = 0, self._now(), 0
        if RESUME_DUMP:      # 이미 B1 쓰레기통 앞에 있음 (엘리베이터 제어기도 붙어 있음) → 팔 투입부터 이어서
            self.ei = next(i for i, st in enumerate(self.eseq) if st[0] in ("armdump", "traydump", "unload", "wait"))
            if TELEPORT_DUMP:
                self.ei -= 1
            self.get_logger().info(f"--resume-dump: 엘리베이터 순서 {self.ei + 1}/{len(self.eseq)} (B1 배출) 부터 이어서")
        elif ELEV_FROM > 1:
            self.ei = min(ELEV_FROM, len(self.eseq)) - 1
            self.get_logger().info(f"--elev-from: 엘리베이터 순서 {self.ei + 1}/{len(self.eseq)} 부터 이어서")
        self._set("ELEVATOR")
        self._elev_announce()

    def _elev_announce(self):
        if self.ei < len(self.eseq):
            st = self.eseq[self.ei]
            # 12-01 버그: dict 안 f-string 은 전부 미리 계산됨 → 인자 없는 ("armdump",) 에서 st[1] IndexError 로 미션이 죽음
            arg = st[1] if len(st) > 1 else ""
            desc = {"isaac": "Isaac 명령", "elev": f"엘리베이터 {arg} 문 열림 대기" + ("" if ELEV_SOCKET else " (Arm 라이다로 판단)"), "wait": "대기", "amcl": "AMCL 위치 다시 잡기",
                    "press": f"Arm 팔로 버튼 누르기 ({arg})" + ("" if SOCKET_CMD else f" — ROS 액션 {ACT_PRESS}"),
                    "armdump": "Arm 팔로 바구니 봉투 → 쓰레기통 투입",
                    "traydump": "Tray 바구니 기울여 쓰레기통에 쏟기 (덤프, 소켓)",
                    "unload": f"Tray 덤프 배출 요청 (ROS 서비스 {SRV_UNLOAD_TRAY})"}.get(st[0], st[0])
            if st[0] == "arm_pose":
                desc = "Arm 팔 수직으로 세우기" if st[1] else "Arm 팔 주행 자세로 접기"
            elif st[0] == "drive":
                desc = f"{st[1]} cmd_vel → " + " → ".join(f"({x:.2f}, {y:.2f}, {yw:.0f}°)" for x, y, yw in st[2])
            elif st[0] == "isaac":
                desc += ": " + st[1].strip().splitlines()[-1][:60]
            self.get_logger().info(f"  [엘리베이터 {self.ei + 1}/{len(self.eseq)}] {desc}")

    def _elev_next(self):
        self.ei += 1
        self.e_t0, self.e_wp = self._now(), 0
        if self.ei >= len(self.eseq):
            self.get_logger().info(f"엘리베이터 → B1 배출 → 2층 시작 자리 완료 → 미션 끝. 기록 {self.history}")
            self._trip_done(); return
        self._elev_announce()

    def _elev_tick(self, now):
        step = self.eseq[self.ei]
        kind = step[0]
        if kind == "isaac":
            try:
                out = send_code(step[1] + "\nprint('@@ok')\n", self.host, self.port, timeout=30)
            except OSError as e:
                self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
            if "Traceback" in out or "@@ok" not in out:
                self.get_logger().error("엘리베이터 Isaac 명령 실패:\n" + out[-800:]); self._set("HALT"); return
            for line in out.splitlines():
                if line.startswith("[ElevRobot]"):
                    self.get_logger().info("    " + line)
            self._elev_next()
        elif kind == "elev" and not ELEV_SOCKET:
            self._door_tick(now, step[1], step[2] if len(step) > 2 else True)
        elif kind == "elev":
            if now - self._e_poll < ELEV_POLL_S:
                return
            self._e_poll = now
            try:
                out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_state', {})))\n", self.host, self.port, timeout=10)
                es = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self._log(f"엘리베이터 상태 확인 실패 ({e})"); return
            if es.get("phase") == "open" and es.get("floor") == step[1]:
                self.get_logger().info(f"    엘리베이터 {step[1]} 문 열림 (카 상대 높이 {es.get('car_z_rel')} m, 바닥 평면 {'켬' if es.get('plane_on') else '끔'})")
                self._elev_next()
            elif now - self.e_t0 > ELEV_TIMEOUT_S:
                self.get_logger().error(f"[ADMIN_ALERT] 엘리베이터 {step[1]} 도착 시간 초과 ({es}) → 정지"); self._set("HALT")
            else:
                self._log(f"엘리베이터: {es}")
        elif kind == "wait":
            if now - self.e_t0 >= step[1]:
                self._elev_next()
        elif kind == "unload":
            self._unload_tick(now)
        elif kind in ("armdump", "traydump"):
            self._armdump_tick(now, "tray_dump" if kind == "traydump" else "arm_dump")
        elif kind == "arm_pose":
            self._elev_arm_pose_tick(now, step[1])
        elif kind == "press" and not SOCKET_CMD:
            self._press_tick(now, step[1])
        elif kind == "press":
            if self.e_wp == 0:                       # 처음: 누르기 시작 명령
                try:
                    out = send_code(f"import builtins\nbuiltins._elev_robot.press({step[1]!r})\n"
                                    "import json\nprint('@@' + json.dumps(getattr(builtins, '_elev_press', {})))\n", self.host, self.port, timeout=30)
                except OSError as e:
                    self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
                for line in out.splitlines():
                    if line.startswith("[ElevRobot]"):
                        self.get_logger().info("    " + line)
                if "Traceback" in out:
                    self.get_logger().error("버튼 누르기 시작 실패:\n" + out[-800:]); self._set("HALT"); return
                self.e_wp = 1
                return
            if now - self._e_poll < ELEV_POLL_S:
                return
            self._e_poll = now
            try:
                out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_press', {})))\n", self.host, self.port, timeout=10)
                pr = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
            except Exception as e:  # noqa: BLE001
                self._log(f"버튼 상태 확인 실패 ({e})"); return
            if pr.get("phase") == "done":
                self.get_logger().info(f"    버튼 {step[1]} 누르기 끝 ({now - self.e_t0:.1f} s)")
                self._elev_next()
            elif pr.get("phase") == "failed":
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {step[1]} 누르기 실패: {pr.get('msg')} → 정지"); self._set("HALT")
            elif now - self.e_t0 > PRESS_TIMEOUT_S:
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {step[1]} 누르기 시간 초과 ({pr}) → 정지"); self._set("HALT")
        elif kind == "elev_release":
            ok = self._call_sim_trigger("/sim/elevator/release", timeout_s=10.0)
            self.get_logger().info(f"    엘리베이터 제어기 해제 (ROS): ok={ok}")
            self._elev_next()
        elif kind == "amcl":
            self._reset_amcl()
            self._elev_next()
        elif kind == "drive":
            who, wps = step[1], step[2]
            if now - self.e_t0 > GOTO_TIMEOUT_S:
                self._stop(who)
                self.get_logger().error(f"[ADMIN_ALERT] {who} cmd_vel 이동 시간 초과 (점 {self.e_wp + 1}/{len(wps)}) → 정지"); self._set("HALT"); return
            last = self.e_wp == len(wps) - 1
            x, y, yw = wps[self.e_wp]
            if self._goto(who, x, y, math.radians(yw), True):   # 모든 점에서 멈춰 정렬 (문 앞 x 오차 4 cm 허용하면 여유 5 cm 를 다 씀)
                if last:
                    p = self.pose[who]
                    self.get_logger().info(f"    {who} 도착 ({p[0]:.3f}, {p[1]:.3f}, {math.degrees(p[2]):.1f}°), {now - self.e_t0:.1f} s")
                    self._elev_next()
                else:
                    self.e_wp += 1

    def _elev_arm_pose_tick(self, now, upright):
        if self._is_ros_only():
            self._stop("arm")
            srv = "/sim/elevator/arm_upright" if upright else "/sim/elevator/arm_fold"
            ok = self._call_sim_trigger(srv, timeout_s=ARM_TRAVEL_POSE_TIMEOUT_S)
            if ok:
                self._elev_next()
            else:
                self.get_logger().error(f"[ADMIN_ALERT] 승하차 팔 자세 서비스 실패 ({srv}) → 정지")
                self._set("HALT")
            return
        starting = self.e_wp == 0
        if not starting and now - self._e_poll < ELEV_POLL_S:
            return
        self._e_poll = now
        code = "import builtins, json\n"
        if starting:
            self._stop("arm")
            code += f"builtins._elev_robot.set_arm_travel_pose({upright!r})\n"
        code += "print('@@' + json.dumps(builtins._elev_robot.presser.travel_pose_status()))"
        try:
            out = send_code(code, self.host, self.port, timeout=10)
            result = json.loads(next(line[2:] for line in out.splitlines() if line.startswith("@@")))
        except (OSError, StopIteration, ValueError) as exc:
            self.get_logger().error(f"[ADMIN_ALERT] 승하차 팔 자세 확인 실패 ({exc}) → 정지")
            self._set("HALT")
            return
        self.e_wp = 1
        if result.get("phase") == "done":
            self._elev_next()
        elif now - self.e_t0 > ARM_TRAVEL_POSE_TIMEOUT_S:
            self.get_logger().error("[ADMIN_ALERT] 승하차 팔 자세 도달 시간 초과 → 정지")
            self._set("HALT")

    def _press_tick(self, now, which):
        """ICD 액션 /echo_trash/press_button. e_wp: 0 = 서버 대기·목표 보냄, 1 = 수락 대기, 2 = 결과 대기"""
        if self.e_wp == 0:
            if not self.act_press.server_is_ready():
                if now - self.e_t0 > ROS_SRV_WAIT_S:
                    self.get_logger().error(f"[ADMIN_ALERT] {ACT_PRESS} 액션 서버가 안 보임 (isaac_sim_adapter.py 확인) → 정지")
                    self._set("HALT")
                else:
                    self._log(f"{ACT_PRESS} 액션 서버 대기 중")
                return
            self._press_goal_fut = self.act_press.send_goal_async(
                PressButton.Goal(button=which),
                feedback_callback=lambda fb: self.get_logger().info(f"    [버튼] {fb.feedback.phase}"))
            self.e_wp = 1
            return
        if self.e_wp == 1:
            if not self._press_goal_fut.done():
                return
            gh = self._press_goal_fut.result()
            if not gh.accepted:
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {which} 목표 거절 → 정지"); self._set("HALT"); return
            self._press_res_fut = gh.get_result_async()
            self.e_wp = 2
            return
        if not self._press_res_fut.done():
            if now - self.e_t0 > PRESS_TIMEOUT_S * 3:
                self.get_logger().error(f"[ADMIN_ALERT] 버튼 {which} 결과 응답 없음 → 정지"); self._set("HALT")
            return
        r = self._press_res_fut.result().result
        if r.success:
            self.get_logger().info(f"    버튼 {which}: {r.message} ({now - self.e_t0:.1f} s)")
            self._elev_next()
        else:
            self.get_logger().error(f"[ADMIN_ALERT] 버튼 {which} 누르기 실패: {r.message} → 정지"); self._set("HALT")

    def _door_open_ratio(self, who="arm"):
        """라이다 빔 중 승강장 문 구간을 향하는 것의 '뚫림' 비율 (0 = 닫힘, 1 = 열림). 판단 못 하면 (None, 빔 수)"""
        scan, p = self.arm_scan, self.pose[who]
        if scan is None or p is None:
            return None, 0
        x, y, yaw = p[0], p[1], p[2]
        n_hit = n_pass = 0
        for i, r in enumerate(scan.ranges):
            th = yaw + scan.angle_min + i * scan.angle_increment     # 빔 월드 방향 (라이다 축 = 차체 축)
            sy = math.sin(th)
            if abs(sy) < 1e-3:
                continue
            t = (DOOR_Y - y) / sy                                  # 문 면까지 빔 길이
            if t <= 0.0:
                continue
            hx = x + t * math.cos(th)
            if not DOOR_X0 <= hx <= DOOR_X1:
                continue
            # inf/nan = '모름' 으로 뺌: 라이다가 ±45°·±135° 에 10° 씩 항상 inf (차체 모서리 조향 기둥 가림, 12-01 확인)
            #   → 예전엔 inf 를 '뚫림' 으로 세서 닫힌 문이 57% 열림으로 나옴. 열린 문 너머엔 카 벽/방 벽이 있어 거리가 나옴
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            n_hit += 1
            if r > t + DOOR_PASS_M:
                n_pass += 1
        return (n_pass / n_hit if n_hit >= DOOR_MIN_BEAMS else None), n_hit

    def _door_tick(self, now, floor, need_closed=True):
        """엘리베이터 도착 대기 (라이다). 닫힘을 먼저 본 뒤 열림이 DOOR_OPEN_HOLD_S 유지되면 다음 단계.
        (카 안 버튼 직후엔 문이 아직 열려 있음 → '닫혔다가 다시 열림' 을 봐야 도착)
        need_closed=False: 승강장 호출 — 카가 이미 그 층이면 버튼 누르는 사이 문이 열려 닫힘을 영영 못 봄
          (12-01 시험: 문 99% 열림인데 '닫힘 봄=False' 로 대기 → Tray 출발 안 함) → 열림 1 s 유지만 봄"""
        if self.e_wp == 0:
            self._door_closed_seen, self._door_open_t = not need_closed, None
            self.e_wp = 1
        ratio, n = self._door_open_ratio()
        if ratio is None:
            self._log(f"문 판단 불가 (문 쪽 빔 {n}개)")
        elif ratio <= DOOR_CLOSED_RATIO:
            if not self._door_closed_seen:
                self.get_logger().info(f"    [라이다] 엘리베이터 문 닫힘 확인 (뚫림 {ratio:.0%}, 빔 {n}개) → {floor} 도착 기다림")
            self._door_closed_seen, self._door_open_t = True, None
        elif ratio >= DOOR_OPEN_RATIO and self._door_closed_seen:
            if self._door_open_t is None:
                self._door_open_t = now
            elif now - self._door_open_t >= DOOR_OPEN_HOLD_S:
                self.get_logger().info(f"    [라이다] 엘리베이터 {floor} 문 열림 (뚫림 {ratio:.0%}, 빔 {n}개, {now - self.e_t0:.1f} s)")
                self._elev_next()
                return
        else:
            self._door_open_t = None
        self._log(f"문 뚫림 {ratio if ratio is None else round(ratio, 2)} (빔 {n}개), 닫힘 봄={self._door_closed_seen}")
        if now - self.e_t0 > ELEV_TIMEOUT_S:
            self.get_logger().error(f"[ADMIN_ALERT] 엘리베이터 {floor} 문 열림을 라이다로 못 봄 (뚫림 {ratio}, 빔 {n}개) → 정지. "
                                    "예비: --elev-socket"); self._set("HALT")

    def _unload_tick(self, now):
        """ROS 서비스로 덤프 배출. e_wp: 0 = 서버 대기·요청, 1 = 응답 대기 (배출 끝나야 대답, 약 15 s)"""
        if self.e_wp == 0:
            if not self.cli_unload.service_is_ready():
                if now - self.e_t0 > UNLOAD_SRV_WAIT_S:
                    self.get_logger().error(f"[ADMIN_ALERT] {SRV_UNLOAD_TRAY} 서비스가 안 보임 (Isaac 쪽 elevator_robot ROS 서비스 확인, "
                                            "ROS_DOMAIN_ID/RMW 일치 확인) → 정지. 예비: --dump-socket")
                    self._set("HALT")
                else:
                    self._log(f"{SRV_UNLOAD_TRAY} 서비스 대기 중")
                return
            self._unload_fut = self.cli_unload.call_async(Trigger.Request())
            self.get_logger().info(f"    {SRV_UNLOAD_TRAY} 요청 보냄 → 배출 끝나면 응답")
            self.e_wp = 1
            return
        if not self._unload_fut.done():
            if now - self.e_t0 > DUMP_TIMEOUT_S:
                self.get_logger().error("[ADMIN_ALERT] 배출 응답 시간 초과 → 정지"); self._set("HALT")
            return
        r = self._unload_fut.result()
        try:
            info = json.loads(r.message)
        except ValueError:
            info = {"message": r.message}
        for line in info.get("log", []):
            self.get_logger().info("    [배출] " + line)
        self.get_logger().info(f"    배출 응답: success={r.success}, {info.get('ok')}/{info.get('n')} {info.get('results', info.get('message'))} "
                               f"({now - self.e_t0:.0f} s)")
        if not r.success and not DUMP_CONTINUE:
            self.get_logger().error("[ADMIN_ALERT] 배출 실패 → 쓰레기통 앞에서 정지 (확인 후 --resume-dump, 그냥 진행은 --dump-continue)")
            self._set("HALT"); return
        self._elev_next()

    def _armdump_tick(self, now, fn="arm_dump"):
        """e_wp: 0 = 시작 명령, 1 = 진행 감시, 2 = Tray 180° 회전 중"""
        if self.e_wp == 0:
            try:
                out = send_code(f"import builtins\nprint('@@n', builtins._elev_robot.{fn}())\n", self.host, self.port, timeout=60)
            except OSError as e:
                self.get_logger().error(f"Isaac 연결 실패 ({e})"); self._set("HALT"); return
            for line in out.splitlines():
                if "[ElevRobot]" in line or "[Nov30]" in line:
                    self.get_logger().info("    " + line.strip())
            if "Traceback" in out:
                self.get_logger().error("배출 시작 실패:\n" + out[-1200:]); self._set("HALT"); return
            self.e_wp, self._dump_log = 1, []
            return
        if self.e_wp == 2:                                   # Tray 제자리 180° 회전 (cmd_vel)
            gx, gy, gyaw = self._turn_goal
            if self._goto("tray", gx, gy, gyaw, True):
                self.get_logger().info(f"    Tray 180° 회전 완료 (방향 {math.degrees(self.pose['tray'][2]):.1f}°) → 팔 투입 이어서")
                send_code("import builtins\nbuiltins._elev_robot.dump_turn_done()\n", self.host, self.port, timeout=10)
                self.e_wp = 1
            return
        if now - self._e_poll < ELEV_POLL_S:
            return
        self._e_poll = now
        try:
            out = send_code("import builtins, json\nprint('@@' + json.dumps(getattr(builtins, '_elev_dump', {}), ensure_ascii=False))\n",
                            self.host, self.port, timeout=10)
            d = json.loads(next(l for l in out.splitlines() if l.startswith("@@"))[2:])
        except Exception as e:  # noqa: BLE001
            self._log(f"투입 상태 확인 실패 ({e})"); return
        for line in d.get("log", []):                         # 팀원 코드 진행 로그 (새 줄만)
            if line not in self._dump_log:
                self.get_logger().info("    [투입] " + line.strip())
        self._dump_log = d.get("log", [])
        ph = d.get("phase")
        if ph == "done":
            res = d.get("results", {})
            ok = sum(1 for v in res.values() if v == "투입 성공")
            self.get_logger().info(f"    배출 끝: {ok}/{d.get('n', 0)} 성공 {res} ({now - self.e_t0:.0f} s)")
            if ok < d.get("n", 0) and not DUMP_CONTINUE:
                # 12-01 사용자: 못 넣었는데 엘리베이터로 돌아가면 안 됨 → 쓰레기통 앞에서 멈춤 (고친 뒤 --resume-dump 로 이어서)
                self.get_logger().error(f"[ADMIN_ALERT] 못 넣은 봉투 {d.get('n', 0) - ok}개 → 쓰레기통 앞에서 정지 "
                                        "(확인 후 --resume-dump, 그냥 진행은 --dump-continue)")
                self._set("HALT"); return
            if ok < d.get("n", 0):
                self.get_logger().warn("[ADMIN_ALERT] 못 넣은 봉투 있음 → --dump-continue 라 계속")
            self._elev_next()
        elif ph == "failed":
            self.get_logger().error("[ADMIN_ALERT] 배출 시작 못 함 (위 [투입] 로그 확인) → 쓰레기통 앞에서 정지"); self._set("HALT")
        elif ph == "turn":
            p = self.pose["tray"]
            self._turn_goal = (p[0], p[1], _wrap(p[2] + math.pi))
            self.get_logger().info(f"    봉투가 팔에서 멀음 → Tray 제자리 180° 회전 ({math.degrees(p[2]):.0f}° → {math.degrees(self._turn_goal[2]):.0f}°)")
            self.e_wp = 2
        elif now - self.e_t0 > DUMP_TIMEOUT_S:
            self.get_logger().error(f"[ADMIN_ALERT] 배출 시간 초과 ({d.get('results')}) → 정지"); self._set("HALT")

    def _stop(self, who):
        (self.pub_arm if who == "arm" else self.pub_tray).publish(Twist())

    def _goto(self, who, gx, gy, gyaw, final) -> bool:
        """월드 목표로 cmd_vel 홀로노믹 이동 (가면서 방향도 맞춤). 도착하면 True (마지막 점이면 정지)"""
        p = self.pose[who]
        if p is None:
            return False
        ex, ey = gx - p[0], gy - p[1]
        dist, yerr = math.hypot(ex, ey), _wrap(gyaw - p[2])
        tol = GOTO_END_TOL_M if final else GOTO_WP_TOL_M
        if dist < tol and (not final or abs(yerr) < GOTO_END_YAW_TOL):
            if final:
                self._stop(who)
            return True
        c, s = math.cos(p[2]), math.sin(p[2])
        cmd = Twist()
        rot = self._goto_rot.get(who, False)
        if abs(yerr) > GOTO_ROT_ENTER or (dist < tol and abs(yerr) >= GOTO_END_YAW_TOL):
            rot = True
        elif abs(yerr) < GOTO_ROT_EXIT:
            rot = False
        self._goto_rot[who] = rot
        if rot:                                      # 제자리 회전만 (최소 속도: Ranger 는 0.05 rad/s 를 못 따라감)
            w = max(GOTO_W_MIN, min(GOTO_W_MAX, GOTO_K_YAW * abs(yerr)))
            cmd.angular.z = math.copysign(w, yerr)
            (self.pub_arm if who == "arm" else self.pub_tray).publish(cmd)
            self._log(f"{who} cmd_vel: 제자리 회전 {math.degrees(yerr):.1f}° (남은 {dist:.2f} m)")
            return False
        if dist >= tol:
            bx, by = c * ex + s * ey, -s * ex + c * ey
            sp = max(FINE_V_MIN, min(GOTO_V_MAX, 0.8 * dist if final else GOTO_V_MAX))
            cmd.linear.x, cmd.linear.y = sp * bx / dist, sp * by / dist
            cmd.angular.z = max(-GOTO_W_TRIM, min(GOTO_W_TRIM, GOTO_K_YAW * yerr))   # 가면서 방향 유지
        (self.pub_arm if who == "arm" else self.pub_tray).publish(cmd)
        self._log(f"{who} cmd_vel: 남은 {dist:.2f} m, {math.degrees(yerr):.1f}°")
        return False

    def _reset_amcl(self):
        """B1 에 다녀오면 AMCL 이 2층 지도 위치를 잃음 → 지금 위치(odom 기준 월드)를 map 좌표로 다시 알려줌"""
        for who in ("arm", "tray"):
            p = self.pose[who]
            if p is None:
                continue
            mx, my, myaw = world_to_map(p[0], p[1], math.degrees(p[2]), self.arm_sp)
            m = PoseWithCovarianceStamped()
            m.header.frame_id = MAP_FRAME
            m.header.stamp = self.get_clock().now().to_msg()
            m.pose.pose.position.x, m.pose.pose.position.y = mx, my
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
            m.pose.covariance[0] = m.pose.covariance[7] = 0.02
            m.pose.covariance[35] = 0.01
            self.pub_init[who].publish(m)
            self.get_logger().info(f"    {who} AMCL 위치 재설정 (map {mx:.3f}, {my:.3f}, {math.degrees(myaw):.1f}°)")

    def _clear(self, dir_body, scan):
        m, msg = math.inf, scan
        if msg is None:
            return m
        for i, r in enumerate(msg.ranges):
            if abs(_wrap(msg.angle_min + i * msg.angle_increment - dir_body)) <= math.radians(25) and msg.range_min < r < msg.range_max:
                m = min(m, r)
        return m

    def _log(self, s):
        if self._now() - self._last_log > 3.0:
            self._last_log = self._now()
            self.get_logger().info(s)


def main():
    doors = []
    if "--doors" in sys.argv:
        doors = [int(x) for x in sys.argv[sys.argv.index("--doors") + 1:] if x.isdigit()]
    # 12-02: ros2 launch 의 Ctrl+C(SIGINT) 때 rclpy 기본 처리는 연결부터 끊음 → 아래 '정지 명령(cmd_vel 0)' 발행이 실패했음.
    #   → rclpy 신호 처리 끄고 KeyboardInterrupt 로 받아, 정지 명령을 보낸 뒤 연결 종료
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    n = Mission(doors, use_elevator="--no-elevator" not in sys.argv, elevator_only="--elevator-only" in sys.argv or RESUME_DUMP or ELEV_FROM > 1)
    try:
        while rclpy.ok() and n.state != "DONE":
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        for nv in n.navs.values():
            nv.cancel()
        n.pub_tray.publish(Twist())
        n.pub_arm.publish(Twist())
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
