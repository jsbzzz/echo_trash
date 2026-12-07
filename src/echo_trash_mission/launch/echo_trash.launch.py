"""Echo Trash 전체 시나리오 — ros2 launch 한 줄 (12-02 jhk, WORKLOG 64)

예전 `python3 run_full_scenario.py` (파이썬이 프로세스를 하나씩 켜고 끔) → ROS 표준 실행으로.
순서:
  ① scene_prepare.py (한 번 실행): Isaac 연결·도메인 확인, Nav2 중복 검사, 장면 준비(맵·로봇·봉투·Play), 손목 카메라 발행과 촬영 화면 설정
     → 실패(코드 ≠ 0)하면 launch 종료
  ② 성공하면 동시에:
     - Nav2 두 벌 (nav2_dual.launch.py, /arm_robot · /tray_robot)
     - isaac_sim_adapter : /echo_trash/detect_trash · pick_and_load (Service), press_button (Action)
     - mission_runner    : /echo_trash/call_room 호출 → 수거 → B1 배출 → 2층 (Nav2 활성 확인 뒤 출동)
     - (detect=yolo) yolo_view → /echo_trash/yolo/image_annotated + rqt_image_view 창   (시연 화면)
     - (ui=true) call_button_ui : 101/102/103호 호출 버튼 창
  미션이 끝나면(ui=false 일 때 한 바퀴 뒤) launch 전체 종료. Ctrl+C 로도 정리됨.

실행 (저장소 루트, ros_set && source install/setup.bash, ROS_DOMAIN_ID 는 Isaac 과 같게):
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py                       # 문 3 → 2 → 1 자동 (기본)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true              # 문 미리 안 정함 → 호출 버튼으로, 계속 대기
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py doors:="2 1"          # 문 순서
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py detect:=truth         # 봉투 위치 = 정답 (YOLO 끔)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py setup:=false          # 장면 다시 안 만들고 지금 상태(Play 중)에서
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py recording_views:=false  # 천장·AMR 추적 분할 화면 끄기
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py rviz:=combined        # RViz (한 창에 두 대)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py bag_offset:="3:0.12,0"   # 봉투를 점선 구역 가장자리로
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py bags:="3:3" bag_kg:=5   # 문 3 구역에 5 kg 봉투 3개 → 만재 → 배출 뒤 나머지 문 (WORKLOG 65)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py pick:=vision_pick doors:="2" elevator:=false   # Part 3 vision_pick 파지 (12-02 통합)
      vp_mode:=pitch_fallback|pitch_rescan|vertical_repos  vision_model:=v9|v6|v2  wrist_cam:=true(손목 카메라 화면)
인자: ui, detect(yolo|truth), pick(camera|pointcloud|classic|vision_pick), doors, setup, nav2_running, rviz, yolo_view, elevator, isaac_port, isaac_host,
      bags(문:개수;…), bag_kg(봉투 질량, 기본 2.5), bag_offset(문:dx,dy;…), bag_gap(2개 사이 틈 m), monitor(팔 부하 감시),
      recording_views(천장·AMR 추적 분할 화면), vp_mode·vision_model·wrist_cam (pick:=vision_pick 일 때)
⚠ 새 이름 /echo_trash/yolo/image_annotated, /arm_robot/wrist_camera/* 는 ICD 미기재 (팀장 합의 필요)
"""
import os
import sys
import time
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here, *here.parents):
        if (p / "models").is_dir() and (p / "assets").is_dir():
            return p
    return here.parents[2]


ROOT = _find_repo_root()
SIM_DIR = ROOT / "isaac_sim" / "nav2_test"
NAV_LAUNCH = Path(get_package_share_directory("echo_trash_navigation")) / "launch" / "nav2_dual.launch.py"
PY = sys.executable                                # ros2 launch 의 파이썬 (시스템 ROS, common_interfaces 보임)
YOLO_PY = os.environ.get("ECHO_YOLO_PY", str(Path.home() / "venvs/yolo/bin/python"))   # torch·ultralytics 있는 가상환경
YOLO_VIEW_TOPIC = "/echo_trash/yolo/image_annotated"
DEFAULT_DOORS = "3 2 1"
PICK_MODES = ("camera", "pointcloud", "classic", "vision_pick")
VP_MODES = ("pitch_fallback", "pitch_rescan", "vertical_repos")


def _true(v: str) -> bool:
    return v.strip().lower() in ("1", "true", "yes", "on")


def _build_missing():
    """공용 메시지(common_interfaces)를 못 찾으면 빌드 안 된 것 → 어댑터·인식 노드가 바로 죽으므로 먼저 알려 줌"""
    import importlib.util
    try:
        return importlib.util.find_spec("common_interfaces") is None
    except (ImportError, ValueError):
        return True


def _launch(context):
    g = lambda k: LaunchConfiguration(k).perform(context)   # noqa: E731
    if _build_missing():
        return [LogInfo(msg="[오류] 빌드가 안 돼 있거나 'source install/setup.bash' 를 안 했습니다 (common_interfaces 없음).\n"
                            "  처음이면 저장소 폴더에서: bash scripts/setup_deps.sh  (또는 colcon build --symlink-install)\n"
                            "  빌드했다면 이 터미널에서: source install/setup.bash  후 다시 실행"),
                EmitEvent(event=Shutdown())]
    ui, detect, pick = _true(g("ui")), g("detect").strip(), g("pick")
    vm = g("vision_model").strip()
    # detect + vision_model 통합: vision_model:=truth|gt 이면 정답 모드, 그 외 모델 지정 시 자동으로 비전 모드(yolo)
    if vm.lower() in ("truth", "gt"):
        detect = "truth"
        vm = "v9"
    elif vm and detect == "":
        detect = "yolo"
    if not detect:
        detect = "yolo"
    if not vm:
        vm = "prod"
    doors = g("doors").strip()
    if doors == "auto":
        doors = "" if ui else DEFAULT_DOORS                  # ui 면 버튼으로만 호출
    vp_mode = g("vp_mode").strip()
    if detect not in ("yolo", "truth") or pick not in PICK_MODES or vp_mode not in VP_MODES:
        return [LogInfo(msg=f"인자 오류: detect={detect} (yolo|truth), pick={pick} ({'|'.join(PICK_MODES)}), vp_mode={vp_mode} ({'|'.join(VP_MODES)})"),
                EmitEvent(event=Shutdown())]
    vc = g("vision_conf").strip()
    env = {"ECHO_DETECT": detect, "ECHO_PICK": pick, "ECHO_ISAAC_PORT": g("isaac_port"), "ECHO_ISAAC_HOST": g("isaac_host"),
           "ECHO_VP_MODE": vp_mode, "ECHO_VP_MODEL": vm, "ECHO_YOLO_WEIGHTS": vm,
           "ECHO_IK_MARKERS": "1" if _true(g("ik_markers")) else "0"}   # detect·yolo_view·vision_pick 모델 통일
    if vc:
        env["ECHO_VISION_CONF"] = vc
    if _true(g("save_frames")):
        env["ECHO_SAVE_LIVE_FRAMES"] = str(ROOT / "captures" / "live_scenario" / time.strftime("%Y%m%d_%H%M%S"))
    # 장면 설정 → scene_prepare 가 Isaac 쪽 os.environ 으로 넘김 (run_full_scenario.FORWARD_ENV)
    for arg, key in (("bags", "ECHO_BAG_COUNT"), ("bag_kg", "ECHO_BAG_KG"), ("bag_offset", "ECHO_BAG_OFFSET"), ("bag_gap", "ECHO_BAG_GAP")):
        if g(arg).strip():
            env[key] = g(arg).strip()

    backend = g("backend").strip().lower() or "legacy"
    env["ECHO_BACKEND"] = backend
    use_sim_time = _true(g("use_sim_time"))
    if backend not in ("ros2", "legacy"):
        return [LogInfo(msg=f"인자 오류: backend={backend} (ros2|legacy)"),
                EmitEvent(event=Shutdown())]

    prep = ExecuteProcess(
        name="scene_prepare", output="screen", cwd=str(ROOT), additional_env=env,
        cmd=[PY, str(SIM_DIR / "scene_prepare.py"), "--pick", pick, "--detect", detect]
        + ([] if _true(g("setup")) else ["--skip-setup"]) + (["--nav2-running"] if _true(g("nav2_running")) else [])
        + (["--wrist-cam-view"] if _true(g("wrist_cam")) else [])
        + ([] if _true(g("recording_views")) else ["--no-recording-views"]))

    mission_args = ["--detect", detect]
    if doors:
        mission_args += ["--doors", *doors.split()]
    if ui:
        mission_args.append("--wait-calls")
    if not _true(g("elevator")):
        mission_args.append("--no-elevator")
    mission = ExecuteProcess(name="mission_runner", output="screen", cwd=str(ROOT), additional_env=env,
                             cmd=[PY, str(ROOT / "src/echo_trash_mission/echo_trash_mission/mission_runner.py"), *mission_args])
    rest = []
    if not _true(g("nav2_running")):
        rest.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(NAV_LAUNCH)),
                                             launch_arguments={"rviz": g("rviz"), "log_level": g("nav2_log")}.items()))
    if backend == "ros2":
        rest.append(Node(
            package="echo_trash_manipulation",
            executable="manipulation_node",
            name="echo_trash_manipulation_node",
            output="screen",
            parameters=[{"use_sim_time": use_sim_time}],
        ))
    else:
        rest.append(ExecuteProcess(name="isaac_sim_adapter", output="screen", cwd=str(ROOT), additional_env=env,
                                   cmd=[PY, str(ROOT / "src/echo_trash_manipulation/echo_trash_manipulation/isaac_sim_adapter.py")]))
    rest.append(mission)
    if detect == "yolo":
        if Path(YOLO_PY).is_file():
            perc_script = ROOT / "src/echo_trash_perception/echo_trash_perception/nodes/perception_node.py"
            pub_dbg = "true" if _true(g("yolo_view")) else "false"
            perc_cmd = [
                YOLO_PY, str(perc_script), "--ros-args",
                "-p", f"use_sim_time:={'true' if use_sim_time else 'false'}",
                "-p", f"model:={env.get('ECHO_VP_MODEL', 'prod')}",
                "-p", f"conf_threshold:={float(env.get('ECHO_VISION_CONF', '0.70'))}",
                "-p", f"publish_debug_image:={pub_dbg}",
            ]
            if env.get("ECHO_SAVE_LIVE_FRAMES"):
                perc_cmd += ["-p", f"save_viz_dir:={env['ECHO_SAVE_LIVE_FRAMES']}"]
            rest.append(ExecuteProcess(name="perception_node", output="screen", cwd=str(ROOT), additional_env=env, cmd=perc_cmd))
            if _true(g("yolo_view")):
                rest.append(ExecuteProcess(name="rqt_image_view", output="log", cmd=["ros2", "run", "rqt_image_view", "rqt_image_view", YOLO_VIEW_TOPIC]))
        else:
            rest.append(LogInfo(msg=f"⚠ 인지 venv 파이썬 없음 ({YOLO_PY}) → 상주 인지 노드 생략 (ECHO_YOLO_PY 로 지정)"))
    if _true(g("monitor")):     # 팔 부하 감시 (읽기만): 5 s 마다 터미널 요약, 끝나면 logs/arm_load/<시각>.csv·png
        rest.append(ExecuteProcess(name="arm_load_monitor", output="screen", cwd=str(ROOT), additional_env=env,
                                   sigterm_timeout="15", cmd=[PY, str(SIM_DIR / "arm_load_monitor.py")]))
    if ui:
        rest.append(Node(package="echo_trash_ui", executable="call_button_ui", name="call_button_ui", output="log"))
    # 미션이 끝나면 전체 종료 (ui 면 계속 대기라 Ctrl+C 로 끝)
    rest.append(RegisterEventHandler(OnProcessExit(target_action=mission, on_exit=[
        LogInfo(msg="미션 끝 → 전체 종료"), EmitEvent(event=Shutdown(reason="mission_runner 종료"))])))

    if backend == "ros2":
        # Phase 3 표준 모드: TCP 8226 scene_prepare 없이 바로 ROS 2 노드들 기동
        return rest

    def _after_prep(event, _ctx):
        if event.returncode != 0:
            return [LogInfo(msg=f"장면 준비 실패 (코드 {event.returncode}) → 위 [전체 시나리오] 메시지 확인, 종료"),
                    EmitEvent(event=Shutdown(reason="scene_prepare 실패"))]
        return rest

    return [prep, RegisterEventHandler(OnProcessExit(target_action=prep, on_exit=_after_prep))]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="legacy", description="조작 백엔드: ros2(Phase 3 표준 ROS 2, 8226 없음) | legacy(기존 isaac_sim_adapter)"),
        DeclareLaunchArgument("use_sim_time", default_value="true", description="시뮬레이션 /clock 동기화 사용 여부"),
        DeclareLaunchArgument("ui", default_value="false", description="true = 호출 버튼 창, 문 미리 안 정함, 한 바퀴 뒤에도 호출 대기"),
        DeclareLaunchArgument("detect", default_value=os.environ.get("ECHO_DETECT", ""), description="(하위호환) 비워두면 vision_model 로 자동 결정 (vision_model:=truth|gt → 정답, 모델명 → 비전)"),
        DeclareLaunchArgument("pick", default_value=os.environ.get("ECHO_PICK", "vision_pick"), description="vision_pick(기본) | camera | pointcloud | classic"),
        DeclareLaunchArgument("vp_mode", default_value=os.environ.get("ECHO_VP_MODE", "pitch_fallback"),
                              description="vision_pick 접근: pitch_fallback(3단계 접근각) | pitch_rescan(경사 재스캔) | vertical_repos(수직만, 안 되면 재배치)"),
        DeclareLaunchArgument("vision_model", default_value=os.environ.get("ECHO_VP_MODEL", "prod"), description="통일 인식 모델: prod(기본) | v2_yolo26n | v2_yolo11n | v2_rfdetr_nano | truth(gt) | .pt/.pth 경로"),
        DeclareLaunchArgument("vision_conf", default_value=os.environ.get("ECHO_VISION_CONF", "0.70"), description="인식 신뢰도 임계값 (detect / yolo_view / vision_pick 공통)"),
        DeclareLaunchArgument("save_frames", default_value="false", description="true = 통합 테스트 중 손목 D455 원본/오버레이 실프레임을 captures/live_scenario/<시각>/ 에 자동 저장"),
        DeclareLaunchArgument("recording_views", default_value="true",
                              description="Isaac 한 창에 천장·AMR 추적 분할 화면 (wrist_cam:=true면 손목 뷰 우선)"),
        DeclareLaunchArgument("wrist_cam", default_value="false", description="true = Isaac 화면을 손목 D455 카메라 시점으로"),
        DeclareLaunchArgument("ik_markers", default_value=os.environ.get("ECHO_IK_MARKERS", "false"),
                              description="true = IK 목표점 디버그 마커(/World/IK_Targets) 표시 (false = 카메라 가림 방지)"),
        DeclareLaunchArgument("doors", default_value="auto", description='수거할 문 순서 (예 "3 2 1"). auto = ui 면 없음, 아니면 3 2 1'),
        DeclareLaunchArgument("setup", default_value="true", description="false = 장면 다시 안 만듦 (이미 Play 중)"),
        DeclareLaunchArgument("nav2_running", default_value="false", description="true = Nav2 를 따로 띄워 둠"),
        DeclareLaunchArgument("nav2_log", default_value="error", description="Nav2 로그 레벨: error(기본, 조용함) | warn | info | debug"),
        DeclareLaunchArgument("rviz", default_value="none", description="none | combined | arm | tray | both"),
        DeclareLaunchArgument("yolo_view", default_value="true", description="YOLO 시연 화면(rqt_image_view)"),
        DeclareLaunchArgument("elevator", default_value="true", description="false = B1 배출 없이 시작 자리에서 끝"),
        DeclareLaunchArgument("bags", default_value=os.environ.get("ECHO_BAG_COUNT", ""), description='구역별 봉투 개수 (예 "3:3" = 문 3 에 3개). 비우면 문마다 1개'),
        DeclareLaunchArgument("bag_kg", default_value=os.environ.get("ECHO_BAG_KG", ""), description="봉투 질량 kg (비우면 2.5, 20 L 기준 시험 = 5)"),
        DeclareLaunchArgument("bag_offset", default_value=os.environ.get("ECHO_BAG_OFFSET", ""), description='구역 중심에서 봉투 옮김 (예 "3:0.12,0")'),
        DeclareLaunchArgument("bag_gap", default_value=os.environ.get("ECHO_BAG_GAP", ""), description="구역에 봉투 2개일 때 사이 틈 m (비우면 0.05)"),
        DeclareLaunchArgument("monitor", default_value="false", description="true = 팔 부하 감시 (관절 오차·토크 %·쥐는 힘 → logs/arm_load)"),
        DeclareLaunchArgument("isaac_port", default_value=os.environ.get("ECHO_ISAAC_PORT", "8226"), description="Isaac 코드 소켓 포트"),
        DeclareLaunchArgument("isaac_host", default_value=os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1"),
                              description="Isaac 코드 소켓 주소 (기본 같은 PC. 다른 PC 는 docs/run_guide/10_REMOTE_AND_CONFIG.md 제약 확인)"),
        OpaqueFunction(function=_launch),
    ])
