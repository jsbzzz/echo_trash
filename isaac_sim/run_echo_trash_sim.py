#!/usr/bin/env python3
"""Echo Trash — Standalone / GUI Isaac Sim 표준 런처 (TCP 8226 코드 소켓 0%).

사용법 (Isaac Sim PC에서):
  ${ISAAC_PATH}/python.sh isaac_sim/run_echo_trash_sim.py                  # GUI 모드
  ${ISAAC_PATH}/python.sh isaac_sim/run_echo_trash_sim.py --headless       # Headless 모드
  ${ISAAC_PATH}/python.sh isaac_sim/run_echo_trash_sim.py --usd assets/... # 지정 USD 바로 로드

역할:
  1) SimulationApp 기동 및 isaacsim.ros2.bridge 활성화
  2) Echo Trash 씬(복도 + Arm AMR + Tray AMR + 봉투 + 손목 카메라 OmniGraph) 직접 로드
  3) IsaacRos2ArmBridge 연결 → 표준 ROS 2 토픽/서비스만으로 외부 조작·인지·주행 노드와 통신
     (TCP 8226 코드 소켓 불필요)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _strip_system_ros_paths(path_str: str) -> str:
    """시스템 ROS 2(Python 3.12) 경로를 제거해 Isaac Sim 내장 Python 3.11 rclpy와 충돌 방지."""
    parts = [p for p in path_str.split(":") if p]
    cleaned = [
        p for p in parts
        if not p.startswith("/opt/ros/") and "/install/" not in p and "python3.12" not in p
    ]
    return ":".join(cleaned)


def _ensure_ros2_bridge_env() -> None:
    """isaacsim.ros2.bridge 내장 Jazzy 환경 격리 (시스템 ROS Python 3.12 경로 제거 + 내장 lib 설정)."""
    isaac_root = Path(os.environ.get("ISAAC_PATH", str(Path.home() / "isaacsim"))).expanduser()
    bridge_lib = isaac_root / "exts/isaacsim.ros2.bridge/jazzy/lib"
    if not bridge_lib.is_dir():
        return

    if os.environ.get("_ECHO_ISAAC_ENV_READY") == "1":
        return

    env = os.environ.copy()
    env["_ECHO_ISAAC_ENV_READY"] = "1"
    env["ROS_DISTRO"] = "jazzy"
    env.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")

    clean_py = _strip_system_ros_paths(env.get("PYTHONPATH", ""))
    if clean_py:
        env["PYTHONPATH"] = clean_py
    else:
        env.pop("PYTHONPATH", None)

    clean_ld = _strip_system_ros_paths(env.get("LD_LIBRARY_PATH", ""))
    env["LD_LIBRARY_PATH"] = f"{bridge_lib}:{clean_ld}" if clean_ld else str(bridge_lib)
    for k in ("AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH"):
        env.pop(k, None)

    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Echo Trash Standalone Isaac Sim + Standard ROS 2 Bridge")
    ap.add_argument("--headless", action="store_true", help="GUI 없이 헤드리스 실행")
    ap.add_argument("--usd", default="", help="직접 열 USD 파일 경로 (비우면 기본 setup_scene 파이프라인 호출)")
    ap.add_argument("--pub-hz", type=float, default=50.0, help="JointState / 접촉력 발행 주파수 (Hz)")
    return ap.parse_args()


def _load_default_scene() -> None:
    """기존 씬 초기화 스크립트(setup_scene / nav_spawn_bag / wrist_cam_ros / elevator_robot)를 소켓 없이 인프로세스 실행."""
    candidates = [
        REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py",
        REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/nav_spawn_bag.py",
        REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py",
        REPO_ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/elevator_robot.py",
    ]
    for script in candidates:
        if script.is_file():
            print(f"[run_echo_trash_sim] 씬 스크립트 실행: {script.name}", flush=True)
            code = script.read_text(encoding="utf-8")
            exec(compile(code, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
        else:
            print(f"[run_echo_trash_sim] 경고: 스크립트 없음 ({script})", flush=True)


def main() -> int:
    _ensure_ros2_bridge_env()
    args = _parse_args()

    from isaacsim import SimulationApp  # Isaac Sim Python 환경 전용

    sim_app = SimulationApp({"headless": bool(args.headless)})
    bridge = None
    try:
        import omni.kit.app
        import omni.timeline
        import omni.usd

        # ROS 2 Bridge 익스텐션 활성화
        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        ext_mgr.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        sim_app.update()

        if args.usd:
            usd_path = str(Path(args.usd).expanduser().resolve())
            print(f"[run_echo_trash_sim] USD 로드: {usd_path}", flush=True)
            omni.usd.get_context().open_stage(usd_path)
            sim_app.update()
        else:
            _load_default_scene()

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(5):
            sim_app.update()

        from isaac_sim.ros2_arm_bridge import IsaacRos2ArmBridge

        def _reset_scene():
            timeline.stop()
            sim_app.update()
            if not args.usd:
                _load_default_scene()
            timeline.play()
            for _ in range(5):
                sim_app.update()
            bridge.bind_physics_views()
            return True, "scene reset complete"

        bridge = IsaacRos2ArmBridge(publish_hz=args.pub_hz, reset_callback=_reset_scene)
        bridge.bind_physics_views()
        print("[run_echo_trash_sim] 시뮬레이션 및 표준 ROS 2 브리지 가동 완료 (Ctrl+C 종료)", flush=True)

        import traceback

        while sim_app.is_running():
            sim_app.update()
            if timeline.is_playing():
                try:
                    bridge.step(dt=1.0 / 60.0)
                except Exception:  # noqa: BLE001
                    print("[run_echo_trash_sim] bridge.step 예외:\n" + traceback.format_exc(), flush=True)
    except KeyboardInterrupt:
        print("\n[run_echo_trash_sim] 사용자 종료 요청", flush=True)
    finally:
        if bridge is not None:
            bridge.shutdown()
        sim_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
