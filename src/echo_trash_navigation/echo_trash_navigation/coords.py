"""Echo Trash 공용 좌표 변환 · 도킹 상수 · 시뮬레이션 접속 유틸.

기존 루트 `navigation/go_to_bag.py`에 혼재되어 있던 공용 좌표·상수 유틸을
순수 파이썬 모듈로 분리해 `echo_trash_mission`, `echo_trash_manipulation`,
`echo_trash_navigation` 및 오프라인 단위테스트에서 `rclpy` 없이도 재사용할 수 있게 합니다.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import socket
import sys
from pathlib import Path
from typing import Tuple


def find_repo_root(start: Path | None = None) -> Path:
    """저장소 최상위 루트(`echo_trash/`)를 symlink/일반 install 무관하게 탐색한다."""
    env_root = os.environ.get("ECHO_TRASH_ROOT", "").strip()
    if env_root:
        ep = Path(env_root).expanduser().resolve()
        if (ep / "assets").is_dir() and (ep / "src").is_dir():
            return ep
    here = (start or Path(__file__).resolve()).parent
    cwd = Path.cwd().resolve()
    for p in (here, *here.parents, cwd, *cwd.parents):
        if (p / "assets").is_dir() and (p / "src").is_dir():
            return p
    return here.parents[min(2, len(here.parents) - 1)]


ROOT = find_repo_root()
TARGET_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
NAV_ACTION = "navigate_to_pose"
MAP_FRAME = "map"
PICK_SCRIPT = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/nav_pick_bag.py"
ISAAC_HOST = os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1")
ISAAC_PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8226"))

DOCK_GAP_M, DOCK_GAP_TOL_M = 0.85, 0.08
DOCK_STILL_V, DOCK_STILL_S = 0.02, 2.0
DOCK_TIMEOUT_S = 120.0


def _spawn(rel: str) -> Tuple[float, float, float]:
    """로봇 설정 파일에서 `SPAWN_ELEVATOR` (x, y, yaw_deg) 월드 좌표를 읽는다."""
    mm_dir = str(ROOT / "assets/robot/mobile_manipulator")
    if mm_dir not in sys.path:
        sys.path.insert(0, mm_dir)
    fp = ROOT / rel
    spec = importlib.util.spec_from_file_location("_cfg_" + fp.stem, fp)
    m = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(m)
    return tuple(m.SPAWN_ELEVATOR)


def _arm_spawn() -> Tuple[float, float, float]:
    """Arm AMR의 엘리베이터 앞 기준 스폰 자세 `(x, y, yaw_deg)` 반환."""
    return _spawn("assets/robot/mobile_manipulator/mm_config.py")


def world_to_map(
    x: float, y: float, yaw_deg: float, spawn: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """월드 좌표 `(x, y, yaw_deg)` → Nav2 `map` 프레임 `(mx, my, myaw_rad)` 변환."""
    sx, sy, syaw = spawn
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    dx, dy = x - sx, y - sy
    return c * dx + s * dy, -s * dx + c * dy, math.radians(yaw_deg - syaw)


def map_to_world(
    mx: float, my: float, myaw_rad: float, spawn: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Nav2 `map` 프레임 `(mx, my, myaw_rad)` → 월드 좌표 `(x, y, yaw_deg)` 역변환."""
    sx, sy, syaw = spawn
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    wx = sx + c * mx - s * my
    wy = sy + s * mx + c * my
    wyaw_deg = syaw + math.degrees(myaw_rad)
    return wx, wy, wyaw_deg


def odom_xy_to_world(px: float, py: float, spawn: Tuple[float, float, float]) -> Tuple[float, float]:
    """Isaac 시작 자세 기준 로컬 오도메트리 `(px, py)` → 월드 `(wx, wy)` 변환."""
    sx, sy, syaw = spawn
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    return sx + c * px - s * py, sy + s * px + c * py


def _odom_world_xy(msg, sp: Tuple[float, float, float]) -> Tuple[float, float]:
    """ROS 2 `Odometry` 메시지의 위치를 월드 `(wx, wy)`로 변환."""
    return odom_xy_to_world(msg.pose.pose.position.x, msg.pose.pose.position.y, sp)


def send_to_isaac(script: Path, host: str, port: int) -> str:
    """Isaac VS Code 코드 소켓으로 스크립트 파일을 전송해 실행한다."""
    fp = str(script.resolve())
    code = f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n"
    with socket.create_connection((host, port), timeout=120) as sk:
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
