"""주행 모듈(navigation/) 복도 맵 궤적 + 편대 간격 시각화 도구.

기능:
  1. 기본(오프라인) 모드: navigation/maps/corridor.pgm + corridor.yaml 위에
     Arm AMR / Tray AMR 편대 주행 경로, 호수별 Pre-Stop 정차점, 편대 간격(1.0~1.3m 제어 밴드)
     시각화 PNG 및 JSON/MD 리포트를 docs/evidence/navigation/ 에 생성
  2. --record 모드: 실제 ROS 2 /arm_robot/odom, /tray_robot/odom 토픽을 녹화해 실궤적 CSV 저장 후 동일 플롯 생성
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

from echo_trash_navigation.coords import _arm_spawn, find_repo_root, world_to_map  # noqa: E402

REPO_ROOT = find_repo_root(Path(__file__).resolve())
MAP_YAML = REPO_ROOT / "src/echo_trash_navigation/maps/corridor.yaml"
TARGET_JSON = REPO_ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"


def _world_to_pixel(x: float, y: float, origin: List[float], res: float, img_h: int) -> Tuple[float, float]:
    px = (x - origin[0]) / res
    py = img_h - (y - origin[1]) / res
    return px, py


def _generate_nominal_corridor_trajectories() -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, float, float]]]:
    """실제 복도 맵(map 프레임, world_to_map 변환 적용) 기준 대표 L자 복도 경로 생성 (Mock 단위테스트용)."""
    sp = _arm_spawn()
    waypoints: List[Tuple[str, float, float]] = [("Start/Elev", 0.0, 0.0)]
    door_pts: List[Tuple[str, float, float]] = []
    if TARGET_JSON.is_file():
        try:
            data = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
            doors = data.get("doors", {})
            for k, label in (("Door_3_West", "Door 3"), ("Door_2_South", "Door 2"), ("Door_1_North", "Door 1")):
                if k in doors and "arm_goal_world" in doors[k]:
                    g = doors[k]["arm_goal_world"]
                    mx, my, _ = world_to_map(float(g["x"]), float(g["y"]), float(g.get("yaw_deg", 0.0)), sp)
                    door_pts.append((label, mx, my))
        except Exception:
            pass

    if len(door_pts) >= 2:
        # L자 복도 코너 경유점: Start(0,0) → 수직 복도 → 코너 → 수평 복도(Door 3→2→1)
        corner_y = door_pts[0][2]
        waypoints.append(("Corridor Corner", 0.0, corner_y))
        waypoints.extend(door_pts)
        waypoints.append(("Corridor Corner", 0.0, corner_y))
        waypoints.append(("Return/Elev", 0.0, 0.0))
    else:
        waypoints = [("Start/Elev", 0.0, 0.0), ("Door 3", -3.0, 0.0), ("Door 2", -5.0, 0.0)]

    arm_pts = []
    for i in range(len(waypoints) - 1):
        _, x0, y0 = waypoints[i]
        _, x1, y1 = waypoints[i + 1]
        seg_len = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.15))
        for s in np.linspace(0.0, 1.0, seg_len, endpoint=False):
            arm_pts.append([x0 + (x1 - x0) * s, y0 + (y1 - y0) * s])
    arm_pts.append([waypoints[-1][1], waypoints[-1][2]])
    arm = np.asarray(arm_pts, dtype=float)

    # Mock Tray AMR: 경로를 따라 약 1.15 m 뒤에서 편대 추종
    tray = np.zeros_like(arm)
    for i in range(len(arm)):
        j = max(0, i - 8)
        tray[i] = arm[j]
    # 라벨 표시용 주요 정차점만 반환
    key_pts = [("Start/Elev", 0.0, 0.0)] + door_pts
    return arm, tray, key_pts


def _record_live_odom(duration_s: float, out_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    """실제 E2E 주행 중 /arm_robot/amcl_pose, /tray_robot/amcl_pose (map 프레임) 녹화."""
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped

    rclpy.init()
    node = rclpy.create_node("nav_trajectory_recorder")
    latest = {"arm": None, "tray": None}
    node.create_subscription(
        PoseWithCovarianceStamped,
        "/arm_robot/amcl_pose",
        lambda m: latest.__setitem__("arm", (m.pose.pose.position.x, m.pose.pose.position.y)),
        10,
    )
    node.create_subscription(
        PoseWithCovarianceStamped,
        "/tray_robot/amcl_pose",
        lambda m: latest.__setitem__("tray", (m.pose.pose.position.x, m.pose.pose.position.y)),
        10,
    )
    rows = []
    t0 = time.time()
    try:
        while time.time() - t0 < duration_s:
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest["arm"] and latest["tray"]:
                rows.append((round(time.time() - t0, 2), *latest["arm"], *latest["tray"]))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not rows:
        raise RuntimeError("amcl_pose 토픽 수신 없음 (Nav2 실행 중인지 확인)")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "arm_x", "arm_y", "tray_x", "tray_y"])
        w.writerows(rows)
    arr = np.asarray(rows, dtype=float)
    return arr[:, 1:3], arr[:, 3:5]


def main() -> int:
    ap = argparse.ArgumentParser(description="주행 모듈 복도 맵 궤적 및 편대 간격 시각화")
    ap.add_argument("--out-dir", default="docs/evidence/navigation")
    ap.add_argument("--record-s", type=float, default=0.0, help=">0 이면 실제 ROS 2 odom 토픽 녹화")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = yaml.safe_load(MAP_YAML.read_text(encoding="utf-8"))
    pgm_path = MAP_YAML.parent / meta["image"]
    map_img = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise FileNotFoundError(f"Map image not found: {pgm_path}")
    res = float(meta["resolution"])
    origin = [float(v) for v in meta["origin"]]
    img_h, img_w = map_img.shape[:2]

    if args.record_s > 0:
        arm, tray = _record_live_odom(args.record_s, out_dir / "live_odom.csv")
        waypoints = [("Start", float(arm[0, 0]), float(arm[0, 1])), ("End", float(arm[-1, 0]), float(arm[-1, 1]))]
        source = "live_ros2_odom"
    else:
        arm, tray, waypoints = _generate_nominal_corridor_trajectories()
        source = "corridor_map_nominal"

    gaps = np.linalg.norm(arm - tray, axis=1)
    t_axis = np.linspace(0.0, len(gaps) * 0.5, len(gaps))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) 복도 맵 위 Arm + Tray 궤적 오버레이
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=150)
    ax.imshow(map_img, cmap="gray", origin="upper")
    arm_px = np.array([_world_to_pixel(x, y, origin, res, img_h) for x, y in arm])
    tray_px = np.array([_world_to_pixel(x, y, origin, res, img_h) for x, y in tray])
    ax.plot(arm_px[:, 0], arm_px[:, 1], color="#1E88E5", linewidth=2.4, label="Arm AMR Path")
    ax.plot(tray_px[:, 0], tray_px[:, 1], color="#43A047", linewidth=2.0, linestyle="--", label="Tray AMR Formation Path")
    for name, wx, wy in waypoints:
        px, py = _world_to_pixel(wx, wy, origin, res, img_h)
        ax.scatter([px], [py], s=55, c="#E53935", zorder=5)
        ax.text(px + 4, py - 5, name, fontsize=8.5, fontweight="bold", color="#B71C1C",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"})
    tag = "LIVE AMCL" if args.record_s > 0 else "MOCK NOMINAL"
    ax.set_title(f"Dual-AMR Corridor Navigation Trajectory [{tag}] ({pgm_path.name}, res={res}m/px)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Map X (px)")
    ax.set_ylabel("Map Y (px)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    traj_png = out_dir / "corridor_trajectory_overlay.png"
    fig.savefig(str(traj_png))
    plt.close(fig)

    # 2) 편대 간격 그래프
    fig, ax = plt.subplots(figsize=(9.5, 3.8), dpi=150)
    ax.plot(t_axis, gaps, color="#1565C0", linewidth=2.0, label="Arm-Tray Center Distance (m)")
    ax.axhspan(1.00, 1.30, color="#C8E6C9", alpha=0.45, label="Formation Control Band (1.00~1.30 m)")
    ax.axhline(0.85, color="#FB8C00", linestyle=":", linewidth=1.4, label="Docking Target Gap (0.85 m)")
    ax.set_title(f"Dual-AMR Formation Following Distance Profile [{tag}]", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Inter-Robot Distance (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    gap_png = out_dir / "formation_gap_profile.png"
    fig.savefig(str(gap_png))
    plt.close(fig)

    report = {
        "source": source,
        "map_yaml": str(MAP_YAML),
        "map_shape_px": [img_h, img_w],
        "resolution_m": res,
        "n_points": int(len(arm)),
        "gap_mean_m": round(float(np.mean(gaps)), 3),
        "gap_min_m": round(float(np.min(gaps)), 3),
        "gap_max_m": round(float(np.max(gaps)), 3),
        "artifacts": {"trajectory": str(traj_png), "formation_gap": str(gap_png)},
    }
    (out_dir / "navigation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Echo Trash — 주행 모듈(`navigation/`) 검증 및 궤적 리포트",
        "",
        f"- **데이터 소스**: `{source}`",
        f"- **복도 지도**: `{pgm_path.name}` (`{img_w}×{img_h} px`, 해상도 `{res} m/px`)",
        f"- **Arm–Tray 편대 간격**: 평균 `{report['gap_mean_m']} m` (최소 `{report['gap_min_m']} m`, 최대 `{report['gap_max_m']} m`)",
        "",
        "## 발표용 시각화 산출물",
        "- 복도 지도 위 Dual-AMR 궤적: `corridor_trajectory_overlay.png`",
        "- 편대 추종 간격 프로파일: `formation_gap_profile.png`",
    ]
    (out_dir / "navigation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[PASS] Navigation trajectory & formation viz saved -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
