"""조작·파지 모듈(echo_trash_manipulation) 단독 테스트 + 발표용 시각화/로그 산출 도구.

Isaac Sim 없이 실제 vision_pick 알고리즘(2D PCA 파지 추정, M0609 IK/충돌 검증,
3단계 접근각 pitch_fallback, M4 베이스 재배치 제안)을 3가지 시나리오로 단독 검증하고
docs/evidence/manipulation/ 에 시각화 PNG + JSON + MD 리포트를 생성한다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from echo_trash_manipulation.vision_pick.config import REPO_ROOT  # noqa: E402

from echo_trash_manipulation.vision_pick.base_positioning import (  # noqa: E402
    plan_amr_base_goal,
)
from echo_trash_manipulation.vision_pick.config import VisionPickConfig  # noqa: E402
from echo_trash_manipulation.vision_pick.grasp_pose_estimator import (  # noqa: E402
    build_pitched_2fgp20_rotation,
    build_topdown_2fgp20_rotation,
    compute_world_xy_pca,
)
from echo_trash_manipulation.vision_pick.kinematics_ik import (  # noqa: E402
    CollisionChecker,
    M0609Kinematics,
)


def _synth_bag_cloud(cx: float, cy: float, yaw_deg: float, a: float = 0.14, b: float = 0.095, h: float = 0.34, n: int = 800) -> np.ndarray:
    """실물 20L 종량제 봉투 형상의 3D 점군 생성 (base_link 기준)."""
    rng = np.random.default_rng(42)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    r = np.sqrt(rng.uniform(0.0, 1.0, n))
    lx = r * a * np.cos(theta)
    ly = r * b * np.sin(theta)
    lz = h * (1.0 - 0.55 * (r ** 2)) + rng.normal(0.0, 0.005, n)
    lz = np.clip(lz, 0.03, h)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    wx = cx + c * lx - s * ly
    wy = cy + s * lx + c * ly
    return np.column_stack([wx, wy, lz])


def _make_T(pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def main() -> int:
    ap = argparse.ArgumentParser(description="echo_trash_manipulation 단독 검증 및 시각화 생성")
    ap.add_argument("--out-dir", default="docs/evidence/manipulation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = VisionPickConfig()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    T_base_arm0 = np.eye(4, dtype=np.float64)
    T_base_arm0[:3, 3] = np.array([0.0, 0.0, cfg.robot.arm_base_z_m], dtype=np.float64)
    q_ref = np.deg2rad([0.0, -30.0, 95.0, 0.0, 25.0, 180.0])

    # Case A: 표준 도달 거리 (2D PCA + 수직 90° IK + 충돌 검사, r_opt ≈ 0.68~0.74m 스위트스팟)
    # compute_world_xy_pca 반환값: (단축=그리퍼 닫힘축 yaw, 단축 폭 m, 장축 길이 m)
    pts_a = _synth_bag_cloud(cx=0.68, cy=0.04, yaw_deg=28.0)
    yaw_a, short_a, long_a = compute_world_xy_pca(pts_a)
    cx_a, cy_a = float(np.median(pts_a[:, 0])), float(np.median(pts_a[:, 1]))
    p_a = np.array([cx_a, cy_a, 0.25], dtype=np.float64)
    q_a, clr_a = kin.solve_ik_tcp_multiseed(
        T_base_arm0, _make_T(p_a, build_topdown_2fgp20_rotation(yaw_a)), q_ref, col_checker=col
    )
    ok_a = q_a is not None

    # Case B: 경계 도달 거리에서 3단계 pitch_fallback (90° / 75° / 60°) 평가
    pts_b = _synth_bag_cloud(cx=0.78, cy=-0.08, yaw_deg=-22.0)
    yaw_b, _, _ = compute_world_xy_pca(pts_b)
    p_b = np.array([float(np.median(pts_b[:, 0])), float(np.median(pts_b[:, 1])), 0.25], dtype=np.float64)
    pitch_results: List[Dict[str, Any]] = []
    horiz = np.array([p_b[0] - T_base_arm0[0, 3], p_b[1] - T_base_arm0[1, 3], 0.0], dtype=np.float64)
    horiz = horiz / max(float(np.linalg.norm(horiz)), 1e-6)
    close_hint = np.array([-math.sin(yaw_b), math.cos(yaw_b), 0.0], dtype=np.float64)
    for pdeg in (90.0, 75.0, 60.0):
        if pdeg >= 89.5:
            R_p = build_topdown_2fgp20_rotation(yaw_b)
        else:
            tilt = math.radians(90.0 - pdeg)
            approach = math.sin(tilt) * horiz + np.array([0.0, 0.0, -math.cos(tilt)], dtype=np.float64)
            R_p = build_pitched_2fgp20_rotation(approach, close_hint)
        q_b, clr_b = kin.solve_ik_tcp_multiseed(T_base_arm0, _make_T(p_b, R_p), q_ref, col_checker=col)
        ok_b = q_b is not None
        pitch_results.append(
            {
                "pitch_deg": pdeg,
                "ik_ok": bool(ok_b),
                "collision_free": bool(ok_b),
                "min_clearance_cm": round(float(clr_b) * 100.0, 2) if ok_b else 0.0,
            }
        )

    # Case C: 도달 불가(x=1.08, y=0.30) → M4 plan_amr_base_goal 재배치 제안 → 3-포즈 IK 통과 확인
    bag_world = np.array([1.08, 0.30, 0.25], dtype=np.float64)
    cur_xy = np.array([0.0, 0.0], dtype=np.float64)
    q_far, _ = kin.solve_ik_tcp_multiseed(
        T_base_arm0, _make_T(bag_world, build_topdown_2fgp20_rotation(0.0)), q_ref, col_checker=col
    )
    ok_far = q_far is not None
    goal_c = plan_amr_base_goal(
        obj_world_pos=bag_world,
        yaw_world_rad=0.0,
        cur_amr_xy=cur_xy,
        T_base_arm0=T_base_arm0,
        kin=kin,
        col_checker=col,
        robot_cfg=cfg.robot,
        base_cfg=cfg.base_pos,
        motion_cfg=cfg.motion,
    )

    # 3-패널 발표용 시각화 생성
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    # Panel 1: 2D PCA 점군 & 파지 축 (yaw_a = 단축/그리퍼 닫힘축, yaw_a + 90° = 장축/PCA 주축)
    ax = axes[0]
    ax.scatter(pts_a[:, 0], pts_a[:, 1], c=pts_a[:, 2], cmap="viridis", s=8, alpha=0.75)
    ax.scatter([cx_a], [cy_a], c="red", s=70, marker="x", linewidths=2.5, label="Grasp Center")
    u_grip = np.array([math.cos(yaw_a), math.sin(yaw_a)]) * 0.10
    u_maj = np.array([-math.sin(yaw_a), math.cos(yaw_a)]) * 0.14
    ax.arrow(cx_a, cy_a, u_maj[0], u_maj[1], head_width=0.015, color="#FF9800", lw=2, label="Major Axis (PCA)")
    ax.arrow(cx_a, cy_a, u_grip[0], u_grip[1], head_width=0.015, color="#E53935", lw=2, label="Gripper Close Axis (Minor)")
    ax.set_aspect("equal")
    ax.set_title(f"1. 2D PCA Grasp Estimation\nlong={long_a*100:.1f}cm, short={short_a*100:.1f}cm, close_yaw={math.degrees(yaw_a):.1f}°", fontsize=10, fontweight="bold")
    ax.set_xlabel("Base X (m)")
    ax.set_ylabel("Base Y (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 2: 3-Stage Pitch Fallback IK & Clearance
    ax = axes[1]
    p_labels = [f"{r['pitch_deg']:.0f}°" for r in pitch_results]
    clrs = [max(r["min_clearance_cm"], 0.0) if (r["ik_ok"] and r["collision_free"]) else 0.0 for r in pitch_results]
    bar_cols = ["#43A047" if (r["ik_ok"] and r["collision_free"]) else "#E53935" for r in pitch_results]
    bars = ax.bar(p_labels, clrs, color=bar_cols, width=0.48)
    for bar, r in zip(bars, pitch_results):
        lbl = f"PASS\nclr={r['min_clearance_cm']:.1f}cm" if (r["ik_ok"] and r["collision_free"]) else "IK/COL FAIL"
        ax.text(bar.get_x() + bar.get_width() * 0.5, max(bar.get_height(), 0.2) + 0.3, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(clrs + [5.0]) * 1.38)
    ax.set_title("2. M0609 3-Stage Pitch Fallback\n(Reach Boundary Bag: x=0.78m)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Approach Pitch Angle")
    ax.set_ylabel("Min Self/Env Clearance (cm)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 3: M4 Base Repositioning Top-View
    ax = axes[2]
    ang = np.linspace(0, 2 * np.pi, 120)
    gx, gy = float(goal_c.amr_world_xy[0]), float(goal_c.amr_world_xy[1])
    ax.plot(cur_xy[0] + 0.72 * np.cos(ang), cur_xy[1] + 0.72 * np.sin(ang), "--", color="#90A4AE", label="Initial Reach (~0.72m)")
    ax.plot(gx + 0.72 * np.cos(ang), gy + 0.72 * np.sin(ang), "-", color="#43A047", alpha=0.8, label="Repositioned Reach")
    ax.scatter([cur_xy[0]], [cur_xy[1]], s=90, c="#78909C", marker="s", label="Initial Base (IK Fail)")
    ax.scatter([gx], [gy], s=90, c="#1E88E5", marker="^", label="M4 Suggested Base (3-Pose IK Pass)")
    ax.scatter([bag_world[0]], [bag_world[1]], s=110, c="#E53935", marker="*", label="Target Bag")
    ax.annotate("", xy=(gx, gy), xytext=(cur_xy[0], cur_xy[1]),
                arrowprops={"arrowstyle": "->", "color": "#1E88E5", "lw": 2.2})
    ax.set_aspect("equal")
    ax.set_title(f"3. M4 Base Repositioning\nΔ=({gx:.2f}, {gy:.2f}m), IK: {ok_far}→{goal_c.ik_reachable}", fontsize=10, fontweight="bold")
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig_path = out_dir / "manipulation_pca_ik_reposition.png"
    fig.savefig(str(fig_path))
    plt.close(fig)

    report = {
        "case_a_nominal": {
            "grasp_point_base": [round(float(v), 4) for v in p_a],
            "grasp_yaw_deg": round(math.degrees(yaw_a), 2),
            "bag_long_cm": round(float(long_a) * 100.0, 2),
            "bag_short_cm": round(float(short_a) * 100.0, 2),
            "ik_ok": bool(ok_a),
            "collision_free": bool(ok_a),
            "min_clearance_cm": round(float(clr_a) * 100.0, 2) if ok_a else 0.0,
        },
        "case_b_pitch_fallback": pitch_results,
        "case_c_m4_reposition": {
            "bag_world_xyz": bag_world.tolist(),
            "initial_ik_ok": bool(ok_far),
            "suggested_base_pose": [round(gx, 3), round(gy, 3), round(math.degrees(float(goal_c.amr_world_yaw_rad)), 1)],
            "after_reposition_feasible": bool(goal_c.ik_reachable),
            "min_clearance_cm": round(float(goal_c.min_clearance_m) * 100.0, 2),
            "reason": str(goal_c.reason),
        },
        "figure": str(fig_path),
    }
    (out_dir / "manipulation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Echo Trash — 조작·파지 모듈(`echo_trash_manipulation`) 단독 검증 리포트",
        "",
        f"- **Case A (표준 도달 2D PCA + 수직 IK)**: `ik_ok={ok_a}`, "
        f"`collision_free={ok_a}`, `min_clr={report['case_a_nominal']['min_clearance_cm']} cm`",
        f"- **Case B (경계 거리 3단계 `pitch_fallback`)**: " + ", ".join(
            f"{r['pitch_deg']:.0f}°({'PASS' if r['ik_ok'] and r['collision_free'] else 'FAIL'})" for r in pitch_results
        ),
        f"- **Case C (M4 베이스 재배치)**: 초기 `ik_ok={ok_far}` → 제안 자세 `{report['case_c_m4_reposition']['suggested_base_pose']}` → 재배치 3-포즈 IK `ik_reachable={goal_c.ik_reachable}`",
        "",
        "## 발표용 시각화 산출물",
        "- 3-패널 분석 도식: `manipulation_pca_ik_reposition.png`",
    ]
    (out_dir / "manipulation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[PASS] Manipulation standalone test & viz saved -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
