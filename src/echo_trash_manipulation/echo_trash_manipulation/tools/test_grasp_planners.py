"""3종 파지 플래너(vision_pick / depth_3d_pca / pointcloud_surface) 공통 인터페이스 단독 테스트."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from echo_trash_manipulation.vision_pick.config import REPO_ROOT  # noqa: E402

from echo_trash_manipulation.planners import GRASP_PLANNERS, create_grasp_planner  # noqa: E402
from echo_trash_manipulation.planners import depth_3d_pca as _d3p  # noqa: E402
from echo_trash_manipulation.planners.pointcloud_surface.closed_loop_grasp import (  # noqa: E402
    wrist_surface_grasp as _wsg,
)


def _draw_gripper_pads_3d(ax, gx: float, gy: float, gz: float, close_yaw_rad: float, width_m: float, approach_vec=None) -> None:
    """3D 플롯 위에 그리퍼 닫힘축(양쪽 손가락 패드)과 접근축을 직관적으로 표시."""
    ux, uy = math.cos(close_yaw_rad), math.sin(close_yaw_rad)
    half = max(0.06, 0.5 * width_m)
    p1 = np.array([gx - half * ux, gy - half * uy, gz])
    p2 = np.array([gx + half * ux, gy + half * uy, gz])
    # 두 손가락을 잇는 닫힘축 (양쪽 패드가 안쪽으로 오므라드는 선)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#E53935", lw=3.0, label="Gripper Close Axis (Finger-to-Finger)")
    # 양쪽 집게 손가락 패드 (수직 바)
    for pt, lbl in ((p1, "Finger Pads (Clamp)"), (p2, None)):
        ax.plot([pt[0], pt[0]], [pt[1], pt[1]], [pt[2] - 0.04, pt[2] + 0.04], color="#B71C1C", lw=5.0, label=lbl)
    ax.scatter([gx], [gy], [gz], c="#FFD600", edgecolors="black", s=95, marker="o", zorder=10, label="TCP Grasp Point")
    if approach_vec is not None:
        av = np.asarray(approach_vec, dtype=float)
        av = av / max(float(np.linalg.norm(av)), 1e-6)
        start = np.array([gx, gy, gz]) - 0.14 * av
        ax.quiver(start[0], start[1], start[2], 0.14 * av[0], 0.14 * av[1], 0.14 * av[2],
                  color="#1E88E5", linewidth=2.4, arrow_length_ratio=0.25, label="Approach Dir")


def _draw_obb_wireframe_3d(ax, T_housing: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str, lw: float = 1.4, label: str = None) -> None:
    """Housing 로컬 OBB(lo~hi)를 base_link 3D 와이어프레임으로 그림."""
    xs = [lo[0], hi[0]]
    ys = [lo[1], hi[1]]
    zs = [lo[2], hi[2]]
    corners_local = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
    corners = (corners_local @ T_housing[:3, :3].T) + T_housing[:3, 3]
    edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for idx, (i, j) in enumerate(edges):
        ax.plot([corners[i, 0], corners[j, 0]], [corners[i, 1], corners[j, 1]], [corners[i, 2], corners[j, 2]],
                color=color, lw=lw, label=label if idx == 0 else None)


def _save_planner_visuals(pts: np.ndarray, results: list, out_dir: Path) -> list[str]:
    """각 파지 플래너별 직관적 3D/극좌표 시각화 PNG 생성."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[str] = []
    res_map = {r["planner_name"]: r for r in results}

    # ------------------------------------------------------------------
    # 1) depth_3d_pca: 좌=3D 파지 자세 / 우=3D 접근 부채꼴 + 2-박스 OBB 충돌 필터
    # ------------------------------------------------------------------
    r3 = res_map["depth_3d_pca"]
    cands_3d, _ = _d3p.generate_grasp_candidates(pts)
    valid_3d, filt_info = _d3p.pre_ik_safety_filter(cands_3d)
    fig = plt.figure(figsize=(12.6, 5.2), dpi=150)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pts[:, 2], cmap="viridis", s=5, alpha=0.35)
    gx, gy, gz = r3["grasp_xyz_base"]
    yaw = math.radians(r3["closing_yaw_deg"])
    appr = valid_3d[0]["ax"] if valid_3d else np.array([0.0, 0.0, -1.0])
    _draw_gripper_pads_3d(ax1, gx, gy, gz, yaw, r3["width_m"], approach_vec=appr)
    ax1.set_title(f"depth_3d_pca — 3D Grasp Pose\nwidth={r3['width_m']*100:.1f}cm, close_yaw={r3['closing_yaw_deg']:.1f}°, z={gz:.3f}m", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.set_zlabel("Base Z (m)")
    ax1.view_init(elev=28, azim=-55)
    ax1.legend(fontsize=7.5, loc="upper left")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="#90A4AE", s=4, alpha=0.22)
    # 40개 후보의 접근 부채꼴 (tcp_pre → tcp_grasp)
    valid_ids = {id(c) for c in valid_3d}
    rej_drawn = False
    for c in cands_3d:
        if id(c) in valid_ids:
            continue
        p0, p1 = c["tcp_pre"], c["tcp_grasp"]
        ax2.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                 color="#E57373", lw=1.0, alpha=0.45,
                 label=f"Rejected Approaches ({len(cands_3d)-len(valid_3d)})" if not rej_drawn else None)
        rej_drawn = True
    for idx, c in enumerate(valid_3d):
        p0, p1 = c["tcp_pre"], c["tcp_grasp"]
        ax2.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                 color="#2E7D32", lw=3.2, label=f"Valid Approach ({len(valid_3d)}/{len(cands_3d)})" if idx == 0 else None)
        ax2.scatter([p1[0]], [p1[1]], [p1[2]], c="#00E676", edgecolors="black", s=95, marker="*", zorder=10)
        if idx == 0:
            _draw_obb_wireframe_3d(ax2, c["T_grasp"], _d3p.HOUSING_OBB_MIN, _d3p.HOUSING_OBB_MAX, "#1565C0", lw=1.6, label="Housing OBB")
            _draw_obb_wireframe_3d(ax2, c["T_grasp"], _d3p.FINGER_OBB_MIN, _d3p.FINGER_OBB_MAX, "#FF8F00", lw=1.6, label="Finger OBB")
    # 바닥 평면 (z=0) 격자 표시
    fx_g, fy_g = np.meshgrid(np.linspace(0.50, 0.85, 2), np.linspace(-0.12, 0.20, 2))
    ax2.plot_surface(fx_g, fy_g, np.zeros_like(fx_g), color="#CFD8DC", alpha=0.25)
    rej_summary = ", ".join(f"{k}={v}" for k, v in (filt_info or {}).items() if isinstance(v, int) and v > 0 and k != "passed")
    ax2.set_title(f"depth_3d_pca — 3D Approach Fan & Pre-IK OBB Filter\n{len(valid_3d)}/{len(cands_3d)} valid ({r3['elapsed_ms']}ms) | {rej_summary or 'collision filtered'}", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Base X (m)")
    ax2.set_ylabel("Base Y (m)")
    ax2.set_zlabel("Base Z (m)")
    ax2.view_init(elev=22, azim=-62)
    ax2.legend(fontsize=7.2, loc="upper left")
    fig.tight_layout()
    p3 = out_dir / "planner_depth_3d_pca.png"
    fig.savefig(str(p3))
    plt.close(fig)
    saved.append(str(p3))

    # ------------------------------------------------------------------
    # 2) pointcloud_surface (changro): 좌=3D 스코어 색상 다층 슬라이스 / 우=선택 단면 Polar 폭·스코어
    # ------------------------------------------------------------------
    rp = res_map["pointcloud_surface"]
    cands_pc, top_z, body_top = _wsg.analyze(pts)
    fig = plt.figure(figsize=(12.6, 5.2), dpi=150)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    gx, gy, gz = rp["grasp_xyz_base"]
    yaw = math.radians(rp["closing_yaw_deg"])
    # 각 높이 슬라이스별 최고 스코어를 점군에 색상 매핑
    best_by_z = {}
    for c in cands_pc:
        zk = round(c["z"], 3)
        if zk not in best_by_z or c["score"] > best_by_z[zk]:
            best_by_z[zk] = c["score"]
    pt_scores = np.array([
        best_by_z.get(min(best_by_z, key=lambda zk: abs(zk - z_val)), 0.0) if best_by_z else 0.0
        for z_val in pts[:, 2]
    ])
    sc3 = ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=pt_scores, cmap="plasma", s=7, alpha=0.55)
    in_slice = np.abs(pts[:, 2] - gz) <= 0.012
    ax1.scatter(pts[in_slice, 0], pts[in_slice, 1], pts[in_slice, 2], c="#00E676", s=22, alpha=0.95, label=f"Best Slice (z={gz:.2f}m)")
    _draw_gripper_pads_3d(ax1, gx, gy, gz, yaw, rp["width_m"], approach_vec=np.array([0.0, 0.0, -1.0]))
    fig.colorbar(sc3, ax=ax1, shrink=0.58, pad=0.06, label="Slice Best Score")
    ax1.set_title(f"pointcloud_surface — 3D Score-Colored Slices\nwidth={rp['width_m']*100:.1f}cm, close_yaw={rp['closing_yaw_deg']:.1f}°, z={gz:.2f}m", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Base X (m)")
    ax1.set_ylabel("Base Y (m)")
    ax1.set_zlabel("Base Z (m)")
    ax1.view_init(elev=28, azim=-55)
    ax1.legend(fontsize=7.2, loc="upper left")

    # 우측: 선택된 높이 단면(z=gz)의 각도별 측정 폭(cm) & 스코어 극좌표(Polar) 차트
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    slice_cands = sorted([c for c in cands_pc if abs(c["z"] - gz) < 1e-3], key=lambda c: c["theta"])
    if slice_cands:
        th_half = np.radians([c["theta"] for c in slice_cands])
        w_half = np.array([c["width"] * 100.0 for c in slice_cands])
        s_half = np.array([c["score"] for c in slice_cands])
        # 180° 대칭 확장해 360° 폐곡선으로 표현 (집게는 양방향 대칭)
        th_full = np.concatenate([th_half, th_half + np.pi, [th_half[0]]])
        w_full = np.concatenate([w_half, w_half, [w_half[0]]])
        s_full = np.concatenate([s_half, s_half])
        ax2.plot(th_full, w_full, color="#5C6BC0", lw=2.0, alpha=0.8, label="Measured Bag Width (cm)")
        ax2.fill(th_full, w_full, color="#9FA8DA", alpha=0.22)
        sc_p = ax2.scatter(np.concatenate([th_half, th_half + np.pi]), np.concatenate([w_half, w_half]),
                           c=s_full, cmap="plasma", s=55, zorder=5)
        fig.colorbar(sc_p, ax=ax2, shrink=0.72, pad=0.10, label="Grasp Score")
        # 그리퍼 최대 허용폭(W_MAX = 30cm) 기준원
        t_ref = np.linspace(0, 2 * np.pi, 180)
        ax2.plot(t_ref, np.full_like(t_ref, _wsg.W_MAX * 100.0), "--", color="#E53935", lw=1.3, label=f"Max Grip Width ({_wsg.W_MAX*100:.0f} cm)")
        # 최적 각도(135° ↔ 315°) 강조
        b0 = cands_pc[0]
        bt = math.radians(b0["theta"])
        bw = b0["width"] * 100.0
        ax2.plot([bt, bt + np.pi], [bw, bw], color="#00C853", lw=2.6, label=f"Best θ={b0['theta']:.0f}° ({bw:.1f}cm, score={b0['score']:.2f})")
        ax2.scatter([bt, bt + np.pi], [bw, bw], c="#00E676", edgecolors="black", s=110, marker="*", zorder=10)
    ax2.set_ylim(0, 34)
    ax2.set_title(f"Selected Slice (z={gz:.2f}m) — Angle vs Width Polar Profile\n(Narrowest & Best-Observed Direction, {rp['elapsed_ms']}ms)", fontsize=9.5, fontweight="bold", pad=18)
    ax2.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)
    fig.subplots_adjust(wspace=0.30, top=0.84, bottom=0.18)
    pp = out_dir / "planner_pointcloud_surface.png"
    fig.savefig(str(pp), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    saved.append(str(pp))

    return saved


def _synth_bag_surface(cx: float = 0.68, cy: float = 0.04, yaw_deg: float = 28.0) -> np.ndarray:
    """실물 20L 종량제 봉투 3D 표면 점군 생성 (base_link 기준)."""
    rng = np.random.default_rng(7)
    n_side, n_top = 900, 300
    a, b, h = 0.135, 0.095, 0.34
    th = rng.uniform(0.0, 2.0 * np.pi, n_side)
    z = rng.uniform(0.03, h * 0.92, n_side)
    scale = 1.0 - 0.35 * (z / h) ** 1.6
    lx = a * scale * np.cos(th) + rng.normal(0.0, 0.004, n_side)
    ly = b * scale * np.sin(th) + rng.normal(0.0, 0.004, n_side)

    th_t = rng.uniform(0.0, 2.0 * np.pi, n_top)
    r_t = np.sqrt(rng.uniform(0.0, 1.0, n_top))
    lx_t = r_t * a * 0.65 * np.cos(th_t)
    ly_t = r_t * b * 0.65 * np.sin(th_t)
    z_t = h - 0.04 * (r_t ** 2) + rng.normal(0.0, 0.004, n_top)

    lx_all = np.concatenate([lx, lx_t])
    ly_all = np.concatenate([ly, ly_t])
    z_all = np.concatenate([z, z_t])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    wx = cx + c * lx_all - s * ly_all
    wy = cy + s * lx_all + c * ly_all
    return np.column_stack([wx, wy, z_all])


def main() -> int:
    ap = argparse.ArgumentParser(description="3종 파지 플래너 공통 인터페이스 단독 검증")
    ap.add_argument("--out-dir", default="docs/evidence/manipulation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pts = _synth_bag_surface()
    results = []
    for name in GRASP_PLANNERS:
        planner = create_grasp_planner(name)
        res = planner.plan(pts)
        results.append(asdict(res))
        print(
            f"[{name}] ok={res.ok} | xyz={res.grasp_xyz_base} | yaw={res.closing_yaw_deg}° | "
            f"width={res.width_m*100:.1f}cm | valid={res.n_valid}/{res.n_candidates} | {res.elapsed_ms:.1f}ms"
        )

    saved_pngs = _save_planner_visuals(pts, results, out_dir)
    (out_dir / "grasp_planners_unit_report.json").write_text(
        json.dumps({"n_points": int(len(pts)), "results": results, "figures": saved_pngs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md = [
        "# Echo Trash — 3종 파지 플래너 공통 인터페이스 단독 검증 리포트",
        "",
        "| 플래너 | 성공 | 파지 중심 (base_link, m) | 닫힘 Yaw | 폭 (cm) | 유효/후보 | 연산 (ms) |",
        "| :--- | :-: | :--- | :-: | :-: | :-: | :-: |",
    ]
    for r in results:
        md.append(
            f"| `{r['planner_name']}` | `{r['ok']}` | `{r['grasp_xyz_base']}` | `{r['closing_yaw_deg']}°` | "
            f"`{r['width_m']*100:.1f}` | `{r['n_valid']}/{r['n_candidates']}` | `{r['elapsed_ms']}` |"
        )
    md += [
        "",
        "## 플래너별 시각화 산출물",
        "- `vision_pick`: `manipulation_pca_ik_reposition.png`",
        "- `depth_3d_pca`: `planner_depth_3d_pca.png`",
        "- `pointcloud_surface`: `planner_pointcloud_surface.png`",
    ]
    (out_dir / "grasp_planners_unit_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    assert all(r["ok"] for r in results), "One or more grasp planners failed!"
    print(f"[PASS] All {len(results)} grasp planners verified -> {out_dir / 'grasp_planners_unit_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
