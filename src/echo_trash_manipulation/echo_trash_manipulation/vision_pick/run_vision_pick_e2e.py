#!/usr/bin/env python3
"""Phase 2 전체 통합 실행기 (M1~M6 Look-then-Move E2E + cmd_vel + DRY_RUN / 실파지).

실행 단계 (Algo 5):
1. SCAN_FLOOR     : OBSERVE_REFINE 정지 촬영 (마커 숨김) -> 대략적 봉투 위치 추정
2. APPROACH_AMR   : M4 도넛 반경 + 3-포즈 IK 사전검증 -> 필요 시 cmd_vel(ROS 2 또는 Isaac Sim 브리지)로 정차
3. OBSERVE_REFINE : 정지 확인 후 N=5 다중 프레임 중앙값 + 원형 평균으로 6-DoF 파지 좌표 확정(Lock) + 3D 마커 표시
4. PRE_GRASP      : M5 충돌 회피 계획 -> PRE_GRASP 이동 (--dry-run이면 여기서 정렬 검증 후 종료)
5. DESCEND        : 1.5cm 간격 수직 선형 보간 하강 + 5N 조기 접촉 감지 (Depth 재독출 금지!)
6. GRASP          : 85N 접촉력 피드백 닫기 + 폭/접촉력 기반 파지 성공/허공 판별
7. LIFT           : +0.30m 수직 상승 및 봉투 실제 인양 높이(dz_cm) 검증
8. SAFE_RETREAT   : 실패 시 즉시 수직 +0.15m 상승 -> HOME 복귀

실행 예:
    # 1단계: DRY_RUN=True (PRE_GRASP 정렬 및 3D 마커 확인)
    python3 src/part3_perception/vision_pick/run_vision_pick_e2e.py --host 10.10.0.2 --port 8226 --bag trashbag_02 --dry-run

    # 2단계: 실제 파지·인양 (DRY_RUN=False)
    python3 src/part3_perception/vision_pick/run_vision_pick_e2e.py --host 10.10.0.2 --port 8226 --bag trashbag_02
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from echo_trash_manipulation.vision_pick.config import REPO_ROOT, VisionPickConfig  # noqa: E402
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from echo_trash_manipulation.vision_pick.base_positioning import (  # noqa: E402
    compute_cmd_vel,
    plan_amr_base_goal,
)
from echo_trash_manipulation.vision_pick.experiment_logger import ExperimentLogger  # noqa: E402
from echo_trash_manipulation.vision_pick.grasp_pose_estimator import (  # noqa: E402
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
)
from echo_trash_manipulation.vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics  # noqa: E402
from echo_trash_manipulation.vision_pick.motion_controller import (  # noqa: E402
    evaluate_grasp_success,
    plan_pick_trajectory,
    plan_safe_retreat,
)
from echo_trash_manipulation.vision_pick.perception_yolo import YoloSegPerceptor  # noqa: E402
from echo_trash_manipulation.vision_pick.pick_state_machine import PickSessionResult, PickState  # noqa: E402
from echo_trash_manipulation.vision_pick.sensor_interface import SensorFrame, filter_valid_depth  # noqa: E402
from echo_trash_manipulation.vision_pick.tests.test_m1_sensor_isaac import sync_vision_pick_to_msi  # noqa: E402
from echo_trash_manipulation.vision_pick.tests.test_m2_m3_multibag import (  # noqa: E402
    BAGS,
    save_4panel_report,
    setup_base_scene,
    spawn_bag_and_observe,
)
from echo_trash_manipulation.vision_pick.transforms import invert_se3  # noqa: E402


def _sync_all_pkg(host: str, port: int) -> None:
    sync_vision_pick_to_msi(host, port)


def _capture_one_frame(host: str, port: int, cfg: VisionPickConfig) -> Tuple[SensorFrame, np.ndarray, np.ndarray, np.ndarray]:
    """마커 숨김 보장 후 정지 시점 SensorFrame + T_world_arm + q_now + bag_z 반환."""
    code = """
import builtins, sys, json, base64, zlib, numpy as np
from isaacsim.core.simulation_manager import SimulationManager
if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.debug_viz import hide_debug_markers
from vision_pick.transforms import physx_pose7_xyzw_to_mat

hide_debug_markers()
cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
lnks = list(v.shared_metatype.link_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_world_arm = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
q_now = np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[ai]
try:
    bv = sv.create_rigid_body_view("/World/test_bags/active_bag/body")
    bag_pos = bv.get_transforms().reshape(-1)[:3].astype(float)
except Exception:
    import omni.usd
    from pxr import UsdGeom
    _st = omni.usd.get_context().get_stage()
    _bc = UsdGeom.BBoxCache(0, ["default", "render"])
    _r = _bc.ComputeWorldBound(_st.GetPrimAtPath("/World/test_bags/active_bag/body")).ComputeAlignedRange()
    bag_pos = 0.5 * (np.array(_r.GetMin()) + np.array(_r.GetMax()))

frame = builtins._vp_sensor.capture(v)
payload = {
    "rgb_shape": list(frame.rgb_u8.shape),
    "K": frame.K.tolist(),
    "T_world_cam_opt": frame.T_world_cam_opt.tolist(),
    "T_base_cam_opt": frame.T_base_cam_opt.tolist(),
    "T_world_base": frame.T_world_base.tolist(),
    "T_world_arm": T_world_arm.tolist(),
    "q_now": q_now.tolist(),
    "bag_pos": bag_pos.tolist(),
    "timestamp_s": frame.timestamp_s,
    "rgb_b64": base64.b64encode(zlib.compress(frame.rgb_u8.tobytes(), 6)).decode("ascii"),
    "depth_b64": base64.b64encode(zlib.compress(frame.depth_m.tobytes(), 6)).decode("ascii"),
}
print("CAP_JSON:" + json.dumps(payload))
"""
    r = exec_remote(code, host=host, port=port, timeout=20.0)
    if r.get("traceback"):
        raise RuntimeError("\n".join(r["traceback"]))
    line = [l for l in r.get("output", "").splitlines() if l.startswith("CAP_JSON:")][-1]
    d = json.loads(line[len("CAP_JSON:"):])
    H, W, _ = d["rgb_shape"]
    rgb_u8 = np.frombuffer(zlib.decompress(base64.b64decode(d["rgb_b64"])), dtype=np.uint8).reshape(H, W, 3)
    depth_m = np.frombuffer(zlib.decompress(base64.b64decode(d["depth_b64"])), dtype=np.float32).reshape(H, W)
    _, valid_mask, valid_ratio = filter_valid_depth(depth_m, cfg.camera.min_depth_m, cfg.camera.max_depth_m)
    frame = SensorFrame(
        rgb_u8=rgb_u8, depth_m=depth_m, valid_mask=valid_mask, valid_ratio=valid_ratio,
        K=np.array(d["K"], dtype=np.float64),
        T_world_cam_opt=np.array(d["T_world_cam_opt"], dtype=np.float64),
        T_base_cam_opt=np.array(d["T_base_cam_opt"], dtype=np.float64),
        T_world_base=np.array(d["T_world_base"], dtype=np.float64),
        timestamp_s=float(d["timestamp_s"]),
    )
    return frame, np.array(d["T_world_arm"], dtype=np.float64), np.array(d["q_now"], dtype=np.float64), np.array(d["bag_pos"], dtype=np.float64)


def _drive_amr_cmd_vel(host: str, port: int, goal_xy: np.ndarray, goal_yaw_rad: float, cfg: VisionPickConfig) -> Tuple[bool, float]:
    """AMR을 /arm_robot/cmd_vel (또는 Isaac Sim steering_wheel_controller cmd_vel 입력)으로 목표 포즈까지 주행."""
    # Isaac Sim 내 steering_wheel_controller에 직접 cmd_vel (linear_x, angular_z) 주입하여
    # ROS 2 /arm_robot/cmd_vel과 동일한 물리 바퀴 구동 루프 실행
    code = f"""
import builtins, sys, numpy as np, omni.physx, omni.usd
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.base_positioning import compute_cmd_vel
from vision_pick.config import VisionPickConfig
from vision_pick.transforms import physx_pose7_xyzw_to_mat

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
lnks = list(v.shared_metatype.link_names)

# 바퀴/조향 관절 (Ranger Mini 4WS)
steer_names = ["fl_steering_joint", "fr_steering_joint", "rl_steering_joint", "rr_steering_joint"]
wheel_names = ["fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel"]
sti = [dofs.index(j) for j in steer_names]
whi = [dofs.index(j) for j in wheel_names]
WHEEL_R = 0.09
LX, LY = 0.247, 0.185

goal_xy = np.array({goal_xy.tolist()}, dtype=np.float64)
goal_yaw = float({goal_yaw_rad:.6f})

S = {{"done": False, "reached": False, "t": 0.0, "moved": 0.0, "start_xy": None}}
builtins._vp_drive_state = S

def _on_drive(dt):
    if S["done"]:
        return
    S["t"] += dt
    Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
    Tb = physx_pose7_xyzw_to_mat(Tl[lnks.index("base_link")])
    cur_xy = Tb[:2, 3]
    cur_yaw = float(np.arctan2(Tb[1, 0], Tb[0, 0]))
    if S["start_xy"] is None:
        S["start_xy"] = cur_xy.copy()
    S["moved"] = float(np.linalg.norm(cur_xy - S["start_xy"]))

    vx, wz, reached = compute_cmd_vel(cur_xy, cur_yaw, goal_xy, goal_yaw, cfg.base_pos)
    if reached or S["t"] >= cfg.base_pos.approach_timeout_s:
        # 정지
        vt = v.get_dof_velocity_targets().reshape(1, -1).copy()
        vt[0, whi] = 0.0
        v.set_dof_velocity_targets(vt, np.array([0], dtype=np.int32))
        S["reached"] = bool(reached)
        S["done"] = True
        return

    # 4WS 기구학: (vx, wz) -> 각 바퀴 조향각 & 각속도
    st_tgt = np.zeros(4, dtype=np.float64)
    wh_tgt = np.zeros(4, dtype=np.float64)
    coords = [(+LX, +LY), (+LX, -LY), (-LX, +LY), (-LX, -LY)]
    for i, (wx, wy) in enumerate(coords):
        vx_i = vx - wz * wy
        vy_i = wz * wx
        spd = float(np.hypot(vx_i, vy_i))
        if spd < 1e-4:
            st_tgt[i] = 0.0
            wh_tgt[i] = 0.0
        else:
            ang = float(np.arctan2(vy_i, vx_i))
            if ang > 0.5 * np.pi:
                ang -= np.pi
                spd = -spd
            elif ang < -0.5 * np.pi:
                ang += np.pi
                spd = -spd
            st_tgt[i] = float(np.clip(ang, -1.45, 1.45))
            wh_tgt[i] = spd / WHEEL_R

    pt = v.get_dof_position_targets().reshape(1, -1).copy()
    pt[0, sti] = st_tgt
    v.set_dof_position_targets(pt, np.array([0], dtype=np.int32))
    vt = v.get_dof_velocity_targets().reshape(1, -1).copy()
    vt[0, whi] = wh_tgt
    v.set_dof_velocity_targets(vt, np.array([0], dtype=np.int32))

old = getattr(builtins, "_drive_sub", None)
if old is not None:
    try: old.unsubscribe()
    except Exception: pass
builtins._drive_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_drive)
print("DRIVE_STARTED")
"""
    r = exec_remote(code, host=host, port=port, timeout=20.0)
    if r.get("traceback"):
        raise RuntimeError("\n".join(r["traceback"]))

    for _ in range(int(cfg.base_pos.approach_timeout_s / 0.35) + 5):
        time.sleep(0.35)
        p = exec_remote(
            "import builtins, json; s = getattr(builtins, '_vp_drive_state', {}); print('DS:' + json.dumps({k: v for k, v in s.items() if k != 'start_xy'}))",
            host=host, port=port, timeout=10.0,
        )
        lines = [l for l in (p.get("output") or "").splitlines() if l.startswith("DS:")]
        if lines:
            ds = json.loads(lines[-1][3:])
            if ds.get("done"):
                exec_remote(
                    "import builtins\ns=getattr(builtins,'_drive_sub',None)\nif s: s.unsubscribe(); builtins._drive_sub=None",
                    host=host, port=port, timeout=10.0,
                )
                time.sleep(cfg.camera.stop_settle_s)
                return bool(ds.get("reached", False)), float(ds.get("moved", 0.0))
    return False, 0.0


def _execute_arm_pick_in_isaac(
    host: str,
    port: int,
    plan_dict: dict,
    dry_run: bool,
    cfg: VisionPickConfig,
    physics_mode: str = "rigid",
) -> dict:
    """M5 실행: PRE_GRASP -> [DRY_RUN 종료] / DESCEND(조기접촉 5N) -> GRASP(85N 피드백) -> LIFT."""
    code = f"""
import builtins, sys, numpy as np, omni.physx, omni.usd
from pxr import UsdGeom
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.config import VisionPickConfig
from vision_pick.motion_controller import evaluate_grasp_success

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
si = [dofs.index(j) for j in cfg.robot.gripper_joints]
_st = omni.usd.get_context().get_stage()
_bag_prim = _st.GetPrimAtPath("/World/test_bags/active_bag/body")
try:
    _bv = sv.create_rigid_body_view("/World/test_bags/active_bag/body")
except Exception:
    _bv = None

def _get_bag_z():
    if _bv is not None:
        try:
            return float(_bv.get_transforms().reshape(-1)[2])
        except Exception:
            pass
    if _bag_prim.IsA(UsdGeom.Mesh):
        pts = np.array(UsdGeom.Mesh(_bag_prim).GetPointsAttr().Get(), dtype=float)
        if len(pts) > 0:
            M = np.array(UsdGeom.Xformable(_bag_prim).ComputeLocalToWorldTransform(0), dtype=float).T
            pw = (M @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
            return float(np.mean(pw[:, 2]))
    _bc = UsdGeom.BBoxCache(0, ["default", "render"])
    _r = _bc.ComputeWorldBound(_bag_prim).ComputeAlignedRange()
    return float(0.5 * (_r.GetMin()[2] + _r.GetMax()[2]))

bag_z0 = _get_bag_z()

# 강체·연체 공통 필터 없는 순접촉력 센서 (get_net_contact_forces)
_sens = [
    sv.create_rigid_contact_view(f"{{cfg.robot.arm_prim_path}}/Tool_2FGP20/{{f}}")
    for f in ("FingerNegative", "FingerPositive")
]

q_pre = np.array({plan_dict["q_pre"]}, dtype=np.float64)
q_desc = [np.array(q, dtype=np.float64) for q in {plan_dict["q_descend_path"]}]
q_lift = [np.array(q, dtype=np.float64) for q in {plan_dict["q_lift_path"]}]
q_home = np.radians(cfg.motion.home_joints_deg)
DRY_RUN = {bool(dry_run)}
IS_SOFT = ("{physics_mode}" == "soft")
SLIDE_MAX_CMD = 0.098 if IS_SOFT else 0.130

q_now = np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[ai]
SIGN = np.array([1.0, -1.0], dtype=np.float64)
FC = {{"target": cfg.robot.target_pad_force_n, "cmd": np.zeros(2), "filt": np.zeros(2), "stable": 0, "stall_cnt": 0, "hold_cmd": None}}

S = {{
    "done": False, "phase": "PRE_GRASP", "wp_i": 0, "st": 0.0,
    "q_cmd": q_now.copy(), "s_cmd": np.zeros(2), "early_hits": 0,
    "grasp_ok": False, "grasp_reason": "dry_run" if DRY_RUN else "pending",
    "pad_forces_n": [0.0, 0.0], "slides_m": [0.0, 0.0], "bag_dz_cm": 0.0,
}}
builtins._vp_exec_state = S

def _read_forces(dt):
    meas = np.array([float(np.linalg.norm(x.get_net_contact_forces(dt)[0])) for x in _sens])
    if not np.all(np.isfinite(meas)):
        meas = np.zeros(2)
    return meas

def _on_exec(dt):
    if S["done"]:
        return
    S["st"] += dt
    ph = S["phase"]
    qq = np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)
    tg = v.get_dof_position_targets().reshape(1, -1).copy()

    if ph == "PRE_GRASP":
        diff = q_pre - S["q_cmd"]
        S["q_cmd"] = S["q_cmd"] + np.clip(diff, -cfg.motion.joint_vmax_rad_s * dt, cfg.motion.joint_vmax_rad_s * dt)
        tg[0, ai] = S["q_cmd"]
        tg[0, si] = [0.0, 0.0]
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
        if float(np.max(np.abs(q_pre - S["q_cmd"]))) < 1e-3 and float(np.max(np.abs(qq[ai] - q_pre))) < 0.03:
            if DRY_RUN:
                S["done"] = True
                return
            S["phase"] = "DESCEND"
            S["wp_i"] = 0
            S["st"] = 0.0
            S["early_hits"] = 0

    elif ph == "DESCEND":
        qg = q_desc[S["wp_i"]]
        diff = qg - S["q_cmd"]
        S["q_cmd"] = S["q_cmd"] + np.clip(diff, -cfg.motion.descend_vmax_rad_s * dt, cfg.motion.descend_vmax_rad_s * dt)
        tg[0, ai] = S["q_cmd"]
        tg[0, si] = [0.0, 0.0]
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

        meas = _read_forces(dt)
        if S["wp_i"] >= 2 and float(np.max(meas)) >= cfg.motion.early_contact_force_n:
            S["early_hits"] += 1
        else:
            S["early_hits"] = 0

        reached_wp = float(np.max(np.abs(qg - S["q_cmd"]))) < 1e-3 and (float(np.max(np.abs(qq[ai] - qg))) < 0.04 or S["st"] > 1.5)
        if S["early_hits"] >= 2 or (reached_wp and S["wp_i"] >= len(q_desc) - 1) or S["st"] > 5.0:
            S["q_cmd"] = qq[ai].copy()
            # GRASP 진입 시 초기 슬라이드 및 초기 접촉력 반영 (끼임 시에도 최소 조임 보장)
            init_slide = np.abs(qq[si])
            FC["cmd"] = init_slide.copy()
            FC["min_cmd"] = np.clip(init_slide + 0.012, 0.012, 0.125)
            init_f = float(np.max(meas))
            FC["target"] = max(cfg.robot.target_pad_force_n, min(145.0, init_f + 20.0))
            S["phase"] = "GRASP"
            S["st"] = 0.0
        elif reached_wp:
            S["wp_i"] += 1
            S["st"] = 0.0

    elif ph == "GRASP":
        meas = _read_forces(dt)
        FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
        dt_scale = float(np.clip(dt * 120.0, 0.5, 2.5))
        step_lim = (0.00050 if IS_SOFT else 0.00065) * dt_scale * (2.0 if (not IS_SOFT and float(np.max(FC["filt"])) < 2.0) else 1.0)
        lo_cmd = FC.get("min_cmd", np.zeros(2))
        FC["cmd"] = np.clip(FC["cmd"] + np.clip((FC["target"] - FC["filt"]) * 2.5e-5 * dt_scale, -step_lim, step_lim), lo_cmd, SLIDE_MAX_CMD)

        # 강체: 힘 수렴 / 연체(IS_SOFT): 위치 막힘(pos_stall >= 14mm) 수렴 시 과압착 전 즉시 Hold 전환
        cur_slides = np.abs(qq[si])
        stall_m = float(np.mean(FC["cmd"] - cur_slides))
        if IS_SOFT and float(np.mean(cur_slides)) > 0.015 and stall_m >= 0.014:
            FC["stall_cnt"] += 1
        else:
            FC["stall_cnt"] = 0

        if np.all(FC["filt"] >= 65.0) and np.all(FC["cmd"] >= lo_cmd - 1e-4):
            FC["stable"] += 1
        else:
            FC["stable"] = 0
        S["s_cmd"] = FC["cmd"] * SIGN
        tg[0, ai] = S["q_cmd"]
        tg[0, si] = S["s_cmd"]
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

        if FC["stable"] >= 10 or (IS_SOFT and FC["stall_cnt"] >= 12) or S["st"] >= cfg.motion.close_timeout_s:
            ok_g, r_g = evaluate_grasp_success(qq[si], FC["filt"], cfg.motion, slide_cmd_m=FC["cmd"])
            S["grasp_ok"] = bool(ok_g)
            S["grasp_reason"] = r_g
            S["pad_forces_n"] = np.round(FC["filt"], 1).tolist()
            S["slides_m"] = np.round(qq[si], 4).tolist()
            # 연체는 LIFT 중 과압착/튀어나감 방지를 위해 현재 슬라이드 명령을 Hold 고정
            if IS_SOFT:
                FC["hold_cmd"] = np.clip(cur_slides + 0.014, 0.015, SLIDE_MAX_CMD)
            S["phase"] = "LIFT" if ok_g else "SAFE_RETREAT"
            S["wp_i"] = 0
            S["st"] = 0.0

    elif ph == "LIFT":
        # 강체: 파지력 유지 / 연체: Hold 고정으로 쥐어짜며 튀어나감 방지
        meas = _read_forces(dt)
        FC["filt"] = 0.8 * FC["filt"] + 0.2 * meas
        if IS_SOFT and FC["hold_cmd"] is not None:
            FC["cmd"] = FC["hold_cmd"]
        else:
            dt_scale = float(np.clip(dt * 120.0, 0.5, 2.5))
            lo_cmd = FC.get("min_cmd", np.zeros(2))
            FC["cmd"] = np.clip(FC["cmd"] + np.clip((FC["target"] - FC["filt"]) * 2.5e-5 * dt_scale, -0.00055 * dt_scale, 0.00055 * dt_scale), lo_cmd, SLIDE_MAX_CMD)
        S["s_cmd"] = FC["cmd"] * SIGN

        qg = q_lift[S["wp_i"]]
        diff = qg - S["q_cmd"]
        S["q_cmd"] = S["q_cmd"] + np.clip(diff, -cfg.motion.descend_vmax_rad_s * dt, cfg.motion.descend_vmax_rad_s * dt)
        tg[0, ai] = S["q_cmd"]
        tg[0, si] = S["s_cmd"]
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

        if float(np.max(np.abs(qg - S["q_cmd"]))) < 1e-3 and (float(np.max(np.abs(qq[ai] - qg))) < 0.05 or S["st"] > 1.2):
            S["wp_i"] += 1
            S["st"] = 0.0
            if S["wp_i"] >= len(q_lift):
                bag_z1 = _get_bag_z()
                S["bag_dz_cm"] = round((bag_z1 - bag_z0) * 100.0, 2)
                S["pad_forces_n"] = np.round(FC["filt"], 1).tolist()
                S["done"] = True

    elif ph == "SAFE_RETREAT":
        # 실패 시 즉시 그리퍼 오픈 + 수직 상승 -> HOME
        qg = q_pre if S["st"] < 2.0 else q_home
        diff = qg - S["q_cmd"]
        S["q_cmd"] = S["q_cmd"] + np.clip(diff, -cfg.motion.joint_vmax_rad_s * dt, cfg.motion.joint_vmax_rad_s * dt)
        tg[0, ai] = S["q_cmd"]
        tg[0, si] = [0.0, 0.0]
        v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))
        if S["st"] >= 2.0 and float(np.max(np.abs(q_home - S["q_cmd"]))) < 1e-3:
            S["done"] = True

old = getattr(builtins, "_pick_sub", None)
if old is not None:
    try: old.unsubscribe()
    except Exception: pass
builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_exec)
print("EXEC_STARTED")
"""
    r = exec_remote(code, host=host, port=port, timeout=25.0)
    if r.get("traceback"):
        raise RuntimeError("\n".join(r["traceback"]))

    for _ in range(240):
        time.sleep(0.4)
        p = exec_remote(
            "import builtins, json; s = getattr(builtins, '_vp_exec_state', {}); print('EX:' + json.dumps({k: v for k, v in s.items() if k not in ('q_cmd', 's_cmd')}))",
            host=host, port=port, timeout=10.0,
        )
        lines = [l for l in (p.get("output") or "").splitlines() if l.startswith("EX:")]
        if lines:
            st = json.loads(lines[-1][3:])
            if st.get("done"):
                return st
    raise TimeoutError("M5/M6 실행 타임아웃")


def main() -> None:
    ap = argparse.ArgumentParser(description="M1~M6 Look-then-Move E2E 통합 실행기")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--bag", default="trashbag_02", choices=list(BAGS.keys()))
    ap.add_argument("--bag-x", type=float, default=0.73, help="초기 봉투 X 거리 (m)")
    ap.add_argument("--bag-yaw-deg", type=float, default=25.0)
    ap.add_argument("--model", default="v6", help="YOLO 모델 (v6, v2 또는 .pt 경로)")
    ap.add_argument("--physics", default="rigid", choices=["rigid", "soft"], help="봉투 물리 모델 (rigid=Tier1 강체, soft=Tier3 FEM 연체)")
    ap.add_argument("--dry-run", action="store_true", help="PRE_GRASP 정렬까지만 수행 (하강/파지 생략)")
    ap.add_argument("--wrist-cam-view", action="store_true", help="시작 시 Isaac Sim 뷰포트를 로봇팔 손목 D455 카메라 시점으로 전환")
    args = ap.parse_args()

    model_map = {
        "v6": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt"),
        "v2": str(REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt"),
    }
    model_path = model_map.get(args.model, args.model)
    model_tag = args.model if args.model in model_map else Path(model_path).stem

    base_cfg = VisionPickConfig()
    cfg = replace(
        base_cfg,
        perception=replace(base_cfg.perception, yolo_model_path=model_path),
        dry_run=bool(args.dry_run),
    )

    mode_tag = "dryrun" if args.dry_run else "pick"
    logger = ExperimentLogger(tag=f"e2e_{mode_tag}_{args.physics}_{model_tag}_{args.bag}")
    res = PickSessionResult(
        success=False, final_state=PickState.INIT.value, dry_run=args.dry_run,
        bag_name=args.bag, model_tag=model_tag,
    )

    print(f"[E2E] Run={logger.run_id} | bag={args.bag} (x={args.bag_x:.2f}m, physics={args.physics}) | YOLO={model_tag} | DRY_RUN={args.dry_run}")
    _sync_all_pkg(args.host, args.port)
    setup_base_scene(args.host, args.port)
    spawn_bag_and_observe(args.host, args.port, args.bag, bag_x=args.bag_x, bag_yaw_deg=args.bag_yaw_deg, physics_mode=args.physics)
    if args.wrist_cam_view:
        exec_remote(
            f"""
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
vp = get_active_viewport()
if vp is not None and omni.usd.get_context().get_stage().GetPrimAtPath({cfg.camera.color_prim_path!r}).IsValid():
    vp.set_active_camera({cfg.camera.color_prim_path!r})
""",
            host=args.host, port=args.port, timeout=10.0,
        )

    perceptor = YoloSegPerceptor(cfg.perception)
    perceptor.load()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)

    # 1) SCAN_FLOOR
    res.state_history.append(PickState.SCAN_FLOOR.value)
    print("[1/5 SCAN_FLOOR] 대략적 봉투 위치 스캔 중...")
    f0, T_wa0, q0, _ = _capture_one_frame(args.host, args.port, cfg)
    seg0 = perceptor.detect(f0)
    if seg0 is None:
        res.final_state, res.reason = PickState.FAILED.value, "scan_yolo_not_detected"
        logger.save_summary([res.__dict__], cfg=cfg, extra_meta={"model": model_tag})
        raise RuntimeError("SCAN_FLOOR에서 봉투 미검출")
    est0 = estimate_grasp_single_frame(f0, seg0, T_wa0, cfg.estimator, robot_cfg=cfg.robot)
    if est0 is None:
        res.final_state, res.reason = PickState.FAILED.value, "scan_estimator_failed"
        logger.save_summary([res.__dict__], cfg=cfg, extra_meta={"model": model_tag})
        raise RuntimeError("SCAN_FLOOR 3D 추정 실패")

    # 2) APPROACH_AMR (M4 도넛 반경 + 3-포즈 IK 검증 -> 현재 위치 IK 불가 또는 이동 > 3cm 시 cmd_vel 주행)
    res.state_history.append(PickState.APPROACH_AMR.value)
    T_ba0 = invert_se3(f0.T_world_base) @ T_wa0
    plan_here = plan_pick_trajectory(est0.T_base_tcp, T_ba0, q0, kin, col, cfg.motion)
    goal = plan_amr_base_goal(
        est0.pos_world_m, est0.yaw_world_rad, f0.T_world_base[:2, 3],
        T_ba0, kin, col, cfg.robot, cfg.base_pos, cfg.motion,
    )
    print(
        f"[2/5 APPROACH_AMR] 현재위치_IK={plan_here.ok} | M4 goal: reachable={goal.ik_reachable}, "
        f"move={goal.move_dist_m*100:.1f}cm, expected_dist={goal.expected_arm_dist_m:.3f}m"
    )
    if (not plan_here.ok) or (goal.move_dist_m > cfg.base_pos.pos_tolerance_m):
        print(f"  -> cmd_vel 주행 시작 (goal_xy={np.round(goal.amr_world_xy,3).tolist()}, yaw={np.degrees(goal.amr_world_yaw_rad):.1f}°)")
        ok_drv, moved = _drive_amr_cmd_vel(args.host, args.port, goal.amr_world_xy, goal.amr_world_yaw_rad, cfg)
        res.amr_moved_m = round(moved, 3)
        print(f"  -> cmd_vel 주행 종료: reached={ok_drv}, moved={moved*100:.1f}cm")

    # 3) OBSERVE_REFINE (N=5 다중 프레임 Lock) + 4) M5 경로 계획 (실패 시 M4 1회 미세 재정렬 후 재-Lock)
    fused = None
    first_f, first_s = None, None
    T_wb_lock, T_wa_lock, q_lock = None, None, None
    plan = None

    for refine_round in range(2):
        res.state_history.append(PickState.OBSERVE_REFINE.value)
        print(f"[3/5 OBSERVE_REFINE] (round {refine_round+1}) 정지 상태 N={cfg.estimator.num_frames} 프레임 Lock 중...")
        fused = None
        first_f, first_s = None, None
        for attempt in range(cfg.max_retries + 1):
            ests = []
            for _ in range(cfg.estimator.num_frames):
                fk, Twak, qk, _ = _capture_one_frame(args.host, args.port, cfg)
                sk = perceptor.detect(fk)
                if sk is None:
                    continue
                ek = estimate_grasp_single_frame(fk, sk, Twak, cfg.estimator, robot_cfg=cfg.robot)
                if ek is not None:
                    ests.append(ek)
                    if first_f is None:
                        first_f, first_s = fk, sk
                T_wb_lock, T_wa_lock, q_lock = fk.T_world_base, Twak, qk
            if ests:
                fused = fuse_multiframe_estimates(ests, T_wb_lock, T_wa_lock, cfg.estimator)
                if fused is not None and fused.is_stable:
                    break
            res.retries_used = attempt + 1
            time.sleep(0.4)

        if fused is None:
            res.final_state, res.reason = PickState.FAILED.value, "observe_refine_failed"
            logger.save_summary([res.__dict__], cfg=cfg, extra_meta={"model": model_tag})
            raise RuntimeError("OBSERVE_REFINE 추정 실패")

        res.est_pos_world_m = np.round(fused.pos_world_m, 4).tolist()
        res.est_yaw_deg = round(float(np.degrees(fused.yaw_world_rad)), 2)
        res.est_width_cm = round(fused.width_minor_m * 100.0, 1)
        res.est_std_cm = round(float(np.max(fused.std_pos_world_m) * 100.0), 3)
        print(f"  -> LOCK 완료: pos={res.est_pos_world_m}m, yaw={res.est_yaw_deg}°, W={res.est_width_cm}cm, std={res.est_std_cm}cm")

        res.state_history.append(PickState.PRE_GRASP.value)
        T_ba_lock = invert_se3(T_wb_lock) @ T_wa_lock
        plan = plan_pick_trajectory(fused.T_base_tcp, T_ba_lock, q_lock, kin, col, cfg.motion)
        if plan.ok:
            break

        print(f"  [경고] M5 경로 계획 실패: {plan.reason} -> M4 미세 재정렬 시도 ({refine_round+1}/1)")
        if refine_round == 0:
            goal2 = plan_amr_base_goal(
                fused.pos_world_m, fused.yaw_world_rad, T_wb_lock[:2, 3],
                T_ba_lock, kin, col, cfg.robot, cfg.base_pos, cfg.motion,
            )
            if goal2.ik_reachable and goal2.move_dist_m > 0.01:
                print(f"  -> cmd_vel 미세 보정 주행 (move={goal2.move_dist_m*100:.1f}cm, goal_xy={np.round(goal2.amr_world_xy,3).tolist()})")
                ok_d2, mv2 = _drive_amr_cmd_vel(args.host, args.port, goal2.amr_world_xy, goal2.amr_world_yaw_rad, cfg)
                res.amr_moved_m = round(res.amr_moved_m + mv2, 3)
                print(f"  -> 미세 보정 완료: reached={ok_d2}, moved={mv2*100:.1f}cm")
                continue
        break

    # Lock 직후 3D 디버그 마커 표시 + 4-패널 리포트 저장
    exec_remote(
        f"""
import sys, numpy as np
if "/tmp/vision_pick_pkg" not in sys.path: sys.path.insert(0, "/tmp/vision_pick_pkg")
from vision_pick.debug_viz import show_grasp_debug_markers
show_grasp_debug_markers(np.array({fused.pos_world_m.tolist()}), np.array({fused.T_world_tcp[:3,:3].tolist()}),
                         pre_grasp_offset_z_m={cfg.motion.pre_grasp_offset_z_m}, gripper_open_m={cfg.estimator.max_gripper_open_m})
""",
        host=args.host, port=args.port, timeout=15.0,
    )
    save_4panel_report(args.bag, cfg, first_f, first_s, fused, np.zeros((0, 3)), logger.run_dir / f"report_{args.bag}.png")

    if plan is None or not plan.ok:
        res.final_state, res.reason = PickState.SAFE_RETREAT.value, (plan.reason if plan else "plan_none")
        logger.save_summary([res.__dict__], cfg=cfg, extra_meta={"model": model_tag})
        raise RuntimeError(f"M5 경로 계획 실패: {res.reason}")
    res.min_clearance_cm = round(plan.min_clearance_m * 100.0, 2)
    print(f"[4/5 M5 PLAN] ok=True, min_clr={res.min_clearance_cm}cm, desc_wps={len(plan.q_descend_path)}, lat_dev={plan.max_lateral_dev_m*1000:.2f}mm")

    # 5) 실행 (DRY_RUN 또는 DESCEND -> GRASP -> LIFT)
    print(f"[5/5 EXECUTE] {'DRY_RUN (PRE_GRASP 정렬까지만)' if args.dry_run else 'DESCEND -> GRASP(85N) -> LIFT(+30cm)'} 실행 중...")
    plan_dict = {
        "q_pre": plan.q_pre.tolist(),
        "q_descend_path": [q.tolist() for q in plan.q_descend_path],
        "q_lift_path": [q.tolist() for q in plan.q_lift_path],
    }
    ex = _execute_arm_pick_in_isaac(args.host, args.port, plan_dict, dry_run=args.dry_run, cfg=cfg, physics_mode=args.physics)

    if args.dry_run:
        res.success = True
        res.final_state = PickState.PRE_GRASP.value
        res.reason = "dry_run_pre_grasp_aligned"
    else:
        res.grasp_pad_forces_n = ex.get("pad_forces_n")
        res.grasp_slides_m = ex.get("slides_m")
        res.bag_lift_dz_cm = ex.get("bag_dz_cm")
        res.success = bool(ex.get("grasp_ok") and (ex.get("bag_dz_cm", 0.0) >= 8.0))
        res.final_state = PickState.DONE.value if res.success else PickState.SAFE_RETREAT.value
        res.reason = str(ex.get("grasp_reason", ""))

    sp = logger.save_summary(
        [{"bag": args.bag, "ok": res.success, "pick_ok": res.success, "width_cm": res.est_width_cm, "std_cm": res.est_std_cm, **res.__dict__}],
        cfg=cfg, extra_meta={"model": model_tag, "dry_run": args.dry_run},
    )
    print("\n=== E2E 통합 실행 결과 ===")
    print(f"  성공 여부: {res.success} (final_state={res.final_state}, reason={res.reason})")
    print(f"  Lock 파지점: pos={res.est_pos_world_m}m, yaw={res.est_yaw_deg}°, W={res.est_width_cm}cm, std={res.est_std_cm}cm")
    if not args.dry_run:
        print(f"  파지/인양: pad_forces={res.grasp_pad_forces_n} N, slides={res.grasp_slides_m} m, 봉투 인양 높이 dZ=+{res.bag_lift_dz_cm} cm")
    print(f"  아카이브 저장: {sp}")


if __name__ == "__main__":
    main()
