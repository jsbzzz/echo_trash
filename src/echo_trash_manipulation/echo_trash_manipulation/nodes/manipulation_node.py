"""외부 표준 ROS 2 조작·파지 노드 (echo_trash_manipulation_node).

Phase 3 리팩터링 본체:
  - 기존 TCP 8226 코드 소켓(`isaac_sim_adapter` + `isaac_pick_job.py`)과 `.npz` 파일 경유를 완전히 제거.
  - 상위 미션(`mission_runner`)과는 기존 ICD 서비스 계약을 100% 유지:
      * /echo_trash/detect_trash   (common_interfaces/DetectTrash)
      * /echo_trash/pick_and_load  (common_interfaces/PickTrash)
      * /echo_trash/stow_arm       (std_srvs/Trigger)
  - 인지(`echo_trash_perception`)와는 Phase 2 표준 인터페이스로 통신:
      * /echo_trash/perception/trigger (std_srvs/Trigger)
      * /echo_trash/detections_3d      (vision_msgs/Detection3DArray)
      * /echo_trash/target_cloud       (sensor_msgs/PointCloud2)
  - 하위 로봇(Isaac Sim 표준 브리지 또는 실기 두산 M0609 `ros2_control`)과는 표준 토픽·TF2로 통신:
      * SUB: /arm_robot/joint_states, /arm_robot/gripper/contact_forces, /tf
      * PUB: /arm_robot/arm_controller/joint_trajectory, /arm_robot/gripper_controller/commands
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from common_interfaces.action import PressButton
from common_interfaces.srv import DetectTrash, PickTrash
from geometry_msgs.msg import PointStamped
from rclpy.action import ActionServer, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory
from vision_msgs.msg import Detection3DArray

from echo_trash_manipulation.nodes.arm_ros_interface import (
    DEFAULT_ARM_JOINTS,
    DEFAULT_GRIPPER_JOINTS,
    SRV_DETECT_TRASH,
    SRV_PERCEPTION_TRIGGER,
    SRV_PICK_AND_LOAD,
    SRV_STOW_ARM,
    TOPIC_ARM_TRAJ,
    TOPIC_CONTACT_FORCES,
    TOPIC_DETECTIONS_3D,
    TOPIC_GRIPPER_CMD,
    TOPIC_JOINT_STATES,
    TOPIC_TARGET_CLOUD,
    build_joint_trajectory_msg,
    estimate_grasp_pose_from_cloud,
    extract_joint_positions,
    transform_points,
    transform_stamped_to_matrix,
    unpack_pointcloud2_xyz,
)
from echo_trash_manipulation.vision_pick.base_positioning import plan_amr_base_goal
from echo_trash_manipulation.vision_pick.config import VisionPickConfig
from echo_trash_manipulation.vision_pick.grasp_pose_estimator import (
    build_pitched_2fgp20_rotation,
)
from echo_trash_manipulation.vision_pick.kinematics_ik import (
    CollisionChecker,
    M0609Kinematics,
)
from echo_trash_manipulation.vision_pick.motion_controller import (
    evaluate_grasp_success,
    plan_pick_trajectory,
)

# 파지 힘 유지 및 트레이 적재 상수 (isaac_pick_job.py 검증 규격 동일)
BAG_CLASS = "trash_bag"
FORCE_HOLD_MIN_N = 65.0
SLIDE_MAX_M = 0.118
SLIDE_STEP_M = 0.008
SCAN_JOINTS_DEG: Tuple[float, ...] = (0.0, -25.0, 105.0, 0.0, 55.0, 180.0)  # Pre-Stop 문 앞 구역 대각선 스캔 자세
TRAY_SLOTS_AL: Tuple[Tuple[float, float], ...] = ((0.15, 0.105), (0.15, -0.105), (0.12, 0.0))
DROP_Z_W: Tuple[float, ...] = (0.98, 0.92, 0.86)
DROP_PITCH_DEG: Tuple[float, ...] = (70.0, 58.0, 48.0, 38.0, 90.0)
ACT_PRESS_BUTTON = "/echo_trash/press_button"
PRESS_BUTTONS: Tuple[str, ...] = ("hall_upper", "hall_lower", "car")
SRV_SIM_PRESS_PREFIX = "/sim/press_button"
DROP_JOINTS_DEG: Tuple[Tuple[float, ...], ...] = (
    (90.0, 15.0, 75.0, 0.0, 90.0, 0.0),
    (80.0, 20.0, 70.0, 0.0, 90.0, 0.0),
    (100.0, 20.0, 70.0, 0.0, 90.0, 0.0),
)


class EchoManipulationNode(Node):
    """표준 ROS 2 기반 M0609 + 2FGP20 조작·파지 제어 노드."""

    def __init__(self, cfg: Optional[VisionPickConfig] = None) -> None:
        super().__init__("echo_trash_manipulation_node")
        base_cfg = cfg or VisionPickConfig()
        # 실기·시뮬 경계 거리 파지를 위해 3단계 pitch_fallback(90->75->60도) 기본 활성화
        self.cfg = replace(
            base_cfg,
            motion=replace(base_cfg.motion, approach_mode="pitch_fallback"),
        )
        self._cb_group = ReentrantCallbackGroup()

        # ROS 2 파라미터
        self.declare_parameter("base_frame", "arm_base_link")
        self.declare_parameter("tray_frame", "tray_robot/base_link")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("joint_tol_rad", 0.05)
        self.declare_parameter("move_timeout_s", 10.0)
        self.declare_parameter("perception_timeout_s", 5.0)
        self.declare_parameter("sim_poll_dt_s", 0.04)

        self.base_frame = str(self.get_parameter("base_frame").value).strip() or "arm_base_link"
        self.tray_frame = str(self.get_parameter("tray_frame").value).strip() or "tray_robot/base_link"
        self.map_frame = str(self.get_parameter("map_frame").value).strip() or "map"
        self.joint_tol_rad = float(self.get_parameter("joint_tol_rad").value)
        self.move_timeout_s = float(self.get_parameter("move_timeout_s").value)
        self.perception_timeout_s = float(self.get_parameter("perception_timeout_s").value)
        self.poll_dt_s = max(0.01, float(self.get_parameter("sim_poll_dt_s").value))

        # 순수 기구학·충돌 검증기 (Isaac Sim 비의존)
        self.kin = M0609Kinematics(self.cfg.robot)
        self.col = CollisionChecker(self.cfg.robot)
        self.T_ba = np.eye(4, dtype=np.float64)
        self.T_ba[2, 3] = self.cfg.robot.arm_base_z_m

        # TF2 리스너
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # 스레드 안전 상태 저장소
        self._state_lock = threading.Lock()
        self._q_arm: Optional[np.ndarray] = None
        self._q_gripper: np.ndarray = np.zeros(2, dtype=np.float64)
        self._contact_forces: np.ndarray = np.zeros(2, dtype=np.float64)

        self._perc_lock = threading.Lock()
        self._latest_dets: Optional[Detection3DArray] = None
        self._latest_cloud: Optional[PointCloud2] = None
        self._dets_seq = 0
        self._cloud_seq = 0
        self._perc_event = threading.Event()

        # 하위 제어 퍼블리셔 & 상태 구독자
        self._pub_traj = self.create_publisher(JointTrajectory, TOPIC_ARM_TRAJ, 10)
        self._pub_grip = self.create_publisher(Float64MultiArray, TOPIC_GRIPPER_CMD, 10)

        self.create_subscription(
            JointState, TOPIC_JOINT_STATES, self._on_joint_states,
            qos_profile_sensor_data, callback_group=self._cb_group,
        )
        self.create_subscription(
            Float64MultiArray, TOPIC_CONTACT_FORCES, self._on_contact_forces,
            qos_profile_sensor_data, callback_group=self._cb_group,
        )
        self.create_subscription(
            Detection3DArray, TOPIC_DETECTIONS_3D, self._on_detections,
            10, callback_group=self._cb_group,
        )
        self.create_subscription(
            PointCloud2, TOPIC_TARGET_CLOUD, self._on_target_cloud,
            qos_profile_sensor_data, callback_group=self._cb_group,
        )

        # 인지 트리거 & 시뮬 엘리베이터 버튼 서비스 클라이언트
        self._cli_trigger = self.create_client(
            Trigger, SRV_PERCEPTION_TRIGGER, callback_group=self._cb_group,
        )
        self._cli_press = {
            btn: self.create_client(
                Trigger, f"{SRV_SIM_PRESS_PREFIX}/{btn}", callback_group=self._cb_group,
            )
            for btn in PRESS_BUTTONS
        }

        # 상위 미션 서비스 & 액션 서버 (기존 ICD 100% 호환)
        self._srv_detect = self.create_service(
            DetectTrash, SRV_DETECT_TRASH, self._handle_detect_trash,
            callback_group=self._cb_group,
        )
        self._srv_pick = self.create_service(
            PickTrash, SRV_PICK_AND_LOAD, self._handle_pick_and_load,
            callback_group=self._cb_group,
        )
        self._srv_stow = self.create_service(
            Trigger, SRV_STOW_ARM, self._handle_stow_arm,
            callback_group=self._cb_group,
        )
        self._act_press = ActionServer(
            self, PressButton, ACT_PRESS_BUTTON,
            execute_callback=self._handle_press_button,
            goal_callback=lambda goal: GoalResponse.ACCEPT if goal.button in PRESS_BUTTONS else GoalResponse.REJECT,
            callback_group=self._cb_group,
        )

        self.get_logger().info(
            f"[MANIP] 표준 조작 노드 기동 완료 — "
            f"SRV=({SRV_DETECT_TRASH}, {SRV_PICK_AND_LOAD}, {SRV_STOW_ARM}), "
            f"CMD=({TOPIC_ARM_TRAJ}, {TOPIC_GRIPPER_CMD})"
        )

    # ------------------------------------------------------------------
    # 상태 구독 콜백
    # ------------------------------------------------------------------
    def _on_joint_states(self, msg: JointState) -> None:
        q_arm = extract_joint_positions(msg, DEFAULT_ARM_JOINTS)
        q_grip = extract_joint_positions(msg, DEFAULT_GRIPPER_JOINTS)
        with self._state_lock:
            if q_arm is not None:
                self._q_arm = q_arm
            if q_grip is not None:
                self._q_gripper = q_grip

    def _on_contact_forces(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            with self._state_lock:
                self._contact_forces = np.array(
                    [float(msg.data[0]), float(msg.data[1])], dtype=np.float64
                )

    def _on_detections(self, msg: Detection3DArray) -> None:
        with self._perc_lock:
            self._latest_dets = msg
            self._dets_seq += 1
        self._perc_event.set()

    def _on_target_cloud(self, msg: PointCloud2) -> None:
        with self._perc_lock:
            self._latest_cloud = msg
            self._cloud_seq += 1
        self._perc_event.set()

    # ------------------------------------------------------------------
    # 상태 조회 & TF2 유틸
    # ------------------------------------------------------------------
    def _get_arm_q(self) -> np.ndarray:
        with self._state_lock:
            if self._q_arm is not None:
                return self._q_arm.copy()
        return np.radians(self.cfg.motion.home_joints_deg)

    def _get_gripper_state(self) -> Tuple[np.ndarray, np.ndarray]:
        with self._state_lock:
            return self._q_gripper.copy(), self._contact_forces.copy()

    def _lookup_tf(self, target_frame: str, source_frame: str) -> Optional[np.ndarray]:
        if not source_frame or target_frame == source_frame:
            return np.eye(4, dtype=np.float64)
        try:
            tf_msg = self._tf_buffer.lookup_transform(
                target_frame, source_frame, Time(), timeout=Duration(seconds=0.2)
            )
            return transform_stamped_to_matrix(tf_msg)
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # 하위 모션 명령 (JointTrajectory / Gripper)
    # ------------------------------------------------------------------
    def _send_gripper(self, slide_m: float) -> None:
        s = max(0.0, min(SLIDE_MAX_M, float(slide_m)))
        msg = Float64MultiArray()
        msg.data = [s, -s]
        self._pub_grip.publish(msg)

    @staticmethod
    def _unwrap_to_nearest(q_tgt: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """1·4·6축 ±2pi 최단 경로 정규화 (360° 헛돌기 및 wrist-flip 방지)."""
        out = np.asarray(q_tgt, dtype=np.float64).copy()
        for j in (0, 3, 5):
            cands = [out[j] + k * 2.0 * math.pi for k in (-1, 0, 1)]
            valid = [a for a in cands if abs(a) <= 2.0 * math.pi]
            if valid:
                out[j] = min(valid, key=lambda a: abs(a - float(q_ref[j])))
        return out

    def _move_arm_waypoints(
        self,
        waypoints: Sequence[Sequence[float]],
        vmax_rad_s: float,
        stop_on_contact_n: Optional[float] = None,
        maintain_force_n: Optional[float] = None,
        current_slide_m: float = 0.0,
    ) -> Tuple[bool, bool, float]:
        """관절 웨이포인트 전송 후 도달 대기.

        Returns:
            (reached, contact_triggered, updated_slide_m)
        """
        if not waypoints:
            return True, False, current_slide_m

        q_start = self._get_arm_q()
        norm_wps: List[np.ndarray] = []
        ref = q_start
        for wp in waypoints:
            q_n = self._unwrap_to_nearest(np.asarray(wp, dtype=np.float64), ref)
            norm_wps.append(q_n)
            ref = q_n

        seg_min = 0.04 if len(norm_wps) > 2 else 0.15
        traj = build_joint_trajectory_msg(
            DEFAULT_ARM_JOINTS, norm_wps, vmax_rad_s=vmax_rad_s, q_start=q_start, min_seg_s=seg_min
        )
        self._pub_traj.publish(traj)

        q_goal = norm_wps[-1]
        deadline = time.monotonic() + self.move_timeout_s
        slide_cmd = current_slide_m

        while time.monotonic() < deadline and rclpy.ok():
            q_cur = self._get_arm_q()
            _, forces = self._get_gripper_state()

            # 하강 중 촉각 조기 정지
            if stop_on_contact_n is not None and float(np.max(forces)) >= stop_on_contact_n:
                # 현재 관절 위치로 즉시 정지 명령
                hold = build_joint_trajectory_msg(
                    DEFAULT_ARM_JOINTS, [q_cur], vmax_rad_s=vmax_rad_s, q_start=q_cur
                )
                self._pub_traj.publish(hold)
                return True, True, slide_cmd

            # 이송 중 파지 힘 유지 (65 N 미만 시 추가 조임)
            if maintain_force_n is not None and float(np.min(forces)) < maintain_force_n:
                if slide_cmd < SLIDE_MAX_M:
                    slide_cmd = min(SLIDE_MAX_M, slide_cmd + 0.004)
                    self._send_gripper(slide_cmd)

            if float(np.max(np.abs(q_cur - q_goal))) <= self.joint_tol_rad:
                return True, False, slide_cmd

            time.sleep(self.poll_dt_s)

        return False, False, slide_cmd

    def _close_gripper_with_force(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """목표 파지력(85 N)에 도달하거나 슬라이드 한계까지 그리퍼를 단계적으로 닫음."""
        slide = 0.0
        target_f = self.cfg.robot.target_pad_force_n
        deadline = time.monotonic() + self.cfg.motion.close_timeout_s

        while time.monotonic() < deadline and rclpy.ok():
            slide = min(SLIDE_MAX_M, slide + SLIDE_STEP_M)
            self._send_gripper(slide)
            time.sleep(self.poll_dt_s)
            q_grip, forces = self._get_gripper_state()
            if float(np.min(forces)) >= target_f or slide >= SLIDE_MAX_M:
                return q_grip, forces, slide

        q_grip, forces = self._get_gripper_state()
        return q_grip, forces, slide

    def _trigger_perception(self) -> Tuple[Optional[Detection3DArray], Optional[PointCloud2], str]:
        """인지 노드 `/echo_trash/perception/trigger` 호출 후 최신 3D 결과 수신."""
        if not self._cli_trigger.wait_for_service(timeout_sec=self.perception_timeout_s):
            return None, None, "perception trigger service unavailable"

        with self._perc_lock:
            prev_det = self._dets_seq
            prev_cld = self._cloud_seq
            self._perc_event.clear()

        fut = self._cli_trigger.call_async(Trigger.Request())
        deadline = time.monotonic() + self.perception_timeout_s
        while not fut.done() and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.02)

        if not fut.done():
            return None, None, "perception trigger timeout"
        resp = fut.result()
        if not resp.success:
            return None, None, f"perception trigger failed: {resp.message}"

        # 새 Detection3DArray + PointCloud2 도착 대기
        while time.monotonic() < deadline and rclpy.ok():
            with self._perc_lock:
                if self._dets_seq > prev_det and self._cloud_seq > prev_cld:
                    return self._latest_dets, self._latest_cloud, resp.message
            self._perc_event.wait(timeout=0.05)
            self._perc_event.clear()

        return None, None, "timed out waiting for detections_3d / target_cloud"

    def _cloud_to_base_frame(self, cloud_msg: PointCloud2) -> np.ndarray:
        """수신한 PointCloud2를 조작 기준 프레임(`base_frame`)으로 변환."""
        pts = unpack_pointcloud2_xyz(cloud_msg)
        if pts.shape[0] == 0:
            return pts
        T = self._lookup_tf(self.base_frame, cloud_msg.header.frame_id)
        if T is not None:
            return transform_points(pts, T)
        return pts

    def _suggest_base_pose_in_map(
        self,
        center_base: np.ndarray,
        yaw_base: float,
    ) -> Optional[Dict[str, float]]:
        """현재 자리에서 IK 불가 시 도넛 기반 재배치 목표(`map` 좌표계) 계산."""
        goal = plan_amr_base_goal(
            center_base, yaw_base,
            np.array([0.0, 0.0], dtype=np.float64),
            self.T_ba, self.kin, self.col,
            self.cfg.robot, self.cfg.base_pos, self.cfg.motion,
        )
        if goal is None:
            return None

        # base_link 상대 이동량을 map 좌표계로 변환
        T_map_base = self._lookup_tf(self.map_frame, self.base_frame)
        if T_map_base is None:
            return {
                "x": round(float(goal.amr_world_xy[0]), 4),
                "y": round(float(goal.amr_world_xy[1]), 4),
                "yaw": round(float(goal.amr_world_yaw_rad), 4),
            }
        p_map = transform_points(
            np.array([[goal.amr_world_xy[0], goal.amr_world_xy[1], 0.0]], dtype=np.float64),
            T_map_base,
        )[0]
        base_yaw_map = math.atan2(T_map_base[1, 0], T_map_base[0, 0])
        yaw_map = float(base_yaw_map + goal.amr_world_yaw_rad)
        # mission_runner는 월드 좌표계(x, y, yaw_deg)를 사용하므로 _arm_spawn 기준으로 변환
        try:
            from echo_trash_navigation.coords import _arm_spawn
            sx, sy, syaw_deg = _arm_spawn()
            c, s_ = math.cos(math.radians(syaw_deg)), math.sin(math.radians(syaw_deg))
            wx = sx + c * float(p_map[0]) - s_ * float(p_map[1])
            wy = sy + s_ * float(p_map[0]) + c * float(p_map[1])
            wyaw_deg = math.degrees(yaw_map) + float(syaw_deg)
            return {
                "frame": "world",
                "x": round(wx, 4),
                "y": round(wy, 4),
                "yaw": round(math.radians(wyaw_deg), 4),
                "yaw_deg": round(wyaw_deg, 1),
            }
        except Exception:  # noqa: BLE001
            return {
                "x": round(float(p_map[0]), 4),
                "y": round(float(p_map[1]), 4),
                "yaw": round(yaw_map, 4),
                "yaw_deg": round(math.degrees(yaw_map), 1),
            }

    # ------------------------------------------------------------------
    # 상위 서비스 콜백: /echo_trash/detect_trash
    # ------------------------------------------------------------------
    def _handle_detect_trash(
        self, request: DetectTrash.Request, response: DetectTrash.Response
    ) -> DetectTrash.Response:
        q_obs = np.radians(self.cfg.motion.observe_joints_deg)
        # 1차: 문 앞 대각선 스캔(SCAN) → 미감지 시 2차: 근접 수직 관측(OBSERVE)
        scan_poses = [np.radians(SCAN_JOINTS_DEG), q_obs]
        dets = None
        cloud = None
        msg = ""
        best_det = None
        best_score = -1.0

        for idx, q_scan in enumerate(scan_poses):
            self._move_arm_waypoints([q_scan], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
            time.sleep(self.cfg.camera.stop_settle_s)  # 정지 후 최신 프레임 안정화 대기

            dets, cloud, msg = self._trigger_perception()
            if dets is None or cloud is None:
                self.get_logger().warn(f"[MANIP] detect_trash pose#{idx} perception 실패: {msg}")
                continue

            for d in dets.detections:
                for r in d.results:
                    if r.hypothesis.class_id == BAG_CLASS and r.hypothesis.score > best_score:
                        best_score = float(r.hypothesis.score)
                        best_det = d
            if best_det is not None:
                break

        if dets is None or cloud is None:
            response.detected = False
            response.message = json.dumps({"ok": False, "reason": msg}, ensure_ascii=False)
            return response

        if best_det is None:
            self.get_logger().info(
                f"[MANIP] detect_trash room={request.room_number}: 미감지 "
                f"(total_detections={len(dets.detections)})"
            )
            response.detected = False
            response.message = json.dumps(
                {"ok": True, "detected": False, "total_detections": len(dets.detections)},
                ensure_ascii=False,
            )
            return response

        target_frame = request.target_frame.strip() or self.map_frame
        pos = np.array([[
            best_det.bbox.center.position.x,
            best_det.bbox.center.position.y,
            best_det.bbox.center.position.z,
        ]], dtype=np.float64)
        T_out = self._lookup_tf(target_frame, dets.header.frame_id)
        if T_out is not None:
            pos = transform_points(pos, T_out)

        pt = PointStamped()
        pt.header.stamp = dets.header.stamp
        pt.header.frame_id = target_frame
        pt.point.x, pt.point.y, pt.point.z = float(pos[0, 0]), float(pos[0, 1]), float(pos[0, 2])
        response.detected = True
        response.target = pt

        # 파지 가능 여부 사전 점검 (불가 시 suggested_base_pose 제안)
        meta: Dict[str, Any] = {"ok": True, "conf": round(best_score, 4), "reachable": True}
        pts_base = self._cloud_to_base_frame(cloud)
        est = estimate_grasp_pose_from_cloud(pts_base, self.cfg)
        if est is not None:
            T_grasp, yaw_rad, width_m, center_base = est
            plan = plan_pick_trajectory(
                T_grasp, self.T_ba, q_obs, self.kin, self.col, self.cfg.motion
            )
            meta["width_m"] = round(width_m, 4)
            meta["reachable"] = bool(plan.ok)
            if not plan.ok:
                meta["plan"] = "reposition"
                meta["plan_message"] = plan.reason
                meta["reposition_reason"] = plan.reason
                sugg = self._suggest_base_pose_in_map(center_base, yaw_rad)
                if sugg is not None:
                    meta["need_reposition"] = True
                    meta["suggested_base_pose"] = sugg

        response.message = json.dumps(meta, ensure_ascii=False)
        return response

    # ------------------------------------------------------------------
    # 상위 서비스 콜백: /echo_trash/pick_and_load
    # ------------------------------------------------------------------
    def _handle_pick_and_load(
        self, request: PickTrash.Request, response: PickTrash.Response
    ) -> PickTrash.Response:
        q_obs = np.radians(self.cfg.motion.observe_joints_deg)
        self._send_gripper(0.0)
        self._move_arm_waypoints([q_obs], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)

        dets, cloud, msg = self._trigger_perception()
        if dets is None or cloud is None:
            response.success = False
            response.message = json.dumps({"reason": msg}, ensure_ascii=False)
            return response

        pts_base = self._cloud_to_base_frame(cloud)
        est = estimate_grasp_pose_from_cloud(pts_base, self.cfg)
        if est is None:
            response.success = False
            response.message = json.dumps(
                {"reason": f"insufficient target points ({len(pts_base)})"}, ensure_ascii=False
            )
            return response

        T_grasp, yaw_rad, width_m, center_base = est
        plan = plan_pick_trajectory(
            T_grasp, self.T_ba, q_obs, self.kin, self.col, self.cfg.motion
        )
        if not plan.ok:
            sugg = self._suggest_base_pose_in_map(center_base, yaw_rad)
            response.success = False
            response.message = json.dumps(
                {
                    "need_reposition": True,
                    "use_yaw": True,
                    "reposition_reason": plan.reason,
                    "suggested_base_pose": sugg,
                },
                ensure_ascii=False,
            )
            return response

        # 1) PRE_GRASP 이동
        reached, _, _ = self._move_arm_waypoints(
            [plan.q_pre], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s
        )
        if not reached:
            response.success = False
            response.message = json.dumps({"reason": "pre_grasp move timeout"}, ensure_ascii=False)
            return response

        # 2) DESCEND (촉각 조기 정지 활성)
        _, early_stop, _ = self._move_arm_waypoints(
            plan.q_descend_path,
            vmax_rad_s=self.cfg.motion.descend_vmax_rad_s,
            stop_on_contact_n=self.cfg.motion.early_contact_force_n,
        )

        # 3) GRASP (85 N 목표 닫기 + 파지 성공 판별)
        q_grip, forces, slide_cmd = self._close_gripper_with_force()
        grasp_ok, grasp_reason = evaluate_grasp_success(q_grip, forces, self.cfg.motion)
        if not grasp_ok:
            self._send_gripper(0.0)
            self._move_arm_waypoints([q_obs], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
            response.success = False
            response.message = json.dumps(
                {"reason": f"grasp_failed: {grasp_reason}", "forces": forces.tolist()},
                ensure_ascii=False,
            )
            return response

        # 4) LIFT (65 N 힘 유지 감시)
        _, _, slide_cmd = self._move_arm_waypoints(
            plan.q_lift_path,
            vmax_rad_s=self.cfg.motion.joint_vmax_rad_s,
            maintain_force_n=FORCE_HOLD_MIN_N,
            current_slide_m=slide_cmd,
        )

        # 5) CARRY & DROP (실시간 Tray TF 기반 슬롯 투입 IK → 폴백 시 고정 관절각)
        slot_idx = max(0, int(request.current_load_count)) % len(TRAY_SLOTS_AL)
        drop_mode, slide_cmd = self._execute_tray_drop(slot_idx, slide_cmd, q_obs)

        # 6) ADR-11: 파지 직후에는 홈 복귀 생략(q_obs 유지 → 같은 문 재스캔 대응; 출발 전 /stow_arm 에서 1회 접기)
        response.success = True
        response.message = json.dumps(
            {
                "ok": True,
                "slot_idx": slot_idx,
                "drop_mode": drop_mode,
                "early_contact_stop": early_stop,
                "width_m": round(width_m, 4),
                "min_clearance_m": round(plan.min_clearance_m, 4),
                "grasp_forces_n": [round(float(f), 1) for f in forces],
            },
            ensure_ascii=False,
        )
        return response

    def _execute_tray_drop(
        self, slot_idx: int, slide_cmd: float, q_obs: np.ndarray
    ) -> Tuple[str, float]:
        """Tray AMR 실시간 TF로 바구니 칸 투입 IK를 계산해 구간별 순차 운반·투하 (TF 없을 시 폴백)."""
        T_bt = self._lookup_tf(self.base_frame, self.tray_frame)
        if T_bt is not None:
            tray_fwd = T_bt[:2, 0] / max(1e-6, float(np.linalg.norm(T_bt[:2, 0])))
            basket_c = T_bt[:2, 3] + tray_fwd * (-0.015)
            to_arm = -basket_c / max(1e-6, float(np.linalg.norm(basket_c)))
            to_left = np.array([-to_arm[1], to_arm[0]], dtype=np.float64)
            a_off, l_off = TRAY_SLOTS_AL[slot_idx % len(TRAY_SLOTS_AL)]
            drop_xy = basket_c + to_arm * a_off + to_left * l_off

            q_cur = self._get_arm_q()
            q_above, q_drop = None, None
            for z_b in DROP_Z_W:
                p_db = np.array([drop_xy[0], drop_xy[1], z_b], dtype=np.float64)
                v_xy = np.array([p_db[0] - self.T_ba[0, 3], p_db[1] - self.T_ba[1, 3], 0.0])
                rn = float(np.linalg.norm(v_xy))
                out_d = (v_xy / rn) if rn > 1e-6 else np.array([0.0, -1.0, 0.0])
                u_hz = np.array([-out_d[1], out_d[0], 0.0])
                for pd in DROP_PITCH_DEG:
                    pr = math.radians(pd)
                    R_d = build_pitched_2fgp20_rotation(
                        out_d * math.cos(pr) + np.array([0.0, 0.0, -math.sin(pr)]), u_hz
                    )
                    if R_d is None:
                        continue
                    T_drop = np.eye(4, dtype=np.float64)
                    T_drop[:3, :3], T_drop[:3, 3] = R_d, p_db
                    T_above = T_drop.copy()
                    T_above[2, 3] += 0.14
                    qa, _ = self.kin.solve_ik_tcp_multiseed(
                        self.T_ba, T_above, q_cur, col_checker=self.col, min_floor_z_m=0.10, iters=80
                    )
                    if qa is None:
                        continue
                    qd, _ = self.kin.solve_ik_tcp_multiseed(
                        self.T_ba, T_drop, qa, col_checker=self.col, min_floor_z_m=0.10, iters=80
                    )
                    if qd is not None:
                        q_above, q_drop = qa, qd
                        break
                if q_drop is not None:
                    break

            if q_above is not None and q_drop is not None:
                # isaac_pick_job.py와 동일: 구간별 순차 이동 (j1 유지 상승 → 바구니 상공 회전 → 투입 하강)
                q_carry = q_above.copy()
                q_carry[0] = float(q_cur[0])
                q_above_s = q_above.copy()
                q_above_s[0] = q_carry[0] + float((q_above[0] - q_carry[0] + math.pi) % (2.0 * math.pi) - math.pi)
                q_drop_s = q_drop.copy()
                q_drop_s[0] = q_above_s[0] + float((q_drop[0] - q_above[0] + math.pi) % (2.0 * math.pi) - math.pi)

                _, _, slide_cmd = self._move_arm_waypoints(
                    [q_carry], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s,
                    maintain_force_n=FORCE_HOLD_MIN_N, current_slide_m=slide_cmd,
                )
                _, _, slide_cmd = self._move_arm_waypoints(
                    [q_above_s], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s,
                    maintain_force_n=FORCE_HOLD_MIN_N, current_slide_m=slide_cmd,
                )
                _, _, slide_cmd = self._move_arm_waypoints(
                    [q_drop_s], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s,
                    maintain_force_n=FORCE_HOLD_MIN_N, current_slide_m=slide_cmd,
                )
                self._send_gripper(0.0)
                time.sleep(0.25)
                self._move_arm_waypoints([q_above_s], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
                self._move_arm_waypoints([q_carry], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
                self._move_arm_waypoints([q_obs], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
                return "tray_tf_ik", slide_cmd

        # TF 미수신 또는 IK 실패 시 고정 안전 투하 자세 폴백
        q_drop = np.radians(DROP_JOINTS_DEG[slot_idx % len(DROP_JOINTS_DEG)])
        _, _, slide_cmd = self._move_arm_waypoints(
            [q_drop],
            vmax_rad_s=self.cfg.motion.joint_vmax_rad_s,
            maintain_force_n=FORCE_HOLD_MIN_N,
            current_slide_m=slide_cmd,
        )
        self._send_gripper(0.0)
        time.sleep(0.2)
        self._move_arm_waypoints([q_obs], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s)
        return "fixed_fallback", slide_cmd

    # ------------------------------------------------------------------
    # 상위 액션 콜백: /echo_trash/press_button
    # ------------------------------------------------------------------
    def _handle_press_button(self, goal_handle) -> PressButton.Result:
        which = goal_handle.request.button
        res = PressButton.Result()
        fb = PressButton.Feedback()
        cli = self._cli_press.get(which)
        if cli is None or not cli.wait_for_service(timeout_sec=5.0):
            goal_handle.abort()
            res.success = False
            res.message = f"sim press service unavailable ({SRV_SIM_PRESS_PREFIX}/{which})"
            return res

        fb.phase = f"pressing:{which}"
        goal_handle.publish_feedback(fb)
        fut = cli.call_async(Trigger.Request())
        deadline = time.monotonic() + 90.0
        while not fut.done() and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.05)

        if not fut.done():
            goal_handle.abort()
            res.success = False
            res.message = f"press_button({which}) timeout"
            return res

        srv_resp = fut.result()
        res.success = bool(srv_resp.success)
        res.message = str(srv_resp.message)
        if res.success:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return res

    # ------------------------------------------------------------------
    # 상위 서비스 콜백: /echo_trash/stow_arm
    # ------------------------------------------------------------------
    def _stow_to_home(self) -> bool:
        q_cur = self._get_arm_q()
        q_home = np.radians(self.cfg.motion.home_joints_deg)
        # 1축·6축 ±2pi 최단 경로 정규화
        for j in (0, 5):
            cands = [q_home[j] + k * 2.0 * math.pi for k in (-1, 0, 1)]
            valid = [a for a in cands if abs(a) <= 2.0 * math.pi]
            if valid:
                q_home[j] = min(valid, key=lambda a: abs(a - q_cur[j]))
        q_mid = q_home.copy()
        q_mid[0] = q_cur[0]
        reached, _, _ = self._move_arm_waypoints(
            [q_mid, q_home], vmax_rad_s=self.cfg.motion.joint_vmax_rad_s
        )
        return reached

    def _handle_stow_arm(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._send_gripper(0.0)
        ok = self._stow_to_home()
        response.success = ok
        response.message = "stowed to home" if ok else "stow timeout"
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EchoManipulationNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.remove_node(node)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
