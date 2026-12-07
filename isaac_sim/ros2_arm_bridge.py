"""Isaac Sim 내부 경량 ROS 2 조작 브리지 (표준 메시지만 사용 → Python 3.11/3.12 ABI 무관).

Phase 3 핵심 설계:
  - Isaac Sim 내부에서는 `common_interfaces`를 전혀 import 하지 않고,
    ROS 2 표준 메시지(`JointState`, `JointTrajectory`, `Float64MultiArray`, `Trigger`)만 사용합니다.
  - 따라서 외부 ROS 2(`echo_trash_manipulation_node`)는 TCP 8226 코드 소켓 없이
    표준 토픽·서비스만으로 시뮬레이터를 완전히 제어할 수 있습니다.

노출 인터페이스:
  PUB  /arm_robot/joint_states                  (sensor_msgs/JointState)
  PUB  /arm_robot/gripper/contact_forces        (std_msgs/Float64MultiArray: [f_neg_N, f_pos_N])
  SUB  /arm_robot/arm_controller/joint_trajectory (trajectory_msgs/JointTrajectory)
  SUB  /arm_robot/gripper_controller/commands   (std_msgs/Float64MultiArray: [slide_neg_m, slide_pos_m])
  SRV  /sim/reset_scene                         (std_srvs/Trigger)
"""
from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

ARM_JOINTS: Tuple[str, ...] = (
    "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"
)
GRIPPER_JOINTS: Tuple[str, ...] = (
    "FingerNegativeSlide", "FingerPositiveSlide"
)

TOPIC_JOINT_STATES = "/arm_robot/joint_states"
TOPIC_CONTACT_FORCES = "/arm_robot/gripper/contact_forces"
TOPIC_ARM_TRAJ = "/arm_robot/arm_controller/joint_trajectory"
TOPIC_GRIPPER_CMD = "/arm_robot/gripper_controller/commands"
SRV_RESET_SCENE = "/sim/reset_scene"
SRV_PRESS_PREFIX = "/sim/press_button"
SRV_DISABLE_INTERLOCK = "/sim/tray/disable_interlock"
SRV_ELEV_ARM_UPRIGHT = "/sim/elevator/arm_upright"
SRV_ELEV_ARM_FOLD = "/sim/elevator/arm_fold"
SRV_ELEV_RELEASE = "/sim/elevator/release"
INTERLOCK_ATTR = "/World/tray_amr/steering_wheel_controller/load_interlock.inputs:enabled"
PRESS_BUTTONS: Tuple[str, ...] = ("hall_upper", "hall_lower", "car")

WRIST_CAM_PRIM = (
    "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/"
    "Camera_OmniVision_OV9782_Color"
)
FRAME_ARM_BASE = "arm_robot/base_link"
FRAME_ARM_BASE_ALIAS = "arm_base_link"
FRAME_WRIST_OPTICAL = "wrist_camera_color_optical_frame"

# USD 카메라(+X 우, +Y 상, -Z 전방) -> ROS 광학 프레임(+X 우, +Y 하, +Z 전방)
_R_USD_TO_OPTICAL = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> Tuple[float, float, float, float]:
    """3x3 회전 행렬 → 단위 쿼터니언 (x, y, z, w)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= max(1e-12, float(np.linalg.norm(q)))
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


class _TrajectoryInterpolator:
    """수신한 JointTrajectory를 시뮬 시간 기준으로 선형 보간하는 경량 보간기."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._times: List[float] = []
        self._points: List[np.ndarray] = []
        self._q_start: Optional[np.ndarray] = None
        self._t0: float = 0.0
        self._active: bool = False

    def set_trajectory(
        self,
        q_current: np.ndarray,
        times_s: Sequence[float],
        points_rad: Sequence[np.ndarray],
        sim_time_s: float,
    ) -> None:
        with self._lock:
            self._q_start = np.asarray(q_current, dtype=np.float64).copy()
            self._times = [0.0] + [max(1e-3, float(t)) for t in times_s]
            self._points = [self._q_start] + [np.asarray(p, dtype=np.float64).copy() for p in points_rad]
            self._t0 = float(sim_time_s)
            self._active = len(self._points) >= 2

    def sample(self, sim_time_s: float) -> Optional[np.ndarray]:
        with self._lock:
            if not self._active or not self._points:
                return None
            elapsed = max(0.0, float(sim_time_s) - self._t0)
            if elapsed >= self._times[-1]:
                return self._points[-1].copy()
            for i in range(len(self._times) - 1):
                t_a, t_b = self._times[i], self._times[i + 1]
                if t_a <= elapsed <= t_b:
                    alpha = (elapsed - t_a) / max(1e-6, t_b - t_a)
                    return (1.0 - alpha) * self._points[i] + alpha * self._points[i + 1]
            return self._points[-1].copy()

    def clear(self) -> None:
        with self._lock:
            self._active = False
            self._times.clear()
            self._points.clear()


class IsaacRos2ArmBridge:
    """Isaac Sim ArticulationView ↔ 표준 ROS 2 토픽/서비스 브리지."""

    def __init__(
        self,
        base_link_path: str = "/World/arm_amr/base_link",
        arm_prim_path: str = "/World/arm_amr/m0609_2fgp20",
        publish_hz: float = 50.0,
        reset_callback: Optional[Callable[[], Tuple[bool, str]]] = None,
    ) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
        from std_srvs.srv import Trigger
        from trajectory_msgs.msg import JointTrajectory

        self._base_link_path = base_link_path
        self._arm_prim_path = arm_prim_path
        self._pub_period_s = 1.0 / max(1.0, float(publish_hz))
        self._reset_cb = reset_callback
        self._last_pub_wall = 0.0
        self._sim_time_s = 0.0

        self._art_view = None
        self._cv_neg = None
        self._cv_pos = None
        self._idx0 = np.array([0], dtype=np.int32)
        self._arm_idx: Optional[np.ndarray] = None
        self._grip_idx: Optional[np.ndarray] = None
        self._grip_target: Optional[np.ndarray] = None
        self._pending_lock = threading.Lock()
        self._pending_traj: Optional[Tuple[List[float], List[np.ndarray]]] = None
        self._interp = _TrajectoryInterpolator()
        self._reset_req_ev = threading.Event()
        self._reset_done_ev = threading.Event()
        self._reset_result: Tuple[bool, str] = (True, "ok")
        self._press_lock = threading.Lock()
        self._press_req_btn: Optional[str] = None
        self._press_done_ev = threading.Event()
        self._press_result: Tuple[bool, str] = (True, "ok")
        self._cmd_lock = threading.Lock()
        self._pending_sim_cmd: Optional[str] = None
        self._cmd_done_ev = threading.Event()
        self._cmd_result: Tuple[bool, str] = (True, "ok")
        self._arm_pose_waiting: bool = False

        if not rclpy.ok():
            rclpy.init()
        from tf2_ros import TransformBroadcaster

        self._node = Node("isaac_ros2_arm_bridge")
        self._tf_bcast = TransformBroadcaster(self._node)
        self._pub_js = self._node.create_publisher(JointState, TOPIC_JOINT_STATES, qos_profile_sensor_data)
        self._pub_force = self._node.create_publisher(Float64MultiArray, TOPIC_CONTACT_FORCES, qos_profile_sensor_data)
        self._node.create_subscription(JointTrajectory, TOPIC_ARM_TRAJ, self._on_trajectory, 10)
        self._node.create_subscription(Float64MultiArray, TOPIC_GRIPPER_CMD, self._on_gripper_cmd, 10)
        self._node.create_service(Trigger, SRV_RESET_SCENE, self._on_reset_scene)
        self._node.create_service(Trigger, SRV_DISABLE_INTERLOCK, lambda req, resp: self._on_sim_cmd("disable_interlock", resp, 10.0))
        self._node.create_service(Trigger, SRV_ELEV_ARM_UPRIGHT, lambda req, resp: self._on_sim_cmd("arm_upright", resp, 30.0))
        self._node.create_service(Trigger, SRV_ELEV_ARM_FOLD, lambda req, resp: self._on_sim_cmd("arm_fold", resp, 30.0))
        self._node.create_service(Trigger, SRV_ELEV_RELEASE, lambda req, resp: self._on_sim_cmd("elev_release", resp, 10.0))
        for btn in PRESS_BUTTONS:
            self._node.create_service(
                Trigger, f"{SRV_PRESS_PREFIX}/{btn}",
                lambda req, resp, b=btn: self._on_press_button(b, req, resp),
            )

        self._spin_stop = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        self._node.get_logger().info("[ISAAC_ARM_BRIDGE] 표준 ROS 2 조작 브리지 초기화 완료")

    def _spin_loop(self) -> None:
        import rclpy
        while not self._spin_stop.is_set() and rclpy.ok():
            try:
                rclpy.spin_once(self._node, timeout_sec=0.02)
            except Exception:  # noqa: BLE001
                break

    def bind_physics_views(self) -> bool:
        """Timeline Play 이후 PhysX ArticulationView / RigidContactView 바인딩."""
        from isaacsim.core.simulation_manager import SimulationManager

        sv = SimulationManager.get_physics_sim_view()
        if sv is None:
            return False
        art = sv.create_articulation_view(self._base_link_path)
        dofs = list(art.shared_metatype.dof_names)
        self._arm_idx = np.array([dofs.index(j) for j in ARM_JOINTS], dtype=np.int32)
        self._grip_idx = np.array([dofs.index(j) for j in GRIPPER_JOINTS], dtype=np.int32)
        self._art_view = art
        self._cv_neg = sv.create_rigid_contact_view(f"{self._arm_prim_path}/Tool_2FGP20/FingerNegative", [])
        self._cv_pos = sv.create_rigid_contact_view(f"{self._arm_prim_path}/Tool_2FGP20/FingerPositive", [])
        self._node.get_logger().info(
            f"[ISAAC_ARM_BRIDGE] PhysX 뷰 바인딩 완료 (arm_idx={self._arm_idx.tolist()}, grip_idx={self._grip_idx.tolist()})"
        )
        return True

    def _read_arm_positions(self) -> Optional[np.ndarray]:
        if self._art_view is None or self._arm_idx is None:
            return None
        q_all = self._art_view.get_dof_positions().reshape(-1)
        return q_all[self._arm_idx].astype(np.float64)

    def _on_trajectory(self, msg) -> None:
        # 주의: 이 콜백은 _spin_thread에서 실행되므로 PhysX API(self._art_view)를 직접 호출하지 않고
        # 큐에만 저장한 뒤 메인 스레드 step()에서 안전하게 적용합니다.
        if not msg.points:
            return
        name_map = {n: i for i, n in enumerate(msg.joint_names)}
        if not all(j in name_map for j in ARM_JOINTS):
            return
        order = [name_map[j] for j in ARM_JOINTS]
        times = [float(p.time_from_start.sec) + float(p.time_from_start.nanosec) * 1e-9 for p in msg.points]
        pts = [np.array([p.positions[i] for i in order], dtype=np.float64) for p in msg.points]
        with self._pending_lock:
            self._pending_traj = (times, pts)

    def _on_gripper_cmd(self, msg) -> None:
        if len(msg.data) >= 2:
            with self._pending_lock:
                self._grip_target = np.array([float(msg.data[0]), float(msg.data[1])], dtype=np.float64)

    def _on_reset_scene(self, _req, resp):
        self._interp.clear()
        with self._pending_lock:
            self._pending_traj = None
            self._grip_target = None
        if self._reset_cb is not None:
            self._reset_done_ev.clear()
            self._reset_req_ev.set()
            if self._reset_done_ev.wait(timeout=30.0):
                resp.success, resp.message = self._reset_result
            else:
                resp.success = False
                resp.message = "scene reset timed out waiting for main thread"
        else:
            resp.success = True
            resp.message = "bridge state cleared (no scene reset callback registered)"
        return resp

    def _on_sim_cmd(self, cmd: str, resp, timeout_s: float = 20.0):
        with self._cmd_lock:
            self._pending_sim_cmd = cmd
            self._cmd_done_ev.clear()
        if self._cmd_done_ev.wait(timeout=timeout_s):
            resp.success, resp.message = self._cmd_result
        else:
            resp.success = False
            resp.message = f"sim_cmd({cmd}) timeout"
        return resp

    def _poll_sim_cmd(self) -> None:
        """메인 스레드에서 인터록 해제 · 엘리베이터 승하차 팔 자세 · 제어기 해제 처리."""
        import builtins

        with self._cmd_lock:
            cmd = self._pending_sim_cmd
        if cmd is None:
            return

        if cmd == "disable_interlock":
            try:
                import omni.graph.core as og
                og.Controller.attribute(INTERLOCK_ATTR).set(False)
                val = og.Controller.attribute(INTERLOCK_ATTR).get()
                self._cmd_result = (True, f"interlock={val}")
            except Exception as exc:  # noqa: BLE001
                self._cmd_result = (False, f"interlock error: {exc}")
            with self._cmd_lock:
                self._pending_sim_cmd = None
            self._cmd_done_ev.set()
            return

        elev = getattr(builtins, "_elev_robot", None)
        if elev is None:
            self._cmd_result = (False, "elevator_robot not loaded")
            with self._cmd_lock:
                self._pending_sim_cmd = None
            self._cmd_done_ev.set()
            return

        if cmd == "elev_release":
            try:
                elev.release()
                self._cmd_result = (True, "elevator_robot released")
            except Exception as exc:  # noqa: BLE001
                self._cmd_result = (False, f"release error: {exc}")
            with self._cmd_lock:
                self._pending_sim_cmd = None
            self._cmd_done_ev.set()
            return

        if cmd in ("arm_upright", "arm_fold"):
            upright = cmd == "arm_upright"
            if not self._arm_pose_waiting:
                try:
                    elev.set_arm_travel_pose(upright)
                    self._arm_pose_waiting = True
                except Exception as exc:  # noqa: BLE001
                    self._cmd_result = (False, f"set_arm_travel_pose error: {exc}")
                    with self._cmd_lock:
                        self._pending_sim_cmd = None
                    self._cmd_done_ev.set()
                return
            st = elev.presser.travel_pose_status()
            if st.get("phase") == "done":
                self._arm_pose_waiting = False
                self._cmd_result = (True, f"arm_travel_pose(upright={upright}) done")
                with self._cmd_lock:
                    self._pending_sim_cmd = None
                self._cmd_done_ev.set()

    def _on_press_button(self, which: str, _req, resp):
        with self._press_lock:
            self._press_req_btn = which
            self._press_done_ev.clear()
        if self._press_done_ev.wait(timeout=90.0):
            resp.success, resp.message = self._press_result
        else:
            resp.success = False
            resp.message = f"press_button({which}) timeout"
        return resp

    def _get_sim_time_msg(self):
        """OmniGraph `/clock`과 동일한 시뮬레이션 타임스탬프 반환 (wall-clock과 섞여 TF_OLD_DATA 방지)."""
        from builtin_interfaces.msg import Time as TimeMsg
        try:
            import omni.timeline
            t_s = float(omni.timeline.get_timeline_interface().get_current_time())
        except Exception:  # noqa: BLE001
            t_s = float(self._sim_time_s)
        t_s = max(0.0, t_s)
        sec = int(t_s)
        nsec = int(round((t_s - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        return TimeMsg(sec=sec, nanosec=nsec)

    def _publish_wrist_and_base_tf(self, stamp) -> None:
        """손목 카메라 광학 프레임 및 arm_base_link 별칭 TF 발행 (메인 스레드)."""
        import omni.usd
        from geometry_msgs.msg import TransformStamped
        from pxr import UsdGeom

        st = omni.usd.get_context().get_stage()
        if st is None:
            return
        tfs = []

        # 1) arm_robot/base_link -> arm_base_link (항등 별칭)
        tf_alias = TransformStamped()
        tf_alias.header.stamp = stamp
        tf_alias.header.frame_id = FRAME_ARM_BASE
        tf_alias.child_frame_id = FRAME_ARM_BASE_ALIAS
        tf_alias.transform.rotation.w = 1.0
        tfs.append(tf_alias)

        # 2) arm_robot/base_link -> wrist_camera_color_optical_frame (실시간 관절 FK 반영)
        p_arm = st.GetPrimAtPath(self._base_link_path)
        p_cam = st.GetPrimAtPath(WRIST_CAM_PRIM)
        if p_arm.IsValid() and p_cam.IsValid():
            xc = UsdGeom.XformCache()
            T_w_arm = np.array(xc.GetLocalToWorldTransform(p_arm), dtype=np.float64).T
            T_w_cam_usd = np.array(xc.GetLocalToWorldTransform(p_cam), dtype=np.float64).T
            T_w_cam_opt = T_w_cam_usd.copy()
            T_w_cam_opt[:3, :3] = T_w_cam_usd[:3, :3] @ _R_USD_TO_OPTICAL
            T_arm_cam = np.linalg.inv(T_w_arm) @ T_w_cam_opt
            qx, qy, qz, qw = _rotmat_to_quat_xyzw(T_arm_cam[:3, :3])
            tf_cam = TransformStamped()
            tf_cam.header.stamp = stamp
            tf_cam.header.frame_id = FRAME_ARM_BASE
            tf_cam.child_frame_id = FRAME_WRIST_OPTICAL
            tf_cam.transform.translation.x = float(T_arm_cam[0, 3])
            tf_cam.transform.translation.y = float(T_arm_cam[1, 3])
            tf_cam.transform.translation.z = float(T_arm_cam[2, 3])
            tf_cam.transform.rotation.x = qx
            tf_cam.transform.rotation.y = qy
            tf_cam.transform.rotation.z = qz
            tf_cam.transform.rotation.w = qw
            tfs.append(tf_cam)

        if tfs:
            self._tf_bcast.sendTransform(tfs)

    def _poll_elevator_press(self) -> None:
        """메인 스레드에서 엘리베이터 버튼 누르기 요청 시작 및 완료 감지."""
        import builtins

        with self._press_lock:
            btn = self._press_req_btn
        if btn is None:
            return
        elev = getattr(builtins, "_elev_robot", None)
        if elev is None:
            self._press_result = (False, "elevator_robot not loaded in Isaac Sim")
            with self._press_lock:
                self._press_req_btn = None
            self._press_done_ev.set()
            return

        state = getattr(builtins, "_elev_press", None)
        if not isinstance(state, dict) or state.get("_bridge_btn") != btn:
            try:
                elev.press(btn)
                st_cur = getattr(builtins, "_elev_press", {})
                if isinstance(st_cur, dict):
                    st_cur["_bridge_btn"] = btn
            except Exception as exc:  # noqa: BLE001
                self._press_result = (False, f"elev.press({btn}) error: {exc}")
                with self._press_lock:
                    self._press_req_btn = None
                self._press_done_ev.set()
            return

        ph = state.get("phase") or ""
        if ph == "done":
            self._press_result = (True, f"{btn} pressed")
            with self._press_lock:
                self._press_req_btn = None
            self._press_done_ev.set()
        elif ph == "failed":
            self._press_result = (False, f"{btn} failed: {state.get('msg')}")
            with self._press_lock:
                self._press_req_btn = None
            self._press_done_ev.set()

    def step(self, dt: float) -> None:
        """매 시뮬레이션 스텝(메인 스레드)에서 호출: 보간 목표 적용 + 상태/접촉력/TF ROS 2 발행."""
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        # 0) 메인 스레드에서 안전하게 씬 리셋 / 엘리베이터 버튼 처리
        if self._reset_req_ev.is_set():
            self._reset_req_ev.clear()
            try:
                ok, message = self._reset_cb()
                self._reset_result = (bool(ok), str(message))
            except Exception as exc:  # noqa: BLE001
                self._reset_result = (False, f"reset failed: {exc}")
            finally:
                self._reset_done_ev.set()
            return

        self._poll_sim_cmd()
        self._poll_elevator_press()

        self._sim_time_s += float(dt)
        if self._art_view is None:
            return

        # 1) 수신된 새 궤적을 메인 스레드에서 현재 관절각 기준으로 보간기 초기화
        with self._pending_lock:
            pending = self._pending_traj
            self._pending_traj = None
            grip_tgt = self._grip_target.copy() if self._grip_target is not None else None

        if pending is not None:
            times, pts = pending
            q_cur = self._read_arm_positions()
            if q_cur is None:
                q_cur = pts[0]
            self._interp.set_trajectory(q_cur, times, pts, self._sim_time_s)

        # 2) 보간된 팔·그리퍼 목표각 적용 (PhysX ArticulationView 규격: (1, N) float32 + indices)
        q_arm_tgt = self._interp.sample(self._sim_time_s)
        if q_arm_tgt is not None or grip_tgt is not None:
            tg = self._art_view.get_dof_position_targets().reshape(1, -1).copy()
            if q_arm_tgt is not None and self._arm_idx is not None:
                tg[0, self._arm_idx] = q_arm_tgt.astype(np.float32)
            if grip_tgt is not None and self._grip_idx is not None:
                tg[0, self._grip_idx] = grip_tgt.astype(np.float32)
            self._art_view.set_dof_position_targets(tg, self._idx0)

        # 2) 상태·접촉력 주기 발행
        now_wall = time.monotonic()
        if now_wall - self._last_pub_wall < self._pub_period_s:
            return
        self._last_pub_wall = now_wall

        q_all = self._art_view.get_dof_positions().reshape(-1)
        now_stamp = self._get_sim_time_msg()
        js = JointState()
        js.header.stamp = now_stamp
        js.name = list(ARM_JOINTS) + list(GRIPPER_JOINTS)
        js.position = [float(q_all[i]) for i in self._arm_idx] + [float(q_all[i]) for i in self._grip_idx]
        self._pub_js.publish(js)

        self._publish_wrist_and_base_tf(now_stamp)

        f_neg = float(np.linalg.norm(self._cv_neg.get_net_contact_forces(dt))) if self._cv_neg is not None else 0.0
        f_pos = float(np.linalg.norm(self._cv_pos.get_net_contact_forces(dt))) if self._cv_pos is not None else 0.0
        fm = Float64MultiArray()
        fm.data = [f_neg, f_pos]
        self._pub_force.publish(fm)

    def shutdown(self) -> None:
        self._spin_stop.set()
        self._spin_thread.join(timeout=1.0)
        self._node.destroy_node()
