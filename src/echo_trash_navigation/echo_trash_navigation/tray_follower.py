"""Tray AMR 추종 노드 — Arm AMR 이 Nav2 로 움직이면 Tray AMR 이 지나간 길을 그대로 따라온다 (Part 1 검증용, 11-30 jhk).
만차 복귀 때는 /echo_trash/follow_mode = "arm_follows_tray" 로 역할을 바꿔 Arm 이 Tray 를 따라옴 (코드의 arm=앞장, tray=따라옴).

왜 이렇게?
  - Arm AMR 위치는 ICD 에 이미 있는 /arm_robot/odom (Topic: 계속 흘러오는 방송) 을 그대로 듣는다 → 새 토픽/ICD 변경 없음.
  - Arm 이 지나간 자리를 '빵부스러기(breadcrumb)'처럼 쌓고, Tray 는 그 길을 순서대로 밟는다.
    → 목표점으로 직선으로 가면 복도 모서리에서 벽을 긁지만, 같은 길을 따라가면 Arm 이 통과한 곳만 지나감.
  - 주행 중에는 길 위에서 FOLLOW_GAP_M 만큼 뒤에 머물고, Arm 이 멈추면 바로 뒤 일렬(DOCK_GAP_M) 로 붙는다
    (재배치 데모에서 확인한 Tray 일렬 배치 = 적재 후보가 제일 많은 배치).
  - 앞이 막히면(라이다) 또는 Arm 과 너무 가까우면 정지.

좌표: Isaac odom 은 각 로봇 '시작 자세' 기준 → 각 config 의 SPAWN_ELEVATOR 로 월드 좌표로 바꿔 비교.

실행 (Isaac 과 같은 ROS_DOMAIN_ID, 저장소 루트):
  source scripts/ros_net_env.sh 87
  python3 isaac_sim/nav2_test/tray_follower.py
"""
from __future__ import annotations

import importlib.util
import math
import sys
from collections import deque
from pathlib import Path

import rclpy
import rclpy.parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

# ---------------------------------------------------------------------------
# 설정 상수 (단위: m, rad, s) — 모두 ROS 파라미터로도 바꿀 수 있음
# ---------------------------------------------------------------------------
TOPIC_ARM_ODOM = "/arm_robot/odom"      # ICD
TOPIC_TRAY_ODOM = "/tray_robot/odom"    # ICD
TOPIC_TRAY_SCAN = "/tray_robot/scan"    # ICD
TOPIC_TRAY_CMD_VEL = "/tray_robot/cmd_vel"  # ICD
TOPIC_ARM_SCAN = "/arm_robot/scan"      # ICD
TOPIC_ARM_CMD_VEL = "/arm_robot/cmd_vel"   # ICD
# 역할 전환 (11-30): 만차 복귀 때는 Tray 가 앞장, Arm 이 따라옴. mission_runner 가 보냄 (검증용 내부 토픽, ICD 아님)
#   "tray_follows_arm"(기본) | "arm_follows_tray" | "off"
TOPIC_FOLLOW_MODE = "/echo_trash/follow_mode"

FOLLOW_GAP_M = 1.10        # Arm 주행 중: 길을 따라 이만큼 뒤 (중심-중심). 1차 1.30 → 출발 대기 줄이려 1.10
DOCK_GAP_M = 0.85          # Arm 정지 후: 바로 뒤 일렬 간격 (spawn_bags.TRAY_BEHIND_M 과 같음, 차체 틈 ~10 cm)
MIN_GAP_M = 0.78           # 직선 거리 이보다 가까우면 무조건 정지 (차체 길이 0.80 m 기준)
CRUMB_STEP_M = 0.05        # 빵부스러기 간격
CRUMB_REACHED_M = 0.25     # 이만큼 가까워지면 그 점은 지나간 것으로
ARM_STOPPED_V = 0.02       # Arm 속도가 이보다 작으면 '정지'
ARM_STOPPED_HOLD_S = 1.0   # 이 시간 동안 정지 상태여야 도킹 시작
MAX_V = 0.50               # Nav2 vx_max(0.4) 보다 약간 빠르게 → 벌어진 간격을 따라잡음 (1차 0.40 에선 최대 3.19 m 벌어짐)
MIN_V = 0.05               # 조향 스크립트가 0.03 m/s 미만 반전은 무시
MAX_W = 0.60
ROTATE_IN_PLACE_RAD = math.radians(50.0)  # (미사용, 1차 방식) 4륜 조향이라 제자리 회전 대신 옆으로 바로 출발
POS_TOL_M = 0.04
YAW_TOL_RAD = math.radians(3.0)
FRONT_STOP_M = 0.35        # 진행 방향(옆으로 갈 땐 옆) 라이다 최소 거리 (라이다 기준)
FRONT_CONE_RAD = math.radians(25.0)
CTRL_HZ = 20.0
ODOM_TIMEOUT_S = 0.5


def _load_spawn(rel: str, fallback):
    """config 파일의 SPAWN_ELEVATOR 를 읽음 (값은 한 곳에서만 관리). 못 읽으면 fallback."""
    from echo_trash_navigation.coords import find_repo_root

    root = find_repo_root(Path(__file__).resolve())
    fp = root / rel
    try:
        sys.path.insert(0, str(root / "assets/robot/mobile_manipulator"))
        spec = importlib.util.spec_from_file_location("_cfg_" + fp.stem, fp)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return tuple(m.SPAWN_ELEVATOR)
    except Exception as e:  # noqa: BLE001
        print(f"[follow] {rel} 읽기 실패({e}) → 기본값 {fallback}")
        return fallback


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class TrayFollower(Node):
    def __init__(self):
        # use_sim_time: Isaac /clock 기준 시간 → Isaac 이 실시간보다 느려도(팀원 Isaac 동시 실행 등) 판단 시간이 정확
        super().__init__("tray_follower", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        arm_sp = _load_spawn("assets/robot/mobile_manipulator/mm_config.py", (-7.5, 2.3, 180.0))
        tray_sp = _load_spawn("assets/robot/tray_amr/tray_config.py", (-7.5, 3.05, 180.0))
        p = self.declare_parameter
        self.arm_spawn = [float(v) for v in p("arm_spawn", list(arm_sp)).value]      # x, y, yaw_deg
        self.tray_spawn = [float(v) for v in p("tray_spawn", list(tray_sp)).value]
        self.follow_gap = p("follow_gap_m", FOLLOW_GAP_M).value
        self.dock_gap = p("dock_gap_m", DOCK_GAP_M).value
        self.min_gap = p("min_gap_m", MIN_GAP_M).value
        self.max_v = p("max_v", MAX_V).value

        self.arm = None    # (x, y, yaw, speed, stamp) 월드
        self.tray = None
        self.crumbs: deque = deque()          # Arm 이 지나간 월드 좌표 (오래된 것 → 최근)
        self.arm_stop_since = None
        self.mode = "WAIT"
        self._last_log = 0.0

        # 아래 코드에서 self.arm = 앞장(leader), self.tray = 따라오는 쪽(follower). 기본은 Arm 앞장 / Tray 따라옴
        self.follow_mode = "tray_follows_arm"
        self.scans = {}
        self.create_subscription(Odometry, TOPIC_ARM_ODOM, lambda m: self._on_odom("arm", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, TOPIC_TRAY_ODOM, lambda m: self._on_odom("tray", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, TOPIC_TRAY_SCAN, lambda m: self.scans.__setitem__("tray", m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, TOPIC_ARM_SCAN, lambda m: self.scans.__setitem__("arm", m), qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_FOLLOW_MODE, self._on_mode, 10)
        self.pubs = {"tray": self.create_publisher(Twist, TOPIC_TRAY_CMD_VEL, 10),
                     "arm": self.create_publisher(Twist, TOPIC_ARM_CMD_VEL, 10)}
        self.create_timer(1.0 / CTRL_HZ, self._tick)
        self.get_logger().info(f"Tray 추종 시작: Arm 시작 {self.arm_spawn}, Tray 시작 {self.tray_spawn}, "
                               f"주행 간격 {self.follow_gap} m / 정지 후 일렬 {self.dock_gap} m")

    # --- odom(시작 자세 기준) → 월드 --------------------------------------
    @staticmethod
    def _to_world(msg: Odometry, sp):
        c, s = math.cos(math.radians(sp[2])), math.sin(math.radians(sp[2]))
        px, py = msg.pose.pose.position.x, msg.pose.pose.position.y
        v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        return (sp[0] + c * px - s * py, sp[1] + s * px + c * py,
                _wrap(math.radians(sp[2]) + _yaw(msg.pose.pose.orientation)), v)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _roles(self):
        """(앞장 로봇, 따라오는 로봇) 이름."""
        return ("tray", "arm") if self.follow_mode == "arm_follows_tray" else ("arm", "tray")

    def _on_mode(self, msg: String):
        m = msg.data.strip()
        if m not in ("tray_follows_arm", "arm_follows_tray", "off") or m == self.follow_mode:
            return
        self._send()                       # 지금 따라오던 로봇 정지
        self.follow_mode = m
        self.crumbs.clear(); self.arm = self.tray = None; self.arm_stop_since = None
        self.get_logger().info(f"역할 전환 → {m} (앞장 {self._roles()[0]}, 따라옴 {self._roles()[1]})")

    def _on_odom(self, who, msg):
        sp = self.arm_spawn if who == "arm" else self.tray_spawn
        x, y, yaw, v = self._to_world(msg, sp)
        leader, _ = self._roles()
        if who == leader:
            self.arm = (x, y, yaw, v, self._now())
            if not self.crumbs or math.hypot(x - self.crumbs[-1][0], y - self.crumbs[-1][1]) >= CRUMB_STEP_M:
                self.crumbs.append((x, y))
        else:
            self.tray = (x, y, yaw, v, self._now())

    def _clear_dist(self, dir_body: float) -> float:
        """몸 기준 진행 방향 dir_body(rad) ±FRONT_CONE_RAD 안의 라이다 최소 거리."""
        msg = self.scans.get(self._roles()[1])   # 따라오는 로봇의 라이다
        if msg is None:
            return math.inf
        m = math.inf
        for i, r in enumerate(msg.ranges):
            a = _wrap(msg.angle_min + i * msg.angle_increment - dir_body)
            if abs(a) <= FRONT_CONE_RAD and msg.range_min < r < msg.range_max:
                m = min(m, r)
        return m

    # --- 제어 ---------------------------------------------------------------
    def _send(self, vx=0.0, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pubs[self._roles()[1]].publish(t)

    def _trail_goal(self, gap):
        """Arm 에서 길(빵부스러기)을 거꾸로 gap 만큼 거슬러 간 점의 인덱스."""
        ax, ay = self.arm[0], self.arm[1]
        acc, px, py = 0.0, ax, ay
        for i in range(len(self.crumbs) - 1, -1, -1):
            cx, cy = self.crumbs[i]
            acc += math.hypot(cx - px, cy - py)
            px, py = cx, cy
            if acc >= gap:
                return i
        return None   # 아직 Arm 이 gap 만큼 안 움직임

    def _tick(self):
        now = self._now()
        if self.follow_mode == "off":
            return
        if self.arm is None or self.tray is None or now - self.arm[4] > ODOM_TIMEOUT_S or now - self.tray[4] > ODOM_TIMEOUT_S:
            self._send(); self._set_mode("WAIT(odom 없음)"); return
        ax, ay, ayaw, av, _ = self.arm
        tx, ty, tyaw, _, _ = self.tray
        direct = math.hypot(ax - tx, ay - ty)

        # Arm 정지 판정 (일정 시간 유지돼야 도킹)
        if av < ARM_STOPPED_V:
            self.arm_stop_since = self.arm_stop_since or now
        else:
            self.arm_stop_since = None
        arm_parked = self.arm_stop_since is not None and now - self.arm_stop_since >= ARM_STOPPED_HOLD_S

        # 지나간 빵부스러기 버리기 (Tray 가 밟은 점 이전은 필요 없음)
        while len(self.crumbs) > 1 and math.hypot(self.crumbs[0][0] - tx, self.crumbs[0][1] - ty) < CRUMB_REACHED_M:
            self.crumbs.popleft()

        if arm_parked:
            # 길 끝 = 앞장 로봇 옆 자리 (dock_gap). 앞장의 앞·뒤·왼·오른쪽 중 따라오는 로봇이 지금 있는 쪽에 붙음
            #   - 옆 파지(Arm 이 복도 방향): Tray 는 Arm 뒤 = 예전과 같음
            #   - 정면 파지(Arm 만 봉투 쪽으로 90° 돌아섬, 11-30 사용자 ②안): Tray 는 Arm 옆(복도 방향) → 복도 일렬 유지
            #   - 복귀: Tray 가 후진으로 앞장 → Tray 의 '앞'쪽
            # 방향: 앞장 방향 + 90° 단위 중 지금 방향에 가장 가까운 것 → 따라오는 로봇은 회전하지 않음 (Tray 는 복도 방향 그대로)
            q = math.pi / 2
            dock_dir = ayaw + q * round(_wrap(math.atan2(ty - ay, tx - ax) - ayaw) / q)
            gx, gy = ax + math.cos(dock_dir) * self.dock_gap, ay + math.sin(dock_dir) * self.dock_gap
            gyaw = _wrap(ayaw + q * round(_wrap(tyaw - ayaw) / q))
            # 길 위 남은 점이 많으면(=아직 멀다) 길을 먼저 따라감
            gi = self._trail_goal(self.dock_gap + 0.30)
            if gi is not None and gi > 0:
                self._drive_to(self.crumbs[0], "FOLLOW(정지한 Arm 쪽으로)", direct)
            else:
                self._dock(gx, gy, gyaw, direct)
            return

        gi = self._trail_goal(self.follow_gap)
        if gi is None:
            self._send(); self._set_mode("HOLD(Arm 과 간격 부족)"); return
        # 길 위 목표점까지 남은 점이 없으면(=이미 gap 만큼 뒤) 정지
        if gi == 0 and math.hypot(self.crumbs[0][0] - tx, self.crumbs[0][1] - ty) < CRUMB_REACHED_M:
            self._send(); self._set_mode("HOLD(간격 유지)"); return
        self._drive_to(self.crumbs[0], "FOLLOW", direct)

    def _drive_to(self, pt, mode, direct):
        """길 위 점 pt 로 이동. 4륜 조향이라 돌지 않고 그 방향으로 바로 감 (옆·대각선), 차 방향은 가면서 길 방향으로 천천히 맞춤."""
        tx, ty, tyaw, _, _ = self.tray
        if direct < self.min_gap:
            self._send(); self._set_mode("STOP(Arm 너무 가까움)"); return
        dx, dy = pt[0] - tx, pt[1] - ty
        dir_body = _wrap(math.atan2(dy, dx) - tyaw)       # 몸 기준 가야 할 방향
        clear = self._clear_dist(dir_body)
        if clear < FRONT_STOP_M:
            self._send(); self._set_mode(f"STOP(진행 방향 장애물 {clear:.2f} m)"); return
        # 남은 간격(Arm 거리 - 최소 간격)에 비례한 속도 → Arm 이 멀어지면 빨라지고(최대 0.5), 가까워지면 느려짐
        slack = max(0.0, direct - self.min_gap)
        v = max(MIN_V, min(self.max_v, 0.8 * slack))
        # 차 방향: 출동 때는 길 방향을 보도록 천천히 돌림.
        # 복귀(arm_follows_tray) 때는 돌리지 않고 그 방향으로 그대로 후진·옆 이동 (11-30 사용자: 4륜 조향 장점 활용)
        #   돌리면서 뒤로 가라고 하면 바퀴 조향이 계속 바뀌어 80 s 동안 0.1 m 밖에 못 감 (1차 시험)
        wz = 0.0 if self.follow_mode == "arm_follows_tray" else max(-MAX_W, min(MAX_W, 1.0 * dir_body))
        self._send(vx=v * math.cos(dir_body), vy=v * math.sin(dir_body), wz=wz)
        self._set_mode(mode if abs(dir_body) < math.radians(30) else mode + "/옆이동")

    def _dock(self, gx, gy, gyaw, direct):
        """Arm 바로 뒤 일렬 자리로 홀로노믹 이동 (4륜 조향: 옆으로도 감) → 방향 맞춤."""
        tx, ty, tyaw, _, _ = self.tray
        ex, ey = gx - tx, gy - ty
        dist = math.hypot(ex, ey)
        yerr = _wrap(gyaw - tyaw)
        if dist < POS_TOL_M and abs(yerr) < YAW_TOL_RAD:
            self._send(); self._set_mode("DOCKED(일렬 정렬 완료)"); return
        if direct < self.min_gap and dist > POS_TOL_M:
            # 1차 시험: Arm 옆에 붙은 채 여기서 계속 멈춰 도킹 못 함 → Arm 반대쪽으로 천천히 물러나 간격부터 확보
            ax, ay = self.arm[0], self.arm[1]
            ux, uy = (tx - ax) / max(direct, 1e-6), (ty - ay) / max(direct, 1e-6)
            c, s = math.cos(tyaw), math.sin(tyaw)
            sp = 0.08
            self._send(vx=sp * (c * ux + s * uy), vy=sp * (-s * ux + c * uy))
            self._set_mode("BACKOFF(Arm 너무 가까움 → 물러남)"); return
        if dist >= POS_TOL_M:
            c, s = math.cos(tyaw), math.sin(tyaw)
            bx, by = c * ex + s * ey, -s * ex + c * ey      # 몸 기준 오차
            sp = max(MIN_V, min(0.20, 0.8 * dist))
            self._send(vx=sp * bx / dist, vy=sp * by / dist, wz=max(-MAX_W, min(MAX_W, 0.8 * yerr)))
            self._set_mode(f"DOCK(남은 {dist:.2f} m)")
        else:
            self._send(wz=max(-MAX_W, min(MAX_W, 1.2 * yerr))); self._set_mode("DOCK(방향 맞춤)")

    def _set_mode(self, m):
        now = self._now()
        key = m.split("(")[0]
        if key != self.mode.split("(")[0] or now - self._last_log > 2.0:
            ax, ay = self.arm[:2] if self.arm else (float("nan"),) * 2
            tx, ty = self.tray[:2] if self.tray else (float("nan"),) * 2
            self.get_logger().info(f"[{m}] Arm ({ax:.2f},{ay:.2f}) Tray ({tx:.2f},{ty:.2f}) "
                                   f"거리 {math.hypot(ax - tx, ay - ty):.2f} m, 길 점 {len(self.crumbs)}")
            self._last_log = now
        self.mode = m


def main():
    rclpy.init()
    n = TrayFollower()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n._send()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
