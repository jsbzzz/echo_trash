"""vision_pick 단일 설정 모듈.

원칙:
- 모든 물리량 단위는 SI(m, rad, s)로 통일한다. (도 단위는 변수명 끝에 `_deg` 명시)
- 매직 넘버(상판 높이, D455 Min-Z, 침식 커널, 충돌 박스, 관찰 높이, cmd_vel 제한 등)는
  반드시 이 파일의 dataclass로만 관리한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


def _find_repo_root(start: Path) -> Path:
    import os
    env_root = os.environ.get("ECHO_TRASH_ROOT", "").strip()
    if env_root:
        ep = Path(env_root).expanduser().resolve()
        if (ep / "models").is_dir() and (ep / "assets").is_dir():
            return ep
    cwd = Path.cwd().resolve()
    for p in (start, *start.parents, cwd, *cwd.parents):
        if (p / "models").is_dir() and (p / "assets").is_dir():
            return p
    return start.parents[min(4, len(start.parents) - 1)]


REPO_ROOT = _find_repo_root(Path(__file__).resolve())


@dataclass(frozen=True)
class CameraConfig:
    """손목 Intel RealSense D455 설정 (mobile_manipulator_m0609c.usd 기준)."""

    # Color Prim 단일 RenderProduct에 rgb + distance_to_image_plane 동시 바인딩 -> 1:1 Aligned Depth
    color_prim_path: str = (
        "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/"
        "Camera_OmniVision_OV9782_Color"
    )
    pseudo_depth_prim_path: str = (
        "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/"
        "Camera_Pseudo_Depth"
    )
    resolution: Tuple[int, int] = (640, 480)   # (width, height)
    min_depth_m: float = 0.52                  # D455 Min-Z 하드웨어 제약 (<= 0.52m 무효 처리)
    max_depth_m: float = 4.00                  # 유효 최대 깊이 (>= 4.0m 무효 처리)
    observe_height_min_m: float = 0.60         # OBSERVE_REFINE 권장 카메라-바닥 최소 거리
    observe_height_max_m: float = 0.90         # OBSERVE_REFINE 권장 카메라-바닥 최대 거리
    stop_settle_s: float = 0.35                # Stop-and-Capture 정지 안정화 대기 시간
    max_joint_vel_for_capture_rad_s: float = 0.02
    max_base_vel_for_capture_m_s: float = 0.01


@dataclass(frozen=True)
class PerceptionConfig:
    """M2 YOLO-Seg + 적응형 마스크 침식 + IQR/MAD 이상치 제거 설정 (Algo 1)."""

    yolo_model_path: str = str(
        REPO_ROOT / "models/legacy/echo_trash_yolov8n_seg_v6.pt"
    )
    conf_threshold: float = 0.25
    target_class_ids: Tuple[int, ...] = ()     # 빈 튜플 = 모든 클래스 허용 (단일 클래스 모델)
    # 적응형 침식: k = clip(int(min(mask_w, mask_h) * ratio), k_min, k_max) (홀수)
    erode_size_ratio: float = 0.12
    erode_kernel_min_px: int = 3
    erode_kernel_max_px: int = 9
    min_eroded_pixels: int = 30                # 침식 후 픽셀 미만이면 침식 전 마스크로 폴백
    iqr_multiplier: float = 1.5                # 깊이/월드 Z 이상치 제거 IQR 계수
    depth_percentile_low: float = 25.0         # 물체 상단부 대표 깊이 백분위수 (%)


@dataclass(frozen=True)
class EstimatorConfig:
    """M3 3D 파지 포즈 추정 및 다중 프레임 융합 설정 (Algo 2)."""

    num_frames: int = 5                        # Look-then-Move 중앙값/원형평균 프레임 수 (N=5)
    max_pos_std_m: float = 0.015               # 다중 프레임 위치 표준편차 허용 상한 (초과 시 재관측)
    floor_z_m: float = 0.0                     # 바닥 높이 (world/base_link 기준)
    floor_point_margin_m: float = 0.025        # 바닥 노이즈 점 제거 하한
    z_surface_percentile: float = 75.0         # 물체 윗면 높이 추정 백분위수 (70~80%)
    d_insert_m: float = 0.145                  # 촉각 종료 심층 하강 목표 깊이 (과삽입 방지 균형점)
    finger_floor_clearance_m: float = 0.110    # TCP 하한 클램핑 (핑거 끝 = TCP - 0.060m -> 바닥 여유 5.0cm 보장)
    min_valid_points: int = 30                 # 3D 복원 최소 유효 점 개수
    max_gripper_open_m: float = 0.330          # 2FGP20 안전 최대 개방폭 (실측 0.350m - 2cm)
    use_min_area_rect_center: bool = True      # True: 2D 외곽(minAreaRect) 중심으로 경사면 밀집 편향 감소
    width_occlusion_scale: float = 1.12        # 단일 시점 가려짐 보정 폭 계수


@dataclass(frozen=True)
class RobotGeometryConfig:
    """최신 origin/jhk Arm AMR (M0609 + 2FGP20 + D455, 팔 바닥 z=0.62m) 기하·충돌 설정."""

    robot_root_path: str = "/World/arm_amr"
    base_link_path: str = "/World/arm_amr/base_link"
    arm_prim_path: str = "/World/arm_amr/m0609_2fgp20"
    arm_base_link_name: str = "base_link_0"
    arm_joints: Tuple[str, ...] = (
        "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"
    )
    gripper_joints: Tuple[str, ...] = ("FingerNegativeSlide", "FingerPositiveSlide")

    # base_link 기준 차체 + 상판(2-박스) 충돌 AABB (m)
    arm_base_z_m: float = 0.620
    chassis_aabb_min: Tuple[float, float, float] = (-0.430, -0.300, -0.050)
    chassis_aabb_max: Tuple[float, float, float] = (+0.415, +0.300, +0.375)
    stand_box1_min: Tuple[float, float, float] = (-0.375, -0.260, +0.270)
    stand_box1_max: Tuple[float, float, float] = (+0.345, +0.260, +0.460)
    stand_box2_min: Tuple[float, float, float] = (-0.290, -0.225, +0.450)
    stand_box2_max: Tuple[float, float, float] = (+0.260, +0.225, +0.610)

    # Tool_2FGP20/Housing 로컬 프레임 기준 공구 + D455 하우징(124x26x29mm + 마운트) OBB (m)
    tcp_in_housing_m: Tuple[float, float, float] = (0.295, 0.0, 0.0)
    housing_obb_min: Tuple[float, float, float] = (-0.020, -0.205, -0.095)
    housing_obb_max: Tuple[float, float, float] = (+0.140, +0.205, +0.145)
    finger_obb_min: Tuple[float, float, float] = (+0.130, -0.235, -0.075)
    finger_obb_max: Tuple[float, float, float] = (+0.355, +0.235, +0.075)
    d455_obb_min: Tuple[float, float, float] = (+0.070, -0.075, +0.095)
    d455_obb_max: Tuple[float, float, float] = (+0.135, +0.075, +0.150)

    min_body_clearance_m: float = 0.015
    target_pad_force_n: float = 85.0


@dataclass(frozen=True)
class BasePositioningConfig:
    """M4 높이 단차 도넛 반경 및 cmd_vel AMR 접근 제어 설정 (Algo 3)."""

    r_deck_edge_m: float = 0.415               # base_link 중심 ~ 앞 범퍼/상판 외곽 거리
    d_deck_margin_m: float = 0.205             # 링크/그리퍼 상판 간섭 여유 -> r_min ≈ 0.62m
    arm_eff_reach_m: float = 0.900             # M0609 유효 리치 R_eff
    alpha_margin: float = 0.92                 # 특이점 회피 축소 계수 (H=0.62, L_ee=0.295 기준)
    target_reach_ratio: float = 0.72           # r_opt = r_min + ratio * (r_max - r_min) (~0.76m 여유 확보)

    # cmd_vel P-제어 파라미터 (ROS 2 /arm_robot/cmd_vel 규격 동일)
    cmd_vel_topic: str = "/arm_robot/cmd_vel"
    max_linear_vel_m_s: float = 0.25
    max_angular_vel_rad_s: float = 0.45
    pos_tolerance_m: float = 0.015             # 정밀 정차 오차 1.5cm (백오프 부족 방지)
    yaw_tolerance_rad: float = 0.05236         # 3.0 deg
    approach_timeout_s: float = 15.0


@dataclass(frozen=True)
class MotionConfig:
    """M5 모션 제어 및 파지 시퀀스 파라미터 (Algo 4~5)."""

    # M0609 inline_gripper + D455(pitch +10°): j2 + j3 + j5 = 170° -> 완벽 수직 하향(Optical +Z = [0,0,-1])
    # (0, 5, 75, 0, 90, -180): 카메라 높이 ~0.95m -> 봉투(0.34m) 꼭대기까지 ~0.61m > 0.52m(D455 Min-Z)
    observe_joints_deg: Tuple[float, ...] = (0.0, 5.0, 75.0, 0.0, 90.0, 180.0)
    home_joints_deg: Tuple[float, ...] = (0.0, -55.0, 135.0, 0.0, 10.0, 180.0)
    pre_grasp_offset_z_m: float = 0.14         # 물체 상방 +0.12~0.15m
    lift_offset_z_m: float = 0.30
    retreat_offset_z_m: float = 0.15           # SAFE_RETREAT 수직 상승 높이
    cartesian_step_m: float = 0.015            # 수직 선형 보간 간격 (1~2cm)
    joint_vmax_rad_s: float = 0.85
    descend_vmax_rad_s: float = 0.40
    ee_pos_tol_m: float = 0.015
    ee_rot_tol_rad: float = 0.05236            # 3.0 deg
    early_contact_force_n: float = 12.0        # 심층 하강 중 봉투 접촉 감지 시 즉시 닫기 전환 임계치 (N)
    grasp_success_force_n: float = 20.0
    gripper_slide_closed_m: float = 0.128      # 완전 닫힘 한계 (허공 파지 판별 기준)
    gripper_width_eps_m: float = 0.008
    close_timeout_s: float = 3.5
    move_timeout_s: float = 15.0
    perceive_timeout_s: float = 5.0
    # Track A 접근각 완화 설정 ("vertical_only" | "pitch_fallback" | "pitch_rescan")
    approach_mode: str = "vertical_only"
    pitch_candidates_near_deg: Tuple[float, ...] = (90.0, 76.0, 66.0, 56.0, 46.0)
    pitch_candidates_far_deg: Tuple[float, ...] = (74.0, 64.0, 54.0, 44.0, 90.0)
    pitch_far_thresh_m: float = 0.74
    enable_horiz_finger_fallback: bool = True
    rescan_standoff_m: float = 0.36            # 재스캔 시 D455 Min-Z(0.52m) 이상 확보용 후퇴 거리


@dataclass(frozen=True)
class VisionPickConfig:
    """전체 파이프라인 통합 설정 루트."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    robot: RobotGeometryConfig = field(default_factory=RobotGeometryConfig)
    base_pos: BasePositioningConfig = field(default_factory=BasePositioningConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    dry_run: bool = True
    max_retries: int = 2
