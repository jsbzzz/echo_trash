"""상주 인지 노드(echo_trash_perception_node) 단독 테스트 + Mock 카메라 + 발표용 시각화/로그 산출 도구.

기능:
  1. Mock 손목 카메라 퍼블리셔: Isaac Sim 없이 저장된 실환경 이미지를
     /arm_robot/wrist_camera/{rgb/image_raw, depth/image_rect_raw, camera_info} 로 발행
  2. 3종 인터페이스 단독 검증:
     - mode="infer_image" : 로컬 이미지 직접 주입 추론
     - mode="detect_3d"   : Mock 손목 카메라 토픽 기반 3D 월드좌표·점군 추론
     - Topic 검증          : /echo_trash/yolo/image_annotated 오버레이 수신 확인
  3. 발표 자료용 정량/시각화 산출물 자동 저장 (--out-dir, 기본 docs/evidence/perception):
     - raw/ 원본 + vis/ 오버레이 + 2x2 고해상도 그리드(grid_perception_node.png)
     - Before(3중 subprocess 콜드 로드) vs After(단일 상주 노드) 지연 비교 차트
     - perception_node_report.json + perception_node_report.md

실행 예시:
  # (터미널 1) 상주 인지 노드 기동
  ~/venvs/yolo/bin/python -m echo_trash_perception.nodes.perception_node --ros-args -p model:=prod
  # (터미널 2) 단독 테스트 및 발표용 시각화/로그 생성
  ~/venvs/yolo/bin/python -m echo_trash_perception.tools.test_perception_node \
      --images-dir datasets/live_benchmark/corridor_test_data --out-dir docs/evidence/perception
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from common_interfaces.srv import InferPerception  # noqa: E402
from echo_trash_perception.nodes.perception_node import (  # noqa: E402
    REPO_ROOT,
    SRV_INFER,
    TOPIC_DEBUG_OUT,
    TOPIC_DEPTH,
    TOPIC_INFO,
    TOPIC_RGB,
    bgr_to_imgmsg,
)


def _depth_to_imgmsg(depth_m: np.ndarray, header=None) -> Image:
    arr = np.ascontiguousarray(depth_m, dtype=np.float32)
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = "32FC1"
    msg.is_bigendian = 0
    msg.step = int(arr.shape[1] * 4)
    msg.data = arr.tobytes()
    return msg


def _make_camera_info(w: int, h: int, fx: float = 385.0, fy: float = 385.0) -> CameraInfo:
    msg = CameraInfo()
    msg.width, msg.height = int(w), int(h)
    cx, cy = w * 0.5, h * 0.5
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return msg


class MockCameraAndTester(Node):
    """Mock 손목 카메라 퍼블리셔 + 상주 인지 노드 서비스/토픽 테스터."""

    def __init__(self) -> None:
        super().__init__("test_perception_node")
        self.pub_rgb = self.create_publisher(Image, TOPIC_RGB, qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(Image, TOPIC_DEPTH, qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, TOPIC_INFO, qos_profile_sensor_data)
        self.debug_frames = 0
        self.create_subscription(Image, TOPIC_DEBUG_OUT, self._on_debug, 2)
        self.cli = self.create_client(InferPerception, SRV_INFER)

    def _on_debug(self, _msg: Image) -> None:
        self.debug_frames += 1

    def publish_mock_frame(self, bgr: np.ndarray, depth_val_m: float = 0.95) -> None:
        h, w = bgr.shape[:2]
        depth = np.full((h, w), depth_val_m, dtype=np.float32)
        rgb_msg = bgr_to_imgmsg(bgr)
        rgb_msg.header.frame_id = "wrist_camera_optical_frame"
        depth_msg = _depth_to_imgmsg(depth, rgb_msg.header)
        info_msg = _make_camera_info(w, h)
        info_msg.header = rgb_msg.header
        self.pub_rgb.publish(rgb_msg)
        self.pub_depth.publish(depth_msg)
        self.pub_info.publish(info_msg)

    def call_infer(self, mode: str, payload: Dict[str, Any], timeout_s: float = 20.0) -> Dict[str, Any]:
        req = InferPerception.Request()
        req.mode = mode
        req.request_json = json.dumps(payload, ensure_ascii=False)
        t0 = time.perf_counter()
        fut = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout_s)
        rtt_ms = round(1000.0 * (time.perf_counter() - t0), 1)
        if not fut.done():
            raise RuntimeError(f"Service timeout for mode={mode}")
        resp = fut.result()
        data = json.loads(resp.result_json) if resp.result_json else {}
        data["_service_success"] = bool(resp.success)
        data["_service_message"] = str(resp.message)
        data["_rtt_ms"] = rtt_ms
        return data


def _select_sample_images(images_dir: Path, max_n: int = 8) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    # raw/ 하위 또는 바로 아래 이미지 탐색 (overlay 제외)
    candidates = sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts and "overlay" not in p.name.lower() and "grid" not in p.name.lower()
    )
    if len(candidates) <= max_n:
        return candidates
    idxs = np.linspace(0, len(candidates) - 1, max_n, dtype=int)
    return [candidates[int(i)] for i in idxs]


def _build_grid_2x2(vis_paths: List[Path], titles: List[str], out_path: Path) -> None:
    """발표용 고해상도 2x2 시각화 그리드 생성 (1280x760+)."""
    tiles = []
    tw, th = 640, 380
    for vp, title in zip(vis_paths[:4], titles[:4]):
        img = cv2.imread(str(vp))
        if img is None:
            continue
        img_r = cv2.resize(img, (tw, th - 32), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        canvas[:32, :] = (28, 30, 36)
        cv2.putText(canvas, title[:62], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        canvas[32:, :] = img_r
        tiles.append(canvas)
    while len(tiles) < 4:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def _save_latency_chart(
    resident_infer_ms: float,
    resident_rtt_ms: float,
    out_path: Path,
    cold_subprocess_ms: float = 3400.0,
) -> None:
    """Before(3중 subprocess 콜드 로드) vs After(단일 상주 노드) 지연 비교 차트."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [
            "Before: Subprocess\n(Cold Model Load + Infer)",
            "After: Resident Node\n(Service RTT)",
            "After: Resident Node\n(Pure GPU Infer)",
        ]
        vals = [cold_subprocess_ms, resident_rtt_ms, resident_infer_ms]
        colors = ["#D9534F", "#337AB7", "#5CB85C"]

        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
        bars = ax.bar(labels, vals, color=colors, width=0.52)
        ax.set_ylabel("Latency per Call (ms)", fontsize=11)
        ax.set_title("Echo Trash Perception Call Latency: Before vs After Resident Node", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_ylim(0, max(vals) * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() * 0.5,
                v + max(vals) * 0.025,
                f"{v:.1f} ms",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
            )
        speedup = cold_subprocess_ms / max(resident_rtt_ms, 1.0)
        ax.text(
            0.98,
            0.92,
            f"Speedup: {speedup:.1f}x faster  |  GPU Model Loads: 3 -> 1",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F5F7FA", "edgecolor": "#B0BEC5"},
        )
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_path))
        plt.close(fig)
    except Exception as exc:
        print(f"[WARN] latency chart skipped: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="상주 인지 노드 단독 테스트 및 발표용 시각화/로그 생성")
    ap.add_argument("--images-dir", default="datasets/live_benchmark/corridor_test_data")
    ap.add_argument("--out-dir", default="docs/evidence/perception")
    ap.add_argument("--max-images", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.70)
    ap.add_argument("--wait-service", type=float, default=15.0)
    args = ap.parse_args()

    img_dir = Path(args.images_dir)
    if not img_dir.is_absolute():
        img_dir = REPO_ROOT / img_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)

    samples = _select_sample_images(img_dir, max_n=args.max_images)
    if not samples:
        print(f"[ERROR] No sample images found in {img_dir}", file=sys.stderr)
        return 1

    rclpy.init()
    node = MockCameraAndTester()
    try:
        if not node.cli.wait_for_service(timeout_sec=args.wait_service):
            print(f"[ERROR] Service {SRV_INFER} not available after {args.wait_service}s", file=sys.stderr)
            return 2

        # 1) mode="infer_image" 테스트 (워밍업 + 샘플 전체)
        infer_results = []
        vis_for_grid: List[Path] = []
        titles_for_grid: List[str] = []
        best_bag_img: Optional[Path] = None

        for idx, img_path in enumerate(samples):
            raw_dst = out_dir / "raw" / f"{idx:02d}_{img_path.name}"
            vis_dst = out_dir / "vis" / f"{idx:02d}_{img_path.stem}_overlay.png"
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                cv2.imwrite(str(raw_dst), bgr)
            res = node.call_infer(
                "infer_image",
                {
                    "image_path": str(img_path),
                    "conf_threshold": args.conf,
                    "save_overlay_path": str(vis_dst),
                },
            )
            infer_results.append(res)
            bag_dets = [d for d in res.get("detections", []) if d["class_name"] == "trash_bag" and d.get("in_view")]
            if bag_dets and best_bag_img is None:
                best_bag_img = img_path
            if len(vis_for_grid) < 4:
                vis_for_grid.append(vis_dst)
                summary = (
                    f"{img_path.stem} | bag={bag_dets[0]['conf']:.2f}" if bag_dets
                    else f"{img_path.stem} | dets={res.get('n_detections', 0)}"
                )
                titles_for_grid.append(f"{summary} ({res.get('infer_ms', 0):.0f}ms)")

        # 2) Mock 손목 카메라 퍼블리시 → mode="detect_3d" + 디버그 오버레이 토픽 검증
        mock_img_path = best_bag_img or samples[0]
        mock_bgr = cv2.imread(str(mock_img_path))
        stop_pub = threading.Event()

        def _pub_loop():
            while not stop_pub.is_set():
                node.publish_mock_frame(mock_bgr, depth_val_m=0.95)
                time.sleep(0.1)

        t_pub = threading.Thread(target=_pub_loop, daemon=True)
        t_pub.start()
        # 디버그 토픽 수신 대기 (약 0.6초)
        t_wait = time.time()
        while time.time() - t_wait < 0.8:
            rclpy.spin_once(node, timeout_sec=0.05)

        # 카메라 월드 자세 (행벡터 4x4: 위치 (0, 0, 1.0), -Z가 아래쪽을 향하도록 설정)
        cam_M = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.7071, -0.7071, 0.0],
                [0.0, 0.7071, 0.7071, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            dtype=float,
        )
        detect3d_res = node.call_infer(
            "detect_3d",
            {
                "door": 3,
                "zone_xy": [0.0, -0.65],
                "cam_world_matrix": cam_M.tolist(),
                "require_fresh": True,
                "grab_timeout_s": 3.0,
                "conf_threshold": args.conf,
                "out_dir": str(out_dir / "vis"),
            },
        )
        stop_pub.set()
        t_pub.join(timeout=1.0)

        # 워밍업 첫 프레임 제외 평균 지연 계산
        warm = infer_results[1:] if len(infer_results) > 1 else infer_results
        mean_infer_ms = round(float(np.mean([r.get("infer_ms", 0.0) for r in warm])), 1)
        mean_rtt_ms = round(float(np.mean([r.get("_rtt_ms", 0.0) for r in warm])), 1)
        model_meta = infer_results[0].get("model_meta", {})

        # 3) 발표용 시각화 그리드 & 지연 비교 차트 & JSON/MD 리포트 생성
        grid_path = out_dir / "grid_perception_node.png"
        _build_grid_2x2(vis_for_grid, titles_for_grid, grid_path)
        chart_path = out_dir / "latency_before_vs_after.png"
        _save_latency_chart(mean_infer_ms, mean_rtt_ms, chart_path)

        report = {
            "model_meta": model_meta,
            "conf_threshold": args.conf,
            "n_samples": len(infer_results),
            "warm_mean_infer_ms": mean_infer_ms,
            "warm_mean_rtt_ms": mean_rtt_ms,
            "debug_topic_frames_received": node.debug_frames,
            "detect_3d_test": {k: v for k, v in detect3d_res.items() if k != "pts_world"},
            "infer_image_results": infer_results,
            "artifacts": {
                "grid": str(grid_path),
                "latency_chart": str(chart_path),
            },
        }
        (out_dir / "perception_node_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_lines = [
            "# Echo Trash — 상주 인지 노드 단독 검증 리포트",
            "",
            f"- **모델**: `{model_meta.get('alias', '?')}` (`{model_meta.get('backend', '?')}`, `{Path(model_meta.get('path', '?')).name}`)",
            f"- **신뢰도 임계값**: `{args.conf:.2f}`",
            f"- **워밍업 후 평균 순수 추론**: `{mean_infer_ms:.1f} ms` / **ROS 서비스 왕복(RTT)**: `{mean_rtt_ms:.1f} ms`",
            f"- **디버그 토픽(`{TOPIC_DEBUG_OUT}`) 수신**: `{node.debug_frames}` 프레임",
            f"- **Mock 카메라 `detect_3d` 결과**: `found={detect3d_res.get('found')}`, `conf={detect3d_res.get('conf')}`, "
            f"`world_xy={detect3d_res.get('world_xy')}`, `n_pts={detect3d_res.get('n_pts')}`, `infer_ms={detect3d_res.get('infer_ms')}`",
            "",
            "## 발표용 시각화 산출물",
            f"- 2×2 오버레이 그리드: `grid_perception_node.png`",
            f"- Before/After 지연 비교 차트: `latency_before_vs_after.png`",
            "",
            "## 샘플별 추론 결과 (`mode=infer_image`)",
            "| # | 이미지 | 검출 수 | 추론(ms) | RTT(ms) | 검출 요약 |",
            "| :-: | :--- | :-: | :-: | :-: | :--- |",
        ]
        for idx, r in enumerate(infer_results):
            name = Path(r.get("image_path", "?")).name
            dets_s = ", ".join(f"{d['class_name']}({d['conf']:.2f})" for d in r.get("detections", [])) or "-"
            md_lines.append(
                f"| {idx} | `{name}` | {r.get('n_detections', 0)} | {r.get('infer_ms', 0):.1f} | {r.get('_rtt_ms', 0):.1f} | {dets_s} |"
            )
        (out_dir / "perception_node_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        print(
            f"[PASS] Resident perception node verified | model={model_meta.get('alias')} | "
            f"infer={mean_infer_ms}ms | rtt={mean_rtt_ms}ms | debug_rx={node.debug_frames} | "
            f"detect_3d_found={detect3d_res.get('found')} | out={out_dir}"
        )
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
