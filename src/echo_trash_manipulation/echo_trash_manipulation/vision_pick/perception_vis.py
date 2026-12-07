"""M2 인식 모듈 공용 시각화 및 결과 검증 유틸리티 (YOLO / RF-DETR / 신규 모델 공용).

라이브러리 사용:
  from src.part3_perception.vision_pick.perception_vis import (
      render_segmentation_overlay,
      save_segmentation_vis,
      save_model_comparison_grid,
      evaluate_perceptor_on_images,
  )

CLI 사용 (모델 경로 확장자에 따라 YOLO .pt / RF-DETR .pth 자동 분기):
  python3 src/part3_perception/vision_pick/perception_vis.py \
      --model <weights.pt 또는 weights.pth> \
      --images assets/robot/mobile_manipulator/test_results/yolo/door*_rgb.png \
      --out-dir logs/perception_vis
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from echo_trash_manipulation.vision_pick.config import REPO_ROOT, PerceptionConfig  # noqa: E402
from echo_trash_manipulation.vision_pick.perception_rfdetr import create_perceptor  # noqa: E402
from echo_trash_manipulation.vision_pick.perception_yolo import SegmentationResult  # noqa: E402
from echo_trash_manipulation.vision_pick.sensor_interface import SensorFrame  # noqa: E402


def render_segmentation_overlay(
    rgb_u8: np.ndarray,
    seg: Optional[SegmentationResult],
    model_name: str = "",
    infer_ms: Optional[float] = None,
) -> np.ndarray:
    """원본 RGB 위에 raw 마스크(주황) + 침식 최종 마스크(초록) + bbox + 지표를 그린 RGB 이미지 반환."""
    import cv2

    vis = np.asarray(rgb_u8, dtype=np.uint8).copy()
    if seg is not None:
        raw_only = seg.raw_mask & (~seg.eroded_mask)
        vis[raw_only] = (vis[raw_only] * 0.45 + np.array([255, 165, 0]) * 0.55).astype(np.uint8)
        vis[seg.eroded_mask] = (vis[seg.eroded_mask] * 0.45 + np.array([0, 230, 80]) * 0.55).astype(np.uint8)
        x1, y1, x2, y2 = seg.bbox_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 100), 2)
        tag = f"conf={seg.conf:.2f} raw={int(np.sum(seg.raw_mask))} er={int(np.sum(seg.eroded_mask))} pts={len(seg.pts_opt)}"
        cv2.putText(vis, tag, (max(4, x1), max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 100), 2)
    else:
        cv2.putText(vis, "NOT DETECTED", (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 60, 60), 2)

    footer = model_name or "Perceptor"
    if infer_ms is not None:
        footer += f" | {infer_ms:.1f} ms"
    cv2.putText(vis, footer, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
    return vis


def save_segmentation_vis(
    rgb_u8: np.ndarray,
    seg: Optional[SegmentationResult],
    save_path: Path,
    model_name: str = "",
    infer_ms: Optional[float] = None,
) -> Path:
    """단일 모델 시각화 오버레이 PNG 저장."""
    import cv2

    vis = render_segmentation_overlay(rgb_u8, seg, model_name=model_name, infer_ms=infer_ms)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return save_path


def save_model_comparison_grid(
    rgb_u8: np.ndarray,
    results: Dict[str, Tuple[Optional[SegmentationResult], float]],
    save_path: Path,
) -> Path:
    """여러 모델의 결과를 한 장의 가로 비교 이미지로 저장."""
    import cv2

    panels = [
        render_segmentation_overlay(rgb_u8, seg, model_name=name, infer_ms=ms)
        for name, (seg, ms) in results.items()
    ]
    grid = np.concatenate(panels, axis=1)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return save_path


def make_synthetic_sensor_frame(rgb_u8: np.ndarray, depth_const_m: float = 1.2) -> SensorFrame:
    """단독 이미지 검증용 SensorFrame 생성 (수직 하향 가상 Depth = depth_const_m)."""
    H, W = rgb_u8.shape[:2]
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T_wc[:3, 3] = np.array([0.0, 0.0, depth_const_m + 0.20])
    return SensorFrame(
        rgb_u8=rgb_u8,
        depth_m=np.full((H, W), depth_const_m, dtype=np.float32),
        valid_mask=np.ones((H, W), dtype=bool),
        valid_ratio=1.0,
        K=np.array([[300.0, 0.0, W / 2.0], [0.0, 300.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        T_world_cam_opt=T_wc,
        T_base_cam_opt=T_wc.copy(),
        T_world_base=np.eye(4, dtype=np.float64),
        timestamp_s=0.0,
    )


def evaluate_perceptor_on_images(
    perceptor: Any,
    image_paths: Iterable[Path],
    out_dir: Path,
    model_name: str = "",
) -> List[Dict[str, Any]]:
    """임의 Perceptor를 이미지 리스트에 일괄 적용하고 PNG + summary.json + 콘솔 리포트 출력."""
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    perceptor.load()

    records: List[Dict[str, Any]] = []
    print(f"\n[PerceptionVis] model={model_name or type(perceptor).__name__}, out_dir={out_dir}")
    print(f"{'Image':24s} | {'Det':3s} | {'Conf':6s} | {'RawPx':6s} | {'ErodPx':6s} | {'Time(ms)':8s} | Saved")
    print("-" * 92)

    for p in image_paths:
        p = Path(p)
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = make_synthetic_sensor_frame(rgb)
        t0 = time.perf_counter()
        seg = perceptor.detect(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        out_png = out_dir / f"{p.stem}_vis.png"
        save_segmentation_vis(rgb, seg, out_png, model_name=model_name or p.name, infer_ms=dt_ms)
        rec = {
            "image": p.name,
            "detected": seg is not None,
            "conf": round(float(seg.conf), 4) if seg is not None else 0.0,
            "raw_px": int(np.sum(seg.raw_mask)) if seg is not None else 0,
            "eroded_px": int(np.sum(seg.eroded_mask)) if seg is not None else 0,
            "pts": int(len(seg.pts_opt)) if seg is not None else 0,
            "infer_ms": round(dt_ms, 2),
            "vis_png": str(out_png),
        }
        records.append(rec)
        print(
            f"{p.name:24s} | {'YES' if rec['detected'] else 'NO ':3s} | "
            f"{rec['conf']:6.3f} | {rec['raw_px']:6d} | {rec['eroded_px']:6d} | {rec['infer_ms']:8.1f} | {out_png.name}"
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    det_cnt = sum(1 for r in records if r["detected"])
    print(f"Summary: {det_cnt}/{len(records)} detected -> {summary_path}")
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal M2 perception visualization & verification CLI")
    ap.add_argument("--model", required=True, help="Model weights path (.pt for YOLO, .pth for RF-DETR)")
    ap.add_argument("--images", nargs="+", required=True, help="Image paths or glob patterns")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "logs/perception_vis"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    img_paths: List[Path] = []
    for pat in args.images:
        matched = sorted(glob.glob(pat))
        img_paths.extend(Path(m) for m in matched) if matched else img_paths.append(Path(pat))

    cfg = PerceptionConfig(yolo_model_path=args.model, conf_threshold=args.conf)
    perceptor = create_perceptor(cfg)
    evaluate_perceptor_on_images(perceptor, img_paths, Path(args.out_dir), model_name=Path(args.model).name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
