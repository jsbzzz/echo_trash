#!/usr/bin/env python3
"""캡처한 실제 통합 테스트 이미지 폴더(raw/*.png)에 여러 모델을 일괄 추론해 시각화 그리드·JSON·리포트를 생성.

실행 예시 (MSI 또는 YOLO 가상환경):
    ~/venvs/yolo/bin/python src/echo_trash_perception/echo_trash_perception/tools/eval_live_samples.py \
        --session-dir datasets/live_benchmark/changro_v1 \
        --models v2_yolo11n v2_yolov8n v2_yolo26n v2_rfdetr_nano \
        --conf 0.45
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

from echo_trash_perception.nodes.perception_node import REPO_ROOT  # noqa: E402
from echo_trash_perception.perceptors.factory import create_perceptor  # noqa: E402

COLORS = {
    "trash_bag": (235, 160, 40),        # BGR cyan-blue
    "parcel_box": (40, 180, 240),       # BGR orange
    "fire_extinguisher": (40, 40, 235), # BGR red
    "bicycle": (220, 60, 220),          # BGR magenta
}


def resolve_from_registry(spec: str) -> Tuple[Path, str]:
    """models/registry.yaml 에서 alias 또는 직접 경로를 해석하여 (가중치 경로, backend) 반환."""
    p = Path(spec).expanduser()
    if p.is_file():
        backend = "rfdetr" if p.suffix.lower() == ".pth" else "yolo"
        return p, backend
    reg_path = REPO_ROOT / "models" / "registry.yaml"
    if reg_path.is_file():
        reg = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
        entry = (reg.get("models") or {}).get(spec)
        if entry:
            for key in ("path", "fallback_path"):
                cand = entry.get(key)
                if not cand:
                    continue
                cp = Path(cand).expanduser()
                if not cp.is_absolute():
                    cp = REPO_ROOT / cp
                if cp.is_file():
                    return cp, entry.get("backend", "yolo")
    raise FileNotFoundError(f"모델을 찾을 수 없습니다: {spec}")


def draw_overlay(rgb_u8: np.ndarray, dets, title: str) -> np.ndarray:
    img = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ov = img.copy()
    for d in dets:
        col = COLORS.get(d.class_name, (0, 255, 0))
        if d.mask is not None and d.mask.shape[:2] == img.shape[:2]:
            ov[d.mask > 0] = (0.55 * ov[d.mask > 0] + 0.45 * np.array(col)).astype(np.uint8)
    img = ov
    for d in dets:
        col = COLORS.get(d.class_name, (0, 255, 0))
        x1, y1, x2, y2 = [int(v) for v in d.bbox_xyxy]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        txt = f"{d.class_name} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), col, -1)
        cv2.putText(img, txt, (x1 + 2, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main() -> None:
    ap = argparse.ArgumentParser(description="캡처한 실프레임 멀티모델 시각화 벤치마크")
    ap.add_argument("--session-dir", required=True, help="live_frame_capturer 저장 폴더 (하위 raw/*.png 사용)")
    ap.add_argument("--models", nargs="+", default=["v2_yolo11n", "v2_yolov8n", "v2_yolo26n", "v2_rfdetr_nano"])
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rows-per-grid", type=int, default=8, help="그리드 1장당 최대 행 수")
    args = ap.parse_args()

    sdir = Path(args.session_dir).resolve()
    raw_dir = sdir / "raw" if (sdir / "raw").is_dir() else sdir
    raw_paths = sorted(raw_dir.glob("*.png"))
    if not raw_paths:
        raise RuntimeError(f"PNG 파일이 없습니다: {raw_dir}")

    out_dir = sdir / f"eval_conf{args.conf:.2f}"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_rgb = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in raw_paths]
    names = [p.name for p in raw_paths]

    preds: Dict[str, List[dict]] = {}
    tiles: Dict[str, List[np.ndarray]] = {}
    summary_rows = []

    for spec in args.models:
        wp, backend = resolve_from_registry(spec)
        rv = "nano" if (backend == "rfdetr" and "nano" in wp.name.lower()) else None
        perc = create_perceptor(str(wp), conf_threshold=args.conf, device=args.device, rfdetr_variant=rv)
        perc.load()
        preds[spec] = []
        tiles[spec] = []
        tb_total = 0
        other_counts: Dict[str, int] = {}
        for im, fn in zip(imgs_rgb, names):
            dets = perc.predict_raw(im)
            c_tb = sum(1 for d in dets if d.class_name == "trash_bag")
            c_ot = len(dets) - c_tb
            tb_total += c_tb
            for d in dets:
                if d.class_name != "trash_bag":
                    other_counts[d.class_name] = other_counts.get(d.class_name, 0) + 1
            preds[spec].append({
                "frame": fn,
                "detections": [
                    {"class": d.class_name, "conf": round(float(d.conf), 4), "bbox": [int(x) for x in d.bbox_xyxy]}
                    for d in dets
                ],
            })
            tiles[spec].append(draw_overlay(im, dets, f"{spec} | tb={c_tb} ot={c_ot}"))
        summary_rows.append((spec, wp.name, tb_total, other_counts))
        print(f"[{spec:16s}] tb={tb_total}/{len(names)} other={other_counts}", flush=True)

    (out_dir / "predictions.json").write_text(
        json.dumps({"conf_threshold": args.conf, "frames": names, "models": preds}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 그리드 이미지 분할 저장 (8행 단위)
    grid_files = []
    scale = 0.58
    for chunk_i in range(0, len(names), args.max_rows_per_grid):
        rows = []
        for i in range(chunk_i, min(chunk_i + args.max_rows_per_grid, len(names))):
            cols = [draw_overlay(imgs_rgb[i], [], f"RAW: {names[i][:-4]}")] + [tiles[m][i] for m in args.models]
            cols = [cv2.resize(c, (int(c.shape[1] * scale), int(c.shape[0] * scale))) for c in cols]
            rows.append(np.hstack(cols))
        grid = np.vstack(rows)
        gname = f"grid_part{chunk_i // args.max_rows_per_grid + 1:02d}.png"
        cv2.imwrite(str(out_dir / gname), grid)
        grid_files.append(gname)

    lines = [
        f"# Live Benchmark Visual Report ({sdir.name})",
        "",
        f"- **프레임 수**: {len(names)}장 (`{raw_dir.name}/`)",
        f"- **Confidence Threshold**: `{args.conf}`",
        f"- **원시 추론 JSON**: [`predictions.json`](predictions.json)",
        "",
        "## 모델별 요약",
        "",
        "| 모델 | 가중치 | `trash_bag` 검출 수 | 기타 클래스 검출 |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for spec, wname, tb_tot, ot in summary_rows:
        lines.append(f"| `{spec}` | `{wname}` | {tb_tot} / {len(names)} | `{ot}` |")
    lines += ["", "## 비교 그리드 이미지", ""]
    for gf in grid_files:
        lines.append(f"- [`{gf}`]({gf})")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] 결과 저장 완료 → {out_dir}")


if __name__ == "__main__":
    main()
