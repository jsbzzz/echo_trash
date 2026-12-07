#!/usr/bin/env python3
"""실제 통합 테스트(또는 ros2 bag 배속 재생) 중 손목 D455 RGB + Instance Segmentation GT 를 동시 캡처하는 ROS 2 노드.

특징:
- cv_bridge 없이 순수 numpy + OpenCV로 디코딩 (NumPy 버전 충돌 없음)
- ros2 bag 오프라인 배속(--rate 3.0~5.0) 재생과 완벽 호환 (RGB ↔ instance_seg 타임스탬프 매칭)
- GT 토픽(/arm_robot/wrist_camera/instance_seg, instance_seg_labels)이 함께 들어오면
  datasets/wrist_v2/ 와 동일한 포맷(images/, masks/*.npy, annotations/*.json, splits.json)으로 자동 저장
  → 별도 변환 없이 benchmark_runner.py 로 정확한 F1 / Precision / Recall / Mask IoU 산출 가능!

키 조작:
    [Space] 또는 [s] : 현재 프레임(+GT) 즉시 저장
    [1] / [2] / [3]  : 저장 태그를 door1 / door2 / door3 으로 전환
    [4] / [0]        : 저장 태그를 grasp(파지중) / corridor(복도) 로 전환
    [g]              : 실시간 GT 마스크 오버레이 표시 토글
    [a]              : 자동 캡처 토글 (기본 2.0초마다 자동 저장)
    [q] 또는 [Esc]   : 종료

녹화 예시 (통합 테스트 실행 중):
    ros2 bag record \
      /arm_robot/wrist_camera/rgb/image_raw \
      /arm_robot/wrist_camera/instance_seg \
      /arm_robot/wrist_camera/instance_seg_labels

오프라인 배속 캡처 예시 (Isaac Sim 꺼도 됨):
    ros2 bag play <bag_dir> --rate 5.0
    python3 src/echo_trash_perception/echo_trash_perception/tools/live_frame_capturer.py --session live_gt_01
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

# 파일 상단 상수 (AGENTS.md 규약 준수)
DEFAULT_RGB_TOPIC = "/arm_robot/wrist_camera/rgb/image_raw"
DEFAULT_DEPTH_TOPIC = "/arm_robot/wrist_camera/depth/image_rect_raw"
DEFAULT_SEG_TOPIC = "/arm_robot/wrist_camera/instance_seg"
DEFAULT_LABELS_TOPIC = "/arm_robot/wrist_camera/instance_seg_labels"
DEFAULT_AUTO_INTERVAL_S = 2.0
MIN_MASK_AREA_PX = 30
MAX_STAMP_DIFF_S = 0.25
from echo_trash_perception.nodes.perception_node import REPO_ROOT  # noqa: E402

TARGET_CLASSES = ("trash_bag", "parcel_box", "fire_extinguisher", "bicycle")
CLASS_TO_ID = {c: i for i, c in enumerate(TARGET_CLASSES)}
CLASS_COLORS_BGR = {
    "trash_bag": (235, 160, 40),
    "parcel_box": (40, 180, 240),
    "fire_extinguisher": (40, 40, 235),
    "bicycle": (220, 60, 220),
}

TAG_KEYS = {
    ord("1"): "door1",
    ord("2"): "door2",
    ord("3"): "door3",
    ord("4"): "grasp",
    ord("0"): "corridor",
}


def _stamp_sec(header) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


def imgmsg_to_bgr(msg: Image) -> Optional[np.ndarray]:
    h, w, enc = msg.height, msg.width, msg.encoding.lower()
    if h == 0 or w == 0 or not msg.data:
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "rgb8":
        return cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if enc == "bgr8":
        return buf.reshape(h, w, 3).copy()
    if enc == "rgba8":
        return cv2.cvtColor(buf.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(buf.reshape(h, w, 4), cv2.COLOR_BGRA2BGR)
    return None


def imgmsg_to_seg(msg: Image) -> Optional[np.ndarray]:
    """instance_seg 토픽(32SC1 또는 16UC1)을 int32 (H, W) ID 맵으로 변환."""
    h, w, enc = msg.height, msg.width, msg.encoding.lower()
    if h == 0 or w == 0 or not msg.data:
        return None
    if enc in ("32sc1", "32uc1"):
        dt = np.int32 if enc == "32sc1" else np.uint32
        return np.frombuffer(msg.data, dtype=dt).reshape(h, w).astype(np.int32).copy()
    if enc == "16uc1":
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w).astype(np.int32).copy()
    return None


def imgmsg_to_depth(msg: Image) -> Optional[np.ndarray]:
    h, w, enc = msg.height, msg.width, msg.encoding.lower()
    if h == 0 or w == 0 or not msg.data:
        return None
    if enc == "32fc1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).copy()
    if enc == "16uc1":
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, w).astype(np.float32) * 0.001
    return None


def _normalize_class_name(raw_val) -> Optional[str]:
    """Isaac Sim instance_seg_labels 값(클래스명·dict·prim경로)을 4클래스 표준명으로 매핑."""
    if isinstance(raw_val, dict):
        raw_val = raw_val.get("class") or raw_val.get("semanticLabel") or ""
    s = str(raw_val).strip().lower()
    if not s or s in ("background", "unlabelled", "unlabeled"):
        return None
    if "trash_bag" in s or "test_bags" in s or "bag_d" in s:
        return "trash_bag"
    if "fire_extinguisher" in s or "extinguish" in s:
        return "fire_extinguisher"
    if "parcel_box" in s or "cardboard" in s:
        return "parcel_box"
    if "bicycle" in s or "bike" in s:
        return "bicycle"
    return None


def extract_gt_instances(
    seg_map: Optional[np.ndarray],
    labels_dict: Optional[Dict],
) -> Tuple[List[dict], List[np.ndarray]]:
    """ID 맵 + 라벨 JSON에서 4클래스 인스턴스 리스트와 bool 마스크 리스트 추출."""
    if seg_map is None or not labels_dict:
        return [], []
    annos: List[dict] = []
    masks: List[np.ndarray] = []
    for k, v in labels_dict.items():
        if k == "time_stamp":
            continue
        cls_name = _normalize_class_name(v)
        if cls_name is None:
            continue
        try:
            inst_id = int(k)
        except ValueError:
            continue
        m = seg_map == inst_id
        area = int(m.sum())
        if area < MIN_MASK_AREA_PX:
            continue
        ys, xs = np.where(m)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        annos.append({
            "class_id": CLASS_TO_ID[cls_name],
            "class_name": cls_name,
            "instance_id": inst_id,
            "bbox_xyxy": [x1, y1, x2, y2],
            "area_px": area,
        })
        masks.append(m)
    return annos, masks


class LiveFrameCapturer(Node):
    """RGB + Instance Segmentation GT (+선택 Depth) 토픽을 구독해 타임스탬프 동기화 버퍼링."""

    def __init__(
        self,
        rgb_topic: str,
        seg_topic: str,
        labels_topic: str,
        depth_topic: str,
        save_depth: bool,
    ) -> None:
        super().__init__("live_frame_capturer")
        self._lock = threading.Lock()
        self.latest_rgb: Optional[Tuple[float, np.ndarray]] = None
        self.seg_buf: deque = deque(maxlen=15)       # (stamp_s, seg_int32)
        self.label_buf: deque = deque(maxlen=15)     # (stamp_s, dict)
        self.latest_depth: Optional[np.ndarray] = None
        self.rx_rgb = 0
        self.rx_seg = 0

        self.create_subscription(Image, rgb_topic, self._on_rgb, qos_profile_sensor_data)
        if seg_topic:
            self.create_subscription(Image, seg_topic, self._on_seg, qos_profile_sensor_data)
        if labels_topic:
            self.create_subscription(String, labels_topic, self._on_labels, qos_profile_sensor_data)
        if save_depth and depth_topic:
            self.create_subscription(Image, depth_topic, self._on_depth, qos_profile_sensor_data)
        self.get_logger().info(f"구독: RGB={rgb_topic}, SEG={seg_topic}, LABELS={labels_topic}")

    def _on_rgb(self, msg: Image) -> None:
        bgr = imgmsg_to_bgr(msg)
        if bgr is None:
            return
        st = _stamp_sec(msg.header)
        with self._lock:
            self.latest_rgb = (st, bgr)
            self.rx_rgb += 1

    def _on_seg(self, msg: Image) -> None:
        seg = imgmsg_to_seg(msg)
        if seg is None:
            return
        st = _stamp_sec(msg.header)
        with self._lock:
            self.seg_buf.append((st, seg))
            self.rx_seg += 1

    def _on_labels(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        ts = d.get("time_stamp") or {}
        st = float(ts.get("sec", 0)) + float(ts.get("nanosec", 0)) * 1e-9
        with self._lock:
            self.label_buf.append((st, d))

    def _on_depth(self, msg: Image) -> None:
        dep = imgmsg_to_depth(msg)
        if dep is not None:
            with self._lock:
                self.latest_depth = dep

    def snapshot(self):
        with self._lock:
            if self.latest_rgb is None:
                return None, None, None, None, 0.0, False
            rgb_st, bgr = self.latest_rgb[0], self.latest_rgb[1].copy()
            seg, seg_dt = None, 999.0
            if self.seg_buf:
                best_s = min(self.seg_buf, key=lambda item: abs(item[0] - rgb_st))
                seg_dt = abs(best_s[0] - rgb_st)
                if seg_dt <= MAX_STAMP_DIFF_S:
                    seg = best_s[1].copy()
            labels = None
            if self.label_buf:
                best_l = min(self.label_buf, key=lambda item: abs(item[0] - rgb_st))
                if abs(best_l[0] - rgb_st) <= MAX_STAMP_DIFF_S or best_l[0] == 0.0:
                    labels = dict(best_l[1])
            dep = None if self.latest_depth is None else self.latest_depth.copy()
            return bgr, seg, labels, dep, seg_dt, (self.rx_seg > 0)


def _draw_hud(
    bgr: np.ndarray,
    tag: str,
    saved: int,
    auto_on: bool,
    show_gt: bool,
    has_gt_topic: bool,
    annos: List[dict],
    masks: List[np.ndarray],
    flash_until: float,
) -> np.ndarray:
    vis = bgr.copy()
    if show_gt and annos:
        ov = vis.copy()
        for a, m in zip(annos, masks):
            col = CLASS_COLORS_BGR.get(a["class_name"], (0, 255, 0))
            if m.shape[:2] == vis.shape[:2]:
                ov[m] = (0.55 * ov[m] + 0.45 * np.array(col)).astype(np.uint8)
        vis = ov
        for a in annos:
            col = CLASS_COLORS_BGR.get(a["class_name"], (0, 255, 0))
            x1, y1, x2, y2 = a["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"GT:{a['class_name']}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 20), -1)
    gt_txt = f"GT:ON({len(annos)})" if (has_gt_topic and show_gt) else ("GT:READY" if has_gt_topic else "GT:NONE")
    gt_col = (80, 230, 255) if has_gt_topic else (140, 140, 140)
    auto_txt = "AUTO:ON" if auto_on else "AUTO:OFF"
    auto_col = (60, 230, 60) if auto_on else (160, 160, 160)
    cv2.putText(vis, f"TAG:[{tag}] SAVED:{saved}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, gt_txt, (w - 235, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gt_col, 2, cv2.LINE_AA)
    cv2.putText(vis, auto_txt, (w - 105, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, auto_col, 2, cv2.LINE_AA)

    cv2.rectangle(vis, (0, h - 26), (w, h), (20, 20, 20), -1)
    cv2.putText(
        vis,
        "[Space/s] Save  [1-3] door1-3 [4] grasp [0] corr  [g] GT  [a] Auto  [q] Quit",
        (8, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    if time.time() < flash_until:
        cv2.rectangle(vis, (2, 2), (w - 3, h - 3), (60, 240, 80), 5)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description="Echo Trash 손목 카메라 RGB + GT 실프레임 캡처 노드 (ros2 bag 배속 호환)")
    ap.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC)
    ap.add_argument("--seg-topic", default=DEFAULT_SEG_TOPIC)
    ap.add_argument("--labels-topic", default=DEFAULT_LABELS_TOPIC)
    ap.add_argument("--depth-topic", default=DEFAULT_DEPTH_TOPIC)
    ap.add_argument("--save-depth", action="store_true")
    ap.add_argument("--session", default="", help="저장 세션 폴더명 (비우면 현재 시각)")
    ap.add_argument("--out-root", default=str(REPO_ROOT / "datasets" / "live_benchmark"))
    ap.add_argument("--auto-interval", type=float, default=DEFAULT_AUTO_INTERVAL_S)
    args = ap.parse_args()

    session_name = args.session.strip() or time.strftime("session_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / session_name
    raw_dir = out_dir / "raw"
    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    anno_dir = out_dir / "annotations"
    depth_dir = out_dir / "depth"
    for d in (raw_dir, img_dir, mask_dir, anno_dir):
        d.mkdir(parents=True, exist_ok=True)
    if args.save_depth:
        depth_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    rclpy.init()
    node = LiveFrameCapturer(args.rgb_topic, args.seg_topic, args.labels_topic, args.depth_topic, args.save_depth)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    win_name = f"Echo Trash Live Capturer ({session_name})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 800, 600)

    tag = "door3"
    saved_ids = sorted([p.stem for p in img_dir.glob("*.png")])
    saved_idx = len(saved_ids)
    auto_on = False
    show_gt = True
    last_auto_t = 0.0
    flash_until = 0.0

    def save_current(bgr, seg, labels, dep, seg_dt, mode: str) -> None:
        nonlocal saved_idx, flash_until
        saved_idx += 1
        ts = time.strftime("%H%M%S")
        stem = f"{saved_idx:03d}_{tag}_{ts}"
        cv2.imwrite(str(raw_dir / f"{stem}.png"), bgr)
        cv2.imwrite(str(img_dir / f"{stem}.png"), bgr)
        dep_rel = None
        if args.save_depth and dep is not None:
            np.save(str(depth_dir / f"{stem}.npy"), dep)
            dep_rel = f"depth/{stem}.npy"

        annos, masks = extract_gt_instances(seg, labels)
        has_gt = seg is not None and labels is not None
        if has_gt:
            h, w = bgr.shape[:2]
            m_arr = np.stack(masks, axis=0).astype(bool) if masks else np.zeros((0, h, w), dtype=bool)
            np.save(str(mask_dir / f"{stem}.npy"), m_arr)
            anno_payload = {
                "frame_id": stem,
                "image_file": f"images/{stem}.png",
                "mask_file": f"masks/{stem}.npy",
                "width": w,
                "height": h,
                "tag": tag,
                "viewpoint": tag,
                "gt_sync_dt_s": round(float(seg_dt), 4),
                "instances": annos,
            }
            (anno_dir / f"{stem}.json").write_text(json.dumps(anno_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_ids.append(stem)
        # splits.json 자동 갱신 → 바로 benchmark_runner.py 입력으로 사용 가능
        (out_dir / "splits.json").write_text(
            json.dumps({"train": [], "val": saved_ids, "test": saved_ids}, indent=2), encoding="utf-8"
        )
        rec = {
            "idx": saved_idx,
            "frame_id": stem,
            "file": f"raw/{stem}.png",
            "depth": dep_rel,
            "tag": tag,
            "mode": mode,
            "has_gt": has_gt,
            "gt_objects": [a["class_name"] for a in annos],
            "gt_sync_dt_s": round(float(seg_dt), 4) if has_gt else None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        flash_until = time.time() + 0.25
        print(f"[CAPTURE #{saved_idx:03d}] {stem}.png ({mode}) | GT={len(annos)} {[a['class_name'] for a in annos]}", flush=True)

    print(f"[INFO] 저장 경로: {out_dir}")
    print("[INFO] 키 안내: [Space/s] 저장 | [1-3] door1~3 | [4] grasp | [0] corridor | [g] GT표시 | [a] 자동 | [q] 종료")

    try:
        while rclpy.ok():
            bgr, seg, labels, dep, seg_dt, has_gt_topic = node.snapshot()
            if bgr is None:
                placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, f"Waiting for {args.rgb_topic} ...", (30, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)
                cv2.imshow(win_name, placeholder)
            else:
                now = time.time()
                if auto_on and (now - last_auto_t) >= args.auto_interval:
                    save_current(bgr, seg, labels, dep, seg_dt, "auto")
                    last_auto_t = now
                annos, masks = extract_gt_instances(seg, labels) if show_gt else ([], [])
                vis = _draw_hud(bgr, tag, saved_idx, auto_on, show_gt, has_gt_topic, annos, masks, flash_until)
                cv2.imshow(win_name, vis)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("s")) and bgr is not None:
                save_current(bgr, seg, labels, dep, seg_dt, "manual")
            elif key in TAG_KEYS:
                tag = TAG_KEYS[key]
                print(f"[TAG] -> {tag}", flush=True)
            elif key == ord("g"):
                show_gt = not show_gt
                print(f"[GT OVERLAY] -> {'ON' if show_gt else 'OFF'}", flush=True)
            elif key == ord("a"):
                auto_on = not auto_on
                last_auto_t = 0.0
                print(f"[AUTO] -> {'ON' if auto_on else 'OFF'} ({args.auto_interval:.1f}s)", flush=True)
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        print(f"\n[DONE] 총 {saved_idx}장 저장 완료 → {out_dir}")


if __name__ == "__main__":
    main()
