"""mission_runner.py(전체 시나리오)용 vision_pick 풀 알고리즘(인식 + 파지 + Tray 바구니 적재) 브리지.

- 지원 vp_mode (A/B 비교용):
  1) "pitch_fallback" (Track A - 초기 수직 PCA 재사용 + 3단계 접근각 완화, 베이스 재배치 없음)
  2) "pitch_rescan"   (Track A - 경사 진입각 채택 시 해당 각도에서 D455 재스캔·PCA 보정 후 재계획)
  3) "vertical_repos" (Track B - 수직 90° 고정 + M4 베이스 재배치)
- 구조 (12-02 jhk 정리): 이 파일 = 바깥(호스트) 쪽 — 인자 정리·Isaac 소켓 호출·실시간 로그·결과 기록.
  Isaac 안에서 도는 알고리즘 본체는 `isaac_pick_job.py` (보통 파이썬 모듈, 단계별 함수).
  예전에는 본체 약 700줄이 이 파일의 f-문자열이었음.
- YOLO-Seg(M2)는 이 파일(바깥, ~/venvs/yolo 파이썬)에서 돌림 — Isaac 파이썬엔 ultralytics 없음 (우리 yolo_detect 와 같은 방식).
  Isaac 이 촬영할 때마다 멈춤 → 프레임 .npz → 여기서 YOLO → segs .npz → Isaac 이어서 (isaac_pick_job.start/resume).
- 실행 (어댑터가 부름, YOLO 가상환경 파이썬으로):
    ~/venvs/yolo/bin/python -m src.part3_perception.vision_pick.nav_vision_bridge --door Door_2_South --target -3.07,-2.91 \
        [--slot 0] [--model v9경로|v6|v2] [--vp-mode pitch_fallback] [--gt-bag-path /World/...] [--run-dir ...]
  마지막 줄 'VP_RESULT:{json}' 이 결과.
- 모든 실행은 `captures/vision_pick/scenario_runs/<YYYYMMDD_HHMMSS>_<git_sha>_<vp_mode>/`에
  3-패널 리포트 이미지(RGB+Mask | Depth | XY 2D PCA), 파지 스냅샷, `results.json`, 누적 `history.csv`를 자동 저장한다.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import REPO_ROOT  # noqa: E402
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from .report_viz import get_git_run_info, make_run_dir_name  # noqa: E402

HISTORY_FIELDS = [
    "timestamp",
    "git_sha",
    "git_subject",
    "run_id",
    "vp_mode",
    "door",
    "ok",
    "reason",
    "used_strategy",
    "used_pitch_deg",
    "repositioned",
    "rescan_applied",
    "rescan_delta_pos_cm",
    "rescan_delta_yaw_deg",
    "min_clr_cm",
    "grip_why",
    "forces_n",
    "lift_forces_n",
    "force_hold_steps",
    "drop_ik_ok",
    "drop_pitch_deg",
    "gt_pos_err_cm",
    "gt_bag_dz_cm",
    "gt_in_basket",
    "elapsed_s",
    "observe_img",
    "rescan_img",
    "grasp_img",
    "kin_img",
    "ts_img",
]


def _append_run_logs(
    run_dir: Path,
    git_sha: str,
    git_subject: str,
    vp_mode: str,
    door_name: str,
    payload: Dict[str, Any],
    elapsed_s: float,
) -> None:
    """실행 결과를 run_dir/results.json 및 scenario_runs/history.csv에 누적 기록."""
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record["git_sha"] = git_sha
    record["git_subject"] = git_subject
    record["run_id"] = run_dir.name
    record["vp_mode"] = vp_mode
    record["door"] = door_name
    record["elapsed_s"] = round(elapsed_s, 2)

    results_json = run_dir / "results.json"
    existing = []
    if results_json.is_file():
        try:
            existing = json.loads(results_json.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing.append(record)
    results_json.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    history_csv = run_dir.parent / "history.csv"
    write_hdr = not history_csv.is_file()
    with history_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if write_hdr:
            w.writeheader()
        w.writerow({k: record.get(k, "") for k in HISTORY_FIELDS})


MODEL_FILES = {
    "v6": REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt",
    "v2": REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt",
}
EXEC_TIMEOUT_S = 140.0          # Isaac 한 단계(촬영까지·파지 전체) 최대

# Isaac 에 보내는 짧은 호출 코드. 시작 때만 모듈 캐시를 지움 (Isaac Kit 이 구버전 .pyc 재사용하는 현상 차단)
_STUB_HEAD = r"""
import importlib, json, os, shutil, sys
_repo = __REPO__
_pkg_root = os.path.join(_repo, "src", "echo_trash_manipulation")
for _p in (_repo, _pkg_root):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
if __FRESH__:
    shutil.rmtree(os.path.join(_pkg_root, "echo_trash_manipulation", "vision_pick", "__pycache__"), ignore_errors=True)
    for _mk in [k for k in list(sys.modules) if k == "echo_trash_manipulation.vision_pick" or k.startswith("echo_trash_manipulation.vision_pick.")]:
        del sys.modules[_mk]
    importlib.invalidate_caches()
from echo_trash_manipulation.vision_pick import isaac_pick_job as _J
"""


def resolve_model(model_name: str) -> str:
    """'v6'·'v2' → 저장소 파일, 그 밖에는 경로로 봄 (v9 는 어댑터가 경로로 넘김)"""
    return str(MODEL_FILES.get(model_name, model_name))


def _isaac_step(host: str, port: int, call: str, fresh: bool = False) -> Dict[str, Any]:
    """isaac_pick_job.<call> 실행 → 결과 dict. 소켓 오류·Isaac 예외면 {'error': ...}"""
    code = (_STUB_HEAD.replace("__REPO__", repr(str(REPO_ROOT))).replace("__FRESH__", "True" if fresh else "False")
            + f"print('VP_STEP:' + json.dumps(_J.{call}, default=str))\n")
    try:
        res = exec_remote(code, host=host, port=port, timeout=EXEC_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        return {"error": f"socket: {e!r}"}
    if res.get("traceback"):
        return {"error": "\n".join(res["traceback"])[-1500:]}
    lines = [l for l in (res.get("output") or "").splitlines() if l.startswith("VP_STEP:")]
    if not lines:
        return {"error": "빈 응답: " + (res.get("output") or "")[-300:]}
    return json.loads(lines[-1][len("VP_STEP:"):])


def _tail_live_log(path: Path, start_off: int, stop_evt: threading.Event,
                   on_line: Optional[Callable[[str], None]]) -> None:
    """Isaac 쪽이 쓰는 live_trace.log 를 0.2 s 마다 읽어 [VP-LIVE] 로 출력"""
    off = start_off
    while not stop_evt.is_set():
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as f:
                    f.seek(off)
                    chunk = f.read()
                    off = f.tell()
                for ln in chunk.splitlines():
                    if ln.strip():
                        print(f"[VP-LIVE] {ln}", flush=True)
                        if on_line is not None:
                            on_line(ln)
            except Exception:
                pass
        stop_evt.wait(0.2)


class ResidentPerceptionClient:
    """상주 인지 노드(/echo_trash/perception/infer, mode=segment_frames) 경량 클라이언트.
    상주 노드가 떠 있으면 모델 중복 로드 없이 ~40ms 내에 세그멘테이션을 수행한다."""

    def __init__(self, bag_class: str = "trash_bag", wait_s: float = 1.5) -> None:
        self.bag_class = bag_class
        self._ok = False
        self._node = None
        self._cli = None
        self._own_rclpy = False
        try:
            import rclpy
            from common_interfaces.srv import InferPerception

            if not rclpy.ok():
                rclpy.init()
                self._own_rclpy = True
            self._rclpy = rclpy
            self._srv_type = InferPerception
            self._node = rclpy.create_node("vision_pick_perception_client")
            self._cli = self._node.create_client(InferPerception, "/echo_trash/perception/infer")
            self._ok = bool(self._cli.wait_for_service(timeout_sec=wait_s))
            if not self._ok:
                self.close()
        except Exception:
            self.close()

    @property
    def available(self) -> bool:
        return self._ok

    def detect_file(self, frames_file: str, target_xy_world=None) -> str:
        req = self._srv_type.Request()
        req.mode = "segment_frames"
        req.request_json = json.dumps(
            {
                "frames_file": str(frames_file),
                "target_xy_world": [float(target_xy_world[0]), float(target_xy_world[1])] if target_xy_world else None,
                "bag_class": self.bag_class,
            },
            ensure_ascii=False,
        )
        fut = self._cli.call_async(req)
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=30.0)
        if not fut.done():
            raise RuntimeError("상주 인지 노드 segment_frames 응답 시간 초과")
        resp = fut.result()
        if not resp.success:
            raise RuntimeError(f"상주 인지 노드 오류: {resp.message}")
        data = json.loads(resp.result_json)
        return str(data["segs_file"])

    def close(self) -> None:
        self._ok = False
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._own_rclpy:
            try:
                self._rclpy.try_shutdown()
            except Exception:
                pass
            self._own_rclpy = False


class BagDetector:
    """M2 YOLO-Seg (바깥 파이썬). 4클래스 모델이면 봉투 클래스만, 목표 봉투 근처 우선"""

    def __init__(self, model_path: str, bag_class: str = "trash_bag") -> None:
        from dataclasses import replace

        from .config import VisionPickConfig
        from .perception_rfdetr import RfDetrSegPerceptor, create_perceptor
        cfg = VisionPickConfig().perception
        env_conf = os.environ.get("ECHO_VISION_CONF", "0.70").strip()
        if env_conf:
            cfg = replace(cfg, conf_threshold=float(env_conf))
        self.per = create_perceptor(replace(cfg, yolo_model_path=model_path))
        if isinstance(self.per, RfDetrSegPerceptor):
            self.per.target_class_name = bag_class
        self.per.load()
        names = getattr(self.per._model, "names", {}) or {}
        ids = tuple(int(k) for k, n in names.items() if n == bag_class)
        # v9 는 그리퍼 손가락을 fire_extinguisher 로 높게 잡음 → 봉투 클래스만
        if ids:
            self.per.cfg = replace(self.per.cfg, target_class_ids=ids)
        self.class_ids = ids if ids else (bag_class,)

    def detect_file(self, frames_file: str, target_xy_world=None) -> str:
        from .frame_io import load_frames, save_segs
        frames = load_frames(frames_file)
        segs = [self.per.detect(f, target_xy_world=target_xy_world) for f in frames]
        return save_segs(frames_file.replace("_frames.npz", "_segs.npz"), segs)


def run_full_vision_pick_and_load(
    host: str,
    port: int,
    door_name: str,
    slot_idx: int = 0,
    model_name: str = "v6",
    vp_mode: str = "pitch_fallback",
    run_dir: Optional[str] = None,
    on_live_line: Optional[Callable[[str], None]] = None,
    target_xy_world: Optional[tuple] = None,
    gt_bag_path: Optional[str] = None,
    bag_class: str = "trash_bag",
    resident_infer_fn: Optional[Callable[[str, Optional[tuple], str], str]] = None,
) -> Dict[str, Any]:
    """vision_pick 풀 알고리즘(M1~M6)으로 파지 후 Tray AMR 바구니에 적재. YOLO 는 이 프로세스에서.

    target_xy_world: 미션이 고른 봉투 월드 XY (한 구역 여러 개일 때 그 봉투 우선). gt_bag_path: 평가 기록용 정답 봉투 prim.
    실패 시 결과에 suggested_base_pose(월드)가 있으면 '그 자리로 가면 잡힘' (이동은 호출 쪽이).
    """
    t_start = time.perf_counter()
    git_sha, git_subject = get_git_run_info(REPO_ROOT)
    if run_dir:
        out_dir = Path(run_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "captures" / "vision_pick" / "scenario_runs" / make_run_dir_name(ts, git_sha, vp_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_model(model_name)
    target = (float(target_xy_world[0]), float(target_xy_world[1])) if target_xy_world is not None else None
    params = {
        "door_name": door_name, "slot_idx": int(slot_idx), "vp_mode": vp_mode, "git_sha": git_sha,
        "model_path": model_path, "out_dir": str(out_dir), "bag_class": bag_class,
        "target_xy_world": list(target) if target else None, "gt_bag_path": gt_bag_path,
    }

    live = out_dir / "live_trace.log"
    stop_evt = threading.Event()
    thr = threading.Thread(target=_tail_live_log, daemon=True,
                           args=(live, live.stat().st_size if live.is_file() else 0, stop_evt, on_live_line))
    thr.start()
    out: Dict[str, Any]
    resident_cli = None
    try:
        t0 = time.perf_counter()
        if resident_infer_fn is not None:
            class _FnWrapper:
                def detect_file(self, frames_file: str, target_xy_world=None) -> str:
                    return resident_infer_fn(frames_file, target_xy_world, bag_class)
            det = _FnWrapper()
            print(f"[VP-LIVE] [M2 PERCEPTION] 어댑터 인프로세스 → 상주 인지 노드 직결 (subprocess 0회)", flush=True)
        else:
            resident_cli = ResidentPerceptionClient(bag_class=bag_class, wait_s=1.5)
            if resident_cli.available:
                det = resident_cli
                print(f"[VP-LIVE] [M2 PERCEPTION] 상주 인지 노드 연결 완료 (중복 모델 로드 0 s)", flush=True)
            else:
                det = BagDetector(model_path, bag_class)    # 단독 CLI 실행 시 로컬 모델 폴백
                print(f"[VP-LIVE] [M2 PERCEPTION] 로컬 폴백 모델 {Path(model_path).name} 클래스 {det.class_ids} "
                      f"({time.perf_counter() - t0:.1f} s)", flush=True)
        step = _isaac_step(host, port, f"start(json.loads({json.dumps(params)!r}))", fresh=True)
        while "need_detect" in step:
            req = step["need_detect"]
            t0 = time.perf_counter()
            segs_file = det.detect_file(req["frames_file"], target)
            print(f"[VP-LIVE] [M2 PERCEPTION] {req['stage']} 추론 {time.perf_counter() - t0:.2f} s", flush=True)
            step = _isaac_step(host, port, f"resume({segs_file!r})")
        if "error" in step:
            out = {"ok": False, "reason": "vp_exec_error", "detail": step["error"]}
            _isaac_step(host, port, "abort()")
        else:
            out = step.get("result") or {"ok": False, "reason": "vp_empty_result"}
    except Exception as e:  # noqa: BLE001  (YOLO 모델 로드 실패 등)
        out = {"ok": False, "reason": "vp_host_error", "detail": repr(e)}
        _isaac_step(host, port, "abort()")
    finally:
        if resident_cli is not None:
            resident_cli.close()
        stop_evt.set()
        thr.join(timeout=1.0)
    out["run_dir"] = str(out_dir)
    _append_run_logs(out_dir, git_sha, git_subject, vp_mode, door_name, out, time.perf_counter() - t_start)
    return out


def main() -> int:
    import argparse
    import os
    ap = argparse.ArgumentParser(description="vision_pick 한 번 (YOLO 는 이 파이썬에서)")
    ap.add_argument("--door", required=True)
    ap.add_argument("--target", default="", help="목표 봉투 월드 x,y")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--model", default="v6")
    ap.add_argument("--vp-mode", default="pitch_fallback")
    ap.add_argument("--gt-bag-path", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ECHO_ISAAC_PORT", "8226")))
    a = ap.parse_args()
    target = tuple(float(x) for x in a.target.split(",")) if a.target else None
    res = run_full_vision_pick_and_load(a.host, a.port, a.door, slot_idx=a.slot, model_name=a.model, vp_mode=a.vp_mode,
                                        run_dir=a.run_dir, target_xy_world=target, gt_bag_path=a.gt_bag_path)
    print("VP_RESULT:" + json.dumps(res, ensure_ascii=False, default=str), flush=True)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
