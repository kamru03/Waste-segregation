"""Cross-platform always-on camera manager with 3.5s multi-frame temporal stabilization."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import threading
import time
import cv2
import numpy as np

from waste_ai.config import CAMERA_CAPTURE_RES, CLASS_TO_STREAM, CLASSES
from waste_ai.edge.fusion import SensorSnapshot, fuse_decision
from waste_ai.edge.inference import VisionPrediction
from waste_ai.edge.thermal_and_fouling import ThermalGovernor


@dataclass
class CameraEnvironment:
    os_name: str
    is_raspberry_pi: bool
    label: str
    preferred_backends: tuple[int, ...]


def detect_camera_environment() -> CameraEnvironment:
    """Automatically detect Windows laptop vs Raspberry Pi 3B / Linux USB camera."""
    sys_name = platform.system()
    if sys_name == "Windows":
        dshow = getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
        msmf = getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)
        return CameraEnvironment(
            os_name="Windows",
            is_raspberry_pi=False,
            label="Windows Laptop Webcam (Auto)",
            preferred_backends=(dshow, msmf, cv2.CAP_ANY),
        )

    model_file = Path("/proc/device-tree/model")
    is_pi = False
    board = "Linux USB Camera (Auto)"
    if model_file.exists():
        try:
            txt = model_file.read_text(encoding="utf-8", errors="ignore").strip("\x00 \n")
            if "Raspberry Pi" in txt:
                is_pi = True
                board = f"{txt} — Iris USB Cam (Auto)"
        except Exception:
            pass
    v4l2 = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)
    return CameraEnvironment(
        os_name=sys_name,
        is_raspberry_pi=is_pi,
        label=board,
        preferred_backends=(v4l2, cv2.CAP_ANY),
    )


def _center_square_crop(bgr: np.ndarray) -> np.ndarray:
    """Center-crop to square and convert BGR -> RGB for 224x224 classification."""
    h, w = bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    sq = bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)


def aggregate_predictions(preds: list[VisionPrediction]) -> VisionPrediction:
    """Average multi-frame VisionPredictions collected over the 3-4s window for rock-solid output."""
    if len(preds) == 1:
        return preds[0]

    avg_probs = {
        c: float(np.mean([p.class_probs.get(c, 0.0) for p in preds]))
        for c in CLASSES
    }
    total = sum(avg_probs.values()) or 1.0
    avg_probs = {c: v / total for c, v in avg_probs.items()}

    p_org = float(np.mean([p.p_organic for p in preds]))
    p_other = 1.0 - p_org
    best_cls = max(avg_probs.items(), key=lambda kv: kv[1])[0]
    stream = "ORGANIC" if p_org >= p_other else "OTHER"

    # Most common raw label seen across the analysis window
    raw_counts: dict[str, int] = {}
    for p in preds:
        if p.raw_label:
            raw_counts[p.raw_label] = raw_counts.get(p.raw_label, 0) + 1
    top_raw = max(raw_counts.items(), key=lambda kv: kv[1])[0] if raw_counts else best_cls

    probs_arr = np.array(list(avg_probs.values()), dtype=np.float32)
    ent = -float(np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-8, 1.0))) / np.log(len(CLASSES)))
    return VisionPrediction(
        predicted_class=best_cls,
        stream=stream,
        confidence=float(max(p_org, p_other)),
        p_organic=p_org,
        p_other=p_other,
        entropy=ent,
        class_probs=avg_probs,
        latency_ms=float(np.mean([p.latency_ms for p in preds])),
        raw_label=top_raw,
    )


class LiveCameraService:
    """Always-on camera stream with 3.5-second multi-frame analysis and locked static results."""

    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline
        self.env = detect_camera_environment()
        self.camera_index = int(os.environ.get("WASTE_AI_CAMERA_INDEX", "0"))
        self.running = False
        self.available = False
        self.error_msg = ""
        self.model_mode = "realtime_mobilenet"
        self.analysis_duration_s = 2.0
        self.auto_rescan = True
        self.sensors = SensorSnapshot(
            moisture_1_pct=50.0,
            moisture_2_pct=50.0,
            metal_detected=False,
            pi_temp_c=46.0,
            camera_ok=True,
        )

        # Temporal analysis state: "ANALYZING" | "LOCKED" | "IDLE"
        self.scan_state = "ANALYZING"
        self.scan_started_ts = time.monotonic()
        self.scan_progress = 0.0
        self.samples_collected = 0

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._latest_jpeg: bytes | None = None
        self._latest_result: dict | None = None
        self._pending_preds: list[VisionPrediction] = []
        self._last_sample_ts = 0.0
        self._locked_roi_gray: np.ndarray | None = None
        self._change_since_ts: float | None = None
        self._frame_size: tuple[int, int] = (0, 0)

    def _open_capture(self):
        for idx in (self.camera_index, 0, 1):
            for backend in self.env.preferred_backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    if self.env.os_name != "Windows":
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CAPTURE_RES[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CAPTURE_RES[1])
                    cap.set(cv2.CAP_PROP_FPS, 15 if self.env.is_raspberry_pi else 30)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        self.camera_index = idx
                        self._frame_size = (int(frame.shape[1]), int(frame.shape[0]))
                        return cap
                    cap.release()
                else:
                    cap.release()
        return None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.trigger_analysis()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="LiveCameraLoop")
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def trigger_analysis(self) -> None:
        """Start a fresh 3.5-second multi-frame analysis window."""
        with self._lock:
            self.scan_state = "ANALYZING"
            self.scan_started_ts = time.monotonic()
            self.scan_progress = 0.0
            self.samples_collected = 0
            self._pending_preds = []
            self._last_sample_ts = 0.0

    def update_settings(
        self,
        moisture_pct: float | None = None,
        metal_detected: bool | None = None,
        pi_temp_c: float | None = None,
        auto_rescan: bool | None = None,
        analysis_duration_s: float | None = None,
        model_mode: str | None = None,
        camera_index: int | None = None,
    ) -> None:
        re_fuse = False
        with self._lock:
            if moisture_pct is not None:
                self.sensors.moisture_1_pct = float(moisture_pct)
                self.sensors.moisture_2_pct = float(moisture_pct)
                re_fuse = True
            if metal_detected is not None:
                self.sensors.metal_detected = bool(metal_detected)
                re_fuse = True
            if pi_temp_c is not None:
                self.sensors.pi_temp_c = float(pi_temp_c)
                re_fuse = True
            if auto_rescan is not None:
                self.auto_rescan = bool(auto_rescan)
            if analysis_duration_s is not None:
                self.analysis_duration_s = float(np.clip(analysis_duration_s, 1.5, 8.0))
            if model_mode in ("realtime_mobilenet", "belt_int8") and model_mode != self.model_mode:
                self.model_mode = model_mode
                self.scan_state = "ANALYZING"
                self.scan_started_ts = time.monotonic()
                self.scan_progress = 0.0
                self.samples_collected = 0
                self._pending_preds = []
            if camera_index is not None and camera_index != self.camera_index:
                self.camera_index = int(camera_index)
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None

            # Recompute fusion immediately on locked vision data when sensor sliders change
            if re_fuse and self.scan_state == "LOCKED" and self._latest_result is not None:
                vis_dict = self._latest_result["decision"].get("vision")
                vis_obj = VisionPrediction(**vis_dict) if vis_dict else None
                gov = ThermalGovernor.evaluate(self.sensors.pi_temp_c)
                dec = fuse_decision(vis_obj if gov.run_vision else None, self.sensors)
                self._latest_result["decision"] = dec.to_dict()
                self._latest_result["governor"] = {
                    "pi_temp_c": gov.pi_temp_c,
                    "target_fps": gov.target_fps,
                    "mode": gov.mode,
                    "led_mode": gov.led_mode,
                    "run_vision": gov.run_vision,
                }

    def _finalize_scan(self, frame: np.ndarray) -> None:
        with self._lock:
            preds = list(self._pending_preds)
            sensors = SensorSnapshot(
                moisture_1_pct=self.sensors.moisture_1_pct,
                moisture_2_pct=self.sensors.moisture_2_pct,
                metal_detected=self.sensors.metal_detected,
                pi_temp_c=self.sensors.pi_temp_c,
                camera_ok=True,
            )

        gov = ThermalGovernor.evaluate(sensors.pi_temp_c)
        agg_vis = aggregate_predictions(preds) if (preds and gov.run_vision) else None
        dec = fuse_decision(agg_vis, sensors)
        self.pipeline._item_seq += 1
        uart = self.pipeline.esp_link.send_sort(
            item_id=self.pipeline._item_seq,
            stream=dec.final_stream,
            confidence=dec.confidence,
            mode=dec.mode,
        )
        result = {
            "item_id": self.pipeline._item_seq,
            "samples_averaged": len(preds),
            "governor": {
                "pi_temp_c": gov.pi_temp_c,
                "target_fps": gov.target_fps,
                "mode": gov.mode,
                "led_mode": gov.led_mode,
                "run_vision": gov.run_vision,
            },
            "decision": dec.to_dict(),
            "uart": uart,
        }
        roi = cv2.resize(cv2.cvtColor(_center_square_crop(frame), cv2.COLOR_RGB2GRAY), (64, 64))
        with self._lock:
            self._latest_result = result
            self.scan_state = "LOCKED"
            self.scan_progress = 1.0
            self._locked_roi_gray = roi
            self._change_since_ts = None

    def _draw_overlay(self, bgr: np.ndarray, scan_state: str, progress: float, result: dict | None) -> np.ndarray:
        out = bgr.copy()
        h, w = out.shape[:2]
        side = int(min(h, w) * 0.76)
        x0, y0 = (w - side) // 2, (h - side) // 2
        x1, y1 = x0 + side, y0 + side

        col = (245, 245, 245) if scan_state == "ANALYZING" else (255, 255, 255)
        L = 20
        for px, py, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(out, (px, py), (px + dx * L, py), col, 2)
            cv2.line(out, (px, py), (px, py + dy * L), col, 2)

        # Clean bottom bar
        bar_h = 34
        overlay = out.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 24, 30), -1)
        cv2.addWeighted(overlay, 0.80, out, 0.20, 0, out)
        if scan_state == "ANALYZING":
            cv2.rectangle(out, (0, h - 3), (int(w * progress), h), (247, 129, 47), -1)
            txt = f"Analyzing waste item... {int(progress * 100)}%"
        elif result and result.get("decision"):
            dec = result["decision"]
            vis = dec.get("vision") or {}
            cls_name = vis.get("predicted_class", dec["final_stream"]).replace("_", " ").title()
            txt = f"LOCKED: {cls_name}  |  {dec['final_stream']} ({dec['target_bin']} BIN)  |  {dec['confidence']*100:.0f}%"
        else:
            txt = f"{self.env.label}  |  Ready"
        cv2.putText(out, txt, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 247, 250), 1, cv2.LINE_AA)
        return out

    def _run_loop(self) -> None:
        while self.running:
            if self._cap is None or not self._cap.isOpened():
                self._cap = self._open_capture()
                if self._cap is None:
                    self.available = False
                    self.error_msg = "No webcam detected. Connect laptop webcam or Iris USB camera."
                    self._latest_jpeg = self._placeholder_jpeg(self.error_msg)
                    time.sleep(1.2)
                    continue
                self.available = True
                self.error_msg = ""

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.available = False
                self._cap.release()
                self._cap = None
                time.sleep(0.3)
                continue

            now = time.monotonic()
            with self._lock:
                state = self.scan_state
                dur = self.analysis_duration_s
                started = self.scan_started_ts
                mode = self.model_mode
                auto_rescan = self.auto_rescan
                pi_temp = self.sensors.pi_temp_c
                locked_gray = self._locked_roi_gray

            if state == "ANALYZING":
                elapsed = now - started
                prog = float(np.clip(elapsed / dur, 0.0, 1.0))
                sample_gap = 0.45 if pi_temp >= 65.0 else 0.28
                if now - self._last_sample_ts >= sample_gap:
                    self._last_sample_ts = now
                    gov = ThermalGovernor.evaluate(pi_temp)
                    if gov.run_vision:
                        rgb_crop = _center_square_crop(frame)
                        pred = None
                        if mode == "realtime_mobilenet" and self.pipeline.realtime_classifier is not None:
                            pred = self.pipeline.realtime_classifier.predict(rgb_crop)
                        elif self.pipeline.classifier is not None:
                            pred = self.pipeline.classifier.predict(rgb_crop)
                        if pred is not None:
                            with self._lock:
                                self._pending_preds.append(pred)
                                self.samples_collected = len(self._pending_preds)
                with self._lock:
                    self.scan_progress = prog
                if elapsed >= dur and (self.samples_collected >= 3 or elapsed >= dur + 0.5):
                    self._finalize_scan(frame)
            elif state == "LOCKED" and auto_rescan and locked_gray is not None:
                # Auto-trigger a fresh 2s analysis when a new closest item stays in the center zone
                cur_gray = cv2.resize(cv2.cvtColor(_center_square_crop(frame), cv2.COLOR_RGB2GRAY), (64, 64))
                diff = float(np.mean(np.abs(cur_gray.astype(np.float32) - locked_gray.astype(np.float32))))
                if diff > 24.0:
                    if self._change_since_ts is None:
                        self._change_since_ts = now
                    elif now - self._change_since_ts >= 0.35:
                        self._change_since_ts = None
                        self.trigger_analysis()
                else:
                    self._change_since_ts = None

            with self._lock:
                st_now = self.scan_state
                pr_now = self.scan_progress
                res_copy = self._latest_result

            annotated = self._draw_overlay(frame, st_now, pr_now, res_copy)
            ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if ok_enc:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()

            time.sleep(0.03)

    @staticmethod
    def _placeholder_jpeg(message: str) -> bytes:
        canvas = np.full((360, 640, 3), 245, dtype=np.uint8)
        cv2.putText(canvas, message[:62], (28, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 42, 52), 1, cv2.LINE_AA)
        cv2.putText(canvas, "You can also upload an image to analyze.", (28, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 110, 125), 1, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", canvas)
        return buf.tobytes()

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
        return self._placeholder_jpeg("Initializing camera stream...")

    def get_status(self) -> dict:
        with self._lock:
            rem = max(0.0, self.analysis_duration_s * (1.0 - self.scan_progress)) if self.scan_state == "ANALYZING" else 0.0
            return {
                "running": self.running,
                "available": self.available,
                "error": self.error_msg,
                "scan_state": self.scan_state,
                "scan_progress": round(self.scan_progress, 3),
                "scan_remaining_s": round(rem, 1),
                "analysis_duration_s": self.analysis_duration_s,
                "samples_collected": self.samples_collected,
                "auto_rescan": self.auto_rescan,
                "platform": {
                    "os": self.env.os_name,
                    "is_raspberry_pi": self.env.is_raspberry_pi,
                    "label": self.env.label,
                    "camera_index": self.camera_index,
                    "resolution": list(self._frame_size),
                },
                "model_mode": self.model_mode,
                "sensors": {
                    "moisture_pct": self.sensors.moisture_pct,
                    "metal_detected": self.sensors.metal_detected,
                    "pi_temp_c": self.sensors.pi_temp_c,
                },
                "latest_result": self._latest_result,
            }
