"""Power/Thermal governor (80 C throttling defense) & event-triggered belt-fouling anomaly monitor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import cv2
import numpy as np

from waste_ai.config import BELT_FOULING_WARN, MODEL_BASE_FPS, PI_TEMP_CRITICAL_C, PI_TEMP_WARN_C


@dataclass
class GovernorState:
    pi_temp_c: float
    target_fps: float
    mode: str                 # "NORMAL", "THROTTLED_ECO", "SENSOR_ONLY_CRITICAL"
    led_mode: str             # "IR_PULSE_ONLY", "OFF"
    run_vision: bool


class ThermalGovernor:
    """Monitors Pi 3B SoC temperature and scales USB camera FPS & LED duty below 80 C."""

    @staticmethod
    def read_pi_temp_c(fallback_c: float = 48.0) -> float:
        thermal_file = Path("/sys/class/thermal/thermal_zone0/temp")
        if thermal_file.exists():
            try:
                return float(thermal_file.read_text(encoding="utf-8").strip()) / 1000.0
            except Exception:
                pass
        try:
            out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=1.0)
            m = re.search(r"temp=([0-9.]+)", out)
            if m:
                return float(m.group(1))
        except Exception:
            pass
        return fallback_c

    @staticmethod
    def evaluate(pi_temp_c: float) -> GovernorState:
        if pi_temp_c >= PI_TEMP_CRITICAL_C:
            return GovernorState(
                pi_temp_c=pi_temp_c,
                target_fps=0.0,
                mode="SENSOR_ONLY_CRITICAL",
                led_mode="OFF",
                run_vision=False,
            )
        if pi_temp_c >= PI_TEMP_WARN_C:
            return GovernorState(
                pi_temp_c=pi_temp_c,
                target_fps=2.0,
                mode="THROTTLED_ECO",
                led_mode="IR_PULSE_ONLY",
                run_vision=True,
            )
        return GovernorState(
            pi_temp_c=pi_temp_c,
            target_fps=MODEL_BASE_FPS,
            mode="NORMAL",
            led_mode="IR_PULSE_ONLY",
            run_vision=True,
        )


@dataclass
class BeltHealthReport:
    fouling_score: float
    item_triggered: bool
    belt_cleaning_needed: bool
    status: str


class BeltMonitor:
    """Event-triggered belt motion detector + empty-belt wet-residue fouling detector."""

    def __init__(self, clean_baseline_rgb: np.ndarray | None = None) -> None:
        self.baseline_gray = self._prep_roi(clean_baseline_rgb) if clean_baseline_rgb is not None else None
        self.prev_gray: np.ndarray | None = None

    @staticmethod
    def _prep_roi(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        # Exclude top/bottom 10% side rails
        crop = rgb[int(h * 0.1) : int(h * 0.9), :]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (160, 128), interpolation=cv2.INTER_AREA)

    def set_clean_baseline(self, rgb: np.ndarray) -> None:
        self.baseline_gray = self._prep_roi(rgb)

    def detect_motion_trigger(self, rgb: np.ndarray, threshold: float = 0.06) -> bool:
        """Cheap frame-diff wake trigger so TFLite sleeps when belt is empty."""
        g = self._prep_roi(rgb)
        if self.prev_gray is None:
            self.prev_gray = g
            return True
        diff = np.mean(np.abs(g.astype(np.float32) - self.prev_gray.astype(np.float32)) > 20.0)
        self.prev_gray = g
        return float(diff) >= threshold

    def check_fouling(self, empty_belt_rgb: np.ndarray) -> BeltHealthReport:
        """Compare empty belt against clean baseline to detect sticky wet-waste residue."""
        g = self._prep_roi(empty_belt_rgb)
        if self.baseline_gray is None:
            self.baseline_gray = g
            return BeltHealthReport(0.0, False, False, "BASELINE_CAPTURED")

        abs_diff = np.abs(g.astype(np.float32) - self.baseline_gray.astype(np.float32)) / 255.0
        # Weight contiguous smeared patches higher than single-pixel sensor noise
        blurred_diff = cv2.GaussianBlur(abs_diff, (7, 7), 0)
        patch_fraction = float(np.mean(blurred_diff > 0.055))
        mean_shift = float(np.mean(blurred_diff))
        score = float(np.clip(0.65 * patch_fraction + 2.0 * mean_shift, 0.0, 1.0))
        dirty = score >= BELT_FOULING_WARN
        return BeltHealthReport(
            fouling_score=round(score, 4),
            item_triggered=False,
            belt_cleaning_needed=dirty,
            status="WET_RESIDUE_WARNING" if dirty else "CLEAN",
        )
