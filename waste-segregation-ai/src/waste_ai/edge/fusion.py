"""Biogas-safe multimodal sensor fusion combining Pi 4 vision with capacitive moisture & inductive metal."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from waste_ai.config import (
    CONFIDENCE_THRESHOLD,
    DISAGREEMENT_MARGIN,
    HIGH_ENTROPY_THRESHOLD,
    MOISTURE_DRY_THRESHOLD,
    MOISTURE_WET_THRESHOLD,
    PI_TEMP_CRITICAL_C,
    STREAM_TO_BIN,
)
from waste_ai.edge.inference import VisionPrediction


@dataclass
class SensorSnapshot:
    moisture_1_pct: float
    moisture_2_pct: float
    metal_detected: bool
    ir_item_present: bool = True
    pi_temp_c: float = 48.0
    camera_ok: bool = True

    @property
    def moisture_pct(self) -> float:
        return float(max(self.moisture_1_pct, self.moisture_2_pct))


@dataclass
class FusionDecision:
    final_stream: str                 # "ORGANIC" or "OTHER"
    target_bin: str                   # "GREEN" or "BLUE"
    fused_p_organic: float
    confidence: float
    reason: str
    mode: str                         # "MULTIMODAL", "METAL_OVERRIDE", "LOW_CONF_GUARD", "SENSOR_FALLBACK"
    capture_for_active_learning: bool
    disagreement: bool
    vision: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _moisture_log_odds(moisture_pct: float) -> float:
    """Smooth log-odds adjustment: wet boosts ORGANIC, bone-dry shifts toward OTHER."""
    if moisture_pct >= MOISTURE_WET_THRESHOLD:
        return float(np.clip((moisture_pct - MOISTURE_WET_THRESHOLD) / 25.0, 0.25, 1.4))
    if moisture_pct <= MOISTURE_DRY_THRESHOLD:
        return -float(np.clip((MOISTURE_DRY_THRESHOLD - moisture_pct) / 15.0, 0.25, 1.1))
    return 0.0


def fuse_decision(vision: VisionPrediction | None, sensors: SensorSnapshot) -> FusionDecision:
    """Fuse camera probabilities with ESP32 moisture/metal sensors using biogas-purity safety rules."""
    moist = sensors.moisture_pct
    v_dict = asdict(vision) if vision is not None else None

    # 1. Hard physical metal override (inductive sensor LJ12A3): never contaminate organic/biogas bin
    if sensors.metal_detected:
        disagree = bool(vision is not None and vision.p_organic > 0.6)
        return FusionDecision(
            final_stream="OTHER",
            target_bin=STREAM_TO_BIN["OTHER"],
            fused_p_organic=0.02,
            confidence=0.98,
            reason="Inductive sensor (LJ12A3) detected metal; hard override to OTHER bin.",
            mode="METAL_OVERRIDE",
            capture_for_active_learning=disagree,
            disagreement=disagree,
            vision=v_dict,
        )

    # 2. Thermal / camera failure fallback (Slide 9 FMEA: ESP32 falls back to moisture + metal)
    if vision is None or not sensors.camera_ok or sensors.pi_temp_c >= PI_TEMP_CRITICAL_C:
        is_wet = moist >= MOISTURE_WET_THRESHOLD
        stream = "ORGANIC" if is_wet else "OTHER"
        conf = float(np.clip(0.65 + abs(moist - MOISTURE_WET_THRESHOLD) / 100.0, 0.65, 0.92))
        return FusionDecision(
            final_stream=stream,
            target_bin=STREAM_TO_BIN[stream],
            fused_p_organic=conf if is_wet else 1.0 - conf,
            confidence=conf,
            reason=f"Sensor-only fallback active (temp={sensors.pi_temp_c:.1f}C, moisture={moist:.0f}%).",
            mode="SENSOR_FALLBACK",
            capture_for_active_learning=False,
            disagreement=False,
            vision=v_dict,
        )

    # 3. Multimodal log-odds fusion (Vision + Moisture)
    p_v = float(np.clip(vision.p_organic, 1e-4, 1.0 - 1e-4))
    vision_log_odds = float(np.log(p_v / (1.0 - p_v)))
    moist_lo = _moisture_log_odds(moist)
    fused_lo = vision_log_odds + moist_lo
    fused_p_org = float(1.0 / (1.0 + np.exp(-fused_lo)))

    # Detect conflict between camera and moisture sensor for Active Learning
    vision_says_org = vision.p_organic >= 0.55
    sensor_says_wet = moist >= MOISTURE_WET_THRESHOLD
    sensor_says_dry = moist <= MOISTURE_DRY_THRESHOLD
    disagreement = (vision_says_org and sensor_says_dry and vision.p_organic > 0.5 + DISAGREEMENT_MARGIN) or (
        (not vision_says_org) and sensor_says_wet and vision.p_other > 0.5 + DISAGREEMENT_MARGIN
    )

    fused_stream = "ORGANIC" if fused_p_org >= 0.5 else "OTHER"
    fused_conf = max(fused_p_org, 1.0 - fused_p_org)

    # 4. Biogas Purity Guard (Slide 12): uncertain / high-entropy items go safely to OTHER
    if fused_stream == "ORGANIC" and (fused_conf < CONFIDENCE_THRESHOLD or vision.entropy > HIGH_ENTROPY_THRESHOLD):
        return FusionDecision(
            final_stream="OTHER",
            target_bin=STREAM_TO_BIN["OTHER"],
            fused_p_organic=fused_p_org,
            confidence=fused_conf,
            reason=(
                f"Biogas purity guard: confidence {fused_conf:.2f} < {CONFIDENCE_THRESHOLD:.2f} "
                f"or high uncertainty (entropy={vision.entropy:.2f}); routed safely to OTHER."
            ),
            mode="LOW_CONF_GUARD",
            capture_for_active_learning=True,
            disagreement=disagreement,
            vision=v_dict,
        )

    return FusionDecision(
        final_stream=fused_stream,
        target_bin=STREAM_TO_BIN[fused_stream],
        fused_p_organic=fused_p_org,
        confidence=fused_conf,
        reason=(
            f"Fused Vision ({vision.predicted_class}, p_org={vision.p_organic:.2f}) "
            f"+ Moisture ({moist:.0f}%) -> {fused_stream}."
        ),
        mode="MULTIMODAL",
        capture_for_active_learning=bool(disagreement or fused_conf < 0.78),
        disagreement=disagreement,
        vision=v_dict,
    )
