"""Biogas spoilage risk estimation & multi-node collection priority engine (Slide 2, 3, 9, 12)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from waste_ai.config import FILL_DISPATCH_PCT, MQ4_ALARM_PPM


@dataclass
class NodeTelemetry:
    node_id: str
    location: str
    organic_weight_g: float
    other_weight_g: float
    organic_fill_pct: float
    other_fill_pct: float
    fill_rate_pct_per_hr: float
    mq4_ppm: float
    mq4_slope_ppm_per_hr: float
    ambient_temp_c: float
    battery_v: float
    belt_fouling_score: float = 0.0


@dataclass
class NodePriority:
    node_id: str
    location: str
    max_fill_pct: float
    hours_until_full: float
    mq4_ppm: float
    gas_alarm: bool
    spoilage_risk: str          # "LOW", "MEDIUM", "HIGH"
    priority_score: float       # 0..100
    dispatch_status: str        # "DISPATCH_NOW", "SCHEDULE_SOON", "OK"
    biogas_yield_est_kwh: float
    recommendation: str

    def to_dict(self) -> dict:
        return asdict(self)


def score_node(n: NodeTelemetry) -> NodePriority:
    max_fill = float(max(n.organic_fill_pct, n.other_fill_pct))
    rate = max(n.fill_rate_pct_per_hr, 0.25)
    hours_full = float(np.clip((100.0 - max_fill) / rate, 0.0, 240.0))

    gas_alarm = n.mq4_ppm >= MQ4_ALARM_PPM
    # Spoilage score rises with methane level, methane climb rate, temperature, and organic mass
    spoilage_idx = (
        0.45 * min(n.mq4_ppm / MQ4_ALARM_PPM, 1.5)
        + 0.30 * min(max(n.mq4_slope_ppm_per_hr, 0.0) / 120.0, 1.2)
        + 0.25 * max(0.0, (n.ambient_temp_c - 24.0) / 20.0)
    )
    if gas_alarm or spoilage_idx >= 0.75:
        spoilage_risk = "HIGH"
    elif spoilage_idx >= 0.40:
        spoilage_risk = "MEDIUM"
    else:
        spoilage_risk = "LOW"

    # Weighted priority score (0-100) for smart truck dispatch
    urgency_time = max(0.0, 1.0 - hours_full / 24.0)
    priority = float(
        np.clip(
            52.0 * (max_fill / 100.0)
            + 24.0 * urgency_time
            + 18.0 * min(spoilage_idx, 1.2)
            + (12.0 if gas_alarm else 0.0),
            0.0,
            100.0,
        )
    )

    if gas_alarm or max_fill >= FILL_DISPATCH_PCT or priority >= 72.0:
        status = "DISPATCH_NOW"
    elif max_fill >= 55.0 or priority >= 48.0:
        status = "SCHEDULE_SOON"
    else:
        status = "OK"

    # Illustrative biogas energy potential (~0.12 kWh electrical equiv per kg sorted wet organic MSW)
    biogas_kwh = round((n.organic_weight_g / 1000.0) * 0.12, 3)

    reasons = []
    if gas_alarm:
        reasons.append("MQ-4 gas alarm: pause shredder, vent organic bin, prioritize pickup")
    if max_fill >= FILL_DISPATCH_PCT:
        reasons.append(f"bin at {max_fill:.0f}% fill")
    if n.belt_fouling_score >= 0.16:
        reasons.append("wet-residue belt cleaning advised")
    if n.battery_v < 11.6:
        reasons.append("low 12V solar battery")
    if not reasons:
        reasons.append(f"est. {hours_full:.1f}h until full")

    return NodePriority(
        node_id=n.node_id,
        location=n.location,
        max_fill_pct=round(max_fill, 1),
        hours_until_full=round(hours_full, 1),
        mq4_ppm=round(n.mq4_ppm, 1),
        gas_alarm=gas_alarm,
        spoilage_risk=spoilage_risk,
        priority_score=round(priority, 1),
        dispatch_status=status,
        biogas_yield_est_kwh=biogas_kwh,
        recommendation="; ".join(reasons),
    )


def default_network_nodes() -> list[NodeTelemetry]:
    """Sample 4-node community network anchored by live Node-01."""
    return [
        NodeTelemetry("VK-NODE-01", "Hostel Block A (Live)", 4250.0, 1850.0, 62.0, 38.0, 4.2, 410.0, 35.0, 33.0, 12.6, 0.05),
        NodeTelemetry("VK-NODE-02", "Community Market", 8900.0, 4100.0, 86.0, 54.0, 6.8, 920.0, 110.0, 35.0, 12.3, 0.12),
        NodeTelemetry("VK-NODE-03", "Campus Canteen", 6400.0, 2900.0, 74.0, 42.0, 5.1, 1080.0, 145.0, 36.5, 12.1, 0.21),
        NodeTelemetry("VK-NODE-04", "Residential Gate 2", 1900.0, 1200.0, 28.0, 21.0, 1.9, 190.0, 12.0, 31.0, 12.8, 0.03),
    ]


def compute_route_savings(priorities: list[NodePriority]) -> dict:
    """Quantify trips saved vs fixed daily collection schedule (Slide 3 metric)."""
    total_nodes = len(priorities)
    dispatch_count = sum(1 for p in priorities if p.dispatch_status == "DISPATCH_NOW")
    fixed_weekly_stops = total_nodes * 7
    smart_weekly_stops = max(1, dispatch_count) * 7
    pct_saved = round((1.0 - smart_weekly_stops / max(fixed_weekly_stops, 1)) * 100.0, 1)
    return {
        "total_nodes": total_nodes,
        "nodes_needing_dispatch": dispatch_count,
        "fixed_weekly_node_visits": fixed_weekly_stops,
        "smart_weekly_node_visits": smart_weekly_stops,
        "estimated_trip_reduction_pct": max(0.0, pct_saved),
        "total_biogas_potential_kwh": round(sum(p.biogas_yield_est_kwh for p in priorities), 2),
    }
