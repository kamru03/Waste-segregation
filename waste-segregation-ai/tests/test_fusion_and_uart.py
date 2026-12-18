"""Unit tests for multimodal sensor fusion, thermal governor, belt fouling, UART CRC-8, and collection analytics."""

import numpy as np

from waste_ai.collection.analytics import compute_route_savings, default_network_nodes, score_node
from waste_ai.config import IMG_SIZE
from waste_ai.edge.active_learning import ActiveLearningQueue
from waste_ai.edge.camera_service import aggregate_predictions
from waste_ai.edge.fusion import SensorSnapshot, fuse_decision
from waste_ai.edge.inference import VisionPrediction
from waste_ai.edge.thermal_and_fouling import BeltMonitor, ThermalGovernor
from waste_ai.edge.uart_bridge import SimulatedESP32Link, decode_frame, encode_frame
from waste_ai.vision.dataset import make_belt_background


def _fake_vision(cls: str, p_org: float, entropy: float = 0.25) -> VisionPrediction:
    return VisionPrediction(
        predicted_class=cls,
        stream="ORGANIC" if p_org >= 0.5 else "OTHER",
        confidence=max(p_org, 1.0 - p_org),
        p_organic=p_org,
        p_other=1.0 - p_org,
        entropy=entropy,
        class_probs={cls: max(p_org, 1.0 - p_org)},
        latency_ms=4.2,
    )


def test_metal_hard_override_beats_organic_vision():
    vis = _fake_vision("apple", p_org=0.92)
    sen = SensorSnapshot(moisture_1_pct=75, moisture_2_pct=70, metal_detected=True)
    dec = fuse_decision(vis, sen)
    assert dec.final_stream == "OTHER"
    assert dec.target_bin == "BLUE"
    assert dec.mode == "METAL_OVERRIDE"
    assert dec.capture_for_active_learning is True


def test_biogas_purity_guard_routes_uncertain_organic_to_other():
    vis = _fake_vision("vegetable", p_org=0.58, entropy=0.85)
    sen = SensorSnapshot(moisture_1_pct=35, moisture_2_pct=30, metal_detected=False)
    dec = fuse_decision(vis, sen)
    assert dec.final_stream == "OTHER"
    assert dec.mode == "LOW_CONF_GUARD"
    assert dec.capture_for_active_learning is True


def test_thermal_critical_falls_back_to_esp32_sensors():
    vis = _fake_vision("plastic_bottle", p_org=0.10)
    sen = SensorSnapshot(moisture_1_pct=82, moisture_2_pct=78, metal_detected=False, pi_temp_c=77.5)
    gov = ThermalGovernor.evaluate(sen.pi_temp_c)
    assert gov.run_vision is False
    assert gov.mode == "SENSOR_ONLY_CRITICAL"
    dec = fuse_decision(None, sen)
    assert dec.mode == "SENSOR_FALLBACK"
    assert dec.final_stream == "ORGANIC"


def test_belt_fouling_detects_wet_residue():
    rng = np.random.default_rng(1)
    clean = make_belt_background(IMG_SIZE, rng, fouled=0.0)
    dirty = make_belt_background(IMG_SIZE, rng, fouled=0.85)
    mon = BeltMonitor(clean)
    rep_clean = mon.check_fouling(make_belt_background(IMG_SIZE, np.random.default_rng(2), fouled=0.0))
    rep_dirty = mon.check_fouling(dirty)
    assert rep_clean.belt_cleaning_needed is False
    assert rep_dirty.belt_cleaning_needed is True
    assert rep_dirty.fouling_score > rep_clean.fouling_score


def test_uart_crc8_roundtrip_and_tamper_rejection():
    frame = encode_frame({"cmd": "SORT", "id": 7, "cls": "ORG", "conf": 0.94})
    decoded = decode_frame(frame)
    assert decoded == {"cmd": "SORT", "id": 7, "cls": "ORG", "conf": 0.94}
    tampered = frame.replace("ORG", "OTH")
    assert decode_frame(tampered) is None

    link = SimulatedESP32Link()
    res = link.send_sort(1, "ORGANIC", 0.91, "MULTIMODAL")
    assert res["rx_ack"]["servo_deg"] == 35
    assert res["rx_ack"]["tb6600_steps"] > 0
    assert res["rx_ack"]["belt_mm"] == 280.0


def test_collection_priority_and_active_learning(tmp_path):
    nodes = default_network_nodes()
    scored = [score_node(n) for n in nodes]
    summary = compute_route_savings(scored)
    assert any(s.gas_alarm for s in scored)
    assert summary["estimated_trip_reduction_pct"] > 0

    q = ActiveLearningQueue(queue_dir=tmp_path / "uq")
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    sen = SensorSnapshot(20, 20, False)
    dec = fuse_decision(_fake_vision("paper", 0.55, entropy=0.8), sen)
    p = q.save_sample(img, sen, dec)
    assert len(q.list_pending()) == 1
    dst = q.promote_sample(p.name, "paper", train_dir=tmp_path / "train")
    assert dst.exists()
    assert len(q.list_pending()) == 0


def test_multiframe_aggregation_stabilizes_predictions():
    p1 = _fake_vision("plastic_bottle", p_org=0.2)
    p1.class_probs = {"plastic_bottle": 0.7, "paper": 0.2, "metal_can": 0.1, "banana_peel": 0.0, "apple": 0.0, "vegetable": 0.0}
    p1.raw_label = "water_bottle"
    p2 = _fake_vision("plastic_bottle", p_org=0.1)
    p2.class_probs = {"plastic_bottle": 0.9, "paper": 0.1, "metal_can": 0.0, "banana_peel": 0.0, "apple": 0.0, "vegetable": 0.0}
    p2.raw_label = "water_bottle"
    agg = aggregate_predictions([p1, p2])
    assert agg.predicted_class == "plastic_bottle"
    assert abs(agg.class_probs["plastic_bottle"] - 0.8) < 1e-5
    assert agg.raw_label == "water_bottle"
