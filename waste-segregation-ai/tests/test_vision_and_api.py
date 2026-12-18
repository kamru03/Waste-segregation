"""End-to-end tests: messy dataset generation, model training, int8 TFLite export, and FastAPI endpoints."""

from fastapi.testclient import TestClient
import numpy as np

from waste_ai.api.app import app
import waste_ai.api.app as app_mod
from waste_ai.edge.pipeline import EdgeSegregatorPipeline
from waste_ai.vision.dataset import generate_synthetic_dataset
from waste_ai.vision.train import train_and_export


def test_end_to_end_train_tflite_and_api(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    counts = generate_synthetic_dataset(data_dir, train_per_class=10, val_per_class=4, seed=123)
    assert counts["train"] == 60
    assert counts["val_messy"] == 24

    meta = train_and_export(data_dir=data_dir, artifacts_dir=art_dir, epochs=3, batch_size=12, backbone="compact_cnn")
    assert (art_dir / "waste_classifier_int8.tflite").exists()
    assert (art_dir / "waste_classifier_fp16.tflite").exists()
    assert meta["int8_size_kb"] > 10

    pipe = EdgeSegregatorPipeline(model_path=art_dir / "waste_classifier_int8.tflite", queue_dir=tmp_path / "uq")
    monkeypatch.setattr(app_mod, "_PIPELINE", pipe)

    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True
    assert h.json()["hardware"]["edge_board"] == "Raspberry Pi 3B"
    assert "TB6600" in h.json()["hardware"]["motor_driver"]

    r = client.post(
        "/api/classify",
        data={
            "sample_class": "banana_peel",
            "sample_messy": "true",
            "moisture_1_pct": "82",
            "moisture_2_pct": "80",
            "metal_detected": "false",
            "pi_temp_c": "49",
            "camera_ok": "true",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decision"]["target_bin"] in ("GREEN", "BLUE")
    assert body["uart"]["tx_frame"].startswith("$")

    # Metal override check via API
    r_met = client.post(
        "/api/classify",
        data={
            "sample_class": "apple",
            "moisture_1_pct": "85",
            "moisture_2_pct": "85",
            "metal_detected": "true",
        },
    )
    assert r_met.status_code == 200
    assert r_met.json()["decision"]["mode"] == "METAL_OVERRIDE"
    assert r_met.json()["decision"]["target_bin"] == "BLUE"

    # Collection analytics API
    col = client.get("/api/collection")
    assert col.status_code == 200
    assert len(col.json()["nodes"]) == 4

    # Real-world MobileNetV3 TFLite classifier + camera sensor endpoint
    if pipe.realtime_classifier is not None:
        r_rt = client.post(
            "/api/classify",
            data={
                "sample_class": "plastic_bottle",
                "moisture_1_pct": "10",
                "moisture_2_pct": "10",
                "model_mode": "realtime_mobilenet",
            },
        )
        assert r_rt.status_code == 200
        assert "raw_label" in r_rt.json()["decision"]["vision"]

    sens_res = client.post("/api/camera/sensors", data={"moisture_pct": "72", "metal_detected": "false"})
    assert sens_res.status_code == 200
    assert sens_res.json()["sensors"]["moisture_pct"] == 72.0
