"""FastAPI backend serving always-on camera streaming, TFLite inference, fusion, and collection analytics."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image

from waste_ai.collection.analytics import compute_route_savings, default_network_nodes, score_node
from waste_ai.config import ARTIFACTS_DIR, CAMERA_MODEL, CLASSES, EDGE_BOARD, IMG_SIZE, STEPPER_DRIVER, STEPPER_MOTOR
from waste_ai.edge.camera_service import LiveCameraService, detect_camera_environment
from waste_ai.edge.fusion import SensorSnapshot
from waste_ai.edge.pipeline import EdgeSegregatorPipeline
from waste_ai.vision.dataset import generate_conveyor_item_image, make_belt_background

STATIC_DIR = Path(__file__).resolve().parent / "static"

_PIPELINE: Optional[EdgeSegregatorPipeline] = None
_CAMERA: Optional[LiveCameraService] = None


def get_pipeline() -> EdgeSegregatorPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = EdgeSegregatorPipeline()
    return _PIPELINE


def get_camera() -> LiveCameraService:
    global _CAMERA
    if _CAMERA is None:
        _CAMERA = LiveCameraService(get_pipeline())
    return _CAMERA


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("WASTE_AI_AUTO_CAMERA") == "1":
        get_camera().start()
    yield
    if _CAMERA is not None:
        _CAMERA.stop()


app = FastAPI(title="Smart Waste Segregation Edge AI", version="0.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _img_to_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    pipe = get_pipeline()
    env = detect_camera_environment()
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {
        "status": "ok",
        "environment": {
            "os": env.os_name,
            "is_raspberry_pi": env.is_raspberry_pi,
            "camera_source": env.label,
        },
        "hardware": {
            "edge_board": EDGE_BOARD,
            "camera": CAMERA_MODEL,
            "motor": STEPPER_MOTOR,
            "motor_driver": STEPPER_DRIVER,
        },
        "model_loaded": pipe.classifier is not None,
        "realtime_model_loaded": pipe.realtime_classifier is not None,
        "model_path": str(pipe.classifier.model_path) if pipe.classifier else None,
        "classes": list(CLASSES),
        "metadata": meta,
    }


@app.get("/api/camera/stream")
def camera_stream():
    cam = get_camera()
    cam.start()

    def gen():
        while cam.running:
            jpg = cam.get_latest_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.05)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/camera/status")
def camera_status() -> dict:
    cam = get_camera()
    if os.environ.get("WASTE_AI_AUTO_CAMERA") == "1" and not cam.running:
        cam.start()
    return cam.get_status()


@app.post("/api/camera/start")
def camera_start() -> dict:
    cam = get_camera()
    cam.start()
    return cam.get_status()


@app.post("/api/camera/analyze")
def camera_analyze() -> dict:
    cam = get_camera()
    cam.start()
    cam.trigger_analysis()
    return cam.get_status()


@app.post("/api/camera/sensors")
def update_camera_sensors(
    moisture_pct: Optional[float] = Form(default=None),
    metal_detected: Optional[bool] = Form(default=None),
    pi_temp_c: Optional[float] = Form(default=None),
    auto_rescan: Optional[bool] = Form(default=None),
    analysis_duration_s: Optional[float] = Form(default=None),
    model_mode: Optional[str] = Form(default=None),
    camera_index: Optional[int] = Form(default=None),
) -> dict:
    cam = get_camera()
    cam.update_settings(
        moisture_pct=moisture_pct,
        metal_detected=metal_detected,
        pi_temp_c=pi_temp_c,
        auto_rescan=auto_rescan,
        analysis_duration_s=analysis_duration_s,
        model_mode=model_mode,
        camera_index=camera_index,
    )
    return cam.get_status()


@app.get("/api/sample/{cls}")
def generate_sample(cls: str, messy: bool = True, seed: int = 0) -> dict:
    if cls not in CLASSES:
        raise HTTPException(status_code=400, detail=f"Unknown class {cls}")
    rng = np.random.default_rng(seed if seed else None)
    rgb = generate_conveyor_item_image(cls, rng, size=IMG_SIZE, messy=messy)
    return {"class": cls, "messy": messy, "image_b64": _img_to_b64(rgb)}


@app.post("/api/classify")
async def classify_waste(
    file: Optional[UploadFile] = File(default=None),
    sample_class: Optional[str] = Form(default=None),
    sample_messy: bool = Form(default=True),
    moisture_1_pct: float = Form(default=30.0),
    moisture_2_pct: float = Form(default=30.0),
    metal_detected: bool = Form(default=False),
    pi_temp_c: float = Form(default=48.0),
    camera_ok: bool = Form(default=True),
    model_mode: str = Form(default="belt_int8"),
) -> JSONResponse:
    pipe = get_pipeline()
    if file is not None:
        raw = await file.read()
        with Image.open(io.BytesIO(raw)) as im:
            rgb = np.asarray(im.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    elif sample_class in CLASSES:
        rgb = generate_conveyor_item_image(sample_class, np.random.default_rng(), size=IMG_SIZE, messy=sample_messy)
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded image file or a valid sample_class.")

    sensors = SensorSnapshot(
        moisture_1_pct=moisture_1_pct,
        moisture_2_pct=moisture_2_pct,
        metal_detected=metal_detected,
        pi_temp_c=pi_temp_c,
        camera_ok=camera_ok,
    )
    res = pipe.process_item(rgb, sensors, save_uncertain=True, model_mode=model_mode)
    res["image_b64"] = _img_to_b64(rgb)
    res["esp_counts"] = pipe.esp_link.sorted_counts
    return JSONResponse(res)


@app.post("/api/belt-check")
def check_belt_fouling(fouled_level: float = Form(default=0.0)) -> dict:
    pipe = get_pipeline()
    rng = np.random.default_rng(11 if fouled_level == 0 else None)
    clean_ref = make_belt_background(IMG_SIZE, np.random.default_rng(10), fouled=0.0)
    pipe.belt_monitor.set_clean_baseline(clean_ref)
    probe = make_belt_background(IMG_SIZE, rng, fouled=float(np.clip(fouled_level, 0.0, 1.0)))
    rep = pipe.check_empty_belt(probe)
    return {
        "fouling_score": rep.fouling_score,
        "belt_cleaning_needed": rep.belt_cleaning_needed,
        "status": rep.status,
        "image_b64": _img_to_b64(probe),
    }


@app.get("/api/active-learning")
def list_active_learning() -> dict:
    pipe = get_pipeline()
    return {"pending": pipe.active_queue.list_pending(limit=25)}


@app.post("/api/active-learning/promote")
def promote_active_learning(image_name: str = Form(...), true_label: str = Form(...)) -> dict:
    pipe = get_pipeline()
    try:
        dst = pipe.active_queue.promote_sample(image_name, true_label)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"promoted_to": str(dst)}


@app.get("/api/collection")
def collection_network() -> dict:
    nodes = default_network_nodes()
    pipe = get_pipeline()
    extra_org = pipe.esp_link.sorted_counts.get("ORGANIC", 0) * 110.0
    extra_oth = pipe.esp_link.sorted_counts.get("OTHER", 0) * 25.0
    nodes[0].organic_weight_g += extra_org
    nodes[0].other_weight_g += extra_oth
    nodes[0].organic_fill_pct = min(99.0, nodes[0].organic_fill_pct + pipe.esp_link.sorted_counts.get("ORGANIC", 0) * 1.5)
    nodes[0].other_fill_pct = min(99.0, nodes[0].other_fill_pct + pipe.esp_link.sorted_counts.get("OTHER", 0) * 1.5)

    scored = [score_node(n) for n in nodes]
    scored_sorted = sorted(scored, key=lambda x: x.priority_score, reverse=True)
    return {
        "nodes": [s.to_dict() for s in scored_sorted],
        "network_summary": compute_route_savings(scored_sorted),
    }
