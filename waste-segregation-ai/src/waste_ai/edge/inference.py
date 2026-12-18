"""Unified TFLite inference wrapper for PC (tensorflow) and Raspberry Pi 3B (ai_edge_litert / tflite_runtime)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image

from waste_ai.config import ARTIFACTS_DIR, CLASS_TO_STREAM, CLASSES, IMG_SIZE, PI_TFLITE_THREADS, PROJECT_ROOT


def _load_interpreter(model_path: Path, num_threads: int = PI_TFLITE_THREADS):
    for mod_name, attr in (
        ("ai_edge_litert.interpreter", "Interpreter"),
        ("tflite_runtime.interpreter", "Interpreter"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr])
            return getattr(mod, attr)(model_path=str(model_path), num_threads=num_threads)
        except ImportError:
            continue
    os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_home"))
    import tensorflow as tf
    return tf.lite.Interpreter(model_path=str(model_path), num_threads=num_threads)


@dataclass
class VisionPrediction:
    predicted_class: str
    stream: str
    confidence: float
    p_organic: float
    p_other: float
    entropy: float
    class_probs: dict[str, float]
    latency_ms: float
    raw_label: str = ""


class TFLiteWasteClassifier:
    """Runs quantized or float TFLite classification with temperature-calibrated probabilities."""

    def __init__(self, model_path: Path | None = None, metadata_path: Path | None = None) -> None:
        self.model_path = model_path or self._default_model_path()
        self.metadata_path = metadata_path or (self.model_path.parent / "model_metadata.json")
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8")) if self.metadata_path.exists() else {}
        self.classes: tuple[str, ...] = tuple(meta.get("classes", CLASSES))
        self.temperature: float = float(meta.get("temperature", 1.0))
        self.img_size: tuple[int, int] = tuple(meta.get("img_size", IMG_SIZE))

        self.interpreter = _load_interpreter(self.model_path)
        self.interpreter.allocate_tensors()
        self.in_detail = self.interpreter.get_input_details()[0]
        self.out_detail = self.interpreter.get_output_details()[0]

    @staticmethod
    def _default_model_path() -> Path:
        int8 = ARTIFACTS_DIR / "waste_classifier_int8.tflite"
        fp16 = ARTIFACTS_DIR / "waste_classifier_fp16.tflite"
        return int8 if int8.exists() else fp16

    def _prepare_input(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[:2] != self.img_size:
            rgb = np.asarray(Image.fromarray(rgb).resize(self.img_size, Image.Resampling.BILINEAR), dtype=np.uint8)
        dtype = self.in_detail["dtype"]
        x = rgb[None, ...]
        if dtype == np.uint8:
            return x.astype(np.uint8)
        if dtype == np.int8:
            scale, zp = self.in_detail["quantization"]
            return np.clip(np.round(x.astype(np.float32) / scale + zp), -128, 127).astype(np.int8)
        return x.astype(np.float32)

    def _dequantize_logits(self, raw: np.ndarray) -> np.ndarray:
        dtype = self.out_detail["dtype"]
        if dtype in (np.int8, np.uint8):
            scale, zp = self.out_detail["quantization"]
            return (raw.astype(np.float32) - zp) * scale
        return raw.astype(np.float32)

    def predict(self, rgb_image: np.ndarray) -> VisionPrediction:
        t0 = time.perf_counter()
        inp = self._prepare_input(rgb_image)
        self.interpreter.set_tensor(self.in_detail["index"], inp)
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.out_detail["index"])[0]
        logits = self._dequantize_logits(raw_out) / max(self.temperature, 1e-3)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        idx = int(np.argmax(probs))
        cls = self.classes[idx]
        class_probs = {c: float(probs[i]) for i, c in enumerate(self.classes)}
        p_organic = sum(p for c, p in class_probs.items() if CLASS_TO_STREAM.get(c) == "ORGANIC")
        p_other = 1.0 - p_organic
        stream = "ORGANIC" if p_organic >= p_other else "OTHER"
        stream_conf = max(p_organic, p_other)
        ent = -float(np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))) / np.log(len(self.classes)))

        return VisionPrediction(
            predicted_class=cls,
            stream=stream,
            confidence=float(stream_conf),
            p_organic=float(p_organic),
            p_other=float(p_other),
            entropy=ent,
            class_probs=class_probs,
            latency_ms=latency_ms,
            raw_label=cls,
        )


_IMAGENET_WASTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "banana_peel": ("banana", "plantain"),
    "apple": ("granny_smith", "apple", "orange", "lemon", "fig", "pineapple", "strawberry", "pomegranate", "custard_apple", "jackfruit"),
    "vegetable": (
        "broccoli", "cabbage", "cauliflower", "zucchini", "spaghetti_squash", "acorn_squash",
        "butternut_squash", "cucumber", "artichoke", "bell_pepper", "cardoon", "mushroom",
        "corn", "mashed_potato", "guacamole", "eggnog", "hotdog", "pizza", "bagel", "pretzel",
    ),
    "plastic_bottle": (
        "water_bottle", "pop_bottle", "pill_bottle", "plastic_bag", "wine_bottle", "beer_bottle",
        "whiskey_jug", "water_jug", "nipple", "soap_dispenser", "lotion", "spray", "bucket",
    ),
    "metal_can": (
        "beer_glass", "cocktail_shaker", "can_opener", "milk_can", "ashcan", "oil_filter",
        "strainer", "frying_pan", "wok", "teapot", "kettle", "tin", "lighter", "screwdriver",
    ),
    "paper": (
        "envelope", "carton", "packet", "book_jacket", "menu", "toilet_tissue", "paper_towel",
        "binder", "notebook", "comic_book", "crossword", "tray", "matchstick",
    ),
}


class RealWorldMobileNetClassifier:
    """Real-world webcam TFLite MobileNetV3Small classifier mapped to the 6 waste categories."""

    def __init__(self, model_path: Path | None = None, index_path: Path | None = None) -> None:
        self.model_path = model_path or (ARTIFACTS_DIR / "mobilenetv3_imagenet.tflite")
        self.index_path = index_path or (ARTIFACTS_DIR / "imagenet_class_index.json")
        raw_idx = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.imagenet_labels = [raw_idx[str(i)][1] for i in range(1000)]

        # Precompute index masks per waste class
        self.class_indices: dict[str, list[int]] = {c: [] for c in CLASSES}
        for i, lbl in enumerate(self.imagenet_labels):
            low = lbl.lower()
            for waste_cls, kws in _IMAGENET_WASTE_KEYWORDS.items():
                if any(kw in low for kw in kws):
                    self.class_indices[waste_cls].append(i)
                    break

        self.interpreter = _load_interpreter(self.model_path)
        self.interpreter.allocate_tensors()
        self.in_detail = self.interpreter.get_input_details()[0]
        self.out_detail = self.interpreter.get_output_details()[0]

    def predict(self, rgb_image: np.ndarray) -> VisionPrediction:
        t0 = time.perf_counter()
        if rgb_image.shape[:2] != IMG_SIZE:
            rgb_image = np.asarray(Image.fromarray(rgb_image).resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
        inp = rgb_image[None, ...].astype(np.float32)
        self.interpreter.set_tensor(self.in_detail["index"], inp)
        self.interpreter.invoke()
        probs1000 = self.interpreter.get_tensor(self.out_detail["index"])[0].astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_idx = int(np.argmax(probs1000))
        raw_label = self.imagenet_labels[top_idx]

        scores = {c: float(np.sum(probs1000[idxs])) if idxs else 0.0 for c, idxs in self.class_indices.items()}
        total_waste_mass = sum(scores.values())
        if total_waste_mass > 1e-4:
            class_probs = {c: v / total_waste_mass for c, v in scores.items()}
        else:
            class_probs = {c: 1.0 / len(CLASSES) for c in CLASSES}

        # Blend certainty with total waste-relevant mass so background scenes yield low confidence
        p_org_raw = sum(p for c, p in class_probs.items() if CLASS_TO_STREAM[c] == "ORGANIC")
        relevance = float(np.clip(total_waste_mass * 2.4, 0.0, 1.0))
        p_organic = 0.5 * (1.0 - relevance) + p_org_raw * relevance
        p_other = 1.0 - p_organic
        best_cls = max(class_probs.items(), key=lambda kv: kv[1])[0]
        stream = "ORGANIC" if p_organic >= p_other else "OTHER"
        ent_arr = np.array(list(class_probs.values()), dtype=np.float32)
        ent = -float(np.sum(ent_arr * np.log(np.clip(ent_arr, 1e-8, 1.0))) / np.log(len(CLASSES)))
        if relevance < 0.25:
            ent = max(ent, 0.80)

        return VisionPrediction(
            predicted_class=best_cls,
            stream=stream,
            confidence=float(max(p_organic, p_other)),
            p_organic=float(p_organic),
            p_other=float(p_other),
            entropy=ent,
            class_probs=class_probs,
            latency_ms=latency_ms,
            raw_label=raw_label,
        )
