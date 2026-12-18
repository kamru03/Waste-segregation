"""Train waste classifier (MobileNetV3-Small or compact CNN), calibrate confidence, and export TFLite."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from waste_ai.config import ARTIFACTS_DIR, CLASS_TO_STREAM, CLASSES, DATA_DIR, IMG_SIZE, PROJECT_ROOT

os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_home"))
import tensorflow as tf
from waste_ai.vision.augment import messy_waste_augment
from waste_ai.vision.dataset import generate_synthetic_dataset, load_image_folder


def build_model(num_classes: int = len(CLASSES), backbone: str = "mobilenetv3", weights: str | None = "imagenet") -> tf.keras.Model:
    """Create a Pi-friendly image classifier returning raw logits."""
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), dtype=tf.float32, name="rgb_image")
    if backbone == "mobilenetv3":
        try:
            base = tf.keras.applications.MobileNetV3Small(
                input_shape=(*IMG_SIZE, 3),
                include_top=False,
                weights=weights,
                minimalistic=True,
                include_preprocessing=True,
            )
            base.trainable = False
            x = base(inputs, training=False)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            x = tf.keras.layers.Dropout(0.25)(x)
            x = tf.keras.layers.Dense(96, activation="relu")(x)
            logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
            return tf.keras.Model(inputs, logits, name="waste_mobilenetv3_small")
        except Exception as exc:
            print(f"[warn] MobileNetV3 weights unavailable ({exc}); falling back to compact_cnn.")

    # Compact depthwise-separable CNN (~180k params, ultra-fast int8 inference on Pi 4)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    for filters in (24, 48, 96, 128):
        x = tf.keras.layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs, logits, name="waste_compact_cnn")


def _augment_batch(x: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for i in range(len(x)):
        img = x[i]
        if rng.random() < 0.5:
            img = np.fliplr(img)
        if rng.random() < 0.5:
            img = np.flipud(img)
        if rng.random() < 0.7:
            img = messy_waste_augment(img, rng, severity=float(rng.uniform(0.25, 0.75)))
        out[i] = img
    return out, y


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation logits."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 51):
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def evaluate_predictions(logits: np.ndarray, labels: np.ndarray, temperature: float) -> dict:
    """Compute item-level accuracy and Organic-vs-Other biogas safety metrics."""
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)

    stream_true = np.array([1 if CLASS_TO_STREAM[CLASSES[y]] == "ORGANIC" else 0 for y in labels])
    stream_pred = np.array([1 if CLASS_TO_STREAM[CLASSES[p]] == "ORGANIC" else 0 for p in preds])
    false_organic = float(np.mean((stream_pred == 1) & (stream_true == 0))) if np.any(stream_true == 0) else 0.0

    return {
        "item_accuracy": float(accuracy_score(labels, preds)),
        "stream_accuracy": float(accuracy_score(stream_true, stream_pred)),
        "false_organic_rate": false_organic,
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "report": classification_report(labels, preds, target_names=list(CLASSES), output_dict=True, zero_division=0),
    }


def export_tflite_models(model: tf.keras.Model, rep_images: np.ndarray, artifacts_dir: Path) -> dict[str, Path]:
    """Export float16 and full int8 quantized TFLite models for Raspberry Pi 4."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fp16_path = artifacts_dir / "waste_classifier_fp16.tflite"
    int8_path = artifacts_dir / "waste_classifier_int8.tflite"

    # Float16 TFLite
    conv_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_fp16.target_spec.supported_types = [tf.float16]
    fp16_bytes = conv_fp16.convert()
    fp16_path.write_bytes(fp16_bytes)

    # Full Int8 TFLite (fastest on Pi 4 ARM Cortex-A72)
    def representative_dataset():
        for i in range(min(60, len(rep_images))):
            yield [rep_images[i : i + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.uint8
    conv_int8.inference_output_type = tf.int8
    int8_bytes = conv_int8.convert()
    int8_path.write_bytes(int8_bytes)

    return {"fp16": fp16_path, "int8": int8_path}


def train_and_export(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 12,
    batch_size: int = 16,
    backbone: str = "compact_cnn",
    use_imagenet: bool = False,
) -> dict:
    """End-to-end training, calibration, evaluation, and TFLite export."""
    if not (data_dir / "train").exists():
        print(f"Generating synthetic messy-waste dataset in {data_dir}...")
        generate_synthetic_dataset(data_dir)

    x_train, y_train = load_image_folder(data_dir / "train")
    x_val_messy, y_val_messy = load_image_folder(data_dir / "val_messy")
    val_clean_dir = data_dir / "val_clean"
    has_clean = val_clean_dir.exists()
    if has_clean:
        x_val_clean, y_val_clean = load_image_folder(val_clean_dir)

    # Add messy augmentations to expand training robustness
    x_aug, y_aug = _augment_batch(x_train, y_train, seed=7)
    x_all = np.concatenate([x_train, x_aug], axis=0).astype(np.float32)
    y_all = np.concatenate([y_train, y_aug], axis=0)

    cls_weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_all)
    class_weight_dict = {i: float(w) for i, w in enumerate(cls_weights)}

    model = build_model(len(CLASSES), backbone=backbone, weights="imagenet" if use_imagenet else None)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    model.fit(
        x_all,
        y_all,
        validation_data=(x_val_messy.astype(np.float32), y_val_messy),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )

    logits_messy = model.predict(x_val_messy.astype(np.float32), verbose=0)
    temperature = calibrate_temperature(logits_messy, y_val_messy)
    metrics_messy = evaluate_predictions(logits_messy, y_val_messy, temperature)
    metrics_clean = (
        evaluate_predictions(model.predict(x_val_clean.astype(np.float32), verbose=0), y_val_clean, temperature)
        if has_clean
        else None
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    keras_path = artifacts_dir / "waste_classifier.keras"
    model.save(keras_path)
    tflite_paths = export_tflite_models(model, x_val_messy, artifacts_dir)

    metadata = {
        "classes": list(CLASSES),
        "class_to_stream": CLASS_TO_STREAM,
        "img_size": list(IMG_SIZE),
        "backbone": model.name,
        "temperature": temperature,
        "metrics_val_messy": metrics_messy,
        "metrics_val_clean": metrics_clean,
        "int8_sha256": hashlib.sha256(tflite_paths["int8"].read_bytes()).hexdigest(),
        "fp16_size_kb": round(tflite_paths["fp16"].stat().st_size / 1024, 1),
        "int8_size_kb": round(tflite_paths["int8"].stat().st_size / 1024, 1),
    }
    (artifacts_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(description="Train messy-waste classifier and export TFLite models.")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--backbone", choices=("compact_cnn", "mobilenetv3"), default="compact_cnn")
    ap.add_argument("--imagenet", action="store_true", help="Download ImageNet weights for MobileNetV3Small")
    args = ap.parse_args()
    meta = train_and_export(
        data_dir=args.data,
        artifacts_dir=args.artifacts,
        epochs=args.epochs,
        backbone=args.backbone,
        use_imagenet=args.imagenet,
    )
    print(json.dumps({
        "backbone": meta["backbone"],
        "temperature": meta["temperature"],
        "val_messy_item_acc": round(meta["metrics_val_messy"]["item_accuracy"], 4),
        "val_messy_stream_acc": round(meta["metrics_val_messy"]["stream_accuracy"], 4),
        "false_organic_rate": round(meta["metrics_val_messy"]["false_organic_rate"], 4),
        "int8_size_kb": meta["int8_size_kb"],
    }, indent=2))


if __name__ == "__main__":
    main()
