"""Active-learning queue: stores uncertain / conflicting belt frames for targeted retraining."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

from waste_ai.config import CLASSES, DATA_DIR, UNCERTAIN_QUEUE_DIR
from waste_ai.edge.fusion import FusionDecision, SensorSnapshot


class ActiveLearningQueue:
    """Persists hard/uncertain belt items on the Pi SD card for human-in-the-loop labeling."""

    def __init__(self, queue_dir: Path = UNCERTAIN_QUEUE_DIR) -> None:
        self.queue_dir = queue_dir
        self.queue_dir.mkdir(parents=True, exist_ok=True)

    def save_sample(self, rgb_image: np.ndarray, sensors: SensorSnapshot, decision: FusionDecision) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stem = f"uncertain_{ts}"
        img_path = self.queue_dir / f"{stem}.png"
        meta_path = self.queue_dir / f"{stem}.json"
        Image.fromarray(rgb_image).save(img_path)
        meta = {
            "image": img_path.name,
            "captured_at": ts,
            "sensors": {
                "moisture_1_pct": sensors.moisture_1_pct,
                "moisture_2_pct": sensors.moisture_2_pct,
                "metal_detected": sensors.metal_detected,
                "pi_temp_c": sensors.pi_temp_c,
            },
            "decision": decision.to_dict(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return img_path

    def list_pending(self, limit: int = 50) -> list[dict]:
        items: list[dict] = []
        for meta_file in sorted(self.queue_dir.glob("uncertain_*.json"), reverse=True)[:limit]:
            try:
                items.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items

    def promote_sample(self, image_name: str, true_label: str, train_dir: Path = DATA_DIR / "train") -> Path:
        if true_label not in CLASSES:
            raise ValueError(f"Label '{true_label}' must be one of {CLASSES}")
        src_img = self.queue_dir / image_name
        src_meta = src_img.with_suffix(".json")
        if not src_img.exists():
            raise FileNotFoundError(f"Queued sample not found: {src_img}")
        dst_dir = train_dir / true_label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_img = dst_dir / src_img.name
        shutil.move(str(src_img), str(dst_img))
        if src_meta.exists():
            src_meta.unlink()
        return dst_img
