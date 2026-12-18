"""Dataset generation (messy conveyor waste) and directory loading utilities."""

from __future__ import annotations

from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image

from waste_ai.config import CLASSES, IMG_SIZE
from waste_ai.vision.augment import messy_waste_augment

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_belt_background(size: tuple[int, int], rng: np.random.Generator, fouled: float = 0.0) -> np.ndarray:
    """Create a dark rubber conveyor belt background with side rails and optional wet residue."""
    w, h = size
    base = np.full((h, w, 3), 38, dtype=np.float32)
    noise = rng.normal(0, 5.5, (h, w, 1)).astype(np.float32)
    stripes = (np.sin(np.linspace(0, 12 * np.pi, w))[None, :, None] * 3.0).astype(np.float32)
    bg = np.clip(base + noise + stripes, 18, 70).astype(np.uint8)

    # Subtle side rails along top/bottom edges
    rail_h = max(8, h // 16)
    bg[:rail_h, :] = [195, 198, 202]
    bg[-rail_h:, :] = [195, 198, 202]

    if fouled > 0.0:
        n_blobs = int(4 + fouled * 14)
        overlay = bg.copy()
        for _ in range(n_blobs):
            cx, cy = int(rng.uniform(0.1 * w, 0.9 * w)), int(rng.uniform(rail_h + 6, h - rail_h - 6))
            rx, ry = int(rng.uniform(8, 28)), int(rng.uniform(5, 18))
            col = (int(rng.uniform(68, 125)), int(rng.uniform(58, 96)), int(rng.uniform(30, 55)))
            cv2.ellipse(overlay, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, col, -1)
        overlay = cv2.GaussianBlur(overlay, (9, 9), 0)
        bg = cv2.addWeighted(overlay, min(0.85, 0.35 + 0.5 * fouled), bg, 1.0 - min(0.85, 0.35 + 0.5 * fouled), 0)
    return bg


def _draw_banana_peel(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    pts = []
    for t in np.linspace(-1.15, 1.15, 9):
        x = cx + int(sc * 44 * np.cos(t) - sc * 28)
        y = cy + int(sc * 44 * np.sin(t))
        pts.append((x, y))
    pts_arr = np.array(pts, dtype=np.int32)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    pts_r = cv2.transform(pts_arr[None, :, :], rot)[0]
    yellow = (int(rng.integers(210, 248)), int(rng.integers(170, 212)), int(rng.integers(22, 55)))
    cv2.polylines(canvas, [pts_r], False, yellow, thickness=max(6, int(14 * sc)))
    # Brown stem & tips
    cv2.circle(canvas, tuple(pts_r[0]), max(3, int(6 * sc)), (98, 66, 30), -1)
    cv2.circle(canvas, tuple(pts_r[-1]), max(3, int(5 * sc)), (85, 55, 25), -1)


def _draw_apple(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    r = max(14, int(28 * sc))
    red = (int(rng.integers(168, 220)), int(rng.integers(28, 62)), int(rng.integers(26, 52)))
    cv2.ellipse(canvas, (cx, cy), (r, int(r * 0.92)), ang, 0, 360, red, -1)
    # Highlight + leaf + stem
    cv2.ellipse(canvas, (cx - r // 3, cy - r // 3), (r // 4, r // 6), ang, 0, 360, (240, 120, 110), -1)
    cv2.line(canvas, (cx, cy - r + 4), (cx + int(5 * sc), cy - r - int(10 * sc)), (88, 56, 26), max(2, int(3 * sc)))
    cv2.ellipse(canvas, (cx + int(9 * sc), cy - r - int(4 * sc)), (int(8 * sc), int(4 * sc)), -25, 0, 360, (68, 152, 52), -1)


def _draw_vegetable(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    pts = []
    for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        rr = sc * rng.uniform(22, 36)
        pts.append([cx + int(rr * np.cos(a)), cy + int(rr * 0.78 * np.sin(a))])
    pts_arr = np.array(pts, dtype=np.int32)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    pts_r = cv2.transform(pts_arr[None, :, :], rot)[0]
    green = (int(rng.integers(72, 130)), int(rng.integers(145, 198)), int(rng.integers(40, 75)))
    cv2.fillPoly(canvas, [pts_r], green)
    cv2.polylines(canvas, [pts_r], True, (165, 212, 115), max(1, int(2 * sc)))


def _draw_plastic_bottle(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    bw, bh = int(58 * sc), int(26 * sc)
    overlay = np.zeros_like(canvas)
    box_pts = np.array([
        [cx - bw // 2, cy - bh // 2],
        [cx + bw // 2, cy - bh // 2],
        [cx + bw // 2, cy + bh // 2],
        [cx - bw // 2, cy + bh // 2],
    ], dtype=np.int32)
    neck_pts = np.array([
        [cx + bw // 2, cy - bh // 4],
        [cx + bw // 2 + int(12 * sc), cy - bh // 5],
        [cx + bw // 2 + int(12 * sc), cy + bh // 5],
        [cx + bw // 2, cy + bh // 4],
    ], dtype=np.int32)
    cap_pts = np.array([
        [cx + bw // 2 + int(12 * sc), cy - bh // 4],
        [cx + bw // 2 + int(20 * sc), cy - bh // 4],
        [cx + bw // 2 + int(20 * sc), cy + bh // 4],
        [cx + bw // 2 + int(12 * sc), cy + bh // 4],
    ], dtype=np.int32)
    lab_pts = np.array([
        [cx - bw // 5, cy - bh // 2],
        [cx + bw // 5, cy - bh // 2],
        [cx + bw // 5, cy + bh // 2],
        [cx - bw // 5, cy + bh // 2],
    ], dtype=np.int32)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    for pts, col in [
        (box_pts, (145, 205, 235)),
        (neck_pts, (175, 220, 240)),
        (cap_pts, (28, 98, 198)),
        (lab_pts, (235, 240, 244)),
    ]:
        pr = cv2.transform(pts[None, :, :], rot)[0]
        cv2.fillPoly(overlay, [pr], col)
    mask = np.any(overlay > 0, axis=-1)
    canvas[mask] = (0.72 * overlay[mask] + 0.28 * canvas[mask]).astype(np.uint8)


def _draw_metal_can(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    cw, ch = int(46 * sc), int(28 * sc)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    body = np.array([
        [cx - cw // 2, cy - ch // 2],
        [cx + cw // 2, cy - ch // 2],
        [cx + cw // 2, cy + ch // 2],
        [cx - cw // 2, cy + ch // 2],
    ], dtype=np.int32)
    label = np.array([
        [cx - cw // 3, cy - ch // 2],
        [cx + cw // 3, cy - ch // 2],
        [cx + cw // 3, cy + ch // 2],
        [cx - cw // 3, cy + ch // 2],
    ], dtype=np.int32)
    for pts, col in [(body, (198, 204, 210)), (label, (195, 48, 44))]:
        pr = cv2.transform(pts[None, :, :], rot)[0]
        cv2.fillPoly(canvas, [pr], col)
    # Metallic sheen stripe
    stripe = np.array([
        [cx - cw // 2, cy - 3],
        [cx + cw // 2, cy - 3],
        [cx + cw // 2, cy + 3],
        [cx - cw // 2, cy + 3],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [cv2.transform(stripe[None, :, :], rot)[0]], (242, 245, 248))


def _draw_paper(canvas: np.ndarray, cx: int, cy: int, sc: float, ang: float, rng: np.random.Generator) -> None:
    pts = []
    for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        rr = sc * rng.uniform(22, 34)
        pts.append([cx + int(rr * np.cos(a)), cy + int(rr * np.sin(a))])
    pts_arr = np.array(pts, dtype=np.int32)
    rot = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    pts_r = cv2.transform(pts_arr[None, :, :], rot)[0]
    offwhite = (int(rng.integers(222, 245)), int(rng.integers(216, 238)), int(rng.integers(200, 224)))
    cv2.fillPoly(canvas, [pts_r], offwhite)
    # Crumple creases
    for _ in range(3):
        i, j = int(rng.integers(0, len(pts_r))), int(rng.integers(0, len(pts_r)))
        cv2.line(canvas, tuple(pts_r[i]), tuple(pts_r[j]), (185, 178, 165), 1)


_DRAWERS = {
    "banana_peel": _draw_banana_peel,
    "apple": _draw_apple,
    "vegetable": _draw_vegetable,
    "plastic_bottle": _draw_plastic_bottle,
    "metal_can": _draw_metal_can,
    "paper": _draw_paper,
}


def generate_conveyor_item_image(
    cls: str,
    rng: np.random.Generator,
    size: tuple[int, int] = IMG_SIZE,
    messy: bool = True,
) -> np.ndarray:
    """Render a synthetic overhead conveyor camera crop for one waste class."""
    fouled = float(rng.uniform(0.0, 0.35)) if messy else 0.0
    canvas = make_belt_background(size, rng, fouled=fouled)
    w, h = size
    cx = int(w // 2 + rng.uniform(-w * 0.12, w * 0.12))
    cy = int(h // 2 + rng.uniform(-h * 0.12, h * 0.12))
    sc = float(rng.uniform(0.85, 1.35))
    ang = float(rng.uniform(-180, 180))
    _DRAWERS[cls](canvas, cx, cy, sc, ang, rng)
    if messy:
        canvas = messy_waste_augment(canvas, rng, severity=float(rng.uniform(0.35, 0.85)))
    return canvas


def generate_synthetic_dataset(
    out_dir: Path,
    train_per_class: int = 80,
    val_per_class: int = 24,
    seed: int = 42,
) -> dict[str, int]:
    """Generate separate train, val_clean, and val_messy folders (zero leakage)."""
    rng = np.random.default_rng(seed)
    counts = {"train": 0, "val_clean": 0, "val_messy": 0}
    specs = [("train", train_per_class, True), ("val_clean", val_per_class, False), ("val_messy", val_per_class, True)]
    for split, n, messy in specs:
        for cls in CLASSES:
            cls_dir = out_dir / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(n):
                img = generate_conveyor_item_image(cls, rng, size=IMG_SIZE, messy=messy)
                Image.fromarray(img).save(cls_dir / f"{cls}_{idx:04d}.png")
                counts[split] += 1

    # Generate empty belt baseline & fouled belt samples for belt-fouling calibration
    belt_dir = out_dir / "belt_samples"
    (belt_dir / "clean").mkdir(parents=True, exist_ok=True)
    (belt_dir / "fouled").mkdir(parents=True, exist_ok=True)
    for idx in range(15):
        Image.fromarray(make_belt_background(IMG_SIZE, rng, fouled=0.0)).save(belt_dir / "clean" / f"clean_{idx:03d}.png")
        Image.fromarray(make_belt_background(IMG_SIZE, rng, fouled=float(rng.uniform(0.45, 0.95)))).save(
            belt_dir / "fouled" / f"fouled_{idx:03d}.png"
        )

    manifest = {"classes": list(CLASSES), "counts": counts}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return counts


def load_image_folder(split_dir: Path, img_size: tuple[int, int] = IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Load RGB images and integer class labels from <split_dir>/<class_name>/*."""
    xs, ys = [], []
    for label_idx, cls in enumerate(CLASSES):
        cdir = split_dir / cls
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() not in VALID_EXTS:
                continue
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize(img_size, Image.Resampling.BILINEAR), dtype=np.uint8)
            xs.append(arr)
            ys.append(label_idx)
    if not xs:
        raise FileNotFoundError(f"No images found under {split_dir} matching classes {CLASSES}")
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)
