"""Domain-randomized augmentations simulating real messy, wet, crushed MSW on a lit conveyor."""

from __future__ import annotations

import cv2
import numpy as np


def apply_wet_sheen(img: np.ndarray, rng: np.random.Generator, strength: float = 0.6) -> np.ndarray:
    """Simulate wet waste surface darkening, saturation boost, and specular moisture glints."""
    out = img.astype(np.float32)
    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + 0.25 * strength), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 - 0.12 * strength), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    h, w = out.shape[:2]
    glint_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(rng.integers(3, 9)):
        cx = int(rng.uniform(0.15 * w, 0.85 * w))
        cy = int(rng.uniform(0.15 * h, 0.85 * h))
        ax = int(rng.uniform(4, 18))
        ay = int(rng.uniform(2, 10))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(glint_mask, (cx, cy), (ax, ay), angle, 0, 360, float(rng.uniform(0.45, 0.9)), -1)
    glint_mask = cv2.GaussianBlur(glint_mask, (0, 0), sigmaX=2.5) * strength
    out = out * (1.0 - glint_mask[..., None]) + 255.0 * glint_mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_crushed_warp(img: np.ndarray, rng: np.random.Generator, severity: float = 0.5) -> np.ndarray:
    """Apply localized spatial warping to mimic crushed bottles, crumpled paper, and mashed produce."""
    h, w = img.shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = rng.normal(0, 1, (h // 16 + 2, w // 16 + 2)).astype(np.float32)
    dy = rng.normal(0, 1, (h // 16 + 2, w // 16 + 2)).astype(np.float32)
    dx = cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC)
    scale = 7.0 * severity
    map_x = np.clip(grid_x + dx * scale, 0, w - 1)
    map_y = np.clip(grid_y + dy * scale, 0, h - 1)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_led_glare(img: np.ndarray, rng: np.random.Generator, intensity: float = 0.45) -> np.ndarray:
    """Simulate overhead 12 V LED strip lighting band and uneven enclosure shadows."""
    h, w = img.shape[:2]
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    cx = float(rng.uniform(-0.5, 0.5))
    cy = float(rng.uniform(-0.5, 0.5))
    theta = float(rng.uniform(-0.4, 0.4))
    proj = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
    band = np.exp(-((proj) / rng.uniform(0.18, 0.4)) ** 2) * intensity * 95.0
    vignette = 1.0 - 0.25 * intensity * (x**2 + y**2)
    out = img.astype(np.float32) * vignette[..., None] + band[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_smear_and_debris(img: np.ndarray, rng: np.random.Generator, amount: float = 0.5) -> np.ndarray:
    """Overlay organic smudges, dirt specks, and moisture residue across item and belt."""
    out = img.copy()
    h, w = out.shape[:2]
    overlay = out.copy()
    smear_colors = [(72, 58, 36), (92, 82, 44), (54, 48, 38), (110, 96, 60)]
    for _ in range(int(rng.integers(2, 6))):
        c = smear_colors[int(rng.integers(0, len(smear_colors)))]
        pt1 = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        pt2 = (int(pt1[0] + rng.uniform(-35, 35)), int(pt1[1] + rng.uniform(-25, 25)))
        cv2.line(overlay, pt1, pt2, c, thickness=int(rng.integers(3, 12)))
    overlay = cv2.GaussianBlur(overlay, (7, 7), 0)
    alpha = float(rng.uniform(0.15, 0.38)) * amount
    out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    for _ in range(int(rng.integers(4, 15))):
        px, py = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        r = int(rng.integers(1, 4))
        c = (int(rng.integers(35, 110)), int(rng.integers(35, 95)), int(rng.integers(25, 70)))
        cv2.circle(out, (px, py), r, c, -1)
    return out


def apply_motion_blur(img: np.ndarray, rng: np.random.Generator, max_k: int = 7) -> np.ndarray:
    """Directional motion blur along conveyor +X axis (~0.1 m/s belt speed)."""
    k = int(rng.choice([3, 5, max_k]))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def messy_waste_augment(
    img: np.ndarray,
    rng: np.random.Generator | None = None,
    severity: float = 0.65,
) -> np.ndarray:
    """Full domain-randomization pipeline for real messy household waste on the belt."""
    rng = rng or np.random.default_rng()
    out = img.copy()
    if rng.random() < 0.75:
        out = apply_crushed_warp(out, rng, severity=severity * float(rng.uniform(0.5, 1.1)))
    if rng.random() < 0.75:
        out = apply_wet_sheen(out, rng, strength=severity * float(rng.uniform(0.4, 1.0)))
    if rng.random() < 0.65:
        out = apply_smear_and_debris(out, rng, amount=severity)
    if rng.random() < 0.80:
        out = apply_led_glare(out, rng, intensity=severity * float(rng.uniform(0.4, 1.0)))
    if rng.random() < 0.45:
        out = apply_motion_blur(out, rng)
    return out
