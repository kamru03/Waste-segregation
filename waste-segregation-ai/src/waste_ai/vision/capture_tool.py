"""USB belt-image capture tool for Ant Esports Iris Webcam (65 deg FOV, 2 MP) on Raspberry Pi 3B."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time
import cv2

from waste_ai.config import CAMERA_CAPTURE_RES, CLASSES, DATA_DIR


def _pulse_led(gpio_pin: int, on: bool) -> None:
    """Toggle MOSFET-switched 12 V LED strip on Raspberry Pi 3B GPIO17 when gpiozero is available."""
    try:
        from gpiozero import LED  # type: ignore
        led = LED(gpio_pin)
        if on:
            led.on()
        else:
            led.off()
    except Exception:
        pass


def capture_belt_sample(
    label: str,
    out_root: Path = DATA_DIR / "real_captured",
    camera_index: int = 0,
    count: int = 1,
    interval_s: float = 0.8,
    led_gpio: int = 17,
    warmup_frames: int = 5,
) -> list[Path]:
    """Capture frames from the Ant Esports Iris USB webcam using MJPG 640x480 for low Pi 3B CPU/USB load."""
    if label not in CLASSES:
        raise ValueError(f"Unknown class '{label}'. Choose from: {CLASSES}")

    save_dir = out_root / label
    save_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open USB camera index {camera_index}")

    # Configure USB 2.0 MJPG mode & 640x480 so Raspberry Pi 3B avoids 1080p raw USB bottlenecks
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CAPTURE_RES[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CAPTURE_RES[1])
    cap.set(cv2.CAP_PROP_FPS, 15)

    saved: list[Path] = []
    try:
        _pulse_led(led_gpio, True)
        time.sleep(0.2)
        # Flush initial frames so Iris USB auto-exposure settles under the LED strip
        for _ in range(warmup_frames):
            cap.read()

        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                continue
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = save_dir / f"{label}_{ts}_{i:02d}.jpg"
            cv2.imwrite(str(path), frame)
            saved.append(path)
            if i + 1 < count:
                time.sleep(interval_s)
    finally:
        _pulse_led(led_gpio, False)
        cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture real belt images from Ant Esports Iris USB webcam.")
    ap.add_argument("--label", required=True, choices=CLASSES, help="Waste item class label")
    ap.add_argument("--count", type=int, default=5, help="Number of frames to capture")
    ap.add_argument("--camera", type=int, default=0, help="USB camera /dev/video index")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "real_captured", help="Target directory")
    args = ap.parse_args()
    paths = capture_belt_sample(args.label, out_root=args.out, camera_index=args.camera, count=args.count)
    print(f"Saved {len(paths)} image(s) to {args.out / args.label}")


if __name__ == "__main__":
    main()
