"""Central hardware, ML, and sensor-fusion configuration for VK26-IITH-SC-0100.

Hardware revision:
- Compute: Raspberry Pi 3B (1 GB RAM, quad-core Cortex-A53)
- Camera: Ant Esports Iris USB Webcam (2 MP, 1920x1080 max, 65 deg FOV, fixed focus, auto exposure)
- Conveyor Drive: Usongshine 17HS4401 NEMA 17 Stepper + TB6600 Stepper Driver (PUL/DIR/ENA)
- Controller: ESP32 DevKit (real-time stepper pulses, servo diverter, sensors, safety interlocks)
"""

import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
UNCERTAIN_QUEUE_DIR = PROJECT_ROOT / "uncertain_queue"

# Fine-grained classes aligned with the digital twin & household MSW streams
CLASSES = (
    "banana_peel",
    "apple",
    "vegetable",
    "plastic_bottle",
    "metal_can",
    "paper",
)

ORGANIC_CLASSES = frozenset({"banana_peel", "apple", "vegetable"})
OTHER_CLASSES = frozenset({"plastic_bottle", "metal_can", "paper"})

# Mapping to physical diverter targets
CLASS_TO_STREAM = {
    cls: ("ORGANIC" if cls in ORGANIC_CLASSES else "OTHER") for cls in CLASSES
}
STREAM_TO_BIN = {"ORGANIC": "GREEN", "OTHER": "BLUE"}

# Vision model & Ant Esports Iris USB Camera settings (on Raspberry Pi 3B)
EDGE_BOARD = "Raspberry Pi 3B"
CAMERA_MODEL = "Ant Esports Iris USB (65 deg FOV, 2MP Fixed Focus)"
CAMERA_CAPTURE_RES = (640, 480)   # Downscaled from 1080p MJPG for low USB 2.0 & Pi 3B CPU load
CAMERA_FOV_DEG = 65.0
IMG_SIZE = (224, 224)
PI_TFLITE_THREADS = 2             # Leaves 2 cores free on Pi 3B for USB capture & UART
MODEL_BASE_FPS = 5.0              # Tuned for Raspberry Pi 3B Cortex-A53 budget
CONVEYOR_SPEED_MMS = 100.0        # ~0.1 m/s belt speed

# Conveyor Stepper Drive: Usongshine 17HS4401 + TB6600
STEPPER_MOTOR = "Usongshine 17HS4401 (NEMA 17, 1.8 deg, 1.7 A)"
STEPPER_DRIVER = "TB6600 (1/8 microstep, 1.5-1.7 A DIP)"
STEPPER_FULL_STEPS_PER_REV = 200
MICROSTEPPING = 8
STEPS_PER_REV = STEPPER_FULL_STEPS_PER_REV * MICROSTEPPING  # 1600 steps/rev
ROLLER_RADIUS_MM = 30.0
BELT_MM_PER_REV = 2.0 * math.pi * ROLLER_RADIUS_MM         # ~188.50 mm/rev
STEPS_PER_MM = STEPS_PER_REV / BELT_MM_PER_REV             # ~8.49 steps/mm

# Biogas-safe fusion & uncertainty guard thresholds
CONFIDENCE_THRESHOLD = 0.68       # Below this -> fail-safe route to OTHER bin
HIGH_ENTROPY_THRESHOLD = 0.72     # Normalized Shannon entropy threshold for OOD / ambiguity
MOISTURE_WET_THRESHOLD = 45.0     # % capacitive moisture indicating wet organic waste
MOISTURE_DRY_THRESHOLD = 20.0     # % capacitive moisture indicating dry waste
DISAGREEMENT_MARGIN = 0.25        # Triggers active-learning capture when vision & sensors conflict

# Thermal & energy governor limits (Raspberry Pi 3B)
PI_TEMP_WARN_C = 65.0             # Reduce USB camera FPS and pulse LED strip only on IR trigger
PI_TEMP_CRITICAL_C = 76.0         # Hand over sorting decisions to ESP32 sensor-only fallback
THERMAL_LIMIT_C = 80.0            # Pi 3B thermal throttling limit

# Belt fouling & gas safety thresholds
BELT_FOULING_WARN = 0.16          # Normalized empty-belt residue score
MQ4_ALARM_PPM = 1000.0            # Methane alarm threshold -> stop shredder & vent organic bin
FILL_DISPATCH_PCT = 80.0          # Bin fill threshold for collection truck dispatch

# Pi 3B <-> ESP32 UART link
UART_PORT = "/dev/serial0"
UART_BAUD = 115200
UART_TIMEOUT_S = 0.25
HEARTBEAT_TIMEOUT_S = 2.0
