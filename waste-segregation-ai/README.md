# Decentralized Smart Waste Segregation & Collection — Edge AI

**Vishwakarma Awards 2026–27 (`VK26-IITH-SC-0100`)**

This repository is a standalone AI/ML & edge-control companion module inside `c:\Users\gunja\Waste-segregation\waste-segregation-ai` (without modifying any existing CAD, simulation, or animation files in the parent folder). It implements the intelligence, safety fallbacks, thermal/energy protections, and smart-collection analytics tailored for your hardware stack:

- **Edge Compute**: **Raspberry Pi 3B** (1 GB RAM, quad-core Cortex-A53; 2-thread int8 TFLite inference at `5 FPS` base)
- **Camera**: **Ant Esports Iris USB Webcam** (`2 MP`, `1920×1080` max, `65°` FOV, fixed focus, auto exposure — captured in `640×480` MJPG over USB 2.0)
- **Conveyor Drive**: **Usongshine `17HS4401` NEMA 17 Stepper** (`1.8°/step`, `1.7 A`) + **`TB6600` Stepper Driver** (`1/8` microstepping = `1600 steps/rev`, `PUL/DIR/ENA` from ESP32)
- **Real-Time Controller & Safety**: **ESP32 DevKit** + capacitive moisture (`x2`), `LJ12A3` inductive metal, `HX711` load cells (`x2`), IR fill (`x4`), `MQ-4` methane sensor, `MG996R` diverter servo

---

## Key Innovations Built

1. **Biogas-Safe Multimodal Sensor Fusion (`src/waste_ai/edge/fusion.py`)**
   - Combines temperature-calibrated **TFLite Vision** with **capacitive moisture sensors** and the **LJ12A3 inductive metal sensor**.
   - **Hard Metal Override**: Any inductive metal detection forces routing to `OTHER` (`BLUE` bin) to protect the bio-waste digester.
   - **Biogas Purity Guard**: Low-confidence or high-entropy (ambiguous/mixed) items fail-safe to `OTHER` rather than contaminating `ORGANIC`.
   - **ESP32 Sensor-Only Fallback**: If the Iris USB camera fails or Pi 3B CPU reaches `76 °C`, decisions fall back cleanly to moisture + metal.

2. **Messy-Waste Domain-Randomized Augmentations (`src/waste_ai/vision/augment.py`)**
   - Targets the **Classification Gap** (clean public datasets vs real wet, crushed household MSW under a `12 V` LED strip) using wet specular sheen, crushed spatial warping, organic smears, directional conveyor blur, and LED glare bands.
   - Includes `src/waste_ai/vision/capture_tool.py` to capture real labeled belt frames from the Ant Esports Iris USB webcam on Pi 3B (MJPG `640×480`, auto-exposure warmup, GPIO17 MOSFET LED pulse).

3. **Pi 3B Thermal & Power Governor + Belt Wet-Residue Fouling Detector (`src/waste_ai/edge/thermal_and_fouling.py`)**
   - Monitors Pi 3B temperature (`vcgencmd measure_temp`) to scale FPS (`5 FPS` → `2 FPS` at `65 °C` → `0 FPS` sensor fallback at `76 °C`) below the `80 °C` hardware throttle limit.
   - Compares empty-belt frames against a clean baseline to warn of wet food residue buildup (`WET_RESIDUE_WARNING`) before belt/shredder jams.

4. **Active-Learning Uncertain Queue (`src/waste_ai/edge/active_learning.py`)**
   - Automatically saves low-confidence or sensor-disagreement frames to `uncertain_queue/` with sensor telemetry so the team can label only hard real-world samples and retrain.

5. **CRC-8 UART Protocol + TB6600/17HS4401 ESP32 Firmware (`src/waste_ai/edge/uart_bridge.py`, `esp32_firmware/smart_node_controller.ino`)**
   - Framed `$<json>*<CRC8>` packets at `115200` baud (`Pi 3B GPIO14/15 ↔ ESP32 GPIO16/17`), plus ESP32 firmware driving the `TB6600` (`PUL=GPIO21`, `DIR=GPIO22`, `ENA=GPIO5`) with deterministic `~8.49 steps/mm` belt tracking.
   - **TB6600 Setup Note**: Set DIP switches for `1/8` microstep (`1600 steps/rev`) and `1.5–1.7 A` current limit for `17HS4401`; use a `3.3 V → 5 V` level shifter (or common-anode low-side transistor drive) between ESP32 and `TB6600` optocouplers.

6. **Smart Community Collection & Biogas Analytics (`src/waste_ai/collection/analytics.py`)**
   - Estimates hours-to-full (`IR` + `HX711`), methane/spoilage risk (`MQ-4`), biogas kWh potential, and multi-node dispatch priority to quantify weekly collection trip savings.

---

## Quick Start (Windows / PC)

```powershell
cd C:\Users\gunja\Waste-segregation\waste-segregation-ai

# 1. Generate synthetic messy-waste dataset (clean + wet/crushed validation splits)
.\.venv\Scripts\python.exe scripts\generate_dataset.py

# 2. Train classifier, calibrate confidence, and export fp16 + int8 TFLite models
.\.venv\Scripts\python.exe -m waste_ai.vision.train --epochs 12

# 3. Run the automated test suite
.\.venv\Scripts\python.exe -m pytest -v

# 4. Start the live interactive Edge AI & Collection Dashboard
.\.venv\Scripts\python.exe scripts\run_demo.py
```

Then open **http://127.0.0.1:8000** in your browser.

---

## Using Real Household Waste Images

Place real photos (captured via `python -m waste_ai.vision.capture_tool --label banana_peel --count 20` or from a public dataset) into:

```text
data/
  train/<class_name>/*.jpg
  val_messy/<class_name>/*.jpg   # kept strictly separate from training images
```

Supported `<class_name>` folders: `banana_peel`, `apple`, `vegetable`, `plastic_bottle`, `metal_can`, `paper`.  
Then re-run training (use `--backbone mobilenetv3 --imagenet` when online for transfer learning):

```powershell
.\.venv\Scripts\python.exe -m waste_ai.vision.train --backbone mobilenetv3 --imagenet --epochs 15
```
