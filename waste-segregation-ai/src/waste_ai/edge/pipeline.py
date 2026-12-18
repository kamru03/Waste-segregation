"""Unified edge runtime orchestrating vision, fusion, thermal governor, UART, and active learning."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from waste_ai.config import ARTIFACTS_DIR
from waste_ai.edge.active_learning import ActiveLearningQueue
from waste_ai.edge.fusion import FusionDecision, SensorSnapshot, fuse_decision
from waste_ai.edge.inference import RealWorldMobileNetClassifier, TFLiteWasteClassifier, VisionPrediction
from waste_ai.edge.thermal_and_fouling import BeltHealthReport, BeltMonitor, GovernorState, ThermalGovernor
from waste_ai.edge.uart_bridge import SerialESP32Link, SimulatedESP32Link


class EdgeSegregatorPipeline:
    """End-to-end edge inference + sensor-fusion controller for one smart waste node."""

    def __init__(
        self,
        model_path: Path | None = None,
        serial_port: str | None = None,
        queue_dir: Path | None = None,
    ) -> None:
        self.classifier = (
            TFLiteWasteClassifier(model_path=model_path)
            if (model_path or TFLiteWasteClassifier._default_model_path().exists())
            else None
        )
        mn_path = ARTIFACTS_DIR / "mobilenetv3_imagenet.tflite"
        idx_path = ARTIFACTS_DIR / "imagenet_class_index.json"
        self.realtime_classifier = (
            RealWorldMobileNetClassifier(mn_path, idx_path) if (mn_path.exists() and idx_path.exists()) else None
        )
        self.belt_monitor = BeltMonitor()
        self.esp_link = SerialESP32Link(port=serial_port) if serial_port else SimulatedESP32Link()
        self.active_queue = ActiveLearningQueue(queue_dir=queue_dir) if queue_dir else ActiveLearningQueue()
        self._item_seq = 0

    def process_item(
        self,
        rgb_image: np.ndarray,
        sensors: SensorSnapshot,
        save_uncertain: bool = True,
        model_mode: str = "belt_int8",
    ) -> dict:
        self._item_seq += 1
        gov: GovernorState = ThermalGovernor.evaluate(sensors.pi_temp_c)

        vision: VisionPrediction | None = None
        if gov.run_vision and sensors.camera_ok:
            if model_mode == "realtime_mobilenet" and self.realtime_classifier is not None:
                vision = self.realtime_classifier.predict(rgb_image)
            elif self.classifier is not None:
                vision = self.classifier.predict(rgb_image)

        decision: FusionDecision = fuse_decision(vision, sensors)
        uart = self.esp_link.send_sort(
            item_id=self._item_seq,
            stream=decision.final_stream,
            confidence=decision.confidence,
            mode=decision.mode,
        )

        saved_path = None
        if save_uncertain and decision.capture_for_active_learning:
            saved_path = str(self.active_queue.save_sample(rgb_image, sensors, decision).name)

        return {
            "item_id": self._item_seq,
            "governor": {
                "pi_temp_c": gov.pi_temp_c,
                "target_fps": gov.target_fps,
                "mode": gov.mode,
                "led_mode": gov.led_mode,
                "run_vision": gov.run_vision,
            },
            "decision": decision.to_dict(),
            "uart": uart,
            "saved_uncertain_sample": saved_path,
        }

    def check_empty_belt(self, empty_belt_rgb: np.ndarray) -> BeltHealthReport:
        return self.belt_monitor.check_fouling(empty_belt_rgb)
