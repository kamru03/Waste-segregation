"""Pi 4 <-> ESP32 UART serial bridge (3.3 V, 115200 baud, CRC-8 framed) + hardware simulator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time

from waste_ai.config import CONVEYOR_SPEED_MMS, STEPS_PER_MM, UART_BAUD, UART_PORT, UART_TIMEOUT_S


def crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def encode_frame(payload: dict) -> str:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    c = crc8(body.encode("utf-8"))
    return f"${body}*{c:02X}\n"


def decode_frame(line: str) -> dict | None:
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, chk = line[1:].rpartition("*")
    try:
        expected = int(chk, 16)
    except ValueError:
        return None
    if crc8(body.encode("utf-8")) != expected:
        return None
    return json.loads(body)


@dataclass
class ESP32LinkStatus:
    connected: bool
    port: str
    baud: int
    last_packet_sent: str
    last_ack: dict | None


class SimulatedESP32Link:
    """In-memory ESP32 + TB6600/17HS4401 UART peer for testing Pi 3B sorting packets and step tracking."""

    def __init__(self) -> None:
        self.last_servo_deg = 0
        self.last_packet = ""
        self.sorted_counts = {"ORGANIC": 0, "OTHER": 0}
        self.belt_steps_total = 0
        self.belt_mm_total = 0.0

    def send_sort(self, item_id: int, stream: str, confidence: float, mode: str) -> dict:
        code = "ORG" if stream == "ORGANIC" else "OTH"
        self.last_servo_deg = 35 if code == "ORG" else -35
        self.sorted_counts[stream] = self.sorted_counts.get(stream, 0) + 1
        # Simulate belt advance for one item spacing (~280 mm at 1600 steps/rev)
        step_delta = int(round(280.0 * STEPS_PER_MM))
        self.belt_steps_total += step_delta
        self.belt_mm_total = round(self.belt_steps_total / STEPS_PER_MM, 1)
        pkt = {
            "cmd": "SORT",
            "id": item_id,
            "cls": code,
            "conf": round(confidence, 3),
            "mode": mode,
            "spd_mms": int(CONVEYOR_SPEED_MMS),
        }
        frame = encode_frame(pkt)
        self.last_packet = frame.strip()
        ack = {
            "ack": "SORT_OK",
            "id": item_id,
            "servo_deg": self.last_servo_deg,
            "tb6600_steps": self.belt_steps_total,
            "belt_mm": self.belt_mm_total,
            "ts": round(time.time(), 2),
        }
        return {"tx_frame": frame.strip(), "rx_ack": ack}

    def send_heartbeat(self, pi_temp_c: float, mode: str) -> str:
        frame = encode_frame({"cmd": "HB", "temp": round(pi_temp_c, 1), "mode": mode})
        self.last_packet = frame.strip()
        return self.last_packet


class SerialESP32Link:
    """Real UART link over Raspberry Pi GPIO14/15 <-> ESP32 GPIO16/17 at 115200 baud."""

    def __init__(self, port: str = UART_PORT, baud: int = UART_BAUD, timeout: float = UART_TIMEOUT_S) -> None:
        import serial  # type: ignore

        self.port = port
        self.baud = baud
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)

    def send_sort(self, item_id: int, stream: str, confidence: float, mode: str) -> dict:
        code = "ORG" if stream == "ORGANIC" else "OTH"
        frame = encode_frame({"cmd": "SORT", "id": item_id, "cls": code, "conf": round(confidence, 3), "mode": mode})
        self.ser.write(frame.encode("utf-8"))
        raw = self.ser.readline().decode("utf-8", errors="ignore")
        return {"tx_frame": frame.strip(), "rx_ack": decode_frame(raw)}

    def send_heartbeat(self, pi_temp_c: float, mode: str) -> str:
        frame = encode_frame({"cmd": "HB", "temp": round(pi_temp_c, 1), "mode": mode})
        self.ser.write(frame.encode("utf-8"))
        return frame.strip()

    def close(self) -> None:
        self.ser.close()
