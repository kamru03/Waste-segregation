/*
 * ESP32 DevKit Real-Time Control, TB6600 Stepper Drive & Sensor Fallback Firmware
 * Hardware Revision:
 *   - Compute: Raspberry Pi 3B + Ant Esports Iris USB Webcam (65 deg FOV)
 *   - Conveyor Drive: Usongshine 17HS4401 NEMA 17 Stepper + TB6600 Driver
 *   - UART2: Pi 3B GPIO14/15 <-> ESP32 GPIO16/17 @ 115200 baud
 *
 * TB6600 DIP Switch Recommended Settings for Usongshine 17HS4401 (1.7 A rated):
 *   - Microstep (S1, S2, S3): 1/8 microstep = 1600 pulses/rev (ON, OFF, ON on standard TB6600)
 *   - Current (S4, S5, S6): 1.5 A run / 1.7 A peak (check your TB6600 silkscreen table)
 *   - Wiring: Common-Cathode (PUL-/DIR-/ENA- -> GND; PUL+/DIR+/ENA+ -> ESP32 pins via 3.3V->5V shifter)
 *             or Common-Anode (PUL+/DIR+/ENA+ -> 5V_B, PUL-/DIR-/ENA- -> NPN/MOSFET low-side sinks)
 *
 * Hardware E-Stop + Lid Interlock stay in series on 12V_SW independently of firmware.
 */

#include <Arduino.h>
#include <ESP32Servo.h>

// --- Pin Map ---
constexpr int PIN_UART_RX2 = 16;
constexpr int PIN_UART_TX2 = 17;

// TB6600 Stepper Driver -> Usongshine 17HS4401 Conveyor Motor
constexpr int PIN_TB6600_PUL = 21; // Step pulse
constexpr int PIN_TB6600_DIR = 22; // Belt direction (+X forward)
constexpr int PIN_TB6600_ENA = 5;  // Active enable (verify polarity for your wiring)

// BTS7960 #2 Shredder Motor (kept for high-torque bag shredder)
constexpr int PIN_SHRED_RPWM = 4;
constexpr int PIN_SHRED_LPWM = 18;
constexpr int PIN_SHRED_EN   = 23;

// MG996R Diverter Servo
constexpr int PIN_SERVO = 13;

// Sensors
constexpr int PIN_MOIST_1   = 34;
constexpr int PIN_MOIST_2   = 35;
constexpr int PIN_METAL_NPN = 39; // LJ12A3 NPN with 10k pull-up to 3V3 (LOW = metal detected)
constexpr int PIN_MQ4_AO    = 36;
constexpr int PIN_IR_FILL[4] = {27, 19, 14, 15};

// Stepper Kinematics (17HS4401 @ 1/8 microstep = 1600 steps/rev, 30 mm roller radius)
constexpr float STEPS_PER_MM = 1600.0f / (2.0f * 3.1415926f * 30.0f); // ~8.488 steps/mm
constexpr float TARGET_BELT_MMS = 100.0f;                              // ~0.1 m/s
constexpr unsigned long STEP_INTERVAL_US = static_cast<unsigned long>(1000000.0f / (TARGET_BELT_MMS * STEPS_PER_MM)); // ~1178 us

constexpr unsigned long PI_TIMEOUT_MS = 2500;
constexpr int SERVO_NEUTRAL = 90;
constexpr int SERVO_ORGANIC = 125; // +35 deg -> Green bin
constexpr int SERVO_OTHER   = 55;  // -35 deg -> Blue bin
constexpr int MOISTURE_WET_RAW = 1850;
constexpr int MQ4_ALARM_RAW    = 2400;

Servo diverter;
unsigned long lastPiPacketMs = 0;
unsigned long lastStepUs = 0;
volatile long totalSteps = 0;
bool beltRunning = true;
String rxBuf;

uint8_t crc8(const String &s) {
  uint8_t crc = 0;
  for (size_t i = 0; i < s.length(); ++i) {
    crc ^= static_cast<uint8_t>(s[i]);
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 0x80) ? ((crc << 1) ^ 0x07) : (crc << 1);
    }
  }
  return crc;
}

void stepConveyorNonBlocking() {
  if (!beltRunning) return;
  unsigned long nowUs = micros();
  if (nowUs - lastStepUs >= STEP_INTERVAL_US) {
    lastStepUs = nowUs;
    digitalWrite(PIN_TB6600_PUL, HIGH);
    delayMicroseconds(5); // TB6600 min pulse width >= 2.2 us
    digitalWrite(PIN_TB6600_PUL, LOW);
    totalSteps++;
  }
}

void actuateDiverter(bool organic) {
  diverter.write(organic ? SERVO_ORGANIC : SERVO_OTHER);
  unsigned long t0 = millis();
  while (millis() - t0 < 650) {
    stepConveyorNonBlocking(); // Keep TB6600 stepping smoothly while diverter holds position
  }
  diverter.write(SERVO_NEUTRAL);
}

bool sensorFallbackIsOrganic() {
  bool metal = (digitalRead(PIN_METAL_NPN) == LOW);
  if (metal) return false;
  int m1 = analogRead(PIN_MOIST_1);
  int m2 = analogRead(PIN_MOIST_2);
  return (m1 < MOISTURE_WET_RAW || m2 < MOISTURE_WET_RAW);
}

void setup() {
  Serial.begin(115200);
  Serial2.begin(115200, SERIAL_8N1, PIN_UART_RX2, PIN_UART_TX2);

  pinMode(PIN_TB6600_PUL, OUTPUT);
  pinMode(PIN_TB6600_DIR, OUTPUT);
  pinMode(PIN_TB6600_ENA, OUTPUT);
  digitalWrite(PIN_TB6600_DIR, HIGH); // Forward conveyor direction (+X)
  digitalWrite(PIN_TB6600_ENA, HIGH); // Enable TB6600 stage

  pinMode(PIN_SHRED_EN, OUTPUT);
  pinMode(PIN_SHRED_RPWM, OUTPUT);
  pinMode(PIN_SHRED_LPWM, OUTPUT);
  pinMode(PIN_METAL_NPN, INPUT);
  for (int i = 0; i < 4; ++i) pinMode(PIN_IR_FILL[i], INPUT);

  diverter.attach(PIN_SERVO);
  diverter.write(SERVO_NEUTRAL);

  digitalWrite(PIN_SHRED_EN, HIGH);
  analogWrite(PIN_SHRED_RPWM, 200);
}

void loop() {
  stepConveyorNonBlocking();

  // MQ-4 methane safety interlock: stop shredder if gas exceeds threshold
  int mq4 = analogRead(PIN_MQ4_AO);
  if (mq4 >= MQ4_ALARM_RAW) {
    analogWrite(PIN_SHRED_RPWM, 0);
    digitalWrite(PIN_SHRED_EN, LOW);
  }

  while (Serial2.available()) {
    char c = static_cast<char>(Serial2.read());
    if (c == '\n') {
      rxBuf.trim();
      if (rxBuf.startsWith("$") && rxBuf.indexOf('*') > 0) {
        int star = rxBuf.indexOf('*');
        String body = rxBuf.substring(1, star);
        uint8_t got = static_cast<uint8_t>(strtol(rxBuf.substring(star + 1).c_str(), nullptr, 16));
        if (crc8(body) == got) {
          lastPiPacketMs = millis();
          if (body.indexOf("\"cmd\":\"SORT\"") >= 0) {
            bool isOrg = (body.indexOf("\"cls\":\"ORG\"") >= 0);
            if (digitalRead(PIN_METAL_NPN) == LOW) isOrg = false;
            actuateDiverter(isOrg);
          }
        }
      }
      rxBuf = "";
    } else {
      rxBuf += c;
    }
  }

  // Watchdog fallback if Pi 3B crashes or enters >76C thermal fallback
  if (millis() - lastPiPacketMs > PI_TIMEOUT_MS) {
    if (digitalRead(PIN_METAL_NPN) == LOW) {
      actuateDiverter(false);
    }
  }
}
