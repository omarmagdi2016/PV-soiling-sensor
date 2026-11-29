// Stage 3 - ADS1115 found on I2C, and both cells give a signal.
// Wiring: ADS1115 VDD -> 3V3, GND -> GND, SCL -> GPIO22, SDA -> GPIO21, ADDR -> GND,
//         test cell across A0 (+) / A1 (-), load resistor across A0-A1, A1 to GND;
//         monitor cell across A2 (+) / A3 (-), load across A2-A3, A3 to GND.
// Expected: "ADS1115 found at 0x48". Then two numbers per line (mV). Room light on the cells -> the numbers
// rise; cover the cells -> close to 0. Send 1/2/3 to switch one LED on, 0 = off.
// Library: "Adafruit ADS1X15" (Library Manager; also installs "Adafruit BusIO").
#include <Wire.h>
#include <Adafruit_ADS1X15.h>

Adafruit_ADS1115 ads;
const int PIN_LED[3] = {25, 26, 27};

void setup() {
  Serial.begin(115200);
  delay(500);
  for (int k = 0; k < 3; k++) { pinMode(PIN_LED[k], OUTPUT); digitalWrite(PIN_LED[k], LOW); }
  Wire.begin(21, 22);
  Serial.println("I2C scan:");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf("  device at 0x%02X\n", a); found++; }
  }
  if (!found) Serial.println("  nothing found: check SDA/SCL, 3V3, GND and the soldered header");
  if (!ads.begin(0x48)) { Serial.println("ADS1115 NOT found at 0x48"); while (1) delay(1000); }
  Serial.println("ADS1115 found at 0x48");
  ads.setGain(GAIN_SIXTEEN);                 // +-0.256 V range, 7.8 uV per code
  ads.setDataRate(RATE_ADS1115_860SPS);
  Serial.println("test_mV, monitor_mV   (send 1/2/3 = LED on, 0 = off)");
}

float meanMilliVolts(int pair, int n) {
  double acc = 0;
  for (int i = 0; i < n; i++) {
    int16_t raw = (pair == 0) ? ads.readADC_Differential_0_1() : ads.readADC_Differential_2_3();
    acc += ads.computeVolts(raw);
  }
  return 1000.0 * acc / n;
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    for (int k = 0; k < 3; k++) digitalWrite(PIN_LED[k], LOW);
    if (c >= '1' && c <= '3') digitalWrite(PIN_LED[c - '1'], HIGH);
  }
  Serial.printf("%.4f, %.4f\n", meanMilliVolts(0, 64), meanMilliVolts(1, 64));
  delay(300);
}
