/*
  Team 23 - ELCT903 Sensing Technology Design Project
  Low-cost, DustIQ-class multi-wavelength PV soiling sensor - ESP32 firmware (Arduino IDE)

  This is the firmware the Milestone-3 digital twin simulates step by step (core/soiling_physics.py):
    dark -> LED on -> N samples -> off, test/monitor ratio, clean baseline, DS18B20 correction,
    3-LED Angstrom fit (Levenberg-Marquardt), soiling ratio from the AM1.5 x c-Si table.

  Parts (all from the Makers + FUT orders): ESP32 30-pin, ADS1115, 55x55 mm test cell, 40x40 mm monitor cell,
  DS18B20 + 4.7k, 3x 2N2222 + 1k, LEDs 463/571/939 nm with 82/130/180 ohm, load resistors, 1.0 ohm sun shunts.

  Libraries (Library Manager): Adafruit ADS1X15, OneWire, DallasTemperature.
  Board: "ESP32 Dev Module". Serial monitor 115200 baud.

  Serial commands:
    b  store the clean baseline (cell freshly brushed, lid on)  - averages BASELINE_CYCLES cycles
    m  one measurement (prints one CSV line)
    s  sun mode: lid off, 1.0 ohm shunts plugged in; prints Isc ratio test/monitor for 10 s
    a  automatic: one measurement every 15 min (send any key to stop)
*/
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <Preferences.h>
#include <WiFi.h>
#include <math.h>
#include "sr_weights.h"

// ---------------- pins ----------------
const int PIN_LED[3] = {25, 26, 27};          // blue, green, IR (through 1k to the 2N2222 bases)
const int PIN_DS18B20 = 4;
// ---------------- settings (keep equal to the simulation) ----------------
const int   N_SAMPLES = 64;                    // samples per reading (twin: n_samples)
const int   BASELINE_CYCLES = 4;
const float LED_NM[3] = {463.2f, 571.1f, 939.1f};      // effective wavelengths (LED x Si), twin: led_centroids()
// temperature coefficients of the test/monitor ratio per kelvin, from bench test 4 (twin: temp_coefficients())
float TEMP_COEF[3] = {-0.00039f, -0.00038f, -0.00032f};
const char *LED_NAME[3] = {"blue", "green", "ir"};

Adafruit_ADS1115 ads;
OneWire ow(PIN_DS18B20);
DallasTemperature ds(&ow);
Preferences prefs;

float base_ratio[3] = {NAN, NAN, NAN};
float base_T = NAN;

// ---------------------------------------------------------------- readout
float readMeanVolts(int pair, int n) {          // pair 0: A0-A1 (test), 1: A2-A3 (monitor)
  double acc = 0;
  for (int i = 0; i < n; i++) {
    int16_t raw = (pair == 0) ? ads.readADC_Differential_0_1() : ads.readADC_Differential_2_3();
    acc += ads.computeVolts(raw);
  }
  return (float)(acc / n);
}

// net (LED on - dark) for test and monitor; dark first, as in the twin
void readChannel(int led, float &test, float &mon) {
  float d_t = readMeanVolts(0, N_SAMPLES), d_m = readMeanVolts(1, N_SAMPLES);
  digitalWrite(PIN_LED[led], HIGH);
  delay(5);
  float o_t = readMeanVolts(0, N_SAMPLES), o_m = readMeanVolts(1, N_SAMPLES);
  digitalWrite(PIN_LED[led], LOW);
  test = o_t - d_t;
  mon = o_m - d_m;
}

float readTemp() {
  ds.requestTemperatures();
  return ds.getTempCByIndex(0);
}

// ---------------------------------------------------------------- Angstrom fit  tau = exp(-b x^-a) + g, x in um
float angstrom(float lam_nm, const double q[3]) {
  double x = lam_nm / 1000.0;
  return (float)(exp(-q[1] * pow(x, -q[0])) + q[2]);
}

bool solve3(double A[3][3], double b[3], double out[3]) {
  // Gaussian elimination with partial pivoting
  double M[3][4];
  for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) M[i][j] = A[i][j]; M[i][3] = b[i]; }
  for (int c = 0; c < 3; c++) {
    int p = c;
    for (int r = c + 1; r < 3; r++) if (fabs(M[r][c]) > fabs(M[p][c])) p = r;
    if (fabs(M[p][c]) < 1e-30) return false;
    for (int k = 0; k < 4; k++) { double t = M[c][k]; M[c][k] = M[p][k]; M[p][k] = t; }
    for (int r = 0; r < 3; r++) if (r != c) {
      double f = M[r][c] / M[c][c];
      for (int k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  for (int i = 0; i < 3; i++) out[i] = M[i][3] / M[i][i];
  return true;
}

void fitAngstrom(const float tau[3], double q[3]) {
  const double LO[3] = {0.0, 0.0, -0.6}, HI[3] = {6.0, 1.0, 0.1};
  q[0] = 2.0; q[1] = 0.01; q[2] = -0.02;
  double lam = 1e-3;
  auto cost = [&](const double qq[3]) {
    double c = 0; for (int i = 0; i < 3; i++) { double r = angstrom(LED_NM[i], qq) - tau[i]; c += r * r; } return c;
  };
  double c = cost(q);
  for (int it = 0; it < 60; it++) {
    double J[3][3], r[3];
    for (int i = 0; i < 3; i++) {
      double x = LED_NM[i] / 1000.0, xa = pow(x, -q[0]), e = exp(-q[1] * xa);
      r[i] = e + q[2] - tau[i];
      J[i][0] = e * q[1] * xa * log(x);
      J[i][1] = -e * xa;
      J[i][2] = 1.0;
    }
    double A[3][3] = {{0}}, g[3] = {0};
    for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) for (int i = 0; i < 3; i++) A[a][b] += J[i][a] * J[i][b];
                                  for (int i = 0; i < 3; i++) g[a] += J[i][a] * r[i]; }
    bool improved = false;
    while (!improved) {
      double Ad[3][3], mg[3], dq[3], qn[3];
      for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) Ad[a][b] = A[a][b]; Ad[a][a] += lam * (A[a][a] + 1e-12); mg[a] = -g[a]; }
      if (!solve3(Ad, mg, dq)) return;
      for (int a = 0; a < 3; a++) qn[a] = fmin(fmax(q[a] + dq[a], LO[a]), HI[a]);
      double cn = cost(qn);
      if (cn < c) { for (int a = 0; a < 3; a++) q[a] = qn[a]; c = cn; lam *= 0.3; improved = true; }
      else { lam *= 10; if (lam > 1e8) return; }
    }
    if (c < 1e-20) return;
  }
}

// soiling ratio of a c-Si cell under AM1.5 for the fitted tau(lambda) (trapezoid, like the twin)
float soilingRatio(const double q[3]) {
  double num = 0, den = 0;
  for (int i = 0; i < SR_N; i++) {
    double w = SR_W[i] * ((i == 0 || i == SR_N - 1) ? 0.5 : 1.0);
    double t = angstrom(SR_WL0 + i * SR_DWL, q);
    if (t < 0) t = 0; if (t > 1.2) t = 1.2;
    num += w * t; den += w;
  }
  return (float)(num / den);
}

// ---------------------------------------------------------------- cycles
void storeBaseline() {
  float acc[3] = {0, 0, 0}, T = 0;
  for (int c = 0; c < BASELINE_CYCLES; c++) {
    for (int k = 0; k < 3; k++) { float t, m; readChannel(k, t, m); acc[k] += t / m; }
    T += readTemp();
  }
  prefs.begin("soil", false);
  for (int k = 0; k < 3; k++) { base_ratio[k] = acc[k] / BASELINE_CYCLES; prefs.putFloat(LED_NAME[k], base_ratio[k]); }
  base_T = T / BASELINE_CYCLES; prefs.putFloat("T", base_T);
  prefs.end();
  Serial.printf("# baseline stored: blue %.5f green %.5f ir %.5f  T %.2f C\n", base_ratio[0], base_ratio[1], base_ratio[2], base_T);
}

void measure() {
  if (isnan(base_ratio[0])) { Serial.println("# no baseline: clean the cell and send 'b'"); return; }
  float tau[3], sig[3], mon[3];
  float T = readTemp();
  for (int k = 0; k < 3; k++) {
    readChannel(k, sig[k], mon[k]);
    tau[k] = (sig[k] / mon[k]) / base_ratio[k];
    tau[k] /= (1.0f + TEMP_COEF[k] * (T - base_T));      // DS18B20 correction
  }
  double q[3]; fitAngstrom(tau, q);
  float SR = soilingRatio(q);
  // CSV: millis, T, tau_blue, tau_green, tau_ir, alpha, beta, gamma, SR, loss_pct, test/monitor mV per LED
  Serial.printf("%lu,%.2f,%.5f,%.5f,%.5f,%.4f,%.5f,%.4f,%.5f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", millis(), T,
                tau[0], tau[1], tau[2], q[0], q[1], q[2], SR, 100.0f * (1 - SR),
                1e3 * sig[0], 1e3 * mon[0], 1e3 * sig[1], 1e3 * mon[1], 1e3 * sig[2], 1e3 * mon[2]);
}

void sunMode() {
  ads.setGain(GAIN_EIGHT);                     // +-0.512 V: 200 mA x 0.85 ohm = 170 mV
  Serial.println("# sun mode: t_ms, V_test_mV, V_mon_mV, ratio");
  unsigned long t0 = millis();
  while (millis() - t0 < 10000) {
    float vt = readMeanVolts(0, 16), vm = readMeanVolts(1, 16);
    Serial.printf("%lu,%.3f,%.3f,%.5f\n", millis() - t0, 1e3 * vt, 1e3 * vm, vt / vm);
  }
  ads.setGain(GAIN_SIXTEEN);
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_OFF);                         // Wi-Fi bursts disturb the 5 V rail that feeds the LEDs
  for (int k = 0; k < 3; k++) { pinMode(PIN_LED[k], OUTPUT); digitalWrite(PIN_LED[k], LOW); }
  Wire.begin(21, 22);
  if (!ads.begin(0x48)) { Serial.println("# ADS1115 not found"); while (1) delay(1000); }
  ads.setGain(GAIN_SIXTEEN);                   // +-0.256 V, 7.8 uV per code
  ads.setDataRate(RATE_ADS1115_860SPS);        // enough noise to dither the codes (see M3 report)
  ds.begin();
  prefs.begin("soil", true);
  for (int k = 0; k < 3; k++) base_ratio[k] = prefs.getFloat(LED_NAME[k], NAN);
  base_T = prefs.getFloat("T", NAN);
  prefs.end();
  Serial.println("# Team 23 soiling sensor ready. Commands: b = baseline, m = measure, s = sun mode, a = auto");
  Serial.println("# millis,T_C,tau_blue,tau_green,tau_ir,alpha,beta,gamma,SR,loss_pct,blue_test_mV,blue_mon_mV,green_test_mV,green_mon_mV,ir_test_mV,ir_mon_mV");
}

void loop() {
  if (!Serial.available()) return;
  char c = Serial.read();
  if (c == 'b') storeBaseline();
  else if (c == 'm') measure();
  else if (c == 's') sunMode();
  else if (c == 'a') {
    while (Serial.available()) Serial.read();
    while (!Serial.available()) {
      measure();
      for (int i = 0; i < 900 && !Serial.available(); i++) delay(1000);
    }
  }
}
