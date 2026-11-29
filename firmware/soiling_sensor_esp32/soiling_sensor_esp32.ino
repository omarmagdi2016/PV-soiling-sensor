/*
  Team 23 - ELCT903 - Multi-wavelength PV soiling sensor, ESP32 firmware v1.0 (M4 prototype)

  Same measurement cycle as the M3 simulation (core/soiling_physics.py in the app):
    for each LED: dark samples -> LED on -> wait 5 ms -> lit samples -> LED off
    signal = lit - dark (test cell and monitor cell), ratio = test / monitor
    tau = ratio / clean-baseline ratio, corrected with the DS18B20 temperature
    fit tau(lambda) = exp(-beta * lambda_um^-alpha) + gamma through the 3 LEDs, then
    soiling ratio SR = integral(E_AM1.5 * SR_Si * tau) / integral(E_AM1.5 * SR_Si), loss = 1 - SR

  Board: "ESP32 Dev Module" (Espressif "esp32" boards package). Serial Monitor: 115200 baud.
  Libraries (Sketch > Include Library > Manage Libraries):
    Adafruit ADS1X15  (accept "Install all" so Adafruit BusIO is installed too)
    OneWire           (by Paul Stoffregen)
    DallasTemperature (by Miles Burton)
  Preferences.h, Wire.h and WiFi.h come with the ESP32 boards package.

  Pins:  GPIO25/26/27 -> 1 kOhm -> 2N2222 bases (blue / green / IR)
         GPIO21 = SDA, GPIO22 = SCL (ADS1115 at 0x48, ADDR to GND)
         GPIO4  = DS18B20 data (4.7 kOhm to 3V3)
         ADS1115: test cell on A0(+)/A1(-), monitor cell on A2(+)/A3(-)

  Serial commands (one letter, then Enter):
    h  help
    r  raw signals of the three LEDs, test and monitor in mV       (electronics check, test 1)
    b  store the clean baseline (cell just brushed clean, lid on)  (needed once after every cleaning)
    m  one full measurement: CSV line starting with M,             (dust test, test 2)
    s  sun mode: lid off, 1.0 ohm plugged in parallel with both loads; 10 s of readings, lines start with S,
    t  temperature log: raw ratios + DS18B20 every 30 s until a key is pressed (lines start with T,)  (test 4)
    a  automatic: one measurement every 15 min until a key is pressed
    1 / 2 / 3  switch one LED on continuously (multimeter checks),  0  all LEDs off
*/
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <Preferences.h>
#include <WiFi.h>
#include <math.h>
#include "sr_weights.h"

// ------------------------------------------------------------------ settings
const int PIN_LED[3] = {25, 26, 27};             // blue, green, IR
const int PIN_DS18B20 = 4;
const int N_SAMPLES = 64;                         // per dark / lit reading; use 256 if the green signal is weak
const int BASELINE_CYCLES = 4;                    // clean baseline = mean of this many cycles
const int LED_SETTLE_MS = 5;                      // LTspice: the cell settles in < 0.1 ms
const float LED_NM[3] = {463.2f, 571.1f, 939.1f}; // effective wavelengths (LED spectrum x Si response)
// Relative change of the clean test/monitor ratio per kelvin. Simulated values for the kit-only loads
// (100 ohm test, 22.7 ohm monitor); replace with the values measured in test 4.
// (Two 100 ohm loads: about -0.00039 for all three.)
float TEMP_COEF[3] = {-0.00100f, -0.00100f, -0.00100f};
const char *LED_NAME[3] = {"blue", "green", "ir"};

Adafruit_ADS1115 ads;
OneWire ow(PIN_DS18B20);
DallasTemperature ds(&ow);
Preferences prefs;

float base_ratio[3] = {NAN, NAN, NAN};
float base_T = NAN;

// ------------------------------------------------------------------ readout
float readMeanVolts(int pair, int n) {           // pair 0: A0-A1 (test cell), 1: A2-A3 (monitor cell)
  double acc = 0;
  for (int i = 0; i < n; i++) {
    int16_t raw = (pair == 0) ? ads.readADC_Differential_0_1() : ads.readADC_Differential_2_3();
    acc += ads.computeVolts(raw);
  }
  return (float)(acc / n);
}

void allLedsOff() { for (int k = 0; k < 3; k++) digitalWrite(PIN_LED[k], LOW); }

// net signal (lit - dark) of the test and monitor cell for one LED
void readChannel(int led, float &test, float &mon) {
  allLedsOff();
  delay(LED_SETTLE_MS);
  float d_t = readMeanVolts(0, N_SAMPLES), d_m = readMeanVolts(1, N_SAMPLES);
  digitalWrite(PIN_LED[led], HIGH);
  delay(LED_SETTLE_MS);
  float o_t = readMeanVolts(0, N_SAMPLES), o_m = readMeanVolts(1, N_SAMPLES);
  digitalWrite(PIN_LED[led], LOW);
  test = o_t - d_t;
  mon = o_m - d_m;
}

float readTemp() {
  ds.requestTemperatures();
  float t = ds.getTempCByIndex(0);
  if (t < -100) return NAN;                      // -127 = sensor not found
  return t;
}

// ------------------------------------------------------------------ Angstrom fit, tau = exp(-b x^-a) + g, x in um
double angstrom(double lam_nm, const double q[3]) {
  double x = lam_nm / 1000.0;
  return exp(-q[1] * pow(x, -q[0])) + q[2];
}

bool solve3(double A[3][3], double b[3], double out[3]) {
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

double fitCost(const double q[3], const float tau[3]) {
  double c = 0;
  for (int i = 0; i < 3; i++) { double r = angstrom(LED_NM[i], q) - tau[i]; c += r * r; }
  return c;
}

void fitAngstrom(const float tau[3], double q[3]) {   // Levenberg-Marquardt with bounds (as in the simulation)
  const double LO[3] = {0.0, 0.0, -0.6}, HI[3] = {6.0, 1.0, 0.1};
  q[0] = 2.0; q[1] = 0.01; q[2] = -0.02;
  double lam = 1e-3, c = fitCost(q, tau);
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
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) for (int i = 0; i < 3; i++) A[a][b] += J[i][a] * J[i][b];
      for (int i = 0; i < 3; i++) g[a] += J[i][a] * r[i];
    }
    bool improved = false;
    while (!improved) {
      double Ad[3][3], mg[3], dq[3], qn[3];
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) Ad[a][b] = A[a][b];
        Ad[a][a] += lam * (A[a][a] + 1e-12);
        mg[a] = -g[a];
      }
      if (!solve3(Ad, mg, dq)) return;
      for (int a = 0; a < 3; a++) qn[a] = fmin(fmax(q[a] + dq[a], LO[a]), HI[a]);
      double cn = fitCost(qn, tau);
      if (cn < c) { for (int a = 0; a < 3; a++) q[a] = qn[a]; c = cn; lam *= 0.3; improved = true; }
      else { lam *= 10; if (lam > 1e8) return; }
    }
    if (c < 1e-20) return;
  }
}

float soilingRatio(const double q[3]) {          // trapezoid over the AM1.5 x c-Si table, like the simulation
  double num = 0, den = 0;
  for (int i = 0; i < SR_N; i++) {
    double w = SR_W[i] * ((i == 0 || i == SR_N - 1) ? 0.5 : 1.0);
    double t = angstrom(SR_WL0 + i * SR_DWL, q);
    if (t < 0) t = 0;
    if (t > 1.2) t = 1.2;
    num += w * t;
    den += w;
  }
  return (float)(num / den);
}

// ------------------------------------------------------------------ commands
bool keyPressed() {
  if (!Serial.available()) return false;
  while (Serial.available()) Serial.read();
  return true;
}

void printHelp() {
  Serial.println("# commands: h help | r raw signals | b store clean baseline | m measure | s sun mode (10 s)");
  Serial.println("#           t temperature log (30 s, any key stops) | a auto every 15 min | 1/2/3 LED on | 0 LEDs off");
}

void rawSignals() {
  float T = readTemp();
  Serial.println("# R,led,test_mV,monitor_mV,ratio,T_C");
  for (int k = 0; k < 3; k++) {
    float t, m;
    readChannel(k, t, m);
    Serial.printf("R,%s,%.4f,%.4f,%.5f,%.2f\n", LED_NAME[k], 1e3 * t, 1e3 * m, t / m, T);
  }
}

void storeBaseline() {
  float acc[3] = {0, 0, 0}, Tacc = 0;
  int nT = 0;
  for (int c = 0; c < BASELINE_CYCLES; c++) {
    for (int k = 0; k < 3; k++) { float t, m; readChannel(k, t, m); acc[k] += t / m; }
    float T = readTemp();
    if (!isnan(T)) { Tacc += T; nT++; }
  }
  prefs.begin("soil", false);
  for (int k = 0; k < 3; k++) { base_ratio[k] = acc[k] / BASELINE_CYCLES; prefs.putFloat(LED_NAME[k], base_ratio[k]); }
  base_T = nT ? Tacc / nT : 25.0f;
  prefs.putFloat("T", base_T);
  prefs.end();
  Serial.printf("# baseline stored: blue %.5f  green %.5f  ir %.5f  at %.2f C\n",
                base_ratio[0], base_ratio[1], base_ratio[2], base_T);
}

void measure() {
  if (isnan(base_ratio[0])) { Serial.println("# no baseline yet: brush the cell clean, close the lid, send b"); return; }
  float tau[3], sig[3], mon[3];
  float T = readTemp();
  float dT = isnan(T) ? 0.0f : T - base_T;
  for (int k = 0; k < 3; k++) {
    readChannel(k, sig[k], mon[k]);
    tau[k] = (sig[k] / mon[k]) / base_ratio[k];
    tau[k] /= (1.0f + TEMP_COEF[k] * dT);           // DS18B20 correction
  }
  double q[3];
  fitAngstrom(tau, q);
  float SR = soilingRatio(q);
  Serial.printf("M,%lu,%.2f,%.5f,%.5f,%.5f,%.4f,%.5f,%.4f,%.5f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                millis() / 1000, T, tau[0], tau[1], tau[2], q[0], q[1], q[2], SR, 100.0f * (1 - SR),
                1e3 * sig[0], 1e3 * mon[0], 1e3 * sig[1], 1e3 * mon[1], 1e3 * sig[2], 1e3 * mon[2]);
  Serial.printf("# soiling loss %.2f %%  (SR %.4f)\n", 100.0f * (1 - SR), SR);
}

void sunMode() {
  allLedsOff();
  ads.setGain(GAIN_EIGHT);                         // +-0.512 V: 200 mA x 0.99 ohm = 198 mV
  Serial.println("# S,t_ms,test_mV,monitor_mV,ratio");
  unsigned long t0 = millis();
  double accR = 0;
  int n = 0;
  while (millis() - t0 < 10000) {
    float vt = readMeanVolts(0, 16), vm = readMeanVolts(1, 16);
    Serial.printf("S,%lu,%.3f,%.3f,%.5f\n", millis() - t0, 1e3 * vt, 1e3 * vm, vt / vm);
    accR += vt / vm;
    n++;
  }
  ads.setGain(GAIN_SIXTEEN);
  Serial.printf("# sun mode mean ratio test/monitor = %.5f over %d readings\n", accR / n, n);
}

void tempLog() {
  Serial.println("# T,t_s,T_C,ratio_blue,ratio_green,ratio_ir   (any key stops)");
  unsigned long t0 = millis();
  while (true) {
    float r[3];
    for (int k = 0; k < 3; k++) { float t, m; readChannel(k, t, m); r[k] = t / m; }
    Serial.printf("T,%lu,%.2f,%.6f,%.6f,%.6f\n", (millis() - t0) / 1000, readTemp(), r[0], r[1], r[2]);
    for (int i = 0; i < 300; i++) { delay(100); if (keyPressed()) { Serial.println("# stopped"); return; } }
  }
}

void autoMode() {
  Serial.println("# automatic: one measurement every 15 min (any key stops)");
  while (true) {
    measure();
    for (int i = 0; i < 9000; i++) { delay(100); if (keyPressed()) { Serial.println("# stopped"); return; } }
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);
  WiFi.mode(WIFI_OFF);                             // Wi-Fi current bursts disturb the 5 V rail that feeds the LEDs
  for (int k = 0; k < 3; k++) { pinMode(PIN_LED[k], OUTPUT); digitalWrite(PIN_LED[k], LOW); }
  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (!ads.begin(0x48)) {
    Serial.println("# ADS1115 not found: check SDA=GPIO21, SCL=GPIO22, VDD=3V3, GND, ADDR=GND");
    while (true) delay(1000);
  }
  ads.setGain(GAIN_SIXTEEN);                       // +-0.256 V, 7.8 uV per code
  ads.setDataRate(RATE_ADS1115_860SPS);            // enough noise to dither the codes (M3 report, Fig. 4)
  ds.begin();
  if (ds.getDeviceCount() == 0) Serial.println("# DS18B20 not found: temperature correction is off");
  prefs.begin("soil", true);
  for (int k = 0; k < 3; k++) base_ratio[k] = prefs.getFloat(LED_NAME[k], NAN);
  base_T = prefs.getFloat("T", NAN);
  prefs.end();
  Serial.println("# Team 23 soiling sensor v1.0 ready");
  if (!isnan(base_ratio[0])) Serial.printf("# stored baseline from %.2f C found\n", base_T);
  printHelp();
  Serial.println("# M,time_s,T_C,tau_blue,tau_green,tau_ir,alpha,beta,gamma,SR,loss_pct,"
                 "blue_test_mV,blue_mon_mV,green_test_mV,green_mon_mV,ir_test_mV,ir_mon_mV");
}

void loop() {
  if (!Serial.available()) return;
  char c = Serial.read();
  switch (c) {
    case 'h': printHelp(); break;
    case 'r': rawSignals(); break;
    case 'b': storeBaseline(); break;
    case 'm': measure(); break;
    case 's': sunMode(); break;
    case 't': while (Serial.available()) Serial.read(); tempLog(); break;
    case 'a': while (Serial.available()) Serial.read(); autoMode(); break;
    case '0': allLedsOff(); Serial.println("# LEDs off"); break;
    case '1': case '2': case '3':
      allLedsOff(); digitalWrite(PIN_LED[c - '1'], HIGH);
      Serial.printf("# %s LED on\n", LED_NAME[c - '1']); break;
    default: break;                                // ignore newline characters
  }
}
