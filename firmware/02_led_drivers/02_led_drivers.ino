// Stage 2 - the three LED switches (2N2222) work.
// Wiring: GPIO25 -> 1k -> base of transistor 1 (blue), GPIO26 -> green, GPIO27 -> IR; emitters to GND;
//         5 V -> 82 / 130 / 180 ohm -> LED anode, LED cathode -> collector.
// Expected: blue on 2 s, green on 2 s, IR on 2 s (IR is invisible to the eye: look at it through a phone camera).
// Serial commands (115200 baud, "No line ending" or "Newline"):
//   1 / 2 / 3  switch only that LED on (stays on, for measuring its current with the multimeter)
//   0          all off and stop the automatic cycle,   c  restart the cycle
const int PIN_LED[3] = {25, 26, 27};
const char *NAME[3] = {"blue 463 nm", "green 571 nm", "IR 939 nm"};
bool cycling = true;

void allOff() { for (int k = 0; k < 3; k++) digitalWrite(PIN_LED[k], LOW); }

void setup() {
  Serial.begin(115200);
  for (int k = 0; k < 3; k++) { pinMode(PIN_LED[k], OUTPUT); digitalWrite(PIN_LED[k], LOW); }
  Serial.println("LED driver test. Commands: 1 2 3 = one LED on, 0 = all off, c = cycle");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c >= '1' && c <= '3') { cycling = false; allOff(); digitalWrite(PIN_LED[c - '1'], HIGH);
                                Serial.printf("%s ON (measure its current now)\n", NAME[c - '1']); }
    else if (c == '0') { cycling = false; allOff(); Serial.println("all OFF"); }
    else if (c == 'c') { cycling = true; Serial.println("cycling"); }
  }
  if (cycling) {
    for (int k = 0; k < 3 && cycling; k++) {
      allOff(); digitalWrite(PIN_LED[k], HIGH);
      Serial.printf("%s ON\n", NAME[k]);
      for (int i = 0; i < 20; i++) { delay(100); if (Serial.available()) { cycling = false; break; } }
    }
    allOff();
  }
}
