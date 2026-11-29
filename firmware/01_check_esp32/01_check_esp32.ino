// Stage 1 - is the ESP32 alive and can the laptop program it?
// Expected: the small blue LED on the board blinks, and the Serial Monitor (115200 baud) prints a line every second.
const int ONBOARD_LED = 2;

void setup() {
  Serial.begin(115200);
  pinMode(ONBOARD_LED, OUTPUT);
}

void loop() {
  digitalWrite(ONBOARD_LED, HIGH);
  delay(500);
  digitalWrite(ONBOARD_LED, LOW);
  delay(500);
  Serial.printf("ESP32 OK, running for %lu s\n", millis() / 1000);
}
