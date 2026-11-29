// Stage 4 - DS18B20 temperature sensor.
// Wiring (flat face towards you, legs down: left GND, middle DQ, right VDD):
//   GND -> GND, VDD -> 3V3, DQ -> GPIO4, and a 4.7 kOhm resistor between DQ and 3V3.
// Expected: room temperature (20-30 C) every second; hold it between two fingers -> it rises.
// If it prints -127: DQ not connected or the 4.7k pull-up is missing.
// Libraries: "OneWire" (by Paul Stoffregen) and "DallasTemperature" (by Miles Burton).
#include <OneWire.h>
#include <DallasTemperature.h>

OneWire ow(4);
DallasTemperature ds(&ow);

void setup() {
  Serial.begin(115200);
  ds.begin();
  Serial.printf("DS18B20 sensors found: %d\n", ds.getDeviceCount());
}

void loop() {
  ds.requestTemperatures();
  Serial.printf("T = %.2f C\n", ds.getTempCByIndex(0));
  delay(1000);
}
