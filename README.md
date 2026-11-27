# PV Soiling Sensor: Simulation and Firmware

Optical sensor that estimates the soiling loss of a PV module. Three LEDs (463, 571 and 939 nm) shine through the dust on the cover of a small silicon solar cell. The drop in cell current at each wavelength gives the dust's transmittance spectrum, which is converted into the soiling ratio of a full-size PV cell. The target is the accuracy of the Kipp & Zonen DustIQ, ±(1 % + 0.1 × loss), using parts that cost under 1,000 EGP.

ELCT903 Sensing Technology Design Project, GUC, Team 23: Omar Magdi, Peter Emad, Mahmoud Elkomy, Abdallah Tamer.

The app is built on Sensor Lab Studio by Dr. Amir Roushdy (ARAtronics Research Center, GUC). The original sensors, pages and tests are unchanged; the original README is kept as `README_SensorLabStudio.md`.

## Run it

**Online:** https://team23-pv-soiling.streamlit.app  (Team 23 page: https://team23-pv-soiling.streamlit.app/soiling_bench)

**Source:** https://github.com/omarmagdi2016/PV-soiling-sensor

**Locally** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, `run_windows.bat` does the same. The app opens at http://localhost:8501.

## What is in the app

**Soiling Sensor (Team 23) page.** A model of the prototype, built only from the parts that were bought for it:

| Tab | Content |
|---|---|
| Box & signals | Layout of the 125 × 80 mm box, light from each LED on the test and monitor cells, signal per channel in ADC codes |
| Virtual M4 dust test | 3 dusts × 5 levels, LED reading vs sun reference, pass/fail against the DustIQ limit, CSV log |
| 1 LED vs 3 LEDs | Error of single-wavelength and three-wavelength estimates on 16 dust spectra |
| Design sweeps | Load resistor, LED position, sample count, LED power, shunt resistance, LED height, ADC data rate |
| Temperature | Drift of each channel and the effect of DS18B20 correction |
| Cleaning decision | 60-day run comparing fixed-interval and sensor-triggered cleaning, in EGP |
| Wiring & firmware | Pin connections and the measurement cycle |
| Circuit (LTspice) | Equivalent circuit of the series-strip cell, linearity check, LTspice results and netlists |

Measured values (cell shunt resistance, LED powers, strip count, Isc/Voc) can be entered in the sidebar; every result updates from them.

**Sensor Lab, Optical → PV soiling (LED transmission).** Two models that work with all existing pages (calibration statistics, parameter sweeps, elasticity, ML drift correction, fault detection):

- `soiling_channel`: one LED channel, net cell voltage (mV) vs soiling loss (%)
- `soiling_system`: full three-LED sensor with firmware, reported loss vs true loss

Direct link: `/sensor_lab?model=soiling_system`

## Hardware

| Part | Use |
|---|---|
| ESP32 dev board | Control, Arduino IDE |
| ADS1115 16-bit ADC | Reads test cell (A0–A1) and monitor cell (A2–A3), ±0.256 V, 860 SPS |
| Solar cell 55 × 55 mm, 2 V 200 mA | Test cell, dust on its cover (4 series strips) |
| Solar cell 40 × 40 mm, 2 V 100 mA | Monitor cell, never dusted |
| LEDs 463 / 571 / 939 nm | Switched by 2N2222 transistors, ~20 mA from 5 V |
| Load resistors 100 Ω | Across each cell (1.0 Ω added in parallel for the sun reference) |
| DS18B20 | Cell temperature |

LEDs sit in one row along the cell strips, 7 mm apart, with a sheet of baking paper 4 mm below them to even out the light. Wiring and the firmware cycle are on the app's Wiring & firmware tab.

## Method

1. For each LED: dark reading, LED on, average N samples, LED off.
2. Transmittance τ = (test / monitor) now ÷ (test / monitor) when clean, corrected for temperature.
3. Fit τ(λ) = exp(−β λ^−α) + γ through the three points (Smestad et al., 2020).
4. Soiling ratio = ∫ E_AM1.5 · SR_Si · τ dλ ÷ ∫ E_AM1.5 · SR_Si dλ.

The model covers the AM1.5 spectrum and c-Si response (pvlib), 12 site-measured dust spectra (Smestad et al., 2020) and 3 Mie-scattering dusts, LED spectra and beam patterns, the series-strip cell (checked against LTspice and ngspice within 0.12 %), ADS1115 noise and quantisation, and temperature effects.

## Repository layout

```
app.py                       entry point
views/soiling_bench.py       Soiling Sensor page
core/soiling_physics.py      sensor physics and firmware model
core/soiling.py              Sensor Lab models
data/                        spectra, dust library, LTspice netlists
firmware/                    ESP32 sketch (soiling_sensor_esp32.ino) and AM1.5 table
tools/build_soiling_data.py  rebuilds the data files (needs pvlib, miepython)
tests/                       pytest suite (68 tests)
```

Other files (`core/`, `views/`, `sample_data/`, `packaging/`) belong to the original Sensor Lab Studio.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Limitations

- LED powers, cell shunt resistance and strip count are estimates until measured on the prototype.
- The dust spectra come from published fits and Mie models, not from the dusts used in the bench test.
- The cleaning-cost comparison uses assumed soiling rates, storm frequency and cleaning cost.
- Results are simulated; measured data from the prototype will follow.

## References

- G. P. Smestad et al., "Modelling photovoltaic soiling losses through optical characterization," *Scientific Reports* 10, 58, 2020.
- Kipp & Zonen, *DustIQ Soiling Monitoring System, Operational Manual*, V3.
- Á. Fernández-Solas et al., "Indoor validation of a multiwavelength measurement approach to estimate soiling losses in photovoltaic modules," *Solar Energy* 241, 2022.
- L. Micheli et al., "Selection of optimal wavelengths for optical soiling modelling and detection in photovoltaic modules," *Sol. Energy Mater. Sol. Cells* 212, 2020.
- Texas Instruments, *ADS111x datasheet*, SBAS444E.
