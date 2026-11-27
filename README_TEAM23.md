# Sensor Lab Studio + Team 23 PV soiling sensor (ELCT903, Milestone 3)

This is Dr. Roushdy's Sensor Lab Studio (ARAtronics Research Center, GUC) with one new sensor family added by
Team 23 (Omar Magdi, Peter Emad, Mahmoud Elkomy, Abdallah Tamer): a low-cost, DustIQ-class PV soiling sensor.
Nothing in the original app was removed; every original sensor, page and test still works.

## Start it

* **Windows (Python installed):** double-click `run_windows.bat`. The browser opens at http://localhost:8501.
* **macOS / Linux:** double-click `run_mac_linux.command` (or `python3 -m streamlit run app.py`).
* **Online link:** see `DEPLOY_STREAMLIT_CLOUD.md` (5 steps, free, the same way the course app is hosted).

## What was added

| Where | What |
|---|---|
| Page **Soiling Sensor (Team 23)** | Step-by-step digital twin of the Milestone-4 bench: box layout and light on the cells, signal budget, virtual M4 dust test, 1 LED vs 3 LEDs on 16 dusts, design sweeps, temperature, 60-day cleaning decision in EGP, wiring and firmware cycle, and the cell circuit checked in LTspice (with the two netlists to download). Your multimeter measurements go in the sidebar. |
| Sensor Lab → Optical → **PV soiling (LED transmission)** | Two new models: *one LED channel* (signal in mV vs soiling loss) and *complete 3-LED system* (reported loss vs true loss). Calibration statistics, parameter sweeps, 2-D maps, elasticity, temperature drift and ML Studio (drift correction, fault detection) all work on them. Link straight to it: `/sensor_lab?model=soiling_system`. |
| `core/soiling_physics.py` | The physics: ASTM G173 sun x c-Si response, dust library (Smestad 2020 fits + 3 Mie bench dusts), LED spectra and beam shapes, geometry of the 125 x 80 mm box, series-strip cell solved exactly, load resistor, ADS1115 noise and quantisation, firmware (Angstrom fit), temperature, sun reference, field economics. |
| `core/soiling.py` | The two Sensor-Lab models built on it. |
| `data/` | Spectra and dust library (rebuild with `tools/build_soiling_data.py`, needs pvlib + miepython). |
| `firmware/soiling_sensor_esp32.ino` | Arduino-IDE sketch for the ESP32 doing exactly the cycle the twin simulates. |
| `tests/` | `test_app_smoke.py` now also opens the new page; all 68 tests pass (`python -m pytest tests -q`). |

Every value that is still a placeholder (LED powers, cell shunt resistance, strip count) can be replaced by a
measurement in the sidebar of the Soiling Sensor page.
