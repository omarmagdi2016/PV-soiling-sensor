# Soiling Sensor Lab

Simulation app for an LED-based soiling sensor for PV modules (ELCT903 Sensor Technology, Team 23, GUC).

The sensor measures how much light a dust layer on a glass cover takes away from a crystalline-silicon PV cell.
Three LEDs (blue, green, IR) shine through the glass onto a test cell; a monitor cell next to it sees the LEDs
without dust. An ADS1115 ADC reads both cells and an ESP32 turns the three transmittances into a soiling ratio
(Ångström fit and integral over the AM1.5 spectrum). A DS18B20 corrects the temperature drift.

The app lets you change the design parameters (LED powers, box geometry, diffuser, cell strips, load resistors,
ADC settings, averaging) and shows the effect on accuracy, noise, detection limit and signal level.

Live app: https://team23-pv-soiling.streamlit.app

## Pages

| Page | Content |
|---|---|
| Overview | Block diagram, current design figures, team |
| Design explorer | Irradiance maps of the cells, signal budget, error vs soiling loss |
| Calibration | Monte Carlo calibration curve, sensitivity, LOD/LOQ, linearity, repeatability |
| Parameter sweeps | 1-D sweeps, 2-D maps, elasticity (tornado) chart, CSV export |
| Dust types | Error of each estimator on 16 dust spectra |
| Temperature | Drift with and without the DS18B20 correction |
| Circuit | Cell circuit, linearity check, LTspice netlists and results |
| Virtual M4 test | The planned bench test run in the model |
| Cleaning decision | 60-day cost comparison of cleaning policies |
| Model & equations | Equations, assumptions, references |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

On Windows, `run_windows.bat` does both steps.

## Folders

- `sslab/` – physics model (`physics.py`), parameter list (`params.py`), figures of merit (`metrics.py`), calibration statistics (`calib.py`), plotting helpers (`ui.py`)
- `sslab/data/` – AM1.5 and dust spectra, LTspice netlists
- `pages/` – one file per app page
- `firmware/` – ESP32 Arduino sketches for the prototype (M4)
- `tools/` – script that rebuilds the spectra files
- `tests/` – smoke test of all pages (`python -m pytest tests`)
- `docs/` – Milestone 3 report (PDF) and its screenshots in full resolution

## Data sources

ASTM G173 AM1.5 spectrum; Smestad et al., Sci. Rep. 10, 58 (2020) for the dust transmittance fits; Kipp & Zonen DustIQ
manual for the accuracy target; TI ADS111x datasheet for the ADC noise. Full list on the "Model & equations" page.

The course example app "Sensor Lab Studio" (ELCT903 teaching staff) was used as a reference for what such a tool
should offer. No code from it is used in this repository.
