"""Design parameters of the soiling sensor: names, units, ranges and how they map onto the physics model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import physics as sp


@dataclass(frozen=True)
class Par:
    key: str
    label: str
    unit: str
    default: object
    lo: float | None = None
    hi: float | None = None
    log: bool = False
    integer: bool = False
    choices: tuple = ()
    group: str = ""
    help: str = ""

    @property
    def numeric(self):
        return not self.choices


DUSTS = sp.dust_library()
DUST_NAMES = tuple(d.name for d in DUSTS.values())
DUST_KEY = {d.name: k for k, d in DUSTS.items()}
ORIENT = {"along the box (towards the monitor)": "y", "across the box": "x"}
FSR = ("±0.256 V", "±0.512 V", "±1.024 V", "±2.048 V")

PARAMS = [
    # operating conditions
    Par("dust", "Dust type", "", DUSTS["elshorouk_1"].name, choices=DUST_NAMES, group="Operating conditions",
        help="Spectrum of the dust on the cell: 12 site fits from Smestad et al. 2020, their average, "
             "or the three bench dusts of the M4 test (Mie models)."),
    Par("estimator", "Firmware estimator", "", "3-LED Angstrom fit", choices=tuple(sp.ESTIMATORS),
        group="Operating conditions",
        help="How the firmware turns the LED readings into a soiling loss. Single-LED estimators use one "
             "factory dust factor, like DustIQ."),
    Par("loss_max", "Evaluate up to soiling loss", "%", 30.0, 5.0, 40.0, group="Operating conditions",
        help="Upper end of the soiling-loss range used for the accuracy figures."),
    # LEDs
    Par("p_blue_mw", "Blue LED power (20 mA)", "mW", 12.0, 1.0, 40.0, log=True, group="LEDs",
        help="Optical power of the 463 nm LED. Estimate until measured on the bench."),
    Par("p_green_mw", "Green LED power (20 mA)", "mW", 0.5, 0.02, 5.0, log=True, group="LEDs",
        help="Optical power of the 571 nm LED. The largest unknown: 0.05 mW (GaP) to 2 mW (AlInGaP)."),
    Par("p_ir_mw", "IR LED power (20 mA)", "mW", 8.0, 1.0, 30.0, log=True, group="LEDs",
        help="Optical power of the 939 nm LED."),
    # geometry
    Par("lid_h", "LED height above the cells", "mm", 30.0, 10.0, 30.0, group="Box geometry",
        help="LED tips to the cell surface. The 32 mm box limits it to about 30 mm."),
    Par("led_y", "LED row position", "mm", 35.0, 0.0, 52.0, group="Box geometry",
        help="Distance from the test-cell centre towards the monitor cell. 0 = over the test cell, "
             "27.5 = over its inner edge, 35 = just past the near edge of the monitor, 52 = over the monitor centre."),
    Par("led_row", "LED row runs", "", "along the box (towards the monitor)", choices=tuple(ORIENT),
        group="Box geometry", help="Line of the three LEDs, 7 mm apart along the box or 10 mm apart across it."),
    Par("diffuser", "Paper diffuser under the LEDs", "", "yes", choices=("yes", "no"), group="Box geometry",
        help="A sheet of baking paper (about 45 % transmission) that spreads the narrow LED beams evenly."),
    Par("diff_gap", "Diffuser distance below the LEDs", "mm", 4.0, 1.0, 20.0, group="Box geometry",
        help="Gap between the LED tips and the paper sheet."),
    # cell
    Par("n_strips", "Strips in the test cell", "", 4, 1, 6, integer=True, group="Solar cells",
        help="The 2 V mini cells are several 0.5 V strips in series."),
    Par("strips", "Strips run", "", "along the box (towards the monitor)", choices=tuple(ORIENT),
        group="Solar cells", help="Orientation of the strips of the 55 x 55 mm cell inside the box."),
    Par("rsh_k", "Test-cell shunt resistance", "kΩ", 2.0, 0.2, 100.0, log=True, group="Solar cells",
        help="Dark resistance of the whole test cell (ohmmeter in a dark box)."),
    Par("rsh_mon_k", "Monitor-cell shunt resistance", "kΩ", 3.0, 0.2, 100.0, log=True, group="Solar cells",
        help="Dark resistance of the 40 x 40 mm monitor cell."),
    # readout
    Par("r_load", "Load resistor, test cell", "Ω", 100.0, 1.0, 1000.0, log=True, group="Readout",
        help="Turns the cell current into a voltage. Parts in the kit: 1.0, 4.7, 5.6, 6.8, 100, 1000 Ω."),
    Par("r_mon", "Load resistor, monitor cell", "Ω", 22.7, 1.0, 1000.0, log=True, group="Readout",
        help="22.7 Ω = 4.7 + 5.6 + 5.6 + 6.8 Ω in series (kit only)."),
    Par("fsr", "ADS1115 input range", "", "±0.256 V", choices=FSR, group="Readout",
        help="Full-scale range. ±0.256 V gives 7.8 µV per code."),
    Par("dr", "ADS1115 data rate", "SPS", 860, choices=tuple(sp.ADS_DR), group="Readout",
        help="Samples per second. At 860 SPS the converter's own noise (about 0.7 code rms on ±0.256 V) "
             "dithers the quantisation, so averaging N samples keeps improving the reading. Below about "
             "128 SPS that noise is too small and averaging stops helping."),
    Par("n_samples", "Samples per reading", "", 64, 4, 1024, log=True, integer=True, group="Readout",
        help="Dark and lit samples averaged per LED reading."),
    Par("baseline", "Clean-baseline cycles", "", 4, 1, 16, integer=True, group="Readout",
        help="Readings averaged when the clean baseline is stored."),
    Par("rail_mv", "USB 5 V rail noise", "mV rms", 5.0, 0.5, 50.0, log=True, group="Readout",
        help="Noise on the supply that feeds the LEDs; the LED current follows it."),
]
P_BY_KEY = {p.key: p for p in PARAMS}
GROUPS = list(dict.fromkeys(p.group for p in PARAMS))
NUMERIC = [p for p in PARAMS if p.numeric and p.key not in ("loss_max",)] + [P_BY_KEY["dr"]]


def defaults():
    return {p.key: p.default for p in PARAMS}


PRESETS = {
    "Kit-only design (100 Ω / 22.7 Ω)": {},
    "Recommended (2 × 100 Ω, +0.50 EGP)": {"r_mon": 100.0},
    "Parts as bought (5.6 Ω loads)": {"r_load": 5.6, "r_mon": 5.6},
    "October plan (LEDs centred, no diffuser)": {"r_load": 5.6, "r_mon": 5.6, "led_y": 0.0, "led_row": "across the box",
                                                 "strips": "across the box", "diffuser": "no"},
}


def config(P) -> sp.Config:
    cfg = sp.Config(r_load=float(P["r_load"]), r_load_mon=float(P["r_mon"]))
    b = cfg.bench
    b.lid_height_mm = float(P["lid_h"])
    b.led_y_mm = float(P["led_y"])
    b.led_row_along = ORIENT[P["led_row"]]
    b.led_spacing_mm = 7.0 if b.led_row_along == "y" else 10.0
    b.diffuser = P["diffuser"] == "yes"
    b.diffuser_height_mm = float(np.clip(float(P["lid_h"]) - float(P["diff_gap"]), 1.0, 29.0))
    b.strips_along = ORIENT[P["strips"]]
    b.test_strips = int(P["n_strips"])
    cfg.cell = sp.Cell(rsh_total_ohm=1e3 * float(P["rsh_k"]))
    cfg.monitor = sp.Cell(rsh_total_ohm=1e3 * float(P["rsh_mon_k"]), isc_sun_a=0.100)
    cfg.fsr_led = float(str(P["fsr"]).replace("±", "").replace(" V", ""))
    cfg.data_rate = int(P["dr"])
    cfg.n_samples = int(P["n_samples"])
    cfg.baseline_cycles = int(P["baseline"])
    cfg.rail_noise_mv = float(P["rail_mv"])
    cfg.led_p20_mw = {"blue": float(P["p_blue_mw"]), "green": float(P["p_green_mw"]), "ir": float(P["p_ir_mw"])}
    return cfg


def fmt(p: Par, v):
    if p.choices:
        return str(v)
    if p.integer:
        return f"{int(v)}"
    return f"{float(v):.3g}"
