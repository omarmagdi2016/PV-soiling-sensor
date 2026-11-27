"""PV soiling sensor (Team 23, ELCT903): two Sensor-Lab models built on the bench digital twin.

  SoilingChannel  one LED channel: LED -> dust on the cell cover -> series-strip Si cell -> R_L -> ADS1115
                  x = soiling loss of the PV cell (%), y = net test-cell voltage (mV)
  SoilingSystem   the complete 3-LED sensor with its firmware estimator
                  x = true soiling loss (%), y = loss reported by the sensor (%)

Physics, part values and references: core/soiling_physics.py.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from . import soiling_physics as sp
from .base import Constraint, Param, SensorModel, T_REF

_DUSTS = sp.dust_library()
DUST_NAMES = [d.name for d in _DUSTS.values()]
_DUST_KEY = {d.name: k for k, d in _DUSTS.items()}
_LED_CHOICES = {"Blue 463 nm": "blue", "Green 571 nm": "green", "IR 939 nm": "ir"}
_STRIPS = {"along y (towards the monitor)": "y", "along x (across the box)": "x"}
_FSR = ["±0.256 V", "±0.512 V", "±1.024 V", "±2.048 V"]
_DR = [str(d) for d in sp.ADS_DR]


def _design_params(extra_first):
    return extra_first + [
        Param("p_blue_mw", "Blue LED power at 20 mA", "mW", 12.0, 1.0, 40.0, log=True,
              help="Radiant power of the blue LED at 20 mA. Datasheet-class estimate until measured "
                   "(cell current under the LED, checklist step 4)."),
        Param("p_green_mw", "Green LED power at 20 mA", "mW", 0.5, 0.02, 5.0, log=True,
              help="Radiant power of the 571 nm LED. The biggest unknown: GaP parts give ~0.05 mW, "
                   "bright AlInGaP parts 1-2 mW. Measure it (checklist step 4)."),
        Param("p_ir_mw", "IR LED power at 20 mA", "mW", 8.0, 1.0, 30.0, log=True,
              help="Radiant power of the 939 nm LED at 20 mA (typical 5 mm IR emitters: 5-15 mW)."),
        Param("lid_h", "LED height above the cell", "mm", 30.0, 10.0, 30.0,
              help="Distance from the LED tips to the cell cover. The 32 mm deep box limits it to about 30 mm."),
        Param("led_y", "LED row position (0 = over test-cell centre)", "mm", 26.0, 0.0, 52.0,
              help="0 puts the LEDs over the middle of the test cell (the M4 plan); 26 over its inner edge, "
                   "so the monitor cell next to it also gets light; 52 over the monitor."),
        Param("led_row", "LED row runs", "", "along y (towards the monitor)", choices=list(_STRIPS),
              help="Put the three LEDs in a line along the strips (along y, 7 mm apart): then no LED sits over one "
                   "edge strip only."),
        Param("diffuser", "Baking-paper diffuser under the LEDs", "", "yes, 4 mm below the LEDs",
              choices=["yes, 4 mm below the LEDs", "no"],
              help="A sheet of baking paper turns the narrow LED beams into a soft, even light (~45 % passes). "
                   "It keeps the series strips evenly lit, which keeps the reading linear for any cell."),
        Param("strips", "Series strips of the test cell run", "", "along y (towards the monitor)",
              choices=list(_STRIPS),
              help="Orientation of the strips of the 55 x 55 mm cell relative to the LED offset. Strips that run "
                   "towards the LEDs share the light evenly; strips across get very unequal light."),
        Param("n_strips", "Number of series strips", "-", 4, 1, 6, integer=True,
              help="The 2 V mini cells are several 0.5 V strips in series (count them, checklist step 1)."),
        Param("r_load", "Load resistor, test cell", "ohm", 100.0, 1.0, 1000.0, log=True, group="Readout",
              help="Kit values: 4.7, 5.6, 6.8, 100, 1000 ohm. Larger = more signal, but more temperature "
                   "dependence through the cell's shunt resistance and less linear when strips are unevenly lit."),
        Param("r_mon", "Load resistor, monitor cell", "ohm", 22.7, 1.0, 1000.0, log=True, group="Readout",
              help="Load across the 40 x 40 mm monitor cell (22.7 ohm = 4.7 + 5.6 + 5.6 + 6.8 in series)."),
        Param("rsh_k", "Test-cell shunt resistance (dark)", "kOhm", 2.0, 0.2, 100.0, log=True, group="Readout",
              help="Whole-cell dark resistance from an ohmmeter in a closed box (checklist step 2)."),
        Param("fsr", "ADS1115 range (PGA)", "", "±0.256 V", choices=_FSR, group="Readout",
              help="Full-scale range of the ADS1115. ±0.256 V gives the smallest code (7.8 uV); the sun mode "
                   "uses ±0.512 V."),
        Param("dr", "ADS1115 data rate", "SPS", "860", choices=_DR, group="Readout",
              help="At low data rates the ADS1115 noise is below one code, so averaging stops helping; "
                   "860 SPS gives enough noise to dither the codes."),
        Param("n_samples", "Samples per reading", "-", 64, 4, 1024, log=True, integer=True, group="Readout"),
        Param("rail_mv", "USB 5 V rail noise (rms)", "mV", 5.0, 0.5, 50.0, log=True, group="Non-idealities",
              help="Noise on the ESP32 VIN rail while sampling; the LED current follows it through the series "
                   "resistor. Wi-Fi bursts make it worse."),
    ]


def config_from_params(p) -> sp.Config:
    cfg = sp.Config(r_load=float(p["r_load"]), r_load_mon=float(p["r_mon"]))
    cfg.bench.lid_height_mm = float(p["lid_h"])
    cfg.bench.led_y_mm = float(p["led_y"])
    cfg.bench.strips_along = _STRIPS[p["strips"]]
    cfg.bench.led_row_along = _STRIPS[p.get("led_row", "along y (towards the monitor)")]
    cfg.bench.led_spacing_mm = 7.0 if cfg.bench.led_row_along == "y" else 10.0
    cfg.bench.diffuser = str(p.get("diffuser", "yes")).startswith("yes")
    cfg.bench.diffuser_height_mm = max(min(26.0, float(p["lid_h"]) - 4.0), 2.0)
    cfg.bench.test_strips = int(p["n_strips"])
    cfg.cell = sp.Cell(rsh_total_ohm=1e3 * float(p["rsh_k"]), isc_sun_a=1e-3 * float(p.get("isc_test_ma", 200.0)),
                       voc_sun_v=float(p.get("voc_test_v", 2.2)))
    cfg.monitor = sp.Cell(rsh_total_ohm=1e3 * float(p.get("rsh_mon_k", 1.5 * float(p["rsh_k"]))),
                          isc_sun_a=1e-3 * float(p.get("isc_mon_ma", 100.0)), voc_sun_v=float(p.get("voc_mon_v", 2.2)))
    cfg.bench.monitor_strips = int(p.get("n_strips_mon", 4))
    cfg.fsr_led = float(p["fsr"].replace("±", "").replace(" V", ""))
    cfg.data_rate = int(p["dr"])
    cfg.n_samples = int(p["n_samples"])
    cfg.rail_noise_mv = float(p["rail_mv"])
    cfg.led_p20_mw = {"blue": float(p["p_blue_mw"]), "green": float(p["p_green_mw"]), "ir": float(p["p_ir_mw"])}
    return cfg


class _Cache:
    def __init__(self, n=48):
        self.d, self.n = OrderedDict(), n

    def get(self, key, fn):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = fn()
        self.d[key] = v
        if len(self.d) > self.n:
            self.d.popitem(last=False)
        return v


def _pkey(p):
    return tuple(sorted((k, v if not isinstance(v, float) else round(v, 9)) for k, v in p.items()))


def _linear_in_T(fn, x, T):
    """Evaluate fn(x, T_scalar) for scalar or array T (array T is handled by a first-order expansion)."""
    T = np.asarray(T, float)
    if T.ndim == 0 or np.ptp(T) < 1e-9:
        return fn(x, float(T.mean()) if T.ndim else float(T))
    tm = float(T.mean())
    y0 = fn(x, tm)
    y1 = fn(x, tm + 1.0)
    return y0 + (y1 - y0) * (T - tm)


class SoilingChannel(SensorModel):
    key = "soiling_channel"
    title = "PV soiling sensor - one LED channel (Team 23 bench)"
    family = "Optical"
    subfamily = "PV soiling (LED transmission)"
    short = "LED -> dust -> 55 x 55 mm Si mini cell -> load resistor -> ADS1115"

    x_name, x_symbol, x_unit = "Soiling loss of the PV cell", "L", "%"
    x_default, x_limits = (0.0, 30.0), (0.0, 40.0)
    y_name, y_symbol, y_unit = "Net test-cell voltage (LED on - dark)", "V_s", "mV"
    s_unit, s_scale = "mV/%", 1.0
    constraint = Constraint("Signal of this channel", "ADC codes", ">=", 200.0)

    problem = (
        "Dust on PV modules in Egypt costs up to a third of the output between cleanings (El Shorouk glass kept 67 % "
        "transmission after 8 weeks, Smestad 2020). Plants clean on a calendar because a soiling monitor such as "
        "Kipp & Zonen DustIQ is a utility-scale instrument. This model is one wavelength channel of a low-cost "
        "DustIQ-class sensor built from parts bought in Cairo: an LED shines through the dust on the cover of a small "
        "Si cell, which is read by an ADS1115 across a load resistor."
    )
    levers = (
        "More LED power on the cell (LED position, height), a larger load resistor (limited by the cell's shunt "
        "resistance, linearity and the ADC range), strips that are lit evenly, and more samples at a data rate high "
        "enough to dither the ADC codes."
    )
    theory = ("I_ph,k = P_LED f_k (R_Si x tau_dust)  ;  series strips: sum V_k(I) = I R_L  ;  "
              "V_s = I R_L  ;  sigma = ADS1115 + LED rail noise, averaged over N samples")

    def __init__(self):
        self.params = _design_params([
            Param("led", "LED channel", "", "Blue 463 nm", choices=list(_LED_CHOICES),
                  help="Which of the three LEDs is switched on for this calibration."),
            Param("dust", "Dust type", "", _DUSTS["elshorouk_1"].name, choices=DUST_NAMES,
                  help="Smestad 2020 site fits (7 sites) or the three bench dusts of Milestone 4 (Mie models)."),
        ])
        self._cache = _Cache()

    def _curve(self, x, p, T):
        x = np.asarray(x, float)
        key = ("v", _pkey(p), tuple(np.round(x.ravel(), 9)), round(T, 6))

        def calc():
            cfg = config_from_params(p)
            sig = sp.channel_signals_vs_loss(cfg, _DUST_KEY[p["dust"]], np.clip(x.ravel(), 0, 99) / 100.0, T)
            return 1e3 * sig[_LED_CHOICES[p["led"]]][0].reshape(x.shape)
        return self._cache.get(key, calc)

    def response(self, x, p, T=T_REF):
        return _linear_in_T(lambda xx, t: self._curve(xx, p, t), np.asarray(x, float), T)

    def noise_sigma(self, x, p, T=T_REF):
        cfg = config_from_params(p)
        lk = _LED_CHOICES[p["led"]]
        y = np.atleast_1d(self.response(np.asarray(x, float), p, float(np.mean(T))))
        return self._bc(x, np.array([1e3 * sp.reading_sigma(cfg, v / 1e3, lk) for v in y]).reshape(np.shape(x)))

    def constraint_value(self, p):
        cfg = config_from_params(p)
        v = sp.channel_signals_vs_loss(cfg, None, [0.0])[_LED_CHOICES[p["led"]]][0][0]
        return float(v / sp.ads_lsb(cfg.fsr_led))

    def derived(self, p, xlo, xhi):
        cfg = config_from_params(p)
        lk = _LED_CHOICES[p["led"]]
        s = sp.cell_signals(cfg)[lk]
        lsb = sp.ads_lsb(cfg.fsr_led)
        it = s["iph_test"]
        sg = sp.reading_sigma(cfg, s["v_test"], lk)
        return {
            "LED current": (1e3 * s["i_led"], "mA", f"(5 V - Vf - 0.2 V) / {cfg.led_r_series[lk]:g} ohm"),
            "LED radiant power": (1e3 * s["p_led"], "mW", "placeholder until measured"),
            "Flux on the test cell": (100 * s["iph_test"].sum() / max(s["p_led"] * sp._spectral_resp(cfg, lk, 25.0), 1e-15),
                                      "%", "share of LED flux on the active strips"),
            "Strip balance (min/max photocurrent)": (float(it.min() / max(it.max(), 1e-15)), "-",
                                                     "1 = every series strip equally lit"),
            "Clean test-cell signal": (1e3 * s["v_test"], "mV", f"I x {cfg.r_load:g} ohm"),
            "Clean test-cell signal (codes)": (s["v_test"] / lsb, "codes", f"1 code = {1e6 * lsb:.3g} uV"),
            "Clean monitor signal (codes)": (s["v_mon"] / lsb, "codes", "the monitor divides out LED drift"),
            "Reading noise": (100 * sg / max(s["v_test"], 1e-15), "% of signal",
                              f"{cfg.n_samples} samples at {cfg.data_rate} SPS, dark-subtracted"),
            "Shunt loss R_L / R_sh": (100 * cfg.r_load / cfg.cell.rsh_total_ohm, "%",
                                      "current lost in the cell's own shunt (changes with temperature)"),
        }

    def warnings(self, p, xlo, xhi):
        cfg = config_from_params(p)
        out = []
        s = sp.cell_signals(cfg)
        lsb = sp.ads_lsb(cfg.fsr_led)
        for lk in sp.LED_ORDER:
            if s[lk]["v_test"] > cfg.fsr_led or s[lk]["v_mon"] > cfg.fsr_led:
                out.append(f"{lk} channel exceeds the ADS1115 range: choose a larger PGA range or a smaller load.")
            if s[lk]["v_mon"] / lsb < 50:
                out.append(f"Monitor cell gets little {lk} light ({s[lk]['v_mon'] / lsb:.0f} codes): a larger monitor "
                           "load (100 ohm) or an LED row closer to the monitor makes this channel quieter.")
        if cfg.data_rate <= 64:
            out.append("At <= 64 SPS the ADS1115 noise is far below one code: averaging cannot beat the quantisation.")
        return out

    def aux_curves(self, p, xlo, xhi, T=T_REF):
        d = _DUSTS[_DUST_KEY[p["dust"]]]
        series = []
        for L in (0.05, 0.15, 0.30):
            series.append((f"dust transmittance, loss {100 * L:.0f} %", sp.WL, sp.dust_tau(d.key, L)))
        for lk in sp.LED_ORDER:
            s = sp.led_spectrum(sp.LEDS[lk])
            series.append((f"{lk} LED spectrum (scaled)", sp.WL, 0.55 + 0.4 * s / s.max()))
        return {"title": f"{d.name}: transmittance and the three LED spectra", "xlabel": "Wavelength (nm)",
                "ylabel": "Transmittance / relative LED power", "series": series}


class SoilingSystem(SensorModel):
    key = "soiling_system"
    title = "PV soiling sensor - complete 3-LED system with firmware (Team 23)"
    family = "Optical"
    subfamily = "PV soiling (LED transmission)"
    short = "3 LEDs + monitor cell + ADS1115 + ESP32 estimator -> reported soiling loss"

    x_name, x_symbol, x_unit = "True soiling loss (AM1.5, c-Si)", "L", "%"
    x_default, x_limits = (0.0, 30.0), (0.0, 40.0)
    y_name, y_symbol, y_unit = "Soiling loss reported by the sensor", "L_m", "%"
    s_unit, s_scale = "%/%", 1.0
    n_eval = 13                        # each point runs the firmware fit: keep sweeps quick
    constraint = Constraint("Worst error / DustIQ limit", "-", "<=", 1.0)

    problem = SoilingChannel.problem + (
        " The firmware turns the three channel transmittances into the soiling ratio of a real PV cell. "
        "DustIQ's accuracy line, +-(1 % + 0.1 x loss), is the pass/fail target.")
    levers = ("Use all three wavelengths (Angstrom fit) so the dust colour is measured instead of assumed; keep every "
              "channel well above the ADC quantisation; normalise by the monitor cell; correct temperature.")
    theory = ("tau_i = (S_i/M_i)/(S_i0/M_i0)  ;  tau(lambda) = exp(-beta lambda^-alpha) + gamma fitted to 3 LEDs  ;  "
              "SR = int E_AM1.5 SR_Si tau / int E_AM1.5 SR_Si  ;  L = 1 - SR")

    def __init__(self):
        self.params = _design_params([
            Param("estimator", "Firmware estimator", "", "3-LED Angstrom fit", choices=list(sp.ESTIMATORS),
                  help="Single-LED estimators use one factory 'dust slope' (fitted on the library average, like "
                       "DustIQ's Common Desert Dust). The 3-LED fit measures the dust colour every night."),
            Param("dust", "Dust type", "", _DUSTS["elshorouk_1"].name, choices=DUST_NAMES,
                  help="Smestad 2020 site fits (7 sites) or the three bench dusts of Milestone 4 (Mie models)."),
        ])
        self._cache = _Cache()

    def _eval(self, x, p, T):
        x = np.asarray(x, float)
        key = ("e", _pkey(p), tuple(np.round(x.ravel(), 9)), round(T, 6))

        def calc():
            cfg = config_from_params(p)
            e, s, tr = sp.estimates_vs_loss(cfg, _DUST_KEY[p["dust"]], np.clip(x.ravel(), 0, 99) / 100.0,
                                            p["estimator"], T)
            return 100 * e.reshape(x.shape), 100 * s.reshape(x.shape), 100 * tr.reshape(x.shape)
        return self._cache.get(key, calc)

    def response(self, x, p, T=T_REF):
        return _linear_in_T(lambda xx, t: self._eval(xx, p, t)[0], np.asarray(x, float), T)

    def noise_sigma(self, x, p, T=T_REF):
        return self._bc(x, self._eval(np.asarray(x, float), p, float(np.mean(T)))[1])

    def _errors(self, p, xlo=0.0, xhi=30.0):
        x = np.linspace(max(xlo, 0.5), xhi, 12)
        e, s, tr = self._eval(x, p, T_REF)
        lim = 100 * sp.dustiq_limit(tr / 100)
        return x, e - tr, s, lim

    def constraint_value(self, p):
        x, err, s, lim = self._errors(p)
        return float(np.max((np.abs(err) + 2 * s) / lim))

    def derived(self, p, xlo, xhi):
        x, err, s, lim = self._errors(p, xlo, max(xhi, 1.0))
        worst = np.argmax(np.abs(err) + 2 * s)
        cfg = config_from_params(p)
        lsb = sp.ads_lsb(cfg.fsr_led)
        sig = sp.cell_signals(cfg)
        weakest = min(sp.LED_ORDER, key=lambda k: min(sig[k]["v_test"], sig[k]["v_mon"]))
        return {
            "Largest bias (model error)": (float(err[np.argmax(np.abs(err))]), "% points",
                                           "estimator error without noise, over the range"),
            "Reading noise (1 sigma)": (float(np.mean(s)), "% points", "propagated from all three channels"),
            "Worst |bias| + 2 sigma": (float(np.abs(err[worst]) + 2 * s[worst]), "% points", f"at {x[worst]:.1f} % loss"),
            "DustIQ limit there": (float(lim[worst]), "% points", "1 % + 0.1 x loss"),
            "Worst error / DustIQ limit": (self.constraint_value(p), "-", "< 1 passes the DustIQ accuracy line"),
            "Weakest channel": (min(sig[weakest]["v_test"], sig[weakest]["v_mon"]) / lsb, "codes",
                                f"{weakest} LED (test or monitor cell)"),
        }

    def warnings(self, p, xlo, xhi):
        return SoilingChannel.warnings(self, p, xlo, xhi)

    def aux_curves(self, p, xlo, xhi, T=T_REF):
        x, err, s, lim = self._errors(p, xlo, max(xhi, 1.0))
        return {"title": "Sensor error against the DustIQ accuracy line", "xlabel": "True soiling loss (%)",
                "ylabel": "Error (% points)",
                "series": [("error (bias)", x, err), ("bias + 2 sigma", x, err + 2 * s), ("bias - 2 sigma", x, err - 2 * s),
                           ("DustIQ +limit", x, lim), ("DustIQ -limit", x, -lim)]}
