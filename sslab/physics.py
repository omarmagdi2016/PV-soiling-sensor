"""Digital twin of the Team-23 soiling-sensor bench (ELCT903, Milestone 3).

Every block corresponds to a part that was actually bought for Milestone 4:

  LEDs (Future Electronics)   blue 460-465 nm diffused 90 deg | green 571 nm clear 30 deg | IR 939 nm 60 deg,
                              5 V USB rail -> series resistor 82/130/180 ohm -> LED -> 2N2222 switch
  Test cell (Makers)          55 x 55 mm "2 V 200 mA" epoxy mini cell = series strips; dust lies on its cover
  Monitor cell (Makers)       40 x 40 mm "2 V 100 mA" mini cell, sees the LEDs but never the dust
  Load (FUT)                  5.6 ohm across each cell (4.7 / 6.8 ohm options); 1.0 ohm plugged in parallel in sun mode
  ADC (Makers)                ADS1115 16-bit, differential A0-A1 (test) and A2-A3 (monitor), PGA and data rate
  Temperature (Makers)        DS18B20 on the back of the test cell
  MCU (Makers)                ESP32: dark -> LED on -> N samples -> off, ratio to monitor, 3-LED fit -> soiling ratio

The functions are plain numpy so the same code runs in the Streamlit app, in the browser (Pyodide) and in the
report scripts. Wavelengths in nm, currents in A, voltages in V unless a name says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import wrightomega

DATA = Path(__file__).resolve().parent / "data"
KB_Q = 8.617333262e-5          # Boltzmann constant / e  [V/K]
Q_E = 1.602176634e-19
KB = 1.380649e-23

# ============================================================================
#  Spectra: sun, silicon, dust
# ============================================================================
_spec = pd.read_csv(DATA / "soiling_spectra.csv")
WL = _spec["wl_nm"].to_numpy(float)
E_SUN = _spec["E_am15g_W_m2_nm"].to_numpy(float)
SR_REL = _spec["sr_csi_rel"].to_numpy(float)
R_PEAK_AW = 0.60                # A/W at the c-Si response peak (EQE ~0.8 near 950 nm)


def si_tc(wl):
    """Relative temperature coefficient of c-Si responsivity [1/K] (bandgap shrink, large only above ~850 nm)."""
    wl = np.asarray(wl, float)
    return np.clip(2.5e-3 * np.exp((wl - 940.0) / 60.0), 0.0, 0.02) + 2e-4


def si_resp(wl, T=25.0):
    """Absolute responsivity of the cell [A/W] at temperature T [deg C]."""
    wl = np.asarray(wl, float)
    return R_PEAK_AW * np.interp(wl, WL, SR_REL) * (1.0 + si_tc(wl) * (T - 25.0))


_W_SUN = E_SUN * SR_REL


def soiling_ratio(tau_spec):
    """True soiling ratio of a c-Si cell under AM1.5G for a spectral transmittance tau(WL) (IEC 61724-1 sense)."""
    return float(np.trapezoid(_W_SUN * tau_spec, WL) / np.trapezoid(_W_SUN, WL))


@dataclass(frozen=True)
class Dust:
    key: str
    name: str
    kind: str
    color: str
    note: str
    delta: np.ndarray            # optical depth spectrum at an arbitrary reference loading


@lru_cache(maxsize=1)
def dust_library() -> dict:
    df = pd.read_csv(DATA / "dust_library.csv")
    out = {}
    for did, g in df.groupby("dust_id", sort=False):
        g = g.sort_values("wl_nm")
        d = np.interp(WL, g["wl_nm"], g["delta"])
        r = g.iloc[0]
        out[did] = Dust(did, r["name"], r["kind"], r["color"], r["note"], d)
    return out


BENCH_DUSTS = ["sand_red", "cement_white", "grime_dark"]          # the three M4 test dusts
EGYPT_DUSTS = ["elshorouk_1", "elshorouk_2"]


@lru_cache(maxsize=64)
def _loading_table(key):
    d = dust_library()[key].delta
    s = np.concatenate([[0.0], np.geomspace(1e-3, 50.0, 400)])
    loss = np.array([1.0 - soiling_ratio(np.exp(-si * d)) for si in s])
    return s, loss


def loading_for_loss(key, loss_frac):
    """Dust loading s (multiplier of the reference optical depth) that gives a broadband soiling loss 1-SR."""
    s, loss = _loading_table(key)
    return np.interp(np.clip(loss_frac, 0.0, loss[-1]), loss, s)


def dust_tau(key, loss_frac):
    """Spectral transmittance tau(WL) of dust `key` at broadband soiling loss `loss_frac` (0..1)."""
    s = loading_for_loss(key, loss_frac)
    return np.exp(-np.multiply.outer(np.atleast_1d(s), dust_library()[key].delta)).squeeze()


# ============================================================================
#  LEDs
# ============================================================================
@dataclass(frozen=True)
class LED:
    key: str
    name: str
    peak_nm: float
    fwhm_nm: float
    half_angle_deg: float        # half of the datasheet viewing angle (2 theta_1/2)
    vf: float                    # forward voltage at 20 mA [V]
    r_series: float              # series resistor bought [ohm]
    p20_mw: float                # radiant power at 20 mA [mW] (placeholder until measured)
    p_tc: float                  # relative power change per K
    peak_tc: float               # peak shift [nm/K]
    vf_tc: float = -2e-3         # V/K
    color: str = "#000"


LEDS = {
    "blue": LED("blue", "Blue 460-465 nm, diffused, 90 deg", 463.0, 25.0, 45.0, 3.1, 82.0, 12.0, -0.003, 0.04,
                color="#2a6fdb"),
    "green": LED("green", "Green 571 nm, clear, 30 deg", 571.0, 20.0, 15.0, 2.1, 130.0, 0.5, -0.006, 0.10,
                 color="#3aa655"),
    "ir": LED("ir", "Infrared 939 nm, clear, 60 deg", 939.0, 45.0, 30.0, 1.3, 180.0, 8.0, -0.005, 0.25,
              color="#a03a3a"),
}
LED_ORDER = ["blue", "green", "ir"]


def led_spectrum(led: LED, T=25.0, peak_offset=0.0):
    """Ohno (2005) single-LED spectral shape, normalised to unit area over WL."""
    lp = led.peak_nm + peak_offset + led.peak_tc * (T - 25.0)
    g = np.exp(-np.log(2) * ((WL - lp) / (0.5 * led.fwhm_nm)) ** 2)
    s = (g + 2 * g ** 5) / 3.0
    return s / np.trapezoid(s, WL)


def led_current(led: LED, v_rail=5.0, v_ce=0.2, T=25.0, r_series=None):
    r = led.r_series if r_series is None else r_series
    return max((v_rail - (led.vf + led.vf_tc * (T - 25.0)) - v_ce) / r, 0.0)


def led_power_w(led: LED, i_a, T=25.0, p20_mw=None):
    p20 = led.p20_mw if p20_mw is None else p20_mw
    return 1e-3 * p20 * (i_a / 0.020) ** 0.95 * (1.0 + led.p_tc * (T - 25.0))


# ============================================================================
#  Bench geometry: LEDs in the lid, test + monitor cells on the floor, optional paper diffuser
# ============================================================================
@dataclass
class Bench:
    lid_height_mm: float = 30.0          # LED tip to cell surface
    led_spacing_mm: float = 10.0         # centre-to-centre distance of the 5 mm LEDs
    led_row_along: str = "x"             # LED row across the box (x) or along the long side (y)
    led_y_mm: float = 26.0               # position of the LED row along y: 0 = over the test-cell centre,
                                         # 26 = over its inner edge (towards the monitor), 52 = over the monitor
    test_size_mm: float = 55.0
    test_strips: int = 4
    monitor_size_mm: float = 40.0
    monitor_strips: int = 4
    monitor_offset_mm: float = 52.0      # centre-to-centre distance test -> monitor along y
    active_fraction: float = 0.85        # active area / cell area (bus bars, margins)
    strips_along: str = "y"              # strips run along y (towards the monitor) or along x
    diffuser: bool = False
    diffuser_height_mm: float = 26.0     # height of the paper sheet above the cells (4 mm under the LED tips)
    diffuser_T: float = 0.45             # transmittance of the sheet (baking paper ~0.4-0.6)
    box_x_mm: float = 73.0               # inner floor of the 125 x 80 mm box: short side
    box_y_mm: float = 118.0              # long side: test and monitor cell side by side along y
    grid_mm: float = 1.0


def _led_positions(b: Bench):
    y, d = b.led_y_mm, b.led_spacing_mm
    if b.led_row_along == "y":
        return {"blue": (0.0, y - d), "green": (0.0, y), "ir": (0.0, y + d)}
    return {"blue": (-d, y), "green": (0.0, y), "ir": (d, y)}


def _lambert_m(half_angle_deg):
    return np.log(0.5) / np.log(np.cos(np.radians(half_angle_deg)))


def _cell_grid(center_y, size, b: Bench):
    n = int(round(size / b.grid_mm))
    c = (np.arange(n) + 0.5) * b.grid_mm - size / 2
    X, Y = np.meshgrid(c, c + center_y)
    return X, Y


def _direct_irradiance(X, Y, x0, y0, h, m):
    """Irradiance per watt of LED flux [1/mm^2] for a cos^m emitter pointing down from height h."""
    r2 = (X - x0) ** 2 + (Y - y0) ** 2 + h ** 2
    cos = h / np.sqrt(r2)
    i0 = (m + 1) / (2 * np.pi)                    # W/sr per W of flux on axis
    return i0 * cos ** m * cos / r2


@lru_cache(maxsize=256)
def _irradiance_maps_cached(key):
    b = Bench(**dict(key))
    out = {}
    Xt, Yt = _cell_grid(0.0, b.test_size_mm, b)
    Xm, Ym = _cell_grid(b.monitor_offset_mm, b.monitor_size_mm, b)
    for lk, (x0, y0) in _led_positions(b).items():
        m = _lambert_m(LEDS[lk].half_angle_deg)
        if not b.diffuser:
            Et = _direct_irradiance(Xt, Yt, x0, y0, b.lid_height_mm, m)
            Em = _direct_irradiance(Xm, Ym, x0, y0, b.lid_height_mm, m)
        else:
            # LED -> sheet (direct), sheet re-emits as a Lambertian source with exitance T*E, sheet -> cells
            hd = b.diffuser_height_mm
            g = 2.0
            ux = np.arange(-b.box_x_mm / 2, b.box_x_mm / 2, g) + g / 2
            uy = np.arange(-b.box_y_mm / 2 + 20, b.box_y_mm / 2 + 20, g) + g / 2
            U, V = np.meshgrid(ux, uy)
            # flux landing on each 2 mm sheet cell: average of a 10 x 10 sub-grid, so a small LED-sheet gap
            # (narrow spot on the sheet) is integrated correctly instead of being point-sampled
            sub = (np.arange(10) + 0.5) / 10 * g - g / 2
            Ed = np.zeros_like(U)
            for sx in sub:
                for sy in sub:
                    Ed += _direct_irradiance(U + sx, V + sy, x0, y0, b.lid_height_mm - hd, m)
            Ed *= b.diffuser_T / sub.size ** 2
            M = (Ed * g * g).ravel()

            def from_sheet(X, Y):
                dx = X.ravel()[:, None] - U.ravel()[None, :]
                dy = Y.ravel()[:, None] - V.ravel()[None, :]
                r2 = dx * dx + dy * dy + hd * hd
                k = hd * hd / (np.pi * r2 * r2)
                return (k @ M).reshape(X.shape)
            Et, Em = from_sheet(Xt, Yt), from_sheet(Xm, Ym)
        out[lk] = (Et, Em)
    return out, (Xt, Yt), (Xm, Ym)


def irradiance_maps(b: Bench):
    key = tuple(sorted(b.__dict__.items()))
    return _irradiance_maps_cached(key)


def _strip_masks(X, Y, size, n, along, active):
    """Boolean masks of the n series strips; an inactive margin of (1-active) of the width is removed."""
    coord = Y - Y.mean() if along == "x" else X - X.mean()
    edges = np.linspace(-size / 2, size / 2, n + 1)
    w = size / n
    gap = 0.5 * w * (1 - active)
    return [(coord >= edges[i] + gap) & (coord < edges[i + 1] - gap) for i in range(n)]


def strip_fluxes(b: Bench):
    """Fraction of each LED's flux that lands on each strip of the test and monitor cell.

    Returns {led: (test_strip_fractions[n_t], monitor_strip_fractions[n_m])}."""
    maps, (Xt, Yt), (Xm, Ym) = irradiance_maps(b)
    mt = _strip_masks(Xt, Yt, b.test_size_mm, b.test_strips, b.strips_along, b.active_fraction)
    mm = _strip_masks(Xm, Ym, b.monitor_size_mm, b.monitor_strips, b.strips_along, b.active_fraction)
    a = b.grid_mm ** 2
    return {lk: (np.array([E[m].sum() * a for m in mt]), np.array([E2[m].sum() * a for m in mm]))
            for lk, (E, E2) in maps.items()}


# ============================================================================
#  Cell = series strips (photo-current || diode || shunt), loaded by R_L
# ============================================================================
@dataclass
class Cell:
    rsh_total_ohm: float = 2000.0    # dark shunt resistance of the whole cell (measure: ohmmeter in the dark)
    isc_sun_a: float = 0.200         # short-circuit current in full sun (label 200 mA)
    voc_sun_v: float = 2.2           # open-circuit voltage in full sun
    n_ideality: float = 1.3
    rsh_tc: float = -0.025           # Rsh changes by exp(rsh_tc * dT)


def strip_params(cell: Cell, n_strips: int, T=25.0):
    vt = KB_Q * (T + 273.15)
    a = cell.n_ideality * vt
    voc_s = cell.voc_sun_v / n_strips
    i0 = cell.isc_sun_a / np.exp(voc_s / (cell.n_ideality * KB_Q * 298.15))
    # I0 roughly doubles every ~8 K
    i0 = i0 * 2.0 ** ((T - 25.0) / 8.0)
    rsh = cell.rsh_total_ohm / n_strips * np.exp(cell.rsh_tc * (T - 25.0))
    return i0, rsh, a


def _strip_voltage(iph, i_load, i0, rsh, a):
    """Voltage of one strip that carries i_load (single-diode, Rs=0), via the Wright omega function."""
    A = (iph + i0 - i_load) * rsh
    z = np.log(i0 * rsh / a) + A / a
    return A - a * np.real(wrightomega(z))


def string_current(iph_strips, r_load, i0, rsh, a, iters=60):
    """Current through R_L for series strips with photocurrents iph_strips[..., n] (vectorised over leading axes)."""
    iph = np.asarray(iph_strips, float)
    lo = np.zeros(iph.shape[:-1])
    hi = iph.max(axis=-1) + 3.0 / max(rsh, 1e-3) + 1e-12
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        v = _strip_voltage(iph, mid[..., None], i0, rsh, a).sum(axis=-1)
        g = v - mid * r_load            # decreasing in current
        lo = np.where(g > 0, mid, lo)
        hi = np.where(g > 0, hi, mid)
    return 0.5 * (lo + hi)


# ============================================================================
#  ADS1115
# ============================================================================
ADS_FSR = [6.144, 4.096, 2.048, 1.024, 0.512, 0.256]
ADS_DR = [8, 16, 32, 64, 128, 250, 475, 860]
# peak-to-peak noise at 860 SPS (TI SBAS444E Table 6-1), converted to an rms analogue noise (pp/6.6)
_PP860 = {6.144: 430.06, 4.096: 266.93, 2.048: 118.63, 1.024: 64.26, 0.512: 40.78, 0.256: 35.83}


def ads_lsb(fsr):
    return fsr / 32768.0


def ads_analog_noise(fsr, dr):
    """rms input-referred analogue noise [V] before quantisation (scaled sqrt(DR) from the 860 SPS value)."""
    return 1e-6 * _PP860[fsr] / 6.6 * np.sqrt(dr / 860.0)


def averaged_quantised_sigma(sig_analog, lsb, n):
    """rms error of the mean of n quantised samples (Widrow): dither from analogue noise lets averaging help."""
    q2 = lsb ** 2 / 12.0
    resid = np.exp(-2 * np.pi ** 2 * (sig_analog / lsb) ** 2)        # fraction of q-error that does not average out
    return np.sqrt(sig_analog ** 2 / n + q2 * (resid + (1 - resid) / n))


# ============================================================================
#  The whole sensor configuration
# ============================================================================
@dataclass
class Config:
    bench: Bench = field(default_factory=Bench)
    cell: Cell = field(default_factory=Cell)
    monitor: Cell = field(default_factory=lambda: Cell(rsh_total_ohm=3000.0, isc_sun_a=0.100, voc_sun_v=2.2))
    r_load: float = 5.6                  # load across the test cell in LED mode
    r_load_mon: float | None = None      # load across the monitor cell (None = same as r_load)
    r_sun_shunt: float = 1.0
    fsr_led: float = 0.256
    fsr_sun: float = 0.512
    data_rate: int = 860
    n_samples: int = 64
    baseline_cycles: int = 4             # clean baseline averaged over this many cycles
    v_rail: float = 5.0
    rail_noise_mv: float = 5.0           # rms ripple/noise of the USB 5 V rail during sampling
    led_p20_mw: dict = field(default_factory=lambda: {k: LEDS[k].p20_mw for k in LED_ORDER})
    led_peak_offset: dict = field(default_factory=lambda: {k: 0.0 for k in LED_ORDER})
    led_r_series: dict = field(default_factory=lambda: {k: LEDS[k].r_series for k in LED_ORDER})
    dust_cv: float = 0.0                 # patchiness of sprinkled dust (coefficient of variation of loading)
    cover_T: float = 0.92                # cell's own clear cover (epoxy) - cancels in ratios
    T_base: float = 25.0


def _spectral_resp(cfg: Config, lk, T, tau_spec=None):
    """A per W of LED flux reaching the cover, through dust tau_spec (None = clean)."""
    led = LEDS[lk]
    s = led_spectrum(led, T, cfg.led_peak_offset[lk])
    t = 1.0 if tau_spec is None else tau_spec
    return cfg.cover_T * np.trapezoid(s * si_resp(WL, T) * t, WL)


def _dust_field(cfg: Config, shape, seed=7):
    if cfg.dust_cv <= 0:
        return None
    rng = np.random.default_rng(seed)
    f = rng.normal(size=shape)
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)       # ~5 mm correlation length on the 1 mm grid
    k /= k.sum()
    f = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, f)
    f = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, f)
    f = (f - f.mean()) / (f.std() + 1e-12)
    s2 = np.log(1 + cfg.dust_cv ** 2)
    return np.exp(np.sqrt(s2) * f - s2 / 2)


def cell_signals(cfg: Config, dust_key=None, loss_frac=0.0, T=None):
    """Noise-free net voltages [V] across R_L of test and monitor cell for each LED.

    Returns dict led -> dict(i_led, p_led, iph_test[n], iph_mon[n], v_test, v_mon)."""
    T = cfg.T_base if T is None else T
    b = cfg.bench
    fl = strip_fluxes(b)
    i0t, rsht, at = strip_params(cfg.cell, b.test_strips, T)
    i0m, rshm, am = strip_params(cfg.monitor, b.monitor_strips, T)
    tau = None
    field_ = None
    if dust_key is not None and loss_frac > 0:
        tau = dust_tau(dust_key, loss_frac)
        if cfg.dust_cv > 0:
            maps, (Xt, Yt), _ = irradiance_maps(b)
            field_ = _dust_field(cfg, Xt.shape)
    out = {}
    for lk in LED_ORDER:
        led = LEDS[lk]
        i_led = led_current(led, cfg.v_rail, T=T, r_series=cfg.led_r_series[lk])
        p = led_power_w(led, i_led, T, cfg.led_p20_mw[lk])
        ft, fm = fl[lk]
        if field_ is None:
            rt = _spectral_resp(cfg, lk, T, tau)
            iph_t = p * ft * rt
        else:
            # strip-by-strip spectral integral with patchy loading
            maps, (Xt, Yt), _ = irradiance_maps(b)
            E = maps[lk][0]
            masks = _strip_masks(Xt, Yt, b.test_size_mm, b.test_strips, b.strips_along, b.active_fraction)
            s0 = loading_for_loss(dust_key, loss_frac)
            delta = dust_library()[dust_key].delta
            spec = led_spectrum(led, T, cfg.led_peak_offset[lk]) * si_resp(WL, T)
            # tabulate response vs local loading multiplier
            wgrid = np.linspace(0, max(4.0, field_.max()), 200)
            resp_w = np.array([np.trapezoid(spec * np.exp(-s0 * w * delta), WL) for w in wgrid]) * cfg.cover_T
            local = np.interp(field_, wgrid, resp_w)
            iph_t = p * np.array([(E[m] * local[m]).sum() * b.grid_mm ** 2 for m in masks])
        iph_m = p * fm * _spectral_resp(cfg, lk, T, None)
        v_t = string_current(iph_t, cfg.r_load, i0t, rsht, at) * cfg.r_load
        rlm = cfg.r_load if cfg.r_load_mon is None else cfg.r_load_mon
        v_m = string_current(iph_m, rlm, i0m, rshm, am) * rlm
        out[lk] = dict(i_led=i_led, p_led=p, iph_test=iph_t, iph_mon=iph_m, v_test=float(v_t), v_mon=float(v_m))
    return out


def reading_sigma(cfg: Config, v_net, lk, n=None):
    """rms noise [V] of one net reading (mean of n LED-on samples minus mean of n dark samples)."""
    n = cfg.n_samples if n is None else n
    led = LEDS[lk]
    lsb = ads_lsb(cfg.fsr_led)
    sa = ads_analog_noise(cfg.fsr_led, cfg.data_rate)
    v_r = max(cfg.v_rail - led.vf - 0.2, 0.1)
    s_led = abs(v_net) * (cfg.rail_noise_mv * 1e-3 / v_r)            # LED intensity noise from rail noise
    on = averaged_quantised_sigma(np.sqrt(sa ** 2 + s_led ** 2), lsb, n)
    off = averaged_quantised_sigma(sa, lsb, n)
    return float(np.sqrt(on ** 2 + off ** 2))


# ============================================================================
#  Firmware: transmittance per LED -> soiling ratio
# ============================================================================
def angstrom(lam_nm, a, b, g):
    return np.exp(-b * (np.asarray(lam_nm, float) / 1000.0) ** (-a)) + g


_LO, _HI = np.array([0.0, 0.0, -0.6]), np.array([6.0, 1.0, 0.1])


def _lm_angstrom(lams, taus, q0, iters=60):
    """Small Levenberg-Marquardt for the 3-parameter Angstrom fit (the same few lines run on the ESP32)."""
    x = np.asarray(lams, float) / 1000.0
    q = np.clip(np.asarray(q0, float), _LO, _HI)
    lam = 1e-3

    def res(q):
        return np.exp(-q[1] * x ** (-q[0])) + q[2] - taus
    r = res(q)
    c = r @ r
    for _ in range(iters):
        e = np.exp(-q[1] * x ** (-q[0]))
        J = np.column_stack([e * q[1] * x ** (-q[0]) * np.log(x), -e * x ** (-q[0]), np.ones_like(x)])
        A = J.T @ J
        g = J.T @ r
        while True:
            try:
                dq = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            except np.linalg.LinAlgError:
                return q, False
            qn = np.clip(q + dq, _LO, _HI)
            rn = res(qn)
            cn = rn @ rn
            if cn < c:
                q, r, c, lam = qn, rn, cn, lam * 0.3
                break
            lam *= 10
            if lam > 1e8:
                return q, c < 1e-14
        if c < 1e-20 or np.max(np.abs(dq)) < 1e-12:
            break
    return q, c < 1e-12


def fit_angstrom(lams, taus, q0=(2.0, 0.01, -0.02)):
    q, ok = _lm_angstrom(lams, taus, q0)
    if np.all(np.isfinite(q)) and np.sum((angstrom(lams, *q) - taus) ** 2) < 1e-4:
        return q
    f = least_squares(lambda q: angstrom(lams, *q) - taus, [2.0, 0.01, -0.02],
                      bounds=(_LO, _HI), xtol=1e-12, ftol=1e-12)
    return f.x


def sr_from_angstrom(q):
    return soiling_ratio(np.clip(angstrom(WL, *q), 0, 1.2))


def effective_led_tau(cfg: Config, dust_key, loss_frac, T=None):
    """Noise-free transmittance seen by each LED channel (what the firmware's ratio estimates)."""
    T = cfg.T_base if T is None else T
    c0 = cell_signals(cfg, None, 0.0, cfg.T_base)
    c1 = cell_signals(cfg, dust_key, loss_frac, T)
    return {lk: (c1[lk]["v_test"] / c1[lk]["v_mon"]) / (c0[lk]["v_test"] / c0[lk]["v_mon"]) for lk in LED_ORDER}


def led_centroids(cfg: Config, T=None):
    """Effective wavelength of each channel (LED spectrum x Si response), used by the firmware fit."""
    T = cfg.T_base if T is None else T
    out = {}
    for lk in LED_ORDER:
        w = led_spectrum(LEDS[lk], T, cfg.led_peak_offset[lk]) * si_resp(WL, T)
        out[lk] = float(np.trapezoid(w * WL, WL) / np.trapezoid(w, WL))
    return out


ESTIMATORS = ["3-LED Angstrom fit", "2-LED linear (blue+IR)", "Single blue", "Single green", "Single IR"]


@lru_cache(maxsize=16)
def _calibration(cal_dust="cdd_avg", cfg_key=None):
    """Factory calibration: single-LED factors k_c and 3-LED linear weights, from noise-free ideal-LED taus.

    Single LED: loss = k * (1 - tau_c), k fitted on the calibration dust (like DustIQ's dust slope).
    3-LED linear: loss = w0 + sum w_i (1 - tau_i), fitted over the 7 Smestad sites at 2-35 % loss."""
    cfg = Config()
    cents = {lk: LEDS[lk].peak_nm for lk in LED_ORDER}
    lib = dust_library()

    def ideal_tau(key, L):
        t = dust_tau(key, L)
        return np.array([np.trapezoid(led_spectrum(LEDS[lk]) * si_resp(WL) * t, WL) /
                         np.trapezoid(led_spectrum(LEDS[lk]) * si_resp(WL), WL) for lk in LED_ORDER])
    Ls = np.linspace(0.02, 0.35, 12)
    k = {}
    for j, lk in enumerate(LED_ORDER):
        x = np.array([1 - ideal_tau(cal_dust, L)[j] for L in Ls])
        k[lk] = float(np.sum(x * Ls) / np.sum(x * x))
    X, y = [], []
    for key in lib:
        if lib[key].kind != "Smestad 2020 fit":
            continue
        for L in Ls:
            X.append(np.r_[1.0, 1 - ideal_tau(key, L)])
            y.append(L)
    X, y = np.array(X), np.array(y)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    w2 = np.linalg.lstsq(X[:, [0, 1, 3]], y, rcond=None)[0]
    return k, (w, w2), cents


def estimate_loss(taus: dict, estimator: str, cents=None, cal_dust="cdd_avg"):
    """cal_dust: dust used for the single-LED factory factors ('cdd_avg' = library average, like DustIQ's CDD)."""
    """Firmware estimate of the soiling loss 1-SR from the three channel transmittances."""
    k, (w, w2), c0 = _calibration(cal_dust)
    cents = c0 if cents is None else cents
    t = np.array([taus[lk] for lk in LED_ORDER])
    if not np.all(np.isfinite(t)):
        return float("nan")
    if estimator == "3-LED Angstrom fit":
        q = fit_angstrom(np.array([cents[lk] for lk in LED_ORDER]), t)
        return 1.0 - sr_from_angstrom(q)
    if estimator == "3-LED linear":
        return float(w[0] + np.dot(w[1:], 1 - t))
    if estimator == "2-LED linear (blue+IR)":
        return float(w2[0] + w2[1] * (1 - t[0]) + w2[2] * (1 - t[2]))
    lk = {"Single blue": "blue", "Single green": "green", "Single IR": "ir"}[estimator]
    return k[lk] * (1 - taus[lk])


def dustiq_limit(loss_frac):
    """DustIQ uncertainty +-(1 % + 0.1 x TL) as a fraction."""
    return 0.01 + 0.1 * np.asarray(loss_frac)


# ============================================================================
#  Monte-Carlo of the exact firmware cycle (used for the virtual bench test)
# ============================================================================
def simulate_reading(cfg: Config, sig, rng, lk, which="v_test"):
    """One net reading (V): N on-samples and N dark samples through the ADS1115 (quantised, clipped)."""
    led = LEDS[lk]
    v = sig[lk][which]
    lsb = ads_lsb(cfg.fsr_led)
    sa = ads_analog_noise(cfg.fsr_led, cfg.data_rate)
    v_r = max(cfg.v_rail - led.vf - 0.2, 0.1)
    n = cfg.n_samples
    led_noise = 1 + rng.normal(0, cfg.rail_noise_mv * 1e-3 / v_r, n)
    on = v * led_noise + rng.normal(0, sa, n) + rng.uniform(-0.5, 0.5) * lsb * 0.0
    off = rng.normal(0, sa, n)
    q = lambda x: np.clip(np.round(x / lsb), -32768, 32767) * lsb
    return float(q(on).mean() - q(off).mean())


def virtual_measurement(cfg: Config, dust_key, loss_frac, T=None, rng=None, cents=None):
    """Full firmware cycle with noise: returns measured taus, estimates of every estimator, and the truth."""
    rng = np.random.default_rng() if rng is None else rng
    T = cfg.T_base if T is None else T
    s0 = cell_signals(cfg, None, 0.0, cfg.T_base)
    s1 = cell_signals(cfg, dust_key, loss_frac, T)
    taus = {}
    for lk in LED_ORDER:
        div = lambda a, b: a / b if b != 0 else np.nan          # a monitor that sees no light gives no ratio
        r0 = np.mean([div(simulate_reading(cfg, s0, rng, lk, "v_test"), simulate_reading(cfg, s0, rng, lk, "v_mon"))
                      for _ in range(cfg.baseline_cycles)])
        r1 = div(simulate_reading(cfg, s1, rng, lk, "v_test"), simulate_reading(cfg, s1, rng, lk, "v_mon"))
        taus[lk] = r1 / r0 if r0 != 0 else np.nan
    cents = led_centroids(cfg) if cents is None else cents
    est = {e: estimate_loss(taus, e, cents) for e in ESTIMATORS}
    truth = 1.0 - soiling_ratio(dust_tau(dust_key, loss_frac)) if loss_frac > 0 else 0.0
    return taus, est, truth


def sun_reference(cfg: Config, dust_key, loss_frac, rng=None, irr_soiled=1000.0, irr_clean=1000.0, T=40.0):
    """Sun-mode reference (lid off, 1.0 ohm plugged in): SR = (I_test/I_mon)_soiled / (I_test/I_mon)_clean."""
    rng = np.random.default_rng() if rng is None else rng
    r_eff = 1.0 / (1.0 / cfg.r_load + 1.0 / cfg.r_sun_shunt)
    rlm = cfg.r_load if cfg.r_load_mon is None else cfg.r_load_mon
    r_eff_m = 1.0 / (1.0 / rlm + 1.0 / cfg.r_sun_shunt)
    lsb = ads_lsb(cfg.fsr_sun)
    sa = ads_analog_noise(cfg.fsr_sun, cfg.data_rate)
    tau = dust_tau(dust_key, loss_frac) if loss_frac > 0 else np.ones_like(WL)
    sr_t = soiling_ratio(tau)

    def read(isc, r=r_eff):
        v = isc * r
        x = v + rng.normal(0, sa, cfg.n_samples) + v * rng.normal(0, 0.002, cfg.n_samples)   # cloud/scintillation
        return float(np.mean(np.clip(np.round(x / lsb), -32768, 32767) * lsb))
    isc_t = lambda irr, t: cfg.cell.isc_sun_a * irr / 1000.0 * t
    isc_m = lambda irr: cfg.monitor.isc_sun_a * irr / 1000.0
    soiled = read(isc_t(irr_soiled, sr_t)) / read(isc_m(irr_soiled), r_eff_m)
    clean = read(isc_t(irr_clean, 1.0)) / read(isc_m(irr_clean), r_eff_m)
    return soiled / clean, sr_t


# ============================================================================
#  Analytic noise propagation (fast, for sweeps)
# ============================================================================
def channel_tau_sigma(cfg: Config, sig_dusty, sig_clean):
    """rms noise of each measured transmittance (test/monitor ratio vs averaged baseline)."""
    out = {}
    for lk in LED_ORDER:
        vt, vm = sig_dusty[lk]["v_test"], sig_dusty[lk]["v_mon"]
        vt0, vm0 = sig_clean[lk]["v_test"], sig_clean[lk]["v_mon"]
        rel = lambda v: reading_sigma(cfg, v, lk) / max(abs(v), 1e-12)
        var = rel(vt) ** 2 + rel(vm) ** 2 + (rel(vt0) ** 2 + rel(vm0) ** 2) / cfg.baseline_cycles
        tau = (vt / vm) / (vt0 / vm0)
        out[lk] = float(tau * np.sqrt(var))
    return out


def estimate_with_sigma(cfg: Config, dust_key, loss_frac, estimator, T=None, cents=None):
    """Noise-free estimate, its rms noise (Jacobian propagation) and the truth."""
    T = cfg.T_base if T is None else T
    s0 = cell_signals(cfg, None, 0.0, cfg.T_base)
    s1 = cell_signals(cfg, dust_key, loss_frac, T) if (loss_frac > 0 or T != cfg.T_base) else s0
    taus = {lk: (s1[lk]["v_test"] / s1[lk]["v_mon"]) / (s0[lk]["v_test"] / s0[lk]["v_mon"]) for lk in LED_ORDER}
    sig = channel_tau_sigma(cfg, s1, s0)
    cents = led_centroids(cfg) if cents is None else cents
    est = estimate_loss(taus, estimator, cents)
    var = 0.0
    for lk in LED_ORDER:
        h = max(sig[lk], 1e-5)
        t2 = dict(taus)
        t2[lk] = taus[lk] + h
        d = (estimate_loss(t2, estimator, cents) - est) / h
        var += (d * sig[lk]) ** 2
    truth = 1.0 - soiling_ratio(dust_tau(dust_key, loss_frac)) if (dust_key and loss_frac > 0) else 0.0
    return est, float(np.sqrt(var)), truth, taus, sig


def signal_budget(cfg: Config):
    """Table of the clean-cell signals per LED: currents, mV, ADC codes, noise and uniformity."""
    s = cell_signals(cfg)
    rows = []
    for lk in LED_ORDER:
        d = s[lk]
        lsb = ads_lsb(cfg.fsr_led)
        sg = reading_sigma(cfg, d["v_test"], lk)
        it = d["iph_test"]
        rows.append({
            "LED": LEDS[lk].name, "LED current [mA]": 1e3 * d["i_led"], "LED power [mW]": 1e3 * d["p_led"],
            "Test cell current [mA]": 1e3 * d["v_test"] / cfg.r_load,
            "Test cell signal [mV]": 1e3 * d["v_test"], "ADC codes (test)": d["v_test"] / lsb,
            "Monitor signal [mV]": 1e3 * d["v_mon"], "ADC codes (monitor)": d["v_mon"] / lsb,
            "Reading noise [% of signal]": 100 * sg / max(d["v_test"], 1e-12),
            "Strip balance (min/max)": float(it.min() / max(it.max(), 1e-15)),
            "Over range": bool(d["v_test"] > cfg.fsr_led or d["v_mon"] > cfg.fsr_led),
        })
    return pd.DataFrame(rows)


# ============================================================================
#  Fast vectorised path (sweeps, Sensor Lab model)
# ============================================================================
def channel_signals_vs_loss(cfg: Config, dust_key, loss_fracs, T=None):
    """Noise-free test and monitor voltages for an array of soiling losses (uniform dust).

    Returns {led: (v_test[len(loss)], v_mon scalar)}."""
    T = cfg.T_base if T is None else T
    b = cfg.bench
    L = np.atleast_1d(np.asarray(loss_fracs, float))
    fl = strip_fluxes(b)
    i0t, rsht, at = strip_params(cfg.cell, b.test_strips, T)
    i0m, rshm, am = strip_params(cfg.monitor, b.monitor_strips, T)
    if dust_key is None:
        taus = np.ones((len(L), len(WL)))
    else:
        taus = np.atleast_2d(dust_tau(dust_key, L))
        taus = np.where((L > 0)[:, None], taus, 1.0)
    rlm = cfg.r_load if cfg.r_load_mon is None else cfg.r_load_mon
    out = {}
    for lk in LED_ORDER:
        led = LEDS[lk]
        i_led = led_current(led, cfg.v_rail, T=T, r_series=cfg.led_r_series[lk])
        p = led_power_w(led, i_led, T, cfg.led_p20_mw[lk])
        ft, fm = fl[lk]
        s = led_spectrum(led, T, cfg.led_peak_offset[lk]) * si_resp(WL, T)
        rt = cfg.cover_T * np.trapezoid(s[None, :] * taus, WL, axis=1)            # per loss level
        rm = cfg.cover_T * np.trapezoid(s, WL)
        iph_t = p * rt[:, None] * ft[None, :]
        v_t = string_current(iph_t, cfg.r_load, i0t, rsht, at) * cfg.r_load
        v_m = float(string_current((p * rm * fm)[None, :], rlm, i0m, rshm, am)[0] * rlm)
        out[lk] = (v_t, v_m)
    return out


def estimates_vs_loss(cfg: Config, dust_key, loss_fracs, estimator, T=None, with_sigma=True, cents=None):
    """Firmware estimate (noise-free), its rms noise and the true loss for an array of losses."""
    T = cfg.T_base if T is None else T
    L = np.atleast_1d(np.asarray(loss_fracs, float))
    base = channel_signals_vs_loss(cfg, None, [0.0], cfg.T_base)
    cur = channel_signals_vs_loss(cfg, dust_key, L, T)
    cents = led_centroids(cfg) if cents is None else cents
    est, sig = np.zeros(len(L)), np.zeros(len(L))
    tau_all = {lk: (cur[lk][0] / cur[lk][1]) / (base[lk][0][0] / base[lk][1]) for lk in LED_ORDER}
    sig_tau = {}
    for lk in LED_ORDER:
        rel = lambda v: reading_sigma(cfg, v, lk) / max(abs(v), 1e-12)
        vt0, vm0 = base[lk][0][0], base[lk][1]
        r_base = (rel(vt0) ** 2 + rel(vm0) ** 2) / cfg.baseline_cycles
        sig_tau[lk] = np.array([tau_all[lk][i] * np.sqrt(rel(v) ** 2 + rel(cur[lk][1]) ** 2 + r_base)
                                for i, v in enumerate(cur[lk][0])])
    for i in range(len(L)):
        taus = {lk: float(tau_all[lk][i]) for lk in LED_ORDER}
        e = estimate_loss(taus, estimator, cents)
        est[i] = e
        if with_sigma:
            var = 0.0
            for lk in LED_ORDER:
                h = max(sig_tau[lk][i], 1e-5)
                t2 = dict(taus)
                t2[lk] += h
                var += ((estimate_loss(t2, estimator, cents) - e) / h * sig_tau[lk][i]) ** 2
            sig[i] = np.sqrt(var)
    truth = np.array([1.0 - soiling_ratio(dust_tau(dust_key, l)) if l > 0 else 0.0 for l in L]) if dust_key else L * 0
    return est, sig, truth


PRESETS = {
    "M4 plan as written (LEDs centred, 5.6 ohm loads)": dict(r_load=5.6, r_load_mon=None, led_y_mm=0.0,
                                                              strips_along="x", led_row_along="x", diffuser=False),
    "As bought, re-arranged (5.6 ohm loads)": dict(r_load=5.6, r_load_mon=None, led_y_mm=26.0, strips_along="y",
                                                   led_row_along="y", diffuser=True),
    "Kit-only fix (100 ohm test, 22.7 ohm monitor)": dict(r_load=100.0, r_load_mon=22.7, led_y_mm=26.0,
                                                          strips_along="y", led_row_along="y", diffuser=True),
    "Recommended (2 x 100 ohm, +0.50 EGP)": dict(r_load=100.0, r_load_mon=100.0, led_y_mm=26.0, strips_along="y",
                                                 led_row_along="y", diffuser=True),
}


def config_from_preset(name, **over):
    p = dict(PRESETS[name])
    p.update(over)
    cfg = Config(r_load=p["r_load"], r_load_mon=p["r_load_mon"])
    cfg.bench.led_y_mm = p["led_y_mm"]
    cfg.bench.strips_along = p["strips_along"]
    cfg.bench.led_row_along = p["led_row_along"]
    cfg.bench.led_spacing_mm = 7.0 if p["led_row_along"] == "y" else 10.0
    cfg.bench.diffuser = p["diffuser"]
    return cfg


# ============================================================================
#  Temperature: DS18B20 correction learned in bench test 4
# ============================================================================
def temp_coefficients(cfg: Config, dT=5.0):
    """Relative change of each clean channel ratio (S/M) per kelvin; what bench test 4 measures."""
    a = channel_signals_vs_loss(cfg, None, [0.0], cfg.T_base - dT)
    b = channel_signals_vs_loss(cfg, None, [0.0], cfg.T_base + dT)
    out = {}
    for lk in LED_ORDER:
        ra, rb = a[lk][0][0] / a[lk][1], b[lk][0][0] / b[lk][1]
        out[lk] = float((rb / ra - 1) / (2 * dT))
    return out


def corrected_taus(taus, T, cfg: Config, coeffs, coeff_error=0.0):
    return {lk: taus[lk] / (1.0 + coeffs[lk] * (1 + coeff_error) * (T - cfg.T_base)) for lk in LED_ORDER}


# ============================================================================
#  Virtual Milestone-4 bench test (dust matrix) and virtual field run
# ============================================================================
BENCH_LEVELS = [0.03, 0.06, 0.10, 0.15, 0.22]          # 1..5 light sprinkles (assumed losses)


def bench_test_matrix(cfg: Config, dusts=None, levels=None, T_range=(25.0, 40.0), seed=1, coeff_error_sd=0.1,
                      repeats=1, cal_dust="cdd_avg"):
    """Monte-Carlo of M4 test 2: per dust and level, an LED-mode reading (firmware cycle, noisy, at a random
    box temperature, DS18B20-corrected) and a sun-mode reference reading (lid off, 1 ohm shunts)."""
    rng = np.random.default_rng(seed)
    dusts = BENCH_DUSTS if dusts is None else dusts
    levels = BENCH_LEVELS if levels is None else levels
    coeffs = temp_coefficients(cfg)
    cents = led_centroids(cfg)
    rows = []
    for d in dusts:
        for i, L in enumerate(levels):
            for rep in range(repeats):
                T = rng.uniform(*T_range)
                taus, _, truth = virtual_measurement(cfg, d, L, T=T, rng=rng, cents=cents)
                taus_c = corrected_taus(taus, T, cfg, coeffs, rng.normal(0, coeff_error_sd))
                est = {e: estimate_loss(taus_c, e, cents, cal_dust) for e in ESTIMATORS}
                sr_ref, sr_true = sun_reference(cfg, d, L, rng, irr_soiled=rng.uniform(850, 1000),
                                                irr_clean=rng.uniform(850, 1000))
                ref_loss = 1 - sr_ref
                row = {"dust": dust_library()[d].name, "dust_key": d, "level": i + 1, "repeat": rep + 1,
                       "T_box_C": T, "true_loss_pct": 100 * truth, "sun_reference_loss_pct": 100 * ref_loss}
                for lk in LED_ORDER:
                    row[f"tau_{lk}"] = taus_c[lk]
                for e in ESTIMATORS:
                    row[f"{e} [%]"] = 100 * est[e]
                    row[f"{e} error vs ref [pp]"] = 100 * (est[e] - ref_loss)
                    row[f"{e} pass"] = bool(abs(est[e] - ref_loss) <= dustiq_limit(ref_loss))
                row["DustIQ limit [pp]"] = 100 * dustiq_limit(ref_loss)
                rows.append(row)
    return pd.DataFrame(rows)


def field_run(cfg: Config, dust_key="elshorouk_1", days=60, rate_pct_day=0.30, storm_p=0.05, storm_pct=(2.0, 8.0),
              estimator="3-LED Angstrom fit", plant_mw=5.6, yield_kwh_kwp=5.5, tariff=1.45, clean_cost=3000.0,
              fixed_interval=3, T_night=(15.0, 30.0), seed=3):
    """60-day virtual field test: true soiling, nightly sensor reading, three cleaning policies and their cost (EGP).

    Policies: fixed interval (Abu Qurqas practice), sensor-triggered (Ilse 2019 rule: clean when the value of the
    energy lost since the last cleaning exceeds one cleaning), and an oracle that knows the true loss."""
    rng = np.random.default_rng(seed)
    e_day_value = plant_mw * 1000 * yield_kwh_kwp * tariff          # EGP/day of a clean plant
    incr = np.maximum(rng.normal(rate_pct_day, 0.3 * rate_pct_day, days), 0) / 100
    storms = rng.random(days) < storm_p
    incr = incr + storms * rng.uniform(*storm_pct, days) / 100
    T = rng.uniform(*T_night, days)
    coeffs = temp_coefficients(cfg)

    def policy(kind):
        L, lost_since, rows, cost_clean, cost_energy, n_clean = 0.0, 0.0, [], 0.0, 0.0, 0
        for d in range(days):
            L = min(L + incr[d], 0.6)
            if L > 0:
                e, s, tr = estimates_vs_loss(cfg, dust_key, [L], estimator, T[d])
                # the firmware corrects temperature with the learned coefficients: remove the modelled drift
                e0, _, _ = estimates_vs_loss(cfg, None, [0.0], estimator, T[d], with_sigma=False)
                est = float(e[0] - e0[0] + rng.normal(0, s[0]))
                truth = float(tr[0])
            else:
                est, truth = 0.0, 0.0
            cost_energy += truth * e_day_value
            lost_since += (est if kind == "sensor" else truth) * e_day_value
            clean = False
            if kind == "fixed" and (d + 1) % fixed_interval == 0:
                clean = True
            if kind in ("sensor", "oracle") and lost_since >= clean_cost:
                clean = True
            rows.append({"day": d + 1, "true_loss_pct": 100 * truth, "sensor_loss_pct": 100 * est, "storm": bool(storms[d]),
                         "cleaned": clean, "T_night_C": T[d]})
            if clean:
                L, lost_since = 0.0, 0.0
                cost_clean += clean_cost
                n_clean += 1
        return pd.DataFrame(rows), dict(cleanings=n_clean, cleaning_EGP=cost_clean, energy_loss_EGP=cost_energy,
                                        total_EGP=cost_clean + cost_energy)
    return {k: policy(k) for k in ("fixed", "sensor", "oracle")}


def led_power_from_measurement(cfg: Config, lk, i_meas_ma, meter_burden_ohm=5.0, led_y_mm=0.0):
    """Back-calculate the LED power at 20 mA from checklist step 4: cell current (mA) read with a multimeter
    across the 55 x 55 mm cell, LED 30 mm above the cell centre, no diffuser."""
    c = Config(**{**cfg.__dict__})
    c.bench = replace(cfg.bench, led_y_mm=led_y_mm, diffuser=False)
    c.r_load = meter_burden_ohm
    c.led_p20_mw = dict(cfg.led_p20_mw)
    c.led_p20_mw[lk] = 1.0
    v = channel_signals_vs_loss(c, None, [0.0])[lk][0][0]
    i_per_mw = v / meter_burden_ohm * 1e3                       # mA per mW
    return float(i_meas_ma / i_per_mw) if i_per_mw > 0 else float("nan")
