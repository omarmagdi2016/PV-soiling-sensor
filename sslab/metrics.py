"""Performance figures of one design, used by every page (and by the sweeps)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import physics as sp
from .params import DUST_KEY, config

METRICS = {
    # key: (label, unit, lower_is_better)
    "accuracy_ratio": ("Worst error / DustIQ limit", "", True),
    "bias_pp": ("Largest bias", "pp", True),
    "noise_pp": ("Soiling-loss noise (1σ)", "pp", True),
    "lod_pct": ("Detection limit (3σ)", "% loss", True),
    "weakest_codes": ("Weakest signal", "ADC codes", False),
    "green_noise_pct": ("Green reading noise", "% of signal", True),
    "drift_pct_K": ("Ratio drift before correction", "%/K", True),
    "strip_balance": ("Strip balance (worst LED)", "min/max", False),
    "sens_blue": ("Blue channel sensitivity", "mV per % loss", False),
    "sens_green": ("Green channel sensitivity", "mV per % loss", False),
    "sens_ir": ("IR channel sensitivity", "mV per % loss", False),
    "cycle_s": ("Measurement time", "s", True),
}


def key_of(P):
    return tuple(sorted(P.items()))


@lru_cache(maxsize=512)
def evaluate(Pt):
    P = dict(Pt)
    cfg = config(P)
    dk = DUST_KEY[P["dust"]]
    L = np.linspace(0.005, float(P["loss_max"]) / 100, 12)
    e, s, tr = sp.estimates_vs_loss(cfg, dk, L, P["estimator"])
    lim = sp.dustiq_limit(tr)
    bud = sp.signal_budget(cfg)
    lsb = sp.ads_lsb(cfg.fsr_led)
    tc = sp.temp_coefficients(cfg)
    sig = sp.channel_signals_vs_loss(cfg, dk, np.array([0.0, 0.05]))
    out = {
        "accuracy_ratio": float(np.max((np.abs(e - tr) + 2 * s) / lim)),
        "bias_pp": float(100 * np.max(np.abs(e - tr))),
        "noise_pp": float(100 * np.mean(s)),
        "lod_pct": float(100 * 3 * s[0]),
        "weakest_codes": float(min(bud["ADC codes (test)"].min(), bud["ADC codes (monitor)"].min())),
        "green_noise_pct": float(bud["Reading noise [% of signal]"][1]),
        "drift_pct_K": float(100 * max(abs(v) for v in tc.values())),
        "strip_balance": float(bud["Strip balance (min/max)"].min()),
        "cycle_s": float(3 * 4 * cfg.n_samples * 1.1 / cfg.data_rate + 3 * 0.01),
        "over_range": bool(bud["Over range"].any()),
    }
    for lk in sp.LED_ORDER:
        v0, v5 = sig[lk][0]
        out[f"sens_{lk}"] = float(1e3 * (v0 - v5) / 5.0)
    out["_curve"] = (100 * tr, 100 * e, 100 * s, 100 * lim)
    out["_budget"] = bud
    return out


def evaluate_P(P):
    return evaluate(key_of(P))


def warnings(P):
    r = evaluate_P(P)
    w = []
    if r["over_range"]:
        w.append("A channel exceeds the ADS1115 input range: pick a wider range or a smaller load resistor.")
    if r["weakest_codes"] < 30:
        w.append(f"The weakest channel gives only {r['weakest_codes']:.0f} ADC codes: its reading is noisy.")
    if r["strip_balance"] < 0.2:
        w.append("The test-cell strips are very unevenly lit, so the cell output becomes nonlinear (see the Circuit page).")
    if int(P["dr"]) <= 64:
        w.append("At 64 SPS or less the ADS1115 noise is below one code: averaging cannot improve the reading.")
    if r["accuracy_ratio"] > 1:
        w.append("This design does not meet the DustIQ accuracy limit for this dust.")
    return w
