"""Virtual calibration experiment: dust levels x repeats through the full firmware cycle, then statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import physics as sp
from .params import DUST_KEY, config


def run(P, n_levels=11, repeats=10, temp_sd=1.0, output="sensor", seed=1):
    """output: 'sensor' = soiling loss reported by the firmware (%), or 'blue'/'green'/'ir' = net test-cell voltage (mV)."""
    rng = np.random.default_rng(seed)
    cfg = config(P)
    dk = DUST_KEY[P["dust"]]
    levels = np.linspace(0.0, float(P["loss_max"]) / 100, n_levels)
    cents = sp.led_centroids(cfg)
    coeffs = sp.temp_coefficients(cfg)
    rows = []
    for L in levels:
        for r in range(repeats):
            T = cfg.T_base + rng.normal(0, temp_sd)
            true = 100 * (1 - sp.soiling_ratio(sp.dust_tau(dk, L))) if L > 0 else 0.0
            if output == "sensor":
                taus, _, _ = sp.virtual_measurement(cfg, dk, L, T=T, rng=rng, cents=cents)
                taus = sp.corrected_taus(taus, T, cfg, coeffs)
                y = 100 * sp.estimate_loss(taus, P["estimator"], cents)
            else:
                sig = sp.cell_signals(cfg, dk, L, T)
                y = 1e3 * sp.simulate_reading(cfg, sig, rng, output, "v_test")
            rows.append({"level": float(100 * L), "true_loss_pct": true, "repeat": r + 1, "T_C": T, "y": y})
    return pd.DataFrame(rows)


def analyse(df, order=1):
    g = df.groupby("true_loss_pct")["y"]
    tab = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.count()}).reset_index()
    x, y = df["true_loss_pct"].to_numpy(), df["y"].to_numpy()
    coef = np.polyfit(x, y, order)
    fit = np.polyval(coef, x)
    res = y - fit
    ss_res, ss_tot = float(np.sum(res ** 2)), float(np.sum((y - y.mean()) ** 2))
    slope = float(np.polyval(np.polyder(coef), x.mean()))
    sd_pooled = float(np.sqrt(np.mean(tab["sd"] ** 2)))
    sd_blank = float(tab["sd"].iloc[0])
    span = float(abs(tab["mean"].iloc[-1] - tab["mean"].iloc[0])) or 1.0
    lin = np.polyfit(tab["true_loss_pct"], tab["mean"], 1)
    nonlin = float(np.max(np.abs(tab["mean"] - np.polyval(lin, tab["true_loss_pct"]))) / span * 100)
    return {
        "table": tab, "coef": coef, "residuals": res, "fit": fit,
        "sensitivity": slope, "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(res ** 2))), "sd_pooled": sd_pooled,
        "lod": 3 * sd_blank / abs(slope) if slope else float("nan"),
        "loq": 10 * sd_blank / abs(slope) if slope else float("nan"),
        "nonlinearity_pct_fs": nonlin,
        "repeatability_pct_fs": 2 * sd_pooled / span * 100,
    }


def equation(coef, yname="y", xname="L"):
    terms = []
    n = len(coef) - 1
    for i, c in enumerate(coef):
        p = n - i
        t = f"{c:+.4g}" + (f"·{xname}" if p == 1 else (f"·{xname}^{p}" if p > 1 else ""))
        terms.append(t)
    s = " ".join(terms).lstrip("+")
    return f"{yname} = {s}"
