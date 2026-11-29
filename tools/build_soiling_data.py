"""Builds the data tables used by the soiling-sensor model (run once; the app only reads the CSV files).

  data/soiling_spectra.csv   wavelength grid, ASTM G173 AM1.5G irradiance, relative c-Si spectral response (pvlib)
  data/dust_library.csv      optical depth spectrum delta(lambda) of every dust at its reference loading

Dust library
------------
1. Smestad et al. 2020 (Sci. Rep. 10:58), Table 2, modified Angstrom fits of 8-week glass coupons at 7 sites:
       tau(lambda) = exp(-beta* lambda_um^-alpha*) + gamma*
   stored as delta = -ln(tau).
2. Three Mie dusts that stand for the three dusts of the Milestone-4 bench test (sieved desert sand, cement dust,
   rooftop grime). Particles lie on the cell cover; light scattered forward still reaches the cell, so the
   effective cross-section is C_abs + b * C_sca, with b the back-hemisphere fraction of a Henyey-Greenstein phase
   function with the Mie asymmetry parameter g. Lognormal number size distributions, refractive indices in the
   range reported by Di Biagio et al. 2019 (ACP 19:15503) for mineral dust; carbonaceous absorption for grime.
3. "Library average (CDD-like)": mean optical depth of the 7 Smestad sites, the analogue of DustIQ's factory
   'Common Desert Dust' (an average of several dust types).

Usage:  python tools/build_soiling_data.py      (needs pvlib and miepython, not needed by the app itself)
"""
from pathlib import Path

import miepython
import numpy as np
import pandas as pd
from pvlib import spectrum

OUT = Path(__file__).resolve().parents[1] / "sslab" / "data"
OUT.mkdir(exist_ok=True)
WL = np.arange(350.0, 1151.0, 5.0)

ref = spectrum.get_reference_spectra()["global"]
sr = spectrum.get_example_spectral_response()
pd.DataFrame({"wl_nm": WL,
              "E_am15g_W_m2_nm": np.interp(WL, ref.index, ref.values),
              "sr_csi_rel": np.interp(WL, sr.index, sr.values)}).to_csv(OUT / "soiling_spectra.csv", index=False)

rows = []


def add(did, name, kind, delta, color, note):
    for w, d in zip(WL, delta):
        rows.append((did, name, kind, color, note, w, float(d)))


# --- 1. Smestad 2020 Table 2 fits (alpha*, beta_sur*, gamma*) ---------------------------------------------
SMESTAD = [
    ("chennai_1", "Chennai, India", 2.093, 0.008, -0.070),
    ("elshorouk_1", "El Shorouk, Egypt (spot 1)", 2.132, 0.029, -0.252),
    ("elshorouk_2", "El Shorouk, Egypt (spot 2)", 2.073, 0.032, -0.250),
    ("golden_1", "Golden CO, USA (spot 1)", 1.994, 0.004, -0.025),
    ("golden_2", "Golden CO, USA (spot 2)", 1.718, 0.004, -0.017),
    ("jaen_1", "Jaen, Spain", 2.604, 0.005, -0.040),
    ("penryn_1", "Penryn, UK (spot 1)", 3.889, 0.0002, -0.002),
    ("penryn_2", "Penryn, UK (spot 2)", 2.988, 0.001, -0.001),
    ("sanjose_1", "San Jose CA, USA (spot 1)", 2.098, 0.005, -0.010),
    ("sanjose_2", "San Jose CA, USA (spot 2)", 1.904, 0.004, -0.004),
    ("tezpur_1", "Tezpur, India (spot 1)", 2.358, 0.002, -0.016),
    ("tezpur_2", "Tezpur, India (spot 2)", 2.415, 0.002, -0.018),
]
deltas = []
for did, name, a, b, g in SMESTAD:
    tau = np.exp(-b * (WL / 1000.0) ** (-a)) + g
    d = -np.log(np.clip(tau, 1e-4, None))
    deltas.append(d / d.mean())
    add(did, name, "Smestad 2020 fit", d, "#8a6d3b" if "Egypt" in name else "#9a9a9a",
        f"alpha*={a}, beta*={b}, gamma*={g} (8-week coupon)")
add("cdd_avg", "Library average (CDD-like)", "Average of 7 sites", np.mean(deltas, axis=0) * 0.2, "#555555",
    "mean normalised optical depth of the Smestad fits; analogue of DustIQ 'Common Desert Dust'")


# --- 2. Mie dusts for the bench test ---------------------------------------------------------------------
def hg_back_fraction(g):
    g = np.clip(g, -0.999, 0.999)
    gs = np.where(np.abs(g) < 1e-6, 1e-6, g)
    return (1 - gs) / (2 * gs) * ((1 + gs) / np.sqrt(1 + gs ** 2) - 1)


def mie_delta(n_re, k_fun, r_med_um, sigma_g):
    r = np.geomspace(0.1, 80.0, 70)                      # radius grid [um]
    lnr = np.log(r)
    pdf = np.exp(-(lnr - np.log(r_med_um)) ** 2 / (2 * np.log(sigma_g) ** 2))
    pdf /= np.trapezoid(pdf, lnr)
    out = []
    for w in WL:
        lam_um = w / 1000.0
        m = complex(n_re, -k_fun(w))
        x = 2 * np.pi * r / lam_um
        qext, qsca, qback, g = miepython.efficiencies_mx(m, x)
        qabs = qext - qsca
        q_eff = qabs + hg_back_fraction(g) * qsca
        c_eff = q_eff * np.pi * (r * 1e-6) ** 2          # m^2 per particle
        out.append(np.trapezoid(c_eff * pdf, lnr))       # per particle (number-weighted)
    out = np.array(out)
    return out / out.max()                               # shape only; loading is set by the level


MIE = [
    ("sand_red", "Desert sand dust (red, iron-rich) - Mie", 1.53, lambda w: 0.0018 * (w / 520.0) ** -2.2, 5.0, 2.0,
     "#c0603a", "n=1.53, k=0.0018 (lambda/520nm)^-2.2, r_med=5 um, sigma_g=2.0"),
    ("cement_white", "Cement dust (white) - Mie", 1.62, lambda w: 2e-4, 5.0, 2.0,
     "#b8b8b0", "n=1.62, k=2e-4 flat, r_med=5 um, sigma_g=2.0"),
    ("grime_dark", "Rooftop grime (dark, soot-mixed) - Mie", 1.58, lambda w: 0.03 * (w / 550.0) ** -1.0, 2.0, 2.2,
     "#3b3b3b", "n=1.58, k=0.03 (lambda/550nm)^-1, r_med=2 um, sigma_g=2.2"),
]
for did, name, n_re, kf, rmed, sg, col, note in MIE:
    add(did, name, "Mie (bench dust)", 0.3 * mie_delta(n_re, kf, rmed, sg), col, note)

df = pd.DataFrame(rows, columns=["dust_id", "name", "kind", "color", "note", "wl_nm", "delta"])
df.to_csv(OUT / "dust_library.csv", index=False)
print(df.groupby("dust_id")["delta"].agg(["min", "max"]))
