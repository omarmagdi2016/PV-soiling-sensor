import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sslab import physics as sp
from sslab import ui
from sslab.params import config

P = st.session_state["P"]
ui.page("1 LED vs 3 LEDs", "A single-LED sensor (like DustIQ) converts one reading into a soiling loss with a factory "
        "'dust slope'. It is right for the dust it was calibrated on and wrong for dusts of another colour. "
        "The three-LED fit measures the dust's colour on every reading.")
ESTS = ["3-LED Angstrom fit", "2-LED linear (blue+IR)", "Single blue", "Single green", "Single IR"]
a, b = st.columns([1, 3])
ests = a.multiselect("Estimators", ESTS, ESTS, key="dl_e")
noise = a.toggle("Include reading noise (2σ)", True, key="dl_n")
a.caption("Bars: worst (|bias| + 2σ) over 1–30 % loss divided by the DustIQ limit. Below 1 passes. "
          "Single-LED factors are fitted on the library average, the stand-in for DustIQ's 'Common Desert Dust'.")


@st.cache_data(show_spinner="Evaluating 16 dusts ...", max_entries=16)
def table(Pt, ests, noise):
    cfg = config(dict(Pt))
    L = np.linspace(0.01, 0.30, 12)
    rows = []
    for dk, d in sp.dust_library().items():
        for e in ests:
            ee, ss_, tt = sp.estimates_vs_loss(cfg, dk, L, e)
            err = np.abs(ee - tt) + (2 * ss_ if noise else 0)
            rows.append({"dust": d.name, "estimator": e, "ratio": float(np.max(err / sp.dustiq_limit(tt))),
                         "worst_pp": float(100 * err.max())})
    return pd.DataFrame(rows)


df = table(tuple(sorted(P.items())), tuple(ests), noise)
with b:
    fig = go.Figure()
    for i, e in enumerate(ests):
        g = df[df.estimator == e]
        fig.add_trace(go.Bar(y=g["dust"], x=g["ratio"], orientation="h", name=e, marker_color=ui.SEQ[i % 6]))
    fig.add_vline(x=1, line=dict(color="#c0392b", dash="dash"))
    ui.style(fig, "Worst error relative to the DustIQ limit", "error / (1 % + 0.1 × loss)", "", h=720)
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="log")
    ui.show(fig)
summ = df.assign(passes=df.ratio < 1).groupby("estimator", sort=False).agg(
    dusts_passed=("passes", "sum"), worst_ratio=("ratio", "max")).reset_index()
summ["dusts_passed"] = summ["dusts_passed"].astype(int).astype(str) + " / " + str(df.dust.nunique())
st.dataframe(summ.style.format(precision=2), hide_index=True, use_container_width=True)

st.markdown("#### Dust spectra")
d = st.selectbox("Dust", [x.name for x in sp.dust_library().values()], key="dl_d")
dk = {x.name: k for k, x in sp.dust_library().items()}[d]
fig = go.Figure()
for L in (0.05, 0.15, 0.30):
    fig.add_trace(go.Scatter(x=sp.WL, y=sp.dust_tau(dk, L), name=f"transmittance at {100*L:.0f} % loss"))
for k in sp.LED_ORDER:
    s = sp.led_spectrum(sp.LEDS[k])
    fig.add_trace(go.Scatter(x=sp.WL, y=0.5 + 0.45 * s / s.max(), name=f"{ui.LED_N[k]} LED (scaled)",
                             line=dict(color=ui.LED_C[k], dash="dot")))
ui.style(fig, f"{d}: how much light gets through at each wavelength", "Wavelength (nm)", "Transmittance", h=380)
ui.show(fig)
