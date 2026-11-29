import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sslab import physics as sp
from sslab import ui
from sslab.params import DUST_KEY, config

P = st.session_state["P"]
ui.page("Temperature", "LEDs lose 0.3–0.6 % of their light per kelvin and the cell's shunt resistance falls as it warms. "
        "Dividing by the monitor cell removes most of this; the DS18B20 correction, with a coefficient measured on the "
        "bench, removes the rest.")
cfg = config(P)
Ts = np.linspace(10, 60, 26)
base = sp.channel_signals_vs_loss(cfg, None, [0.0], 25.0)
rows = []
for T in Ts:
    s = sp.channel_signals_vs_loss(cfg, None, [0.0], T)
    for lk in sp.LED_ORDER:
        rows.append({"T": T, "led": lk, "raw": 100 * (s[lk][0][0] / base[lk][0][0] - 1),
                     "ratio": 100 * ((s[lk][0][0] / s[lk][1]) / (base[lk][0][0] / base[lk][1]) - 1)})
t = pd.DataFrame(rows)
fig = make_subplots(rows=1, cols=2, subplot_titles=("Test cell alone", "Test / monitor ratio"))
for lk in sp.LED_ORDER:
    g = t[t.led == lk]
    fig.add_trace(go.Scatter(x=g["T"], y=g["raw"], name=ui.LED_N[lk], line=dict(color=ui.LED_C[lk], width=2.5)), 1, 1)
    fig.add_trace(go.Scatter(x=g["T"], y=g["ratio"], showlegend=False, line=dict(color=ui.LED_C[lk], width=2.5)), 1, 2)
ui.style(fig, "", "", "", h=380)
fig.update_xaxes(title_text="Temperature (°C)")
fig.update_yaxes(title_text="Change from 25 °C (%)", row=1, col=1)
ui.show(fig)
coeffs = sp.temp_coefficients(cfg)
ui.cards([(f"{ui.LED_N[k]} coefficient", f"{100 * v:+.4f}", "%/K", "") for k, v in coeffs.items()])
c1, c2, c3 = st.columns(3)
L = c1.slider("Soiling loss [%]", 1.0, 30.0, 15.0, key="t_L") / 100
cerr = c2.slider("Error of the measured coefficient [%]", 0, 50, 10, key="t_ce") / 100
c3.caption("The firmware divides each transmittance by (1 + coefficient × ΔT). ΔT is the difference to the "
           "temperature when the clean baseline was stored.")
dk = DUST_KEY[P["dust"]]
tr = 1 - sp.soiling_ratio(sp.dust_tau(dk, L))
dTs = np.linspace(-20, 30, 26)
fig = go.Figure()
for e, col in (("3-LED Angstrom fit", ui.MAIN), ("Single blue", "#2a64c8")):
    unc, cor = [], []
    for dT in dTs:
        taus = sp.effective_led_tau(cfg, dk, L, 25 + dT)
        unc.append(100 * (sp.estimate_loss(taus, e) - tr))
        cor.append(100 * (sp.estimate_loss(sp.corrected_taus(taus, 25 + dT, cfg, coeffs, cerr), e) - tr))
    fig.add_trace(go.Scatter(x=dTs, y=unc, name=f"{e}, no correction", line=dict(color=col, dash="dash")))
    fig.add_trace(go.Scatter(x=dTs, y=cor, name=f"{e}, DS18B20 correction", line=dict(color=col, width=2.5)))
lim = 100 * float(sp.dustiq_limit(tr))
fig.add_hrect(y0=-lim, y1=lim, fillcolor="rgba(120,120,120,0.15)", line_width=0)
ui.style(fig, f"Error at {100 * L:.0f} % loss versus temperature change (grey band: DustIQ limit)",
         "Temperature now − at baseline (K)", "Error (pp)", h=400)
ui.show(fig)
