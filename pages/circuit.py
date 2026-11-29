from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sslab import physics as sp
from sslab import ui
from sslab.params import config

P = st.session_state["P"]
D = Path(__file__).resolve().parents[1] / "sslab" / "data"
ui.page("Cell circuit (LTspice)", "The 55 × 55 mm test cell is four strips in series. Each strip is a photocurrent "
        "source in parallel with a diode, its shunt resistance and its capacitance. With even light the output is "
        "proportional to the light; with uneven light the bright strips forward-bias and the output bends.")
c1, c2 = st.columns([1.2, 1])
with c1:
    st.image(str(D / "team23_cell_circuit.png"), caption="Equivalent circuit used in the model and in the LTspice files.")
with c2:
    lk = st.radio("LED", sp.LED_ORDER, index=2, format_func=ui.LED_N.get, horizontal=True, key="c_led")
    rsh = st.select_slider("Shunt resistance per strip [kΩ]", [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0], 5.0, key="c_rsh")
    st.caption("LTspice run 1 uses 5 kΩ per strip. Your measured whole-cell value divided by the number of strips goes here.")
cfg = config(P)
cu = config(P)
cu.bench.led_row_along, cu.bench.diffuser, cu.bench.led_spacing_mm = "x", False, 10.0
i0, _, a = sp.strip_params(cfg.cell, cfg.bench.test_strips)
taus = np.linspace(0.5, 1.0, 21)
fig = go.Figure()
rows = []
for (name, c), col in zip((("this design", cfg), ("LEDs across the strips, no diffuser", cu)), (ui.MAIN, ui.ACC)):
    iph = sp.cell_signals(c)[lk]["iph_test"]
    v = sp.string_current(taus[:, None] * iph[None, :], cfg.r_load, i0, 1e3 * rsh, a) * cfg.r_load
    fig.add_trace(go.Scatter(x=taus, y=1e3 * v, name=name, line=dict(color=col, width=2.6)))
    fig.add_trace(go.Scatter(x=taus, y=1e3 * taus * v[-1], name=f"straight line, {name}", line=dict(color=col, dash="dash", width=1.3)))
    i6 = int(np.argmin(np.abs(taus - 0.6)))
    rows.append({"Light": name, "Strip photocurrents (µA)": ", ".join(f"{1e6 * x:.1f}" for x in iph),
                 "Weakest / brightest strip": float(iph.min() / iph.max()),
                 "Error at τ = 0.6": f"{100 * (v[i6] / (0.6 * v[-1]) - 1):+.1f} %"})
ui.style(fig, f"Cell output versus dust transmittance, {ui.LED_N[lk]}, R_L = {cfg.r_load:g} Ω", "Dust transmittance τ",
         "V across R_L (mV)", h=420)
ui.show(fig)
st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, use_container_width=True)
st.markdown("#### Checked in LTspice 24.1.7")
st.dataframe(pd.DataFrame([
    {"Run": "1 · linearity, IR LED, 5 kΩ per strip, 100 Ω", "Result": "even light on the straight line; uneven light +16 % at τ = 0.6, +22 % at τ = 0.5"},
    {"Run": "2 · green LED on at 1 ms, R_L = 5.6 Ω", "Result": "35.7 µV = 4.6 ADC codes, settles (99 %) in 11 µs"},
    {"Run": "2 · R_L = 22.7 Ω", "Result": "143.4 µV = 18.4 codes, 19 µs"},
    {"Run": "2 · R_L = 100 Ω", "Result": "608.6 µV = 77.9 codes, 61 µs"},
    {"Run": "Python model vs LTspice / ngspice", "Result": "within 0.12 % in six cases"}]), hide_index=True, use_container_width=True)
d1, d2 = st.columns(2)
for col, fn, lab in ((d1, "1_linearity_even_vs_uneven.cir", "Download LTspice run 1"),
                     (d2, "2_led_pulse_and_load.cir", "Download LTspice run 2")):
    col.download_button(lab, (D / "ltspice" / fn).read_bytes(), fn, "text/plain", key=f"dl_{fn}")
