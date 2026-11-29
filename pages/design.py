import numpy as np
import plotly.graph_objects as go
import streamlit as st

from sslab import physics as sp
from sslab import ui
from sslab.metrics import evaluate_P, warnings
from sslab.params import DUST_KEY, config

P = st.session_state["P"]
ui.page("Design & performance", "The sensor as set in the sidebar: where the LED light lands, how large each signal is, "
        "and how accurately the firmware reports the soiling loss.")
cfg = config(P)
r = evaluate_P(P)
ui.cards([
    ("Worst error / DustIQ limit", f"{r['accuracy_ratio']:.2f}", "", "good" if r["accuracy_ratio"] < 1 else "bad"),
    ("Largest bias", f"{r['bias_pp']:.3f}", "pp", ""),
    ("Soiling-loss noise (1σ)", f"{r['noise_pp']:.3f}", "pp", ""),
    ("Detection limit", f"{r['lod_pct']:.2f}", "% loss", ""),
    ("Weakest signal", f"{r['weakest_codes']:.0f}", "codes", "bad" if r["weakest_codes"] < 30 else ""),
    ("Drift before correction", f"{r['drift_pct_K']:.3f}", "%/K", ""),
])
for w in warnings(P):
    st.warning(w)

c1, c2 = st.columns([1.15, 1])
with c1:
    lk = st.radio("LED shown", sp.LED_ORDER, format_func=ui.LED_N.get, horizontal=True, key="d_led")
    maps, (Xt, Yt), (Xm, Ym) = sp.irradiance_maps(cfg.bench)
    Et, Em = maps[lk]
    zmax = float(max(Et.max(), Em.max()))
    fig = go.Figure()
    for Xg, Yg, Eg in ((Xt, Yt, Et), (Xm, Ym, Em)):
        fig.add_trace(go.Heatmap(x=Yg[:, 0], y=Xg[0, :], z=Eg.T * 1e3, zmin=0, zmax=zmax * 1e3, colorscale="Inferno",
                                 colorbar=dict(title="mW/mm²<br>per W", thickness=12), hoverinfo="skip"))
    b = cfg.bench
    fig.add_shape(type="rect", x0=-36.75, x1=81.25, y0=-b.box_x_mm / 2, y1=b.box_x_mm / 2, line=dict(color=ui.INK, width=2))
    fig.add_shape(type="rect", x0=-27.5, x1=27.5, y0=-27.5, y1=27.5, line=dict(color=ui.SAND, width=2))
    fig.add_shape(type="rect", x0=b.monitor_offset_mm - 20, x1=b.monitor_offset_mm + 20, y0=-20, y1=20,
                  line=dict(color="#9a9a9a", width=2))
    for i in range(1, b.test_strips):
        v = -27.5 + 55 * i / b.test_strips
        if b.strips_along == "y":
            fig.add_shape(type="line", x0=-27.5, x1=27.5, y0=v, y1=v, line=dict(color=ui.SAND, width=1, dash="dot"))
        else:
            fig.add_shape(type="line", x0=v, x1=v, y0=-27.5, y1=27.5, line=dict(color=ui.SAND, width=1, dash="dot"))
    for k2, (x0, y0) in sp._led_positions(b).items():
        fig.add_trace(go.Scatter(x=[y0], y=[x0], mode="markers", marker=dict(size=12, color=ui.LED_C[k2],
                      line=dict(color="white", width=1.5)), name=ui.LED_N[k2], hoverinfo="name"))
    ui.style(fig, f"Light of the {ui.LED_N[lk]} LED on the cells (top view)", "along the box (mm)", "across (mm)", h=340)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    ui.show(fig)
    st.caption("Left square: 55 × 55 mm test cell (dust goes here), dotted lines = its series strips. "
               "Right square: 40 × 40 mm monitor cell. Dots: LED positions in the lid.")
with c2:
    bud = r["_budget"]
    st.markdown("#### Signals with a clean cell")
    t = bud[["LED", "Test cell signal [mV]", "ADC codes (test)", "ADC codes (monitor)", "Reading noise [% of signal]",
             "Strip balance (min/max)"]].copy()
    t["LED"] = [ui.LED_N[k] for k in sp.LED_ORDER]
    st.dataframe(t.style.format({"Test cell signal [mV]": "{:.2f}", "ADC codes (test)": "{:.0f}", "ADC codes (monitor)": "{:.0f}"}, precision=3), hide_index=True, use_container_width=True)
    st.markdown("#### Channel sensitivity")
    ui.cards([(ui.LED_N[k], f"{r['sens_' + k]:.3f}", "mV per % loss", "") for k in sp.LED_ORDER])
    st.caption("Drop of the net test-cell voltage per percentage point of soiling loss, for the selected dust.")

c3, c4 = st.columns(2)
with c3:
    tr, e, s, lim = r["_curve"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[tr, tr[::-1]], y=np.r_[lim, -lim[::-1]], fill="toself", mode="lines",
                             line=dict(width=0), fillcolor="rgba(120,120,120,0.18)", name="DustIQ limit ±(1 % + 0.1·L)"))
    fig.add_trace(go.Scatter(x=tr, y=e - tr, mode="lines+markers", line=dict(color=ui.MAIN, width=2.5),
                             name=f"{P['estimator']}: bias"))
    fig.add_trace(go.Scatter(x=np.r_[tr, tr[::-1]], y=np.r_[e - tr + 2 * s, (e - tr - 2 * s)[::-1]], fill="toself",
                             mode="lines", line=dict(width=0), fillcolor="rgba(31,111,92,0.18)", name="± 2σ noise"))
    if P["estimator"] != "Single blue":
        c = config(P)
        eb, sb, trb = sp.estimates_vs_loss(c, DUST_KEY[P["dust"]], tr / 100, "Single blue")
        fig.add_trace(go.Scatter(x=100 * trb, y=100 * (eb - trb), mode="lines", line=dict(color="#2a64c8", dash="dash"),
                                 name="single blue LED (DustIQ-style), for comparison"))
    ui.style(fig, "Sensor error against the DustIQ limit", "True soiling loss (%)", "Reported − true (pp)", h=400)
    ui.show(fig)
with c4:
    L = np.linspace(0, float(P["loss_max"]) / 100, 25)
    sig = sp.channel_signals_vs_loss(cfg, DUST_KEY[P["dust"]], L)
    fig = go.Figure()
    for k in sp.LED_ORDER:
        fig.add_trace(go.Scatter(x=100 * L, y=1e3 * sig[k][0], name=ui.LED_N[k], line=dict(color=ui.LED_C[k], width=2.5)))
    ui.style(fig, "Net test-cell voltage per LED", "Soiling loss (%)", "V across load (mV)", h=400)
    fig.update_yaxes(type="log")
    ui.show(fig)

with st.expander("All parameter values of this design"):
    st.dataframe(ui.param_table(P), hide_index=True, use_container_width=True)
