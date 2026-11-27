"""Soiling Sensor Bench: a step-by-step digital twin of the Team-23 Milestone-4 prototype (ELCT903)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import branding, help_ui, registry, viz
from core import soiling_physics as sp
from core.soiling import DUST_NAMES, _DUST_KEY, _STRIPS, config_from_params
from core.sweeps import param_values

PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}
LEDC = {"blue": "#2a6fdb", "green": "#2e9e4f", "ir": "#a83232"}
LEDN = {"blue": "Blue 463 nm", "green": "Green 571 nm", "ir": "IR 939 nm"}


def show(fig):
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG, theme=None)


def style(fig, title="", x="", y="", h=380, legend=True):
    fig.update_layout(template=viz.TEMPLATE, height=h, paper_bgcolor=viz.SURFACE, plot_bgcolor=viz.SURFACE,
                      title=dict(text=title, x=0, font=dict(size=17, color=viz.INK)), showlegend=legend,
                      font=dict(family="Times New Roman, Times, serif", size=14, color=viz.INK2),
                      margin=dict(l=60, r=20, t=50 if title else 30, b=60),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(title_text=x, gridcolor=viz.GRID, zeroline=False)
    fig.update_yaxes(title_text=y, gridcolor=viz.GRID, zeroline=False)
    return fig


st.markdown(branding.header_html(
    "Soiling Sensor Bench (Team 23)",
    "A digital twin of the low-cost, DustIQ-class PV soiling sensor, built only from the parts bought for "
    "Milestone 4. Set it up like your real box, run the dust test before you do it, and see what to change."),
    unsafe_allow_html=True)

ss = st.session_state
KIT_R = {"1.0 ohm": 1.0, "4.7 ohm": 4.7, "5.6 ohm": 5.6, "6.8 ohm": 6.8, "22.7 ohm (4.7+5.6+5.6+6.8 in series)": 22.7,
         "100 ohm": 100.0, "1 kohm": 1000.0}

# ============================================================================
#  Sidebar: the bench as built
# ============================================================================
with st.sidebar:
    st.subheader("1 · Start from")
    preset = st.selectbox("Design", list(sp.PRESETS), index=2, key="sb_preset",
                          help="Four versions of the same box. 'M4 plan as written' is the plan from October; the others "
                               "are what this simulation recommends.")
    pr = sp.PRESETS[preset]
    rl_names = list(KIT_R)
    rl_default = min(rl_names, key=lambda k: abs(KIT_R[k] - pr["r_load"]))
    rm_default = min(rl_names, key=lambda k: abs(KIT_R[k] - (pr["r_load_mon"] or pr["r_load"])))

    st.subheader("2 · Geometry")
    led_y = st.slider("LED row position [mm]", 0.0, 52.0, float(pr["led_y_mm"]), 1.0, key=f"sb_ledy_{preset}",
                      help="0 = LEDs over the middle of the test cell. 26 = over its inner edge, next to the monitor cell. "
                           "52 = over the monitor.")
    lid_h = st.slider("LED height above the cells [mm]", 10.0, 30.0, 30.0, 1.0, key="sb_lid")
    led_row = st.radio("LED row runs", list(_STRIPS), index=list(_STRIPS.values()).index(pr["led_row_along"]),
                       key=f"sb_row_{preset}", help="Along y = the three LEDs in a line towards the monitor, 7 mm apart.")
    diffuser = st.toggle("Baking-paper diffuser 4 mm under the LEDs", pr["diffuser"], key=f"sb_diff_{preset}",
                         help="A household sheet of baking paper spreads the narrow LED beams evenly over the strips.")
    strips = st.radio("Strips of the 55 x 55 mm cell run", list(_STRIPS),
                      index=list(_STRIPS.values()).index(pr["strips_along"]), key=f"sb_strips_{preset}",
                      help="Look at the cell: the thin silver lines between the bands are the strip boundaries.")

    st.subheader("3 · Readout")
    r_load = st.selectbox("Load across the test cell", rl_names, index=rl_names.index(rl_default), key=f"sb_rl_{preset}")
    r_mon = st.selectbox("Load across the monitor cell", rl_names, index=rl_names.index(rm_default), key=f"sb_rm_{preset}")
    n_samples = st.select_slider("Samples per reading", [16, 32, 64, 128, 256, 512], 64, key="sb_n")
    dr = st.select_slider("ADS1115 data rate [SPS]", [str(d) for d in sp.ADS_DR], "860", key="sb_dr")

    with st.expander("4 · Your measurements (checklist)", expanded=False):
        st.caption("Leave the defaults until you have measured. Step numbers refer to the multimeter checklist.")
        mode = st.radio("LED power from", ["datasheet estimate", "my cell-current measurement (step 4)"], key="sb_pmode")
        meas = {}
        if mode.startswith("my"):
            st.caption("Cell current [mA] with the LED 30 mm above the centre of the 55 x 55 mm cell, meter on mA.")
            for lk, dflt in (("blue", 0.41), ("green", 0.034), ("ir", 0.72)):
                meas[lk] = st.number_input(f"{LEDN[lk]}: cell current [mA]", 0.0, 50.0, dflt, 0.001, format="%.3f",
                                           key=f"sb_meas_{lk}")
            pw = {}
        else:
            pw = {"blue": st.number_input("Blue LED power at 20 mA [mW]", 0.1, 60.0, 12.0, 0.5, key="sb_pb"),
                  "green": st.number_input("Green LED power at 20 mA [mW]", 0.01, 10.0, 0.5, 0.05, key="sb_pg"),
                  "ir": st.number_input("IR LED power at 20 mA [mW]", 0.1, 60.0, 8.0, 0.5, key="sb_pi")}
        rsh_k = st.number_input("Test cell dark resistance [kOhm] (step 2)", 0.05, 500.0, 2.0, 0.1, key="sb_rsh")
        rsh_mon_k = st.number_input("Monitor cell dark resistance [kOhm] (step 2)", 0.05, 500.0, 3.0, 0.1, key="sb_rshm")
        n_strips = st.number_input("Strips in the 55 x 55 mm cell (step 1)", 1, 8, 4, key="sb_ns")
        isc_t = st.number_input("Test cell Isc in sun [mA] (step 5)", 1.0, 1000.0, 200.0, 5.0, key="sb_isct")
        voc_t = st.number_input("Test cell Voc in sun [V] (step 5)", 0.3, 5.0, 2.2, 0.05, key="sb_voct")
        rail = st.number_input("USB 5 V rail noise [mV rms]", 0.5, 50.0, 5.0, 0.5, key="sb_rail")

P = dict(p_blue_mw=12.0, p_green_mw=0.5, p_ir_mw=8.0, lid_h=lid_h, led_y=led_y, strips=strips, n_strips=n_strips,
         led_row=led_row, diffuser="yes, 4 mm below the LEDs" if diffuser else "no",
         r_load=KIT_R[r_load], r_mon=KIT_R[r_mon], rsh_k=rsh_k, rsh_mon_k=rsh_mon_k, fsr="±0.256 V", dr=dr,
         n_samples=n_samples, rail_mv=rail, isc_test_ma=isc_t, voc_test_v=voc_t)
if pw:
    P.update(p_blue_mw=pw["blue"], p_green_mw=pw["green"], p_ir_mw=pw["ir"])
else:
    tmp = config_from_params(P)
    for lk, key in (("blue", "p_blue_mw"), ("green", "p_green_mw"), ("ir", "p_ir_mw")):
        P[key] = max(sp.led_power_from_measurement(tmp, lk, meas[lk]), 1e-4)
cfg = config_from_params(P)
ss["soil_P"] = dict(P)


@st.cache_data(show_spinner=False, max_entries=24)
def budget(Pt):
    return sp.signal_budget(config_from_params(dict(Pt)))


@st.cache_data(show_spinner=False, max_entries=24)
def errors_vs_loss(Pt, dust_key, estimator, Ls, T=25.0):
    c = config_from_params(dict(Pt))
    e, s, tr = sp.estimates_vs_loss(c, dust_key, np.array(Ls), estimator, T)
    return e, s, tr


Pt = tuple(sorted(P.items()))
bud = budget(Pt)

# ============================================================================
#  KPI row
# ============================================================================
codes_t = dict(zip(sp.LED_ORDER, bud["ADC codes (test)"]))
codes_m = dict(zip(sp.LED_ORDER, bud["ADC codes (monitor)"]))
weak = min(sp.LED_ORDER, key=lambda k: min(codes_t[k], codes_m[k]))
Lgrid = tuple(np.round(np.linspace(0.01, 0.30, 12), 4))
e3, s3, tr3 = errors_vs_loss(Pt, "elshorouk_1", "3-LED Angstrom fit", Lgrid)
ratio3 = float(np.max((np.abs(e3 - tr3) + 2 * s3) / sp.dustiq_limit(tr3)))
eb, sb_, trb = errors_vs_loss(Pt, "elshorouk_1", "Single blue", Lgrid)
ratiob = float(np.max((np.abs(eb - trb) + 2 * sb_) / sp.dustiq_limit(trb)))
K = [branding.kpi("Weakest channel", f"{min(codes_t[weak], codes_m[weak]):.0f}", "codes", f"{LEDN[weak]} (test or monitor)"),
     branding.kpi("Reading noise, green", f"{bud['Reading noise [% of signal]'][1]:.3g}", "%", "one test-cell reading"),
     branding.kpi("3-LED error / DustIQ line", f"{ratio3:.2f}", "", "El Shorouk dust, worst of 1-30 %; < 1 passes"),
     branding.kpi("1-LED (blue) error / line", f"{ratiob:.2f}", "", "same dust, factory dust slope"),
     branding.kpi("Parts cost", "990.65", "EGP", "Makers + FUT, before delivery")]
st.markdown(branding.kpi_grid(K), unsafe_allow_html=True)
for w in registry.get("soiling_system").warnings(P, 0, 30):
    st.warning(w, icon=":material/warning:")

tabs = st.tabs(["① Box & signals", "② Virtual M4 dust test", "③ 1 LED vs 3 LEDs", "④ Design sweeps",
                "⑤ Temperature", "⑥ Cleaning decision", "⑦ Wiring & firmware", "⑧ Circuit (LTspice)"])

# ============================================================================
#  TAB 1: box layout, light on the cells, signal budget
# ============================================================================
with tabs[0]:
    help_ui.how_to_read("the drawing is a top view of the black box: the 55 x 55 mm test cell (dust goes here), the "
                        "40 x 40 mm monitor cell (never dusted) and the three LEDs in the lid. The colour map shows "
                        "how the chosen LED's light falls on both cells.")
    c1, c2 = st.columns([3, 2])
    with c2:
        lk_map = st.radio("LED shown", sp.LED_ORDER, format_func=LEDN.get, horizontal=True, key="sb_mapled")
    maps, (Xt, Yt), (Xm, Ym) = sp.irradiance_maps(cfg.bench)
    Et, Em = maps[lk_map]
    zmax = float(max(Et.max(), Em.max()))
    fig = go.Figure()
    for X, Y, E in ((Xt, Yt, Et), (Xm, Ym, Em)):
        fig.add_trace(go.Heatmap(x=Y[:, 0] if False else Y[:, 0], y=X[0, :], z=E.T, zmin=0, zmax=zmax,
                                 colorscale="Inferno", showscale=False, hoverinfo="skip"))
    b = cfg.bench
    fig.add_shape(type="rect", x0=-36.75, x1=81.25, y0=-b.box_x_mm / 2, y1=b.box_x_mm / 2, line=dict(color=viz.INK, width=2))
    fig.add_shape(type="rect", x0=-27.5, x1=27.5, y0=-27.5, y1=27.5, line=dict(color="#d9a441", width=2))
    fig.add_shape(type="rect", x0=b.monitor_offset_mm - 20, x1=b.monitor_offset_mm + 20, y0=-20, y1=20,
                  line=dict(color="#9a9a9a", width=2))
    for i in range(1, b.test_strips):
        v = -27.5 + 55 * i / b.test_strips
        if b.strips_along == "y":
            fig.add_shape(type="line", x0=-27.5, x1=27.5, y0=v, y1=v, line=dict(color="#d9a441", width=1, dash="dot"))
        else:
            fig.add_shape(type="line", x0=v, x1=v, y0=-27.5, y1=27.5, line=dict(color="#d9a441", width=1, dash="dot"))
    for lk2, (x0, y0) in sp._led_positions(b).items():
        fig.add_trace(go.Scatter(x=[y0], y=[x0], mode="markers+text", text=[LEDN[lk2].split()[0]], textposition="top center",
                                 marker=dict(size=13, color=LEDC[lk2], line=dict(color="white", width=1.5)),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_annotation(x=0, y=-31, text="test cell 55 x 55 (dust)", showarrow=False, font=dict(size=12))
    if b.diffuser:
        fig.add_annotation(x=60, y=33, text="paper diffuser under the LEDs", showarrow=False, font=dict(size=11))
    fig.add_annotation(x=b.monitor_offset_mm, y=-24, text="monitor 40 x 40", showarrow=False, font=dict(size=12))
    style(fig, f"Top view, light of the {LEDN[lk_map]} LED", "along the long side of the box (mm)", "mm", h=330, legend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    with c1:
        show(fig)
    with c2:
        st.markdown("**What changed from the M4 plan, and why**")
        st.markdown(
            "- The monitor cell sits **beside** the test cell, never dusted. With the LEDs over the test-cell centre "
            "it gets almost no light (the green LED has a 30° beam), so the LED row moves to the **inner edge** "
            "(≈ 26 mm).\n"
            "- The 55 x 55 mm cell is **4 strips in series**. If one strip gets much less light, the bright strips "
            "drive it in reverse and the reading turns **nonlinear** (worse the better the cell's shunt resistance). "
            "So: LEDs in a row **along** the strips, 7 mm apart, and a **baking-paper diffuser** 4 mm under them.\n"
            "- A **100 Ω** load gives ~18x more signal than 5.6 Ω, which the weak green channel needs.")
    st.markdown("#### Signal budget (clean cell)")
    show_cols = ["LED", "LED current [mA]", "LED power [mW]", "Test cell signal [mV]", "ADC codes (test)",
                 "Monitor signal [mV]", "ADC codes (monitor)", "Reading noise [% of signal]", "Strip balance (min/max)"]
    st.dataframe(bud[show_cols].style.format(precision=3), hide_index=True, width="stretch")
    st.caption("1 ADS1115 code = 7.8 µV on the ±0.256 V range. A channel needs a few hundred codes on both cells "
               "for a 0.1 % reading. LED power is a placeholder until you enter your measurement in the sidebar.")

# ============================================================================
#  TAB 2: virtual M4 dust matrix
# ============================================================================
with tabs[1]:
    help_ui.how_to_read("this is test 2 of the M4 plan, done virtually: three dusts x five sprinkle levels. For each "
                        "level the firmware takes an LED reading (dark, LED on, 64 samples, ratio to the monitor, "
                        "temperature correction) and you take a sun reference with the lid off. The sensor passes "
                        "when its error stays inside DustIQ's line ±(1 % + 0.1 x loss).")
    a1, a2, a3, a4 = st.columns(4)
    dsel = a1.multiselect("Dusts", DUST_NAMES, [sp.dust_library()[k].name for k in sp.BENCH_DUSTS], key="sb_dusts")
    reps = a2.number_input("Repeats per level", 1, 10, 3, key="sb_reps")
    Tlo, Thi = a3.slider("Box temperature during the test [°C]", 10.0, 60.0, (25.0, 40.0), key="sb_Tr")
    cal = a4.selectbox("Single-LED factory calibration on", ["Library average (CDD-like)",
                                                              sp.dust_library()["sand_red"].name], key="sb_cal",
                       help="DustIQ is factory-calibrated on an average desert dust. The M4 plan calibrates the "
                            "single-LED estimate on the desert sand and applies it to the other two dusts.")
    seed = st.number_input("Random seed", 0, 9999, 1, key="sb_seed")

    @st.cache_data(show_spinner="Running the virtual dust test ...", max_entries=12)
    def run_matrix(Pt, dkeys, reps, Tr, cal_key, seed):
        return sp.bench_test_matrix(config_from_params(dict(Pt)), list(dkeys), None, Tr, seed=seed, repeats=reps,
                                    cal_dust=cal_key)

    cal_key = "cdd_avg" if cal.startswith("Library") else "sand_red"
    df = run_matrix(Pt, tuple(_DUST_KEY[n] for n in dsel), int(reps), (Tlo, Thi), cal_key, int(seed)) if dsel else None
    if df is not None and len(df):
        ests = st.multiselect("Estimators to compare", sp.ESTIMATORS, ["3-LED Angstrom fit", "Single blue"], key="sb_ests")
        fig = go.Figure()
        xs = np.linspace(0, max(df["sun_reference_loss_pct"].max() * 1.1, 5), 50)
        lim = 100 * sp.dustiq_limit(xs / 100)
        fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[lim, -lim[::-1]], fill="toself", mode="lines",
                                 line=dict(width=0), fillcolor="rgba(120,120,120,0.18)", name="DustIQ accuracy line"))
        syms = ["circle", "square", "diamond", "triangle-up", "x"]
        cols = [viz.BLUE, viz.ORANGE, viz.AQUA, "#d9a441", "#555"]
        for i, e in enumerate(ests):
            for j, (dname, g) in enumerate(df.groupby("dust", sort=False)):
                fig.add_trace(go.Scatter(x=g["sun_reference_loss_pct"], y=g[f"{e} error vs ref [pp]"], mode="markers",
                                         marker=dict(symbol=syms[j % 5], color=cols[i % 5], size=9, opacity=0.85),
                                         name=f"{e} · {dname.split(' (')[0].split(' -')[0]}"))
        style(fig, "Error of the sensor against the sun reference", "Sun-reference soiling loss (%)",
              "Sensor - reference (% points)", h=520)
        show(fig)
        summ = []
        for e in sp.ESTIMATORS:
            for dname, g in df.groupby("dust", sort=False):
                summ.append({"Estimator": e, "Dust": dname, "Pass rate": f"{100 * g[f'{e} pass'].mean():.0f} %",
                             "Mean |error| [pp]": g[f"{e} error vs ref [pp]"].abs().mean(),
                             "Worst |error| [pp]": g[f"{e} error vs ref [pp]"].abs().max()})
        st.dataframe(pd.DataFrame(summ).style.format(precision=2), hide_index=True, width="stretch")
        st.download_button("Download the virtual test log (CSV)", df.to_csv(index=False).encode(),
                           "virtual_M4_dust_matrix.csv", "text/csv")
        st.caption("Same columns as the real M4 log will have, so the measured test can be compared row by row.")

# ============================================================================
#  TAB 3: dust library
# ============================================================================
with tabs[2]:
    help_ui.how_to_read("each bar is the worst error over 1-30 % soiling for one dust. Single-LED sensors (like "
                        "DustIQ) use one factory 'dust slope'; they are right for the dust they were calibrated on "
                        "and wrong for others. The three-LED fit measures the dust colour every night.")
    b1, b2 = st.columns([1, 3])
    noise_on = b1.toggle("Include reading noise (2σ)", True, key="sb_noise")
    ests = b1.multiselect("Estimators", sp.ESTIMATORS, ["3-LED Angstrom fit", "2-LED linear (blue+IR)", "Single blue",
                                                        "Single green", "Single IR"], key="sb_ests3")
    rows = []
    for dk, d in sp.dust_library().items():
        for e in ests:
            ee, ss_, tt = errors_vs_loss(Pt, dk, e, Lgrid)
            err = np.abs(ee - tt) + (2 * ss_ if noise_on else 0)
            rows.append({"dust": d.name, "estimator": e, "worst_pp": float(err.max()),
                         "ratio": float(np.max(err / (100 * sp.dustiq_limit(tt)) * 100))})
    dl = pd.DataFrame(rows)
    fig = go.Figure()
    for i, e in enumerate(ests):
        g = dl[dl.estimator == e]
        fig.add_trace(go.Bar(y=g["dust"], x=g["ratio"], orientation="h", name=e,
                             marker_color=[viz.BLUE, viz.ORANGE, viz.AQUA, "#d9a441", "#8a6d3b"][i % 5]))
    fig.add_vline(x=1.0, line=dict(color=viz.RED, dash="dash"))
    style(fig, "Worst error relative to the DustIQ line (1 = on the line)", "error / (1 % + 0.1 x loss)", "", h=620)
    fig.update_layout(barmode="group")
    with b2:
        show(fig)
    st.caption("Smestad 2020 site fits (8-week glass coupons from 7 sites) and three Mie dusts for the bench test. "
               "The library average plays the role of DustIQ's 'Common Desert Dust'.")

# ============================================================================
#  TAB 4: design sweeps
# ============================================================================
with tabs[3]:
    help_ui.how_to_read("pick one design value and watch the worst error on Egyptian dust (relative to the DustIQ "
                        "line), the weakest ADC signal and the temperature drift. Everything else stays as set in the "
                        "sidebar.")
    SW = {"Load resistor, test cell [ohm]": ("r_load", np.geomspace(1, 1000, 15), True),
          "Load resistor, monitor cell [ohm]": ("r_mon", np.geomspace(1, 1000, 15), True),
          "LED row position [mm]": ("led_y", np.linspace(0, 52, 14), False),
          "Samples per reading": ("n_samples", np.array([8, 16, 32, 64, 128, 256, 512, 1024]), True),
          "Green LED power [mW]": ("p_green_mw", np.geomspace(0.02, 5, 12), True),
          "Test-cell shunt resistance [kOhm]": ("rsh_k", np.geomspace(0.2, 100, 12), True),
          "LED height [mm]": ("lid_h", np.linspace(10, 30, 9), False),
          "ADS1115 data rate [SPS]": ("dr", np.array(sp.ADS_DR), True)}
    c1, c2 = st.columns([1, 3])
    sname = c1.radio("Sweep", list(SW), key="sb_sweep")
    est_s = c1.selectbox("Estimator", sp.ESTIMATORS, key="sb_sweep_est")
    dust_s = c1.selectbox("Dust", DUST_NAMES, DUST_NAMES.index(sp.dust_library()["elshorouk_1"].name), key="sb_sweep_dust")

    @st.cache_data(show_spinner="Sweeping ...", max_entries=16)
    def sweep(Pt, key, vals, est, dk):
        out = []
        for v in vals:
            q = dict(Pt)
            q[key] = str(int(v)) if key == "dr" else (int(v) if key == "n_samples" else float(v))
            c = config_from_params(q)
            e, s, tr = sp.estimates_vs_loss(c, dk, np.array(Lgrid), est)
            b = sp.signal_budget(c)
            tc = sp.temp_coefficients(c)
            out.append({"value": float(v), "ratio": float(np.max((np.abs(e - tr) + 2 * s) / sp.dustiq_limit(tr))),
                        "noise_pp": float(100 * np.mean(s)),
                        "weakest_codes": float(min(b["ADC codes (test)"].min(), b["ADC codes (monitor)"].min())),
                        "drift_pct_per_10K": float(1000 * max(abs(x) for x in tc.values()))})
        return pd.DataFrame(out)

    key, vals, logx = SW[sname]
    sw = sweep(Pt, key, tuple(vals), est_s, _DUST_KEY[dust_s])
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Worst error / DustIQ line", "Weakest channel (ADC codes)",
                                                        "Channel drift before correction (%/10 K)"))
    for i, (col, c) in enumerate((("ratio", viz.BLUE), ("weakest_codes", viz.ORANGE), ("drift_pct_per_10K", viz.AQUA))):
        fig.add_trace(go.Scatter(x=sw["value"], y=sw[col], mode="lines+markers", line=dict(color=c, width=2.2),
                                 showlegend=False), row=1, col=i + 1)
        fig.update_xaxes(type="log" if logx else None, title_text=sname, row=1, col=i + 1)
    fig.add_hline(y=1.0, line=dict(color=viz.RED, dash="dash"), row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    style(fig, "", "", "", h=380, legend=False)
    with c2:
        show(fig)
    st.dataframe(sw.rename(columns={"value": sname, "ratio": "worst error / DustIQ line", "noise_pp": "noise 1σ [pp]",
                                    "weakest_codes": "weakest channel [codes]",
                                    "drift_pct_per_10K": "drift before correction [%/10 K]"}).style.format(precision=3),
                 hide_index=True, width="stretch")

# ============================================================================
#  TAB 5: temperature
# ============================================================================
with tabs[4]:
    help_ui.how_to_read("the LEDs lose 0.3-0.6 % of their light per kelvin and the cell's shunt resistance falls with "
                        "temperature. The monitor cell divides out most of it; the DS18B20 correction (coefficient "
                        "from bench test 4) removes the rest.")
    Ts = np.linspace(10, 60, 26)

    @st.cache_data(show_spinner=False, max_entries=12)
    def tempcurves(Pt):
        c = config_from_params(dict(Pt))
        base = sp.channel_signals_vs_loss(c, None, [0.0], 25.0)
        rows = []
        for T in Ts:
            s = sp.channel_signals_vs_loss(c, None, [0.0], T)
            for lk in sp.LED_ORDER:
                rows.append({"T": T, "led": lk, "raw": 100 * (s[lk][0][0] / base[lk][0][0] - 1),
                             "ratio": 100 * ((s[lk][0][0] / s[lk][1]) / (base[lk][0][0] / base[lk][1]) - 1)})
        return pd.DataFrame(rows)
    tcv = tempcurves(Pt)
    coeffs = sp.temp_coefficients(cfg)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Test cell alone", "Test / monitor ratio"))
    for lk in sp.LED_ORDER:
        g = tcv[tcv.led == lk]
        fig.add_trace(go.Scatter(x=g["T"], y=g["raw"], name=LEDN[lk], line=dict(color=LEDC[lk], width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=g["T"], y=g["ratio"], name=LEDN[lk], showlegend=False,
                                 line=dict(color=LEDC[lk], width=2.2)), row=1, col=2)
    style(fig, "", "", "", h=360)
    fig.update_xaxes(title_text="Temperature (°C)")
    fig.update_yaxes(title_text="Change from 25 °C (%)", row=1, col=1)
    show(fig)
    t1, t2 = st.columns(2)
    dT = t1.slider("Night temperature minus baseline temperature [K]", -20.0, 30.0, 15.0, key="sb_dT")
    cerr = t2.slider("Error of the learned coefficient [%]", 0, 50, 10, key="sb_cerr")
    rows = []
    for e in ["3-LED Angstrom fit", "Single blue"]:
        ee, s0, tt = errors_vs_loss(Pt, "elshorouk_1", e, (0.15,), 25.0 + dT)
        taus = sp.effective_led_tau(cfg, "elshorouk_1", 0.15, 25.0 + dT)
        tc = sp.corrected_taus(taus, 25.0 + dT, cfg, coeffs, cerr / 100)
        corr = sp.estimate_loss(tc, e, sp.led_centroids(cfg))
        rows.append({"Estimator": e, "Error, no correction [pp]": 100 * (ee[0] - tt[0]),
                     "Error after DS18B20 correction [pp]": 100 * (corr - tt[0]),
                     "DustIQ limit [pp]": 100 * float(sp.dustiq_limit(tt[0]))})
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")
    st.caption("El Shorouk dust at 15 % loss. Coefficients learned per channel: " +
               ", ".join(f"{LEDN[k]} {1e2 * v:+.3f} %/K" for k, v in coeffs.items()))

# ============================================================================
#  TAB 6: cleaning decision
# ============================================================================
with tabs[5]:
    help_ui.how_to_read("a 60-day virtual field run. Dust builds up every day, with random dust storms. Three plants "
                        "decide when to clean: every 3 days (Abu Qurqas practice), when this sensor says the lost "
                        "energy is worth one cleaning (Ilse 2019 rule), or with perfect knowledge (oracle).")
    f1, f2, f3, f4 = st.columns(4)
    rate = f1.number_input("Soiling rate [% per day]", 0.05, 3.0, 0.30, 0.05, key="sb_rate")
    stp = f2.number_input("Dust-storm chance per day", 0.0, 0.5, 0.05, 0.01, key="sb_stp")
    ccost = f3.number_input("Cost of one cleaning [EGP]", 100.0, 50000.0, 3000.0, 100.0, key="sb_cc")
    fixed = f4.number_input("Fixed schedule: every N days", 1, 14, 3, key="sb_fix")
    g1, g2, g3, g4 = st.columns(4)
    mw = g1.number_input("Plant size [MW]", 0.01, 500.0, 5.6, 0.1, key="sb_mw")
    yld = g2.number_input("Yield [kWh/kWp/day]", 2.0, 8.0, 5.5, 0.1, key="sb_yld")
    tariff = g3.number_input("Tariff [EGP/kWh]", 0.1, 10.0, 1.45, 0.05, key="sb_tar")
    est_f = g4.selectbox("Sensor estimator", sp.ESTIMATORS, key="sb_fest")

    @st.cache_data(show_spinner="Running 60 days ...", max_entries=12)
    def field(Pt, rate, stp, ccost, fixed, mw, yld, tariff, est):
        return sp.field_run(config_from_params(dict(Pt)), rate_pct_day=rate, storm_p=stp, clean_cost=ccost,
                            fixed_interval=fixed, plant_mw=mw, yield_kwh_kwp=yld, tariff=tariff, estimator=est)
    fr = field(Pt, rate, stp, ccost, int(fixed), mw, yld, tariff, est_f)
    fig = go.Figure()
    names = {"fixed": f"every {fixed} days", "sensor": "sensor-triggered", "oracle": "oracle"}
    for (k, (d, s)), c in zip(fr.items(), (viz.AQUA, viz.BLUE, viz.ORANGE)):
        fig.add_trace(go.Scatter(x=d["day"], y=d["true_loss_pct"], name=f"true loss, {names[k]}",
                                 line=dict(color=c, width=2, dash="dot" if k == "oracle" else None)))
    d = fr["sensor"][0]
    fig.add_trace(go.Scatter(x=d["day"], y=d["sensor_loss_pct"], mode="markers", name="sensor reading",
                             marker=dict(color=viz.BLUE, size=5)))
    st_days = d[d.storm]["day"]
    for x in st_days:
        fig.add_vline(x=x, line=dict(color="#d9a441", width=1, dash="dash"))
    style(fig, "Soiling loss over 60 days (dashed yellow = dust storm)", "Day", "Soiling loss (%)", h=380)
    show(fig)
    st.dataframe(pd.DataFrame([{"Policy": names[k], "Cleanings": s["cleanings"], "Cleaning cost [EGP]": s["cleaning_EGP"],
                                "Lost energy [EGP]": s["energy_loss_EGP"], "Total [EGP]": s["total_EGP"]}
                               for k, (d, s) in fr.items()]).style.format(precision=0, thousands=","),
                 hide_index=True, width="stretch")
    sv = fr["fixed"][1]["total_EGP"] - fr["sensor"][1]["total_EGP"]
    st.success(f"Over 60 days the sensor-triggered plant spends {sv:,.0f} EGP less than the fixed schedule "
               f"({100 * sv / fr['fixed'][1]['total_EGP']:.0f} %). Sensor parts: 990.65 EGP.")
    st.caption("Illustrative: soiling rate, storm statistics and cleaning cost are adjustable assumptions; tariff and "
               "plant size default to the Abu Qurqas plant (El Morshedy & Elbanhawy 2026).")

# ============================================================================
#  TAB 7: wiring and firmware
# ============================================================================
with tabs[6]:
    st.markdown("#### Wiring (all parts from the Makers + FUT orders)")
    st.markdown(branding.html_table([
        {"From": "ESP32 3V3 / GND", "To": "ADS1115 VDD / GND, DS18B20 VDD / GND", "Note": "ADS1115 at 3.3 V: inputs must stay below 3.6 V"},
        {"From": "ESP32 GPIO21 / GPIO22", "To": "ADS1115 SDA / SCL", "Note": "module has its own I²C pull-ups; ADDR to GND (0x48)"},
        {"From": "ESP32 GPIO4", "To": "DS18B20 DQ + 4.7 kΩ to 3V3", "Note": "taped to the back of the test cell"},
        {"From": "ESP32 GPIO25 / 26 / 27", "To": "1 kΩ → 2N2222 base (blue / green / IR)", "Note": "emitters to GND"},
        {"From": "ESP32 VIN (5 V USB)", "To": "82 / 130 / 180 Ω → LED anode; LED cathode → 2N2222 collector", "Note": "≈20 mA each"},
        {"From": "Test cell + / −", "To": f"ADS1115 A0 / A1, load {P['r_load']:g} Ω across A0-A1, A1 to GND", "Note": "sun mode: plug 1.0 Ω in parallel"},
        {"From": "Monitor cell + / −", "To": f"ADS1115 A2 / A3, load {P['r_mon']:g} Ω across A2-A3, A3 to GND", "Note": "sun mode: plug 1.0 Ω in parallel"},
    ]), unsafe_allow_html=True)
    st.markdown("#### One measurement cycle (what the firmware does every 15 min at night)")
    t_conv = 1.0 / int(dr) * 1.1
    n = int(n_samples)
    st.markdown(
        f"1. Wi-Fi off (its current bursts disturb the 5 V rail).\n"
        f"2. For each LED: read **{n} dark samples** from A0-A1 and A2-A3, switch the LED on, wait 5 ms, read "
        f"**{n} samples** from each, switch it off. ≈ {4 * n * t_conv:.2f} s per LED at {dr} SPS.\n"
        "3. Net signal = mean(on) − mean(dark); ratio = test / monitor.\n"
        "4. Transmittance τ = ratio / clean-baseline ratio (stored after each cleaning), corrected with the DS18B20 "
        "reading and the coefficient from bench test 4.\n"
        "5. Fit τ(λ) = exp(−β λ^−α) + γ through the three LEDs (Levenberg-Marquardt, 3 parameters).\n"
        "6. Soiling ratio SR = ∫E·SR_Si·τ dλ / ∫E·SR_Si dλ (AM1.5 table in flash); loss = 1 − SR.\n"
        "7. Wi-Fi on, publish SR, loss, temperature and the clean/wait flag.")
    st.caption("The Arduino sketch that does exactly these steps is in the project zip (firmware/soiling_sensor_esp32.ino).")

# ============================================================================
#  TAB 8: circuit level - the series-strip cell, checked in LTspice
# ============================================================================
with tabs[7]:
    help_ui.how_to_read("the 55 x 55 mm test cell is four strips in series. Each strip is a photocurrent source in "
                        "parallel with a diode, its shunt (leakage) resistance and its capacitance; the load "
                        "resistor turns the current into the voltage the ADS1115 reads. The curves below are solved "
                        "live for your sidebar settings; the table shows what LTspice gave for the same circuit.")
    from pathlib import Path as _P
    _root = _P(__file__).resolve().parents[1]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.image(str(_root / "assets" / "team23_cell_circuit.png"),
                 caption="Equivalent circuit of the test cell and its load (the circuit in the two LTspice files).")
    with c2:
        st.markdown("**Why the circuit matters**")
        st.markdown(
            "- With **even** light, the cell current is proportional to the light, so the reading is proportional "
            "to the dust transmittance τ.\n"
            "- With **uneven** light, the bright strips forward-bias and push current through the dim strip's diode "
            "and shunt. The output then bends away from the straight line: a **nonlinearity** that no ratio can "
            "cancel.\n"
            "- A **good** cell (high shunt resistance) makes this worse, so the even-light layout is needed even "
            "if your measured Rsh is high.")
        lk_c = st.radio("LED channel", sp.LED_ORDER, index=2, format_func=LEDN.get, horizontal=True, key="sb_circ_led")
        rsh_c = st.select_slider("Shunt resistance per strip [kOhm]", [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0],
                                 5.0, key="sb_circ_rsh",
                                 help="Run 1 in LTspice uses 5 kOhm per strip (a 20 kOhm cell). Your measured "
                                      "whole-cell value divided by the number of strips goes here.")

    @st.cache_data(show_spinner=False, max_entries=24)
    def circuit_linearity(Pt, lk, rsh_strip):
        c = config_from_params(dict(Pt))
        cu = config_from_params(dict(Pt))
        cu.bench.led_row_along, cu.bench.diffuser, cu.bench.led_spacing_mm = "x", False, 10.0
        i0, _, a = sp.strip_params(c.cell, c.bench.test_strips)
        taus = np.linspace(0.5, 1.0, 21)
        out = {}
        for name, cc in (("even (your layout)", c), ("uneven (LEDs across strips, no diffuser)", cu)):
            iph = sp.cell_signals(cc)[lk]["iph_test"]
            v = sp.string_current(taus[:, None] * iph[None, :], c.r_load, i0, rsh_strip, a) * c.r_load
            out[name] = (iph, v)
        return taus, out

    taus, lin = circuit_linearity(Pt, lk_c, 1e3 * rsh_c)
    fig = go.Figure()
    for (name, (iph, v)), col in zip(lin.items(), (viz.BLUE, viz.ORANGE)):
        fig.add_trace(go.Scatter(x=taus, y=1e3 * v, name=f"{name}", line=dict(color=col, width=2.6)))
        fig.add_trace(go.Scatter(x=taus, y=1e3 * taus * v[-1], name=f"ideal straight line, {name.split(' ')[0]}",
                                 line=dict(color=col, width=1.4, dash="dash")))
    style(fig, f"Linearity of the series-strip cell, {LEDN[lk_c]} LED, R_L = {cfg.r_load:g} Ω",
          "Dust transmittance τ (1 = clean)", "V(out) across R_L (mV)", h=420)
    show(fig)
    rows = []
    for name, (iph, v) in lin.items():
        i6 = int(np.argmin(np.abs(taus - 0.6)))
        rows.append({"Light": name, "Strip photocurrents (µA)": ", ".join(f"{1e6 * x:.1f}" for x in iph),
                     "Weakest / brightest strip": float(iph.min() / iph.max()),
                     "Reading at τ = 0.6, error vs straight line": f"{100 * (v[i6] / (0.6 * v[-1]) - 1):+.1f} %"})
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")

    st.markdown("#### Checked in LTspice 24.1.7 (Team 23, 28 Nov 2026)")
    st.markdown(branding.html_table([
        {"Run": "1 · linearity (IR LED, 5 kΩ per strip, 100 Ω)", "Result": "even light on the straight line; uneven light +16 % at τ = 0.6, +22 % at τ = 0.5"},
        {"Run": "2 · green LED switched on at 1 ms, R_L = 5.6 Ω", "Result": "35.7 µV = 4.6 ADS1115 codes, settles (99 %) in 11 µs"},
        {"Run": "2 · R_L = 22.7 Ω (kit monitor load)", "Result": "143.4 µV = 18.4 codes, 19 µs"},
        {"Run": "2 · R_L = 100 Ω (chosen)", "Result": "608.6 µV = 77.9 codes, 61 µs (firmware waits 5 ms)"},
        {"Run": "Python model vs LTspice / ngspice", "Result": "agree within 0.12 % in six cases, LED light to full sun"},
    ]), unsafe_allow_html=True)
    st.markdown("**Run it yourself:** download a netlist, open it in LTspice with *File → Open* (file type "
                "*Netlists*), press *Run*, then right-click the plot → *Add Traces*. Run 1: add V(outU), V(idealU), "
                "V(outE), V(idealE). Run 2: add V(out), and read the *.meas* results with *View → SPICE Error Log*.")
    d1, d2 = st.columns(2)
    for col, fn, lab in ((d1, "1_linearity_even_vs_uneven.cir", "Download run 1 (linearity)"),
                         (d2, "2_led_pulse_and_load.cir", "Download run 2 (LED pulse, 3 loads)")):
        col.download_button(lab, (_root / "data" / "ltspice" / fn).read_bytes(), fn, "text/plain", key=f"dl_{fn}")
