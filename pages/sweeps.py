import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sslab import ui
from sslab.metrics import METRICS, evaluate, key_of
from sslab.params import NUMERIC, P_BY_KEY

P = st.session_state["P"]
ui.page("Parameter sweeps", "Vary one or two design parameters over a range you choose and see how the sensor's "
        "performance follows. Everything not swept stays as set in the sidebar.")

SWEEPABLE = {p.key: p for p in NUMERIC}
LABEL = {k: f"{p.label} [{p.unit}]" if p.unit else p.label for k, p in SWEEPABLE.items()}
MLAB = {k: f"{v[0]}" + (f" [{v[1]}]" if v[1] else "") for k, v in METRICS.items()}


def values(key, lo, hi, n):
    p = SWEEPABLE[key]
    if p.choices:
        return [v for v in p.choices if lo <= v <= hi]
    v = np.geomspace(lo, hi, n) if (p.log and lo > 0) else np.linspace(lo, hi, n)
    return [int(round(x)) for x in v] if p.integer else [float(x) for x in v]


def at(key, v):
    q = dict(P)
    q[key] = v
    return q


def metric_of(q, m):
    return evaluate(key_of(q))[m]


def range_inputs(prefix, key):
    p = SWEEPABLE[key]
    lo0 = min(p.choices) if p.choices else p.lo
    hi0 = max(p.choices) if p.choices else p.hi
    c1, c2 = st.columns(2)
    lo = c1.number_input("From", value=float(lo0), key=f"{prefix}_lo_{key}", format="%.4g")
    hi = c2.number_input("To", value=float(hi0), key=f"{prefix}_hi_{key}", format="%.4g")
    return min(lo, hi), max(lo, hi)


tab1, tab2, tab3 = st.tabs(["One parameter", "Two parameters (map)", "Which parameter matters most"])

with tab1:
    a, b = st.columns([1, 2.4])
    with a:
        key = st.selectbox("Parameter to sweep", list(SWEEPABLE), format_func=LABEL.get,
                           index=list(SWEEPABLE).index("r_load"), key="s1_key")
        lo, hi = range_inputs("s1", key)
        n = st.slider("Points", 5, 30, 15, key="s1_n")
        ms = st.multiselect("Show", list(METRICS), ["accuracy_ratio", "noise_pp", "weakest_codes", "drift_pct_K"],
                            format_func=MLAB.get, key="s1_m")
        st.caption(f"Current value: {P[key]}. " + (SWEEPABLE[key].help or ""))
    vals = values(key, lo, hi, n)
    with b:
        if not ms or not vals:
            st.info("Choose at least one quantity and a valid range.")
        else:
            with st.spinner("Sweeping ..."):
                rows = [{"x": v, **{m: metric_of(at(key, v), m) for m in ms}} for v in vals]
            df = pd.DataFrame(rows)
            cols = 2 if len(ms) > 1 else 1
            nrow = int(np.ceil(len(ms) / cols))
            fig = make_subplots(rows=nrow, cols=cols, subplot_titles=[MLAB[m] for m in ms], vertical_spacing=0.16)
            p = SWEEPABLE[key]
            for i, m in enumerate(ms):
                rr, cc = i // cols + 1, i % cols + 1
                fig.add_trace(go.Scatter(x=df["x"], y=df[m], mode="lines+markers", line=dict(color=ui.SEQ[i % 6], width=2.5),
                                         showlegend=False), rr, cc)
                fig.add_vline(x=float(P[key]), line=dict(color=ui.ACC, dash="dash"), row=rr, col=cc)
                if m == "accuracy_ratio":
                    fig.add_hline(y=1, line=dict(color="#c0392b", dash="dot"), row=rr, col=cc)
                if (p.log or p.choices) and min(vals) > 0:
                    fig.update_xaxes(type="log", row=rr, col=cc)
                if m in ("weakest_codes", "accuracy_ratio", "noise_pp", "lod_pct") and df[m].min() > 0:
                    fig.update_yaxes(type="log", row=rr, col=cc)
            ui.style(fig, "", "", "", h=300 * nrow + 40, legend=False)
            fig.update_xaxes(title_text=LABEL[key])
            ui.show(fig)
            st.caption("Dashed orange line: the current design. Dotted red line: the DustIQ accuracy limit (ratio 1).")
            st.dataframe(df.rename(columns={"x": LABEL[key], **MLAB}).style.format(precision=4), hide_index=True,
                         use_container_width=True)
            st.download_button("Download this sweep (CSV)", df.to_csv(index=False).encode(), f"sweep_{key}.csv", "text/csv")

with tab2:
    a, b = st.columns([1, 2.4])
    numeric_keys = [k for k, p in SWEEPABLE.items() if not p.choices]
    with a:
        kx = st.selectbox("X parameter", numeric_keys, format_func=LABEL.get, index=numeric_keys.index("r_load"), key="s2_x")
        xlo, xhi = range_inputs("s2x", kx)
        ky = st.selectbox("Y parameter", numeric_keys, format_func=LABEL.get, index=numeric_keys.index("p_green_mw"), key="s2_y")
        ylo, yhi = range_inputs("s2y", ky)
        m2 = st.selectbox("Quantity", list(METRICS), format_func=MLAB.get, key="s2_m")
        g = st.slider("Grid points per axis", 5, 14, 9, key="s2_g")
    with b:
        if kx == ky:
            st.info("Choose two different parameters.")
        else:
            xs, ys = values(kx, xlo, xhi, g), values(ky, ylo, yhi, g)
            with st.spinner(f"Evaluating {len(xs) * len(ys)} designs ..."):
                Z = np.array([[metric_of({**at(kx, x), ky: y}, m2) for x in xs] for y in ys])
            logz = bool(Z.min() > 0 and Z.max() / Z.min() > 30)
            fig = go.Figure(go.Heatmap(x=xs, y=ys, z=np.log10(Z) if logz else Z, colorscale="Viridis_r" if METRICS[m2][2] else "Viridis",
                                       colorbar=dict(title=("log10 " if logz else "") + METRICS[m2][1])))
            if m2 == "accuracy_ratio":
                fig.add_trace(go.Contour(x=xs, y=ys, z=Z, contours=dict(start=1, end=1, size=1, coloring="none"),
                                         line=dict(color="white", width=3), showscale=False, name="DustIQ limit"))
            fig.add_trace(go.Scatter(x=[P[kx]], y=[P[ky]], mode="markers", marker=dict(symbol="x", size=14, color=ui.ACC),
                                     name="current design"))
            ui.style(fig, MLAB[m2], LABEL[kx], LABEL[ky], h=480)
            if SWEEPABLE[kx].log:
                fig.update_xaxes(type="log")
            if SWEEPABLE[ky].log:
                fig.update_yaxes(type="log")
            ui.show(fig)
            if m2 == "accuracy_ratio":
                st.caption("White line: worst error equals the DustIQ limit. Designs on the low side of it pass.")

with tab3:
    a, b = st.columns([1, 2.4])
    with a:
        me = st.selectbox("Quantity", list(METRICS), format_func=MLAB.get, index=list(METRICS).index("noise_pp"), key="s3_m")
        st.caption("Elasticity = % change of the quantity for a 1 % change of the parameter, around the current "
                   "design (each parameter is moved by ±10 %). A bar of −1 means the quantity falls in proportion.")
    keys = [k for k, p in SWEEPABLE.items() if not p.choices and not p.integer]
    with b:
        with st.spinner("Computing elasticities ..."):
            base = metric_of(P, me)
            rows = []
            for k in keys:
                v0 = float(P[k])
                if v0 <= 0:
                    continue
                up, dn = v0 * 1.1, v0 / 1.1
                yu, yd = metric_of(at(k, up), me), metric_of(at(k, dn), me)
                el = (np.log(abs(yu) + 1e-15) - np.log(abs(yd) + 1e-15)) / (np.log(up) - np.log(dn))
                rows.append({"parameter": LABEL[k], "elasticity": float(el)})
        df = pd.DataFrame(rows).sort_values("elasticity", key=np.abs)
        fig = go.Figure(go.Bar(y=df["parameter"], x=df["elasticity"], orientation="h",
                               marker_color=[ui.MAIN if v < 0 else ui.ACC for v in df["elasticity"]]))
        ui.style(fig, f"What controls: {MLAB[me]} (current value {base:.4g})", "elasticity", "", h=520, legend=False)
        ui.show(fig)
        st.caption("Green bars: increasing the parameter lowers the quantity. Orange bars: it raises it.")
