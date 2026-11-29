import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sslab import physics as sp
from sslab import ui
from sslab.params import DUST_KEY, DUST_NAMES, config

P = st.session_state["P"]
ui.page("Virtual M4 dust test", "The bench test planned for the prototype, run in the model first: dusts × five sprinkle "
        "levels. Each level gets an LED reading (dark, LED on, samples, ratio to the monitor, temperature correction) and "
        "a sun reference with the lid off and the 1.0 Ω shunts plugged in. Pass = error within the DustIQ limit.")
c = st.columns(4)
dsel = c[0].multiselect("Dusts", DUST_NAMES, [sp.dust_library()[k].name for k in sp.BENCH_DUSTS], key="b_d")
reps = c[1].number_input("Repeats per level", 1, 10, 3, key="b_r")
Tlo, Thi = c[2].slider("Box temperature [°C]", 10.0, 60.0, (25.0, 40.0), key="b_T")
cal = c[3].selectbox("Single-LED factor calibrated on", ["Desert sand (as in the M4 plan)", "Library average"], key="b_c")


@st.cache_data(show_spinner="Running the dust test ...", max_entries=12)
def run(Pt, dkeys, reps, Tr, cal_key):
    return sp.bench_test_matrix(config(dict(Pt)), list(dkeys), None, Tr, seed=1, repeats=reps, cal_dust=cal_key)


if dsel:
    df = run(tuple(sorted(P.items())), tuple(DUST_KEY[n] for n in dsel), int(reps), (Tlo, Thi),
             "sand_red" if cal.startswith("Desert") else "cdd_avg")
    ests = st.multiselect("Estimators", sp.ESTIMATORS, ["3-LED Angstrom fit", "Single blue"], key="b_e")
    fig = go.Figure()
    xs = np.linspace(0, max(df["sun_reference_loss_pct"].max() * 1.1, 5), 50)
    lim = 100 * sp.dustiq_limit(xs / 100)
    fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[lim, -lim[::-1]], fill="toself", mode="lines",
                             line=dict(width=0), fillcolor="rgba(120,120,120,0.18)", name="DustIQ limit"))
    syms = ["circle", "square", "diamond", "triangle-up", "x"]
    for i, e in enumerate(ests):
        for j, (dn, g) in enumerate(df.groupby("dust", sort=False)):
            fig.add_trace(go.Scatter(x=g["sun_reference_loss_pct"], y=g[f"{e} error vs ref [pp]"], mode="markers",
                                     marker=dict(symbol=syms[j % 5], color=ui.SEQ[i % 6], size=9),
                                     name=f"{e} · {dn.split(' (')[0].split(' -')[0]}"))
    ui.style(fig, "Sensor minus sun reference", "Sun-reference soiling loss (%)", "Error (pp)", h=480)
    ui.show(fig)
    summ = []
    for e in sp.ESTIMATORS:
        for dn, g in df.groupby("dust", sort=False):
            summ.append({"Estimator": e, "Dust": dn, "Pass rate": f"{100 * g[f'{e} pass'].mean():.0f} %",
                         "Worst |error| (pp)": g[f"{e} error vs ref [pp]"].abs().max()})
    st.dataframe(pd.DataFrame(summ).style.format(precision=2), hide_index=True, use_container_width=True)
    st.download_button("Download the virtual test log (CSV)", df.to_csv(index=False).encode(), "virtual_M4_test.csv", "text/csv")
