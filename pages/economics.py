import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sslab import physics as sp
from sslab import ui
from sslab.params import DUST_KEY, config

P = st.session_state["P"]
ui.page("Cleaning decision", "Sixty days of dust on a PV plant, with random dust storms. Three plants decide when to clean: "
        "every N days (the Abu Qurqas practice), when this sensor says the lost energy is worth one cleaning "
        "(Ilse et al. 2019), or with perfect knowledge.")
c = st.columns(4)
rate = c[0].number_input("Soiling rate [% per day]", 0.05, 3.0, 0.30, 0.05, key="e_r")
stp = c[1].number_input("Dust-storm chance per day", 0.0, 0.5, 0.05, 0.01, key="e_s")
cost = c[2].number_input("Cost of one cleaning [EGP]", 100.0, 50000.0, 3000.0, 100.0, key="e_c")
fixed = c[3].number_input("Fixed schedule: every N days", 1, 14, 3, key="e_f")
c = st.columns(3)
mw = c[0].number_input("Plant size [MW]", 0.01, 500.0, 5.6, 0.1, key="e_mw")
yld = c[1].number_input("Yield [kWh/kWp/day]", 2.0, 8.0, 5.5, 0.1, key="e_y")
tar = c[2].number_input("Tariff [EGP/kWh]", 0.1, 10.0, 1.45, 0.05, key="e_t")


@st.cache_data(show_spinner="Running 60 days ...", max_entries=12)
def run(Pt, *a):
    P = dict(Pt)
    rate, stp, cost, fixed, mw, yld, tar = a
    return sp.field_run(config(P), DUST_KEY[P["dust"]], rate_pct_day=rate, storm_p=stp, clean_cost=cost,
                        fixed_interval=int(fixed), plant_mw=mw, yield_kwh_kwp=yld, tariff=tar, estimator=P["estimator"])


fr = run(tuple(sorted(P.items())), rate, stp, cost, fixed, mw, yld, tar)
names = {"fixed": f"every {fixed} days", "sensor": "sensor-triggered", "oracle": "perfect knowledge"}
fig = go.Figure()
for (k, (d, s)), col in zip(fr.items(), ("#9aa7a0", ui.MAIN, ui.INK)):
    fig.add_trace(go.Scatter(x=d["day"], y=d["true_loss_pct"], name=names[k], line=dict(color=col, width=2,
                                                                                         dash="dot" if k == "oracle" else None)))
d = fr["sensor"][0]
fig.add_trace(go.Scatter(x=d["day"], y=d["sensor_loss_pct"], mode="markers", name="sensor reading",
                         marker=dict(color=ui.MAIN, size=5)))
for x in d[d.storm]["day"]:
    fig.add_vline(x=x, line=dict(color=ui.ACC, width=1, dash="dash"))
ui.style(fig, "Soiling loss over 60 days (dashed orange = dust storm)", "Day", "Soiling loss (%)", h=400)
ui.show(fig)
t = pd.DataFrame([{"Policy": names[k], "Cleanings": s["cleanings"], "Cleaning cost (EGP)": s["cleaning_EGP"],
                   "Lost energy (EGP)": s["energy_loss_EGP"], "Total (EGP)": s["total_EGP"]} for k, (d, s) in fr.items()])
st.dataframe(t.style.format(precision=0, thousands=","), hide_index=True, use_container_width=True)
sv = fr["fixed"][1]["total_EGP"] - fr["sensor"][1]["total_EGP"]
st.markdown(f"Over 60 days the sensor-triggered plant spends **{sv:,.0f} EGP** less than the fixed schedule. "
            "Soiling rate, storms and cleaning cost are assumptions you can change; tariff and plant size default to "
            "the Abu Qurqas plant (El Morshedy & Elbanhawy 2026).")
