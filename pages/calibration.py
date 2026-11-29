import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from sslab import calib, ui

P = st.session_state["P"]
ui.page("Virtual calibration", "A calibration experiment run through the full measurement chain: dust levels from clean "
        "to the chosen maximum, several repeats each, ADC quantisation, LED and supply noise, temperature jitter and "
        "the DS18B20 correction. The statistics are the ones a real calibration would report.")

c = st.columns(5)
out_names = {"sensor": "Soiling loss reported by the sensor (%)", "blue": "Blue channel voltage (mV)",
             "green": "Green channel voltage (mV)", "ir": "IR channel voltage (mV)"}
output = c[0].selectbox("Output", list(out_names), format_func=out_names.get, key="c_out")
n_levels = c[1].number_input("Calibration levels", 5, 21, 11, key="c_lv")
repeats = c[2].number_input("Repeats per level", 3, 50, 10, key="c_rep")
temp_sd = c[3].number_input("Temperature jitter σ [K]", 0.0, 10.0, 1.0, 0.5, key="c_t")
order = c[4].selectbox("Fit order", [1, 2], key="c_ord")


@st.cache_data(show_spinner="Running the calibration ...", max_entries=16)
def run(Pt, output, n_levels, repeats, temp_sd):
    return calib.run(dict(Pt), int(n_levels), int(repeats), float(temp_sd), output)


df = run(tuple(sorted(P.items())), output, n_levels, repeats, temp_sd)
a = calib.analyse(df, order)
unit = "%" if output == "sensor" else "mV"
ui.cards([
    ("Sensitivity", f"{a['sensitivity']:.4g}", f"{unit} per % loss", ""),
    ("Pooled standard deviation", f"{a['sd_pooled']:.3g}", unit, ""),
    ("Detection limit (3σ/S)", f"{a['lod']:.3g}", "% loss", ""),
    ("Quantification limit (10σ/S)", f"{a['loq']:.3g}", "% loss", ""),
    ("R²", f"{a['r2']:.5f}", "", ""),
    ("Nonlinearity", f"{a['nonlinearity_pct_fs']:.2f}", "% FS", ""),
    ("Repeatability (2σ)", f"{a['repeatability_pct_fs']:.2f}", "% FS", ""),
])
if not np.isfinite(a["sensitivity"]):
    st.error("This design gives no usable signal (the monitor cell receives almost no LED light), so no calibration "
             "can be fitted. Load another design.")
    st.stop()
st.caption("LOD and LOQ here use the scatter of the clean (0 %) readings in this run, including the "
           "temperature jitter, so they differ slightly from the detection limit on the Design page, which uses "
           "the model's noise figure at 25 °C.")
st.markdown(f"**Calibration equation:** `{calib.equation(a['coef'], 'y', 'L')}`  (y in {unit}, L = true loss in %)")

fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38],
                    subplot_titles=("Calibration curve (mean ± 1 SD per level)", "Residuals from the fit"))
tab = a["table"]
fig.add_trace(go.Scatter(x=df["true_loss_pct"], y=df["y"], mode="markers", marker=dict(size=4, color="#9aa7a0"),
                         name="single readings"), 1, 1)
fig.add_trace(go.Scatter(x=tab["true_loss_pct"], y=tab["mean"], error_y=dict(array=tab["sd"]), mode="markers",
                         marker=dict(size=8, color=ui.MAIN), name="mean ± SD"), 1, 1)
xs = np.linspace(tab["true_loss_pct"].min(), tab["true_loss_pct"].max(), 100)
fig.add_trace(go.Scatter(x=xs, y=np.polyval(a["coef"], xs), mode="lines", line=dict(color=ui.ACC, width=2),
                         name="fit"), 1, 1)
fig.add_trace(go.Scatter(x=df["true_loss_pct"], y=a["residuals"], mode="markers", marker=dict(size=5, color=ui.MAIN),
                         showlegend=False), 1, 2)
fig.add_hline(y=0, line=dict(color=ui.MUTED, dash="dot"), row=1, col=2)
ui.style(fig, "", "", "", h=420)
fig.update_xaxes(title_text="True soiling loss (%)")
fig.update_yaxes(title_text=out_names[output], row=1, col=1)
fig.update_yaxes(title_text=f"residual ({unit})", row=1, col=2)
ui.show(fig)

t2 = tab.rename(columns={"true_loss_pct": "True loss (%)", "mean": f"Mean ({unit})", "sd": f"SD ({unit})", "n": "n"})
st.dataframe(t2.style.format(precision=4), hide_index=True, use_container_width=True)
st.download_button("Download the readings (CSV)", df.to_csv(index=False).encode(), "virtual_calibration.csv", "text/csv")
