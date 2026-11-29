"""Soiling Sensor Lab - Team 23, ELCT903 (GUC).

Simulation app for a low-cost, three-wavelength optical PV soiling sensor. Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Soiling Sensor Lab", page_icon="☀️", layout="wide")

from sslab import ui  # noqa: E402

st.session_state["P"] = ui.sidebar()

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("pages/design.py", title="Design & performance", icon=":material/tune:"),
    st.Page("pages/calibration.py", title="Virtual calibration", icon=":material/straighten:"),
    st.Page("pages/sweeps.py", title="Parameter sweeps", icon=":material/stacked_line_chart:"),
    st.Page("pages/dust.py", title="1 LED vs 3 LEDs", icon=":material/grain:"),
    st.Page("pages/temperature.py", title="Temperature", icon=":material/thermostat:"),
    st.Page("pages/circuit.py", title="Cell circuit (LTspice)", icon=":material/electrical_services:"),
    st.Page("pages/bench_test.py", title="Virtual M4 dust test", icon=":material/science:"),
    st.Page("pages/economics.py", title="Cleaning decision", icon=":material/payments:"),
    st.Page("pages/theory.py", title="Model & equations", icon=":material/menu_book:"),
]
st.navigation(pages).run()
with st.sidebar:
    st.caption("Soiling Sensor Lab · Team 23, ELCT903, GUC · "
               "[source](https://github.com/omarmagdi2016/PV-soiling-sensor)")
