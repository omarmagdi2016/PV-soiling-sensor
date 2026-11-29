import streamlit as st

from sslab import ui
from sslab.metrics import evaluate_P

P = st.session_state["P"]
ui.page("Soiling Sensor Lab",
        "Simulation of a low-cost optical sensor that measures how much dust on a PV module reduces its output. "
        "Change the design in the sidebar; every page updates.")

st.markdown("""
<svg viewBox="0 0 1000 170" width="100%" style="max-width:1000px" role="img" aria-label="Sensor block diagram">
 <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#1d2a24"/></marker></defs>
 <g font-family="Inter, sans-serif" font-size="14" fill="#1d2a24">
  <rect x="5" y="40" width="150" height="80" rx="10" fill="#e8f1ec" stroke="#1f6f5c"/>
  <circle cx="45" cy="66" r="8" fill="#2a64c8"/><circle cx="80" cy="66" r="8" fill="#2e9e4f"/><circle cx="115" cy="66" r="8" fill="#8e3bd6"/>
  <text x="80" y="100" text-anchor="middle">3 LEDs</text><text x="80" y="116" text-anchor="middle" font-size="12" fill="#5f6b65">463 / 571 / 939 nm</text>
  <rect x="200" y="40" width="160" height="80" rx="10" fill="#f4ead8" stroke="#c9a66b"/>
  <text x="280" y="76" text-anchor="middle">dust on the cover</text><text x="280" y="96" text-anchor="middle" font-size="12" fill="#5f6b65">transmittance τ(λ)</text>
  <rect x="405" y="40" width="160" height="80" rx="10" fill="#e3e9f4" stroke="#2a64c8"/>
  <text x="485" y="70" text-anchor="middle">Si cells</text><text x="485" y="90" text-anchor="middle" font-size="12" fill="#5f6b65">test 55×55 mm</text><text x="485" y="106" text-anchor="middle" font-size="12" fill="#5f6b65">monitor 40×40 mm</text>
  <rect x="610" y="40" width="150" height="80" rx="10" fill="#efe7f6" stroke="#8e3bd6"/>
  <text x="685" y="76" text-anchor="middle">load R + ADS1115</text><text x="685" y="96" text-anchor="middle" font-size="12" fill="#5f6b65">16-bit, 860 SPS</text>
  <rect x="805" y="40" width="190" height="80" rx="10" fill="#1f6f5c"/>
  <text x="900" y="72" text-anchor="middle" fill="#fff">ESP32 firmware</text><text x="900" y="94" text-anchor="middle" font-size="12" fill="#dcefe7">Ångström fit → soiling ratio</text>
  <line x1="155" y1="80" x2="196" y2="80" stroke="#1d2a24" stroke-width="2" marker-end="url(#a)"/>
  <line x1="360" y1="80" x2="401" y2="80" stroke="#1d2a24" stroke-width="2" marker-end="url(#a)"/>
  <line x1="565" y1="80" x2="606" y2="80" stroke="#1d2a24" stroke-width="2" marker-end="url(#a)"/>
  <line x1="760" y1="80" x2="801" y2="80" stroke="#1d2a24" stroke-width="2" marker-end="url(#a)"/>
  <text x="5" y="20" font-size="13" fill="#5f6b65">Every block is modelled from the parts bought for the prototype (990.65 EGP).</text>
  <text x="5" y="155" font-size="13" fill="#5f6b65">Target: the accuracy of the Kipp &amp; Zonen DustIQ, ±(1 % + 0.1 × soiling loss).</text>
 </g></svg>
""", unsafe_allow_html=True)

r = evaluate_P(P)
ui.cards([
    ("Worst error / DustIQ limit", f"{r['accuracy_ratio']:.2f}", "", "good" if r["accuracy_ratio"] < 1 else "bad"),
    ("Soiling-loss noise (1σ)", f"{r['noise_pp']:.3f}", "pp", ""),
    ("Detection limit", f"{r['lod_pct']:.2f}", "% loss", ""),
    ("Weakest signal", f"{r['weakest_codes']:.0f}", "codes", "bad" if r["weakest_codes"] < 30 else ""),
    ("Measurement time", f"{r['cycle_s']:.2f}", "s", ""),
])
st.caption(f"Current design · dust: {P['dust']} · estimator: {P['estimator']}")

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### How to use it")
    st.markdown(
        "1. Pick a starting design in the sidebar (**Load this design**), then change any parameter.\n"
        "2. **Design & performance** shows the light on the cells, the signals and the accuracy for that design.\n"
        "3. **Virtual calibration** runs a noisy calibration experiment and reports sensitivity, standard deviation, "
        "detection limit and the calibration equation.\n"
        "4. **Parameter sweeps** varies one or two parameters over a range you choose and ranks which parameters "
        "matter most.\n"
        "5. The other pages compare against a single-LED sensor, check temperature and the cell circuit, and run "
        "the M4 bench test and a cleaning-cost study.")
with c2:
    st.markdown("#### Project")
    st.markdown(
        "**A Low-Cost, Multi-Wavelength Optical Soiling Sensor for PV Cleaning Decisions in Egypt**  \n"
        "ELCT903 Sensing Technology Design Project, GUC, Team 23:\n\n"
        "| Name | ID |\n|---|---|\n| Omar Magdi | 58-23874 |\n| Peter Emad | 58-8101 |\n"
        "| Mahmoud Elkomy | 58-19451 |\n| Abdallah Tamer | 58-6299 |")
