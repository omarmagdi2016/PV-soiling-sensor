"""Look of the app: colours, plot style, sidebar with the design parameters, number cards."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from .params import GROUPS, PARAMS, PRESETS, defaults, fmt

INK = "#1d2a24"
MUTED = "#5f6b65"
GRID = "#e4e8e3"
ACC = "#d9822b"        # sun
MAIN = "#1f6f5c"       # deep green
SAND = "#c9a66b"
LED_C = {"blue": "#2a64c8", "green": "#2e9e4f", "ir": "#8e3bd6"}
LED_N = {"blue": "Blue 463 nm", "green": "Green 571 nm", "ir": "IR 939 nm"}
SEQ = [MAIN, ACC, "#2a64c8", "#8e3bd6", "#7d7d7d", SAND]
PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}

CSS = """
<style>
html, body, [class*="css"] { font-family: "Inter", system-ui, sans-serif; }
h1, h2, h3 { letter-spacing: -0.01em; }
.ssl-title { font-size: 2.0rem; font-weight: 700; color: #1d2a24; margin: 0 0 .2rem 0; line-height: 1.15; }
.ssl-sub { color: #5f6b65; margin: 0 0 1rem 0; max-width: 72ch; }
.ssl-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(10.5rem, 1fr)); gap: .6rem; margin: .4rem 0 1rem; }
.ssl-card { border: 1px solid #dfe5df; border-radius: 10px; padding: .6rem .8rem; background: #fbfcfa; }
.ssl-card .l { font-size: .78rem; color: #5f6b65; }
.ssl-card .v { font-size: 1.45rem; font-weight: 700; color: #1d2a24; line-height: 1.2; }
.ssl-card .u { font-size: .8rem; color: #5f6b65; margin-left: .2rem; }
.ssl-card.good { border-left: 4px solid #2e9e4f; }
.ssl-card.bad { border-left: 4px solid #c0392b; }
section[data-testid="stSidebar"] { background: #f3f6f2; }
</style>
"""


def page(title, sub=""):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<p class="ssl-title">{html.escape(title)}</p>' +
                (f'<p class="ssl-sub">{html.escape(sub)}</p>' if sub else ""), unsafe_allow_html=True)


def cards(items):
    """items: (label, value, unit, state) with state in {'', 'good', 'bad'}."""
    h = "".join(f'<div class="ssl-card {s}"><div class="l">{html.escape(l)}</div><div class="v">{html.escape(v)}'
                f'<span class="u">{html.escape(u)}</span></div></div>' for l, v, u, s in items)
    st.markdown(f'<div class="ssl-cards">{h}</div>', unsafe_allow_html=True)


def style(fig, title="", x="", y="", h=380, legend=True):
    fig.update_layout(template="plotly_white", height=h, title=dict(text=title, x=0, font=dict(size=16, color=INK)),
                      font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK), showlegend=legend,
                      margin=dict(l=60, r=20, t=48 if title else 24, b=60),
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(title_text=x, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text=y, gridcolor=GRID, zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)


def sidebar():
    """Design parameters, shared by every page. Returns the parameter dict."""
    ss = st.session_state
    for k, v in defaults().items():
        ss.setdefault(f"p_{k}", v)
    with st.sidebar:
        st.markdown("### Design parameters")
        pr = st.selectbox("Start from a design", list(PRESETS), key="preset_pick")
        if st.button("Load this design", use_container_width=True):
            d = defaults()
            d.update(PRESETS[pr])
            for k, v in d.items():
                ss[f"p_{k}"] = v
            st.rerun()
        for g in GROUPS:
            with st.expander(g, expanded=g in ("Operating conditions", "Readout")):
                for p in [q for q in PARAMS if q.group == g]:
                    lab = f"{p.label}" + (f" [{p.unit}]" if p.unit else "")
                    k = f"p_{p.key}"
                    if p.choices:
                        st.selectbox(lab, list(p.choices), key=k, help=p.help)
                    elif p.integer:
                        st.number_input(lab, int(p.lo), int(p.hi), step=1, key=k, help=p.help)
                    else:
                        st.number_input(lab, float(p.lo), float(p.hi), key=k, help=p.help,
                                        step=float(p.lo if p.log else (p.hi - p.lo) / 100), format="%.3g")
        st.caption("Values marked as estimates in the help (LED powers, shunt resistances) should be replaced by "
                   "bench measurements.")
    return {p.key: ss[f"p_{p.key}"] for p in PARAMS}


def param_table(P, keys=None):
    rows = []
    for p in PARAMS:
        if keys and p.key not in keys:
            continue
        rows.append({"Parameter": p.label, "Value": fmt(p, P[p.key]), "Unit": p.unit})
    return rows
