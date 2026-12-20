"""Shared Streamlit helpers for the v2 pages. Data comes from the folder in MV2_DATA (default: ./data)."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from .model import Equation, prepare, drop_bad, contrasts, EFFECTS
from .verdict import myth_verdict, DELTA, CLAIMED

DATA = Path(os.environ.get("MV2_DATA", "data"))
OLD = json.load(open(Path(__file__).with_name("old_findings.json")))
COLOURS = {"Supported": "#2e7d32", "Inconclusive": "#8d6e00", "Busted: no meaningful effect": "#b23b3b", "Busted: opposite direction": "#b23b3b"}
HYP = {
    "H1": dict(title="H1: League adaptation", variable="L", claim="Moving to a different league hurts a player's chance of succeeding.",
               new="Effect of a league change on P(success), holding age, prior output, minutes, club and position fixed.",
               why="The old page asked whether a move looked good or bad. This one asks how much a league change shifts the chance of success after the other factors are held fixed."),
    "H2": dict(title="H2: Workload", variable="W_cong", claim="Heavier workload lowers the chance of succeeding at the next club.",
               new="Effect of last season's schedule congestion (appearances of 45+ minutes within 3 days of the previous match) on P(success).",
               why="Catapult data exists for only 5 of the 517 moves, so the equation uses match-schedule load from StatsBomb. Catapult stays in the separate injury study."),
    "H3": dict(title="H3: Age", variable="age", claim="Success chances fall once a player is past the physical peak.",
               new="Effect of age 31 against age 25 on P(success), with a curved age term.",
               why="The old page found a peak by clustering. This one estimates the cost of age directly in the same equation as everything else."),
    "H4": dict(title="H4: Squad diversity", variable="D", claim="A more nationally diverse squad helps newcomers succeed.",
               new="Effect of the destination club's previous-season Blau diversity (90th vs 10th percentile) on P(success).",
               why="The old page tested diversity against team points. This one tests it where it is meant to act: on the newcomer's own outcome."),
}


@st.cache_data
def results():
    return json.load(open(DATA / "results_v2.json"))


@st.cache_data
def moves():
    return pd.read_parquet(DATA / "moves_v2.parquet")


@st.cache_resource
def equation():
    mv = prepare(moves())
    dm = drop_bad(mv)
    return Equation(dm).fit(dm), dm


def pts(x):
    return f"{x * 100:+.1f}"


def verdict_badge(v):
    st.markdown(f"<span style='background:{COLOURS.get(v, '#555')};color:white;padding:4px 12px;border-radius:12px;font-weight:600'>{v}</span>",
                unsafe_allow_html=True)


def effect_chart(rec, delta):
    import plotly.graph_objects as go
    f = go.Figure()
    f.add_vrect(x0=-delta * 100, x1=delta * 100, fillcolor="grey", opacity=.15, line_width=0, annotation_text="no meaningful effect")
    f.add_trace(go.Scatter(x=[rec["low"] * 100, rec["high"] * 100], y=[0, 0], mode="lines", line=dict(width=6)))
    f.add_trace(go.Scatter(x=[rec["effect"] * 100], y=[0], mode="markers", marker=dict(size=14, symbol="diamond")))
    f.add_vline(x=0, line_dash="dot")
    f.update_layout(height=170, showlegend=False, margin=dict(l=10, r=10, t=30, b=30),
                    xaxis_title="Effect on chance of success (percentage points)", yaxis=dict(visible=False))
    st.plotly_chart(f, use_container_width=True)


def whatif_curve(h, subset):
    """Predicted P(success) as the hypothesis variable moves, other columns left as observed in `subset`."""
    eq, dm = equation()
    col = HYP[h]["variable"]
    if col == "L":
        grid = [0, 1]
    elif col == "age":
        grid = list(np.arange(20, 37, 1.0))
    else:
        lo, hi = dm[col].quantile([.02, .98])
        grid = list(np.linspace(lo, hi, 15))
    ys = []
    for g in grid:
        d = subset.copy()
        d[col] = g
        ys.append(eq.p(d).mean())
    return grid, ys


def _new_body(h):
    spec = HYP[h]
    res = results()
    rec = res["effects"][h]
    st.markdown(f"**Myth tested:** {spec['claim']}")
    delta = st.slider("Smallest effect that matters (points)", 1.0, 10.0, DELTA * 100, 0.5, key=f"d_{h}") / 100
    sign = st.radio("Direction the myth claims", ["Harmful (-)", "Helpful (+)"], index=0 if CLAIMED[h] < 0 else 1, key=f"s_{h}", horizontal=True)
    s = -1 if sign.startswith("Harm") else 1
    v = myth_verdict(rec["low"], rec["high"], delta, s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Effect on P(success)", f"{pts(rec['effect'])} pts")
    c2.metric("95% interval", f"{pts(rec['low'])} to {pts(rec['high'])}")
    c3.metric("Moves analysed", res["n_moves"])
    verdict_badge(v)
    effect_chart(rec, delta)
    st.markdown(f"**What was measured.** {spec['new']}")
    st.markdown(f"**Why this method.** {spec['why']}")
    st.subheader("What-if curve")
    eq, dm = equation()
    pos = st.multiselect("Positions", sorted(dm.grp.unique()), default=sorted(dm.grp.unique()), key=f"p_{h}")
    sub = dm[dm.grp.isin(pos)] if pos else dm
    grid, ys = whatif_curve(h, sub)
    import plotly.graph_objects as go
    if spec["variable"] == "L":
        f = go.Figure(go.Bar(x=["Stayed in league", "Changed league"], y=[y * 100 for y in ys]))
    else:
        f = go.Figure(go.Scatter(x=grid, y=[y * 100 for y in ys], mode="lines+markers"))
        f.update_layout(xaxis_title={"age": "Age at the move", "W_cong": "Congested appearances last season", "D": "Destination squad diversity (Blau)"}[spec["variable"]])
    f.update_layout(yaxis_title="Average predicted P(success), %", height=320, margin=dict(l=10, r=10, t=20, b=30))
    st.plotly_chart(f, use_container_width=True)
    st.caption("A model-based average for the selected moves, not a forecast for one player. Wide intervals mean the curve is not firmly established.")
    return v


def side_by_side(h, v2_verdict):
    from . import legacy_ui
    o, n = OLD[h], results()["effects"][h]
    live = legacy_ui.v1_summary()[h]
    rows = [("Dissertation text (as reported)", o["finding"]), ("Previous method, rerun live on your data", live["v1"])]
    if live["v1c"]:
        rows.append(("Previous method on corrected Catapult data", live["v1c"]))
    rows.append(("v2: one equation", f"{pts(n['effect'])} points [{pts(n['low'])}, {pts(n['high'])}]"))
    rows.append(("v2 verdict", v2_verdict))
    st.table(pd.DataFrame(rows, columns=["", h]).set_index(""))
    if o["check"]:
        st.warning(o["check"])
    st.caption("The methods answer different questions, so compare conclusions rather than numbers. v1 used a different outcome for each hypothesis; v2 uses one.")


def hypothesis_page(h, legacy_fn):
    spec = HYP[h]
    st.title(spec["title"])
    t1, t2, t3 = st.tabs(["New method (v2)", "Previous method (v1, live)", "Side by side"])
    with t1:
        v = _new_body(h)
    with t2:
        legacy_fn()
    with t3:
        side_by_side(h, v)
