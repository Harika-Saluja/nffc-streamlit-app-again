"""Per-player panels: the v1 signing score next to the v2 move probabilities."""
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from . import legacy as lg
from . import data as dt
from .ui import moves, equation, prepare


def v1_score(pid, version="original"):
    r = dt.raw()
    _, s = dt.h3_run(version)
    load, _ = dt.loads()[version]
    return lg.v1_signing_score(pid, dt.ps_v1(), r["lineups"], r["matches"], s, load)


def v2_rows(pid):
    eq, dm = equation()
    d = dm[dm.player_id == pid]
    if d.empty:
        return d
    pr, pq, ps_ = eq.parts(d)
    d = d.assign(p_play=pr, p_good=pq, p_success=ps_)
    return d[["season", "A", "B", "Aleague", "Bleague", "share", "R", "Q", "p_play", "p_good", "p_success"]]


def panel(pid, name, version="original", key=""):
    a, b = st.columns(2)
    with a:
        st.markdown("**Previous method (v1): signing score**")
        sc = v1_score(pid, version)
        if sc["overall"] is None:
            st.info("Not enough data for a v1 score.")
        else:
            word = "Strong" if sc["overall"] >= 70 else "Mixed" if sc["overall"] >= 45 else "Weak"
            st.metric("Signing score", f"{sc['overall']:.0f} / 100", help="Equal-weight average of the components the player has data for.")
            st.caption(f"{word} signing case under the v1 rule")
            comp = pd.DataFrame({"Component": list(sc["components"]), "Score": list(sc["components"].values())})
            f = go.Figure(go.Bar(x=list(comp.Score), y=list(comp.Component), orientation="h"))
            f.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=20), xaxis_range=[0, 100])
            st.plotly_chart(f, use_container_width=True)
    with b:
        st.markdown("**New method (v2): move model**")
        rows = v2_rows(pid)
        if rows.empty:
            st.info("No summer move for this player in the 2023-24 or 2024-25 windows, so v2 has no prediction for them.")
        for r in rows.itertuples():
            st.markdown(f"{r.season}: {r.A} -> {r.B}")
            c1, c2, c3 = st.columns(3)
            c1.metric("P(plays)", f"{r.p_play*100:.0f}%"); c2.metric("P(good | plays)", f"{r.p_good*100:.0f}%"); c3.metric("P(success)", f"{r.p_success*100:.0f}%")
            q = "n/a" if pd.isna(r.Q) else "above median" if r.Q == 1 else "below median"
            st.caption(f"Actual: played {r.share*100:.0f}% of minutes; output {q}.")
    return sc
