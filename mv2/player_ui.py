"""Per-player panels: the v1 signing score next to the v2 move probabilities, plus a same-scale comparison."""
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from . import legacy as lg
from . import data as dt
from .ui import moves, equation, prepare, results

V1_COLOUR, V2_COLOUR = "#4f8bf9", "#2e9e6b"

HELP_V1 = (
    "The signing score from the dissertation, shown as a percentage from 0% to 100%. It is the equal-weight average of up to four components, "
    "using only those the player has data for: league-move quality, age readiness, injury-risk safety (Catapult) and "
    "current performance percentile (his latest xG per 90 compared with league peers that season). "
    "70% or more = Strong, 45% to 69% = Mixed, below 45% = Weak. "
    "It describes how good the player looks before a move. It never predicted an outcome."
)
HELP_PLAYS = ("Chance that he plays at least half of the new club's league minutes. This is the first factor of the outcome equation. "
              "It is the average of five learners (logistic regression, boosting, SVM, neural net, kNN).")
HELP_GOOD = ("If he does play at least half the minutes, the chance that his output beats the median player in the same position, league and season. "
             "Output is a mix of position-specific per-90 measures such as xG, passes into the box or tackles. This is the second factor.")
HELP_SUCCESS = ("P(plays) multiplied by P(good | plays). A move counts as a success only if both happen. "
                "About one move in four succeeds in the data, so 25% is the typical level.")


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


def _bars(labels, values, colours, height, key, xtitle=None, refs=None):
    """Thin horizontal bars on a fixed 0-100 axis."""
    f = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colours, width=0.32,
                         text=[f"{v:.0f}%" for v in values], textposition="outside", cliponaxis=False))
    for x, t in (refs or []):
        f.add_vline(x=x, line_dash="dot", line_width=1, annotation_text=t, annotation_position="top")
    f.update_layout(height=height, margin=dict(l=10, r=30, t=25, b=30), xaxis=dict(range=[0, 100], title=xtitle),
                    yaxis=dict(autorange="reversed"), showlegend=False)
    st.plotly_chart(f, use_container_width=True, key=key)


def panel(pid, name, version="original", key="", compare=False):
    a, b = st.columns(2)
    sc = None
    with a:
        st.markdown("**Previous method (v1): signing score**")
        sc = v1_score(pid, version)
        if sc["overall"] is None:
            st.info("Not enough data for a v1 score.")
        else:
            word = "Strong" if sc["overall"] >= 70 else "Mixed" if sc["overall"] >= 45 else "Weak"
            st.metric("Signing score", f"{sc['overall']:.0f}%", help=HELP_V1)
            st.caption(f"{word} signing case under the v1 rule. Components with data: {', '.join(sc['components'])}.")
            _bars(list(sc["components"]), list(sc["components"].values()), V1_COLOUR, 110 + 38 * len(sc["components"]),
                  f"v1bars_{pid}_{key}", refs=[(45, "Mixed"), (70, "Strong")])
    with b:
        st.markdown("**New method (v2): move model**")
        rows = v2_rows(pid)
        if rows.empty:
            st.info("No summer move for this player in the 2023-24 or 2024-25 windows, so v2 has no prediction for them.")
        for i, r in enumerate(rows.itertuples()):
            st.markdown(f"{r.season}: {r.A} -> {r.B}")
            c1, c2, c3 = st.columns(3)
            c1.metric("P(plays)", f"{r.p_play*100:.0f}%", help=HELP_PLAYS)
            c2.metric("P(good | plays)", f"{r.p_good*100:.0f}%", help=HELP_GOOD)
            c3.metric("P(success)", f"{r.p_success*100:.0f}%", help=HELP_SUCCESS)
            st.caption("Picture it as 100 moves like this one:")
            _bars(["All 100 moves", "Play at least half the minutes", "Play and perform above median (success)"],
                  [100, r.p_play * 100, r.p_success * 100], [ "#b0b7c3", V2_COLOUR, V2_COLOUR], 170,
                  f"v2funnel_{pid}_{key}_{i}", xtitle="Moves out of 100")
            q = "n/a" if pd.isna(r.Q) else "above median" if r.Q == 1 else "below median"
            st.caption(f"Actual: played {r.share*100:.0f}% of minutes; output {q}.")
    if compare:
        _comparison(pid, sc, v2_rows(pid), key)
    return sc


def _comparison(pid, sc, rows, key):
    st.markdown("---")
    st.subheader("What the comparison shows")
    if sc is None or sc["overall"] is None or rows.empty:
        st.info("The comparison needs both a v1 score and a v2 move for this player.")
        return
    r = rows.iloc[-1]
    base = results()["rates"]["S"] * 100
    v1 = sc["overall"]
    word = "Strong" if v1 >= 70 else "Mixed" if v1 >= 45 else "Weak"
    ok = (r.R == 1) and (r.Q == 1)
    st.caption("Both methods are shown as percentages on the same 0% to 100% axis. v1 is a signing score, v2 is a chance of success.")
    labels = ["v1: signing score (%)", "v2: P(plays)", "v2: P(good | plays)", "v2: P(success)"]
    vals = [v1, r.p_play * 100, r.p_good * 100, r.p_success * 100]
    _bars(labels, vals, [V1_COLOUR, V2_COLOUR, V2_COLOUR, V2_COLOUR], 230, f"cmp_{pid}_{key}",
          xtitle="Percent (same axis for both)", refs=[(base, "typical move")])
    v1_fav = v1 >= 45
    v2_fav = r.p_success * 100 >= base
    outcome = "a success (he played at least half the minutes and his output was above the median)" if ok else \
        "not a success (" + ("he played at least half the minutes but his output was below the median" if r.R == 1
                             else f"he played only {r.share*100:.0f}% of the minutes") + ")"
    lines = [
        f"- **v1** rates him {v1:.0f}%, a {word.lower()} signing case. It looks only at the player before the move.",
        f"- **v2** gives this move a {r.p_success*100:.0f}% chance of success, {'above' if v2_fav else 'below'} the typical {base:.0f}%. "
        f"The weak link is {'playing time' if r.p_play <= r.p_good else 'performance once he plays'} "
        f"({r.p_play*100:.0f}% to play, {r.p_good*100:.0f}% to be above median if he plays).",
        f"- **What happened:** the move was {outcome}.",
    ]
    if v1_fav == v2_fav:
        lines.append(f"- **Agreement:** both methods pointed the same way ({'favourable' if v1_fav else 'unfavourable'}). "
                     + ("Both turned out right." if v1_fav == ok else "Both turned out wrong for this player."))
    else:
        right = "v1" if v1_fav == ok else "v2"
        lines.append(f"- **Agreement:** the methods disagree ({'v1 favourable, v2 unfavourable' if v1_fav else 'v1 unfavourable, v2 favourable'}). "
                     f"For this player, {right} pointed the right way.")
    st.markdown("\n".join(lines))
    st.caption("The two share an axis but not a meaning, so compare direction and ranking, not exact numbers. "
               "One player is an example, not a test of either method. v2 was fitted on all 517 moves including this one, so its number for him is not an out-of-sample prediction.")
