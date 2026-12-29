"""Shared Streamlit helpers for the v2 pages. Data comes from the folder in MV2_DATA (default: ./data)."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from .model import Equation, prepare, drop_bad, contrasts, EFFECTS
from .verdict import myth_verdict, final_verdict, DELTA, CLAIMED
 
DATA = Path(os.environ.get("MV2_DATA", "data"))
OLD = json.load(open(Path(__file__).with_name("old_findings.json")))
COLOURS = {"Supported": "#2e7d32", "Inconclusive": "#8d6e00", "Busted: no meaningful effect": "#b23b3b", "Busted: opposite direction": "#b23b3b"}
HYP = {
    "H1": dict(title="H1: League adaptation", variable="L", claim="Moving to a different league hurts a player's chance of succeeding.",
               new="Effect of a league change on P(success). The input is the league style distance: how different the origin and destination leagues look in their players' per-90 output.",
               why="The old page asked whether a move looked good or bad. Here the five learners estimate how much a league change shifts the chance of success, using a measured league distance instead of a plain yes/no flag."),
    "H2": dict(title="H2: Workload", variable="W_cong", claim="Heavier workload lowers the chance of succeeding at the next club.",
               new="Effect of last season's schedule congestion (appearances of 45+ minutes within 3 days of the previous match) on P(success).",
               why="Catapult data exists for only 5 of the 517 moves, so the equation uses match-schedule load from StatsBomb. Catapult stays in the separate injury study."),
    "H3": dict(title="H3: Age", variable="age", claim="Success chances fall once a player is past the physical peak.",
               new="Effect of age 31 against age 25 on P(success). The boosting, SVM, neural net and kNN learners let the age curve bend freely, so no peak is assumed.",
               why="The old page found a peak by clustering. Here the age curve is read straight from the learners inside the same equation as everything else."),
    "H4": dict(title="H4: Squad diversity", variable="D", claim="A more nationally diverse squad helps newcomers succeed.",
               new="Effect of moving from a low-diversity to a high-diversity destination squad (bottom vs top 10% by Blau index) on P(success). Squad type comes from k-means clustering on Blau diversity, domestic share and number of nations.",
               why="The old page tested diversity against team points. Here clustering describes the destination squad and the learners test it on the newcomer's own outcome."),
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
 
 
def whatif_curve(h, subset, eq=None):
    """Predicted P(success) as the hypothesis variable moves, other columns left as observed in `subset`."""
    _eq, dm = equation()
    eq = eq or _eq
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
        if col == "L":
            d["Ld"] = float(dm[dm.L == 1].Ld.mean()) if g == 1 else 0.0
        elif col == "D":  # move the whole squad-composition vector with diversity
            lo_, hi_ = dm.D.quantile([.1, .9])
            near = dm.iloc[(dm.D - g).abs().argsort()[:30]]
            d["Dom"], d["NatN"] = float(near.Dom.mean()), float(near.NatN.mean())
        ys.append(eq.p(d).mean())
    return grid, ys
 
 
def _whatif_section(h, eq=None):
    spec = HYP[h]
    st.subheader("What-if curve")
    _, dm = equation()
    pos = st.multiselect("Positions", sorted(dm.grp.unique()), default=sorted(dm.grp.unique()), key=f"p_{h}",
                         help="CB = centre-back, FB = full-back, MID = midfielder, WNG = winger, FWD = forward. Remove positions to see the curve for the rest.")
    sub = dm[dm.grp.isin(pos)] if pos else dm
    grid, ys = whatif_curve(h, sub, eq)
    import plotly.graph_objects as go
    if spec["variable"] == "L":
        f = go.Figure(go.Bar(x=["Stayed in league", "Changed league"], y=[y * 100 for y in ys], width=0.35))
    else:
        f = go.Figure(go.Scatter(x=grid, y=[y * 100 for y in ys], mode="lines+markers"))
        f.update_layout(xaxis_title={"age": "Age at the move", "W_cong": "Congested appearances last season", "D": "Destination squad diversity (Blau)"}[spec["variable"]])
    f.update_layout(yaxis_title="Average predicted P(success), %", height=320, margin=dict(l=10, r=10, t=20, b=30))
    st.plotly_chart(f, use_container_width=True, key=f"whatif_{h}")
    st.caption("A model-based average for the selected moves, not a forecast for one player. Wide intervals mean the curve is not firmly established.")
 
 
def _new_body(h):
    spec = HYP[h]
    res = results()
    rec = res["effects"][h]
    st.markdown(f"**Myth tested:** {spec['claim']}")
    delta = st.slider("Smallest effect that matters (points)", 1.0, 10.0, DELTA * 100, 0.5, key=f"d_{h}") / 100
    sign = st.radio("Direction the myth claims", ["Harmful (-)", "Helpful (+)"], index=0 if CLAIMED[h] < 0 else 1, key=f"s_{h}", horizontal=True)
    s = -1 if sign.startswith("Harm") else 1
    v = final_verdict(rec, delta, s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Effect on P(success)", f"{pts(rec['effect'])} pts")
    c2.metric("95% interval", f"{pts(rec['low'])} to {pts(rec['high'])}")
    c3.metric("Moves analysed", res["n_moves"])
    verdict_badge(v)
    st.caption("A firm verdict needs the ensemble and every learner to agree. Otherwise it is Inconclusive.")
    effect_chart(rec, delta)
    lr = pd.DataFrame([{"Learner": n, "Effect (pts)": round(x["effect"] * 100, 1), "Low": round(x["low"] * 100, 1), "High": round(x["high"] * 100, 1),
                        "Verdict": myth_verdict(x["low"], x["high"], delta, s)} for n, x in rec["learners"].items()]
                      + [{"Learner": "Ensemble (average)", "Effect (pts)": round(rec["effect"] * 100, 1), "Low": round(rec["low"] * 100, 1),
                          "High": round(rec["high"] * 100, 1), "Verdict": myth_verdict(rec["low"], rec["high"], delta, s)}])
    st.markdown("**Each learner on its own**")
    st.dataframe(lr, hide_index=True, use_container_width=True)
    st.markdown(f"**What was measured.** {spec['new']}")
    st.markdown(f"**Why this method.** {spec['why']}")
    _whatif_section(h)
    return v
 
 
# ---------------------------------------------------------------- H1: league adaptation, player by player
GREEN, GREY, BLUE = "#2e9e6b", "#9aa3af", "#4f8bf9"
 
HELP_HELPFUL = ("A move counts as helpful when it ended in success: the player played at least half of the new club's league minutes "
                "AND his output was above the median for his position, league and season. Anything else is not helpful.")
 
 
@st.cache_data
def best_learner():
    """Pick one learner by a rule fixed in advance: lowest cross-validated Brier error on the FIRST season's moves only
    (folds split by destination club-season). No later-season results are used. Returns (name, scores, base-rate score)."""
    from sklearn.model_selection import GroupKFold
    from .model import LEARNERS
    dm = drop_bad(prepare(moves()))
    tr = dm[dm.season == sorted(dm.season.unique())[0]].reset_index(drop=True)
    g = (tr.B + "|" + tr.season).values
    scores = {}
    for n in LEARNERS:
        p = np.zeros(len(tr))
        for a, b in GroupKFold(5).split(tr, groups=g):
            p[b] = Equation(tr.iloc[a], learners=[n]).fit(tr.iloc[a]).p(tr.iloc[b])
        scores[n] = float(np.mean((p - tr.S.values) ** 2))
    base = float(np.mean((tr.S.mean() - tr.S.values) ** 2))
    return min(scores, key=scores.get), scores, base
 
 
@st.cache_resource
def equation_best():
    best = best_learner()[0]
    dm = drop_bad(prepare(moves()))
    return Equation(dm, learners=[best]).fit(dm), dm
 
 
def helpful_counts(dm):
    out = {}
    for name, g in (("League changers", dm[dm.L == 1]), ("Same-league movers", dm[dm.L == 0])):
        out[name] = (len(g), int(g.S.sum()))
    return out
 
 
def helpful_chart(dm, key):
    import plotly.graph_objects as go
    c = helpful_counts(dm)
    names = list(c)
    hp = [c[n][1] / c[n][0] * 100 for n in names]
    f = go.Figure()
    f.add_bar(y=names, x=hp, orientation="h", name="Helpful", marker_color=GREEN, width=0.4,
              text=[f"{c[n][1]} helpful ({h:.0f}%)" for n, h in zip(names, hp)], textposition="inside")
    f.add_bar(y=names, x=[100 - h for h in hp], orientation="h", name="Not helpful", marker_color=GREY, width=0.4,
              text=[f"{c[n][0] - c[n][1]} not helpful ({100 - h:.0f}%)" for n, h in zip(names, hp)], textposition="inside")
    f.update_layout(barmode="stack", height=200, margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(range=[0, 100], title="Share of moves, %"),
                    yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.25))
    st.plotly_chart(f, use_container_width=True, key=key)
 
 
def helpful_by_position(dm, key):
    import plotly.graph_objects as go
    rows = []
    for gname, g in dm.groupby("grp"):
        for lab, gg in (("League changers", g[g.L == 1]), ("Same-league movers", g[g.L == 0])):
            if len(gg):
                rows.append((gname, lab, gg.S.mean() * 100, len(gg)))
    t = pd.DataFrame(rows, columns=["pos", "who", "rate", "n"])
    f = go.Figure()
    for lab, col in (("League changers", BLUE), ("Same-league movers", GREY)):
        x = t[t.who == lab]
        f.add_bar(x=x.pos, y=x.rate, name=lab, marker_color=col, text=[f"{r:.0f}% (n={n})" for r, n in zip(x.rate, x.n)], textposition="outside")
    f.update_layout(barmode="group", height=320, yaxis=dict(range=[0, 100], title="Helpful moves, % of moves"), margin=dict(l=10, r=10, t=10, b=30), legend=dict(orientation="h", y=1.15))
    st.plotly_chart(f, use_container_width=True, key=key)
 
 
def _player_check(best):
    eq, dm = equation_best()
    nm = dm.drop_duplicates("player_id").set_index("player_id").player_name
    changers = set(dm[dm.L == 1].player_id)
    st.subheader("Check one player")
    st.caption("🟢 = changed league in a summer move, so H1 can be checked. ⚪ = only same-league moves, so H1 does not apply. "
               "Players with no analysed summer move (2023-24 or 2024-25) are not in the list.")
    mode = st.radio("Show", ["League changers only", "All players with a summer move"], horizontal=True, key="h1_mode",
                    help="The move table holds one row per summer move. League changers are the ones where the origin and destination clubs are in different leagues.")
    ids = sorted(changers if mode.startswith("League") else set(dm.player_id), key=lambda i: nm[i])
    pid = st.selectbox("Player", ids, format_func=lambda i: f"{'🟢' if i in changers else '⚪'} {nm[i]}", key="h1_player",
                       help="Pick a player to see how his move turned out and what the model says the league change itself did.")
    chg_ld = dm[dm.L == 1].Ld
    for i, r in enumerate(dm[dm.player_id == pid].itertuples()):
        st.markdown(f"**{r.season}: {r.A} ({r.Aleague}) → {r.B} ({r.Bleague})**")
        if r.L == 0:
            st.info("Same league, so there was no league change to judge. H1 does not apply to this move.")
            continue
        row = dm.loc[[r.Index]]
        stay = row.copy()
        stay["L"], stay["Ld"] = 0, 0.0
        p_move, p_stay = float(eq.p(row)[0]), float(eq.p(stay)[0])
        ok = (r.R == 1) and (r.Q == 1)
        colour = GREEN if ok else "#b23b3b"
        st.markdown(f"<span style='background:{colour};color:white;padding:4px 12px;border-radius:12px;font-weight:600'>{'Helpful' if ok else 'Not helpful'}</span>",
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Share of league minutes", f"{r.share * 100:.0f}%",
                  help="The share of the new club's league minutes he played (minutes divided by 90 times the club's matches). 50% or more counts as a regular.")
        q = "n/a" if pd.isna(r.Q) else ("above median" if r.Q == 1 else "below median")
        c2.metric("Output vs peers", q if r.R == 1 else "not rated",
                  help="Only rated if he played at least half the minutes. His output score mixes position-specific per-90 measures (xG, passes into the box, tackles and so on), compared with players in the same position, league and season. Above the median counts as good.")
        pct = float((chg_ld < r.Ld).mean() * 100)
        c3.metric("League style gap", f"{pct:.0f}th percentile",
                  help="How different the two leagues look in their players' per-90 output. 100th percentile means a bigger style gap than every other league change in the data. Larger gaps are the harder transitions in the model.")
        if pd.notna(r.Y_new):
            st.caption(f"Output score (0 = a typical player in his position and league): before {r.Y_prior:+.2f} at {r.A}, after {r.Y_new:+.2f} at {r.B}. "
                       f"The median at his position in the new league was {r.Ymed_new:+.2f}.")
        import plotly.graph_objects as go
        f = go.Figure(go.Bar(x=[p_stay * 100, p_move * 100], y=["If he had stayed in his league", "With the league change"], orientation="h",
                             marker_color=[GREY, BLUE], width=0.3, text=[f"{p_stay*100:.0f}%", f"{p_move*100:.0f}%"], textposition="outside", cliponaxis=False))
        f.update_layout(height=140, margin=dict(l=10, r=30, t=10, b=30), xaxis=dict(range=[0, 100], title="Model chance of success, %"),
                        yaxis=dict(autorange="reversed"), showlegend=False)
        st.plotly_chart(f, use_container_width=True, key=f"h1_cf_{pid}_{i}")
        d = (p_move - p_stay) * 100
        why = ("he played at least half the minutes and his output was above the median" if ok else
               "he played only " + f"{r.share*100:.0f}% of the league minutes" if r.R == 0 else
               "he played regularly but his output was below the median")
        if ok:
            myth_line = ("this move goes against the idea that a league change hurts" +
                         (f", and the model agrees: it credits the league change with {d:+.1f} points." if d > 0 else
                          f", although the model says the league change itself cost him {abs(d):.1f} points, so he succeeded despite it."))
        else:
            myth_line = ("the move did not work out, but the model does not blame the league change: it puts its effect at " + f"{d:+.1f} points, "
                         "so other things such as role, form or the club probably mattered more." if d > 0 else
                         f"the move did not work out and the model also sees the league change as a drag ({d:+.1f} points), which fits the myth.")
        myth_line += " One player cannot prove or disprove the myth; see the totals above."
        st.markdown(f"- **Result:** {'helpful' if ok else 'not helpful'}, because {why}.\n"
                    f"- **The league change itself, per the model ({best}):** {d:+.1f} points on his chance of success "
                    f"({p_stay*100:.0f}% if he had stayed, {p_move*100:.0f}% with the move).\n"
                    f"- **For the myth:** {myth_line}")
        st.caption("The model number is an estimate for a typical player like him, not a measurement. It comes from the learner picked for this page and is fitted on all 517 moves including this one.")
 
 
def _h1_body():
    spec = HYP["H1"]
    res = results()
    rec = res["effects"]["H1"]
    best, cv, base = best_learner()
    b = rec["learners"][best]
    eq, dm = equation_best()
    st.markdown(f"**Myth tested:** {spec['claim']}")
    delta = st.slider("Smallest effect that matters (points)", 1.0, 10.0, DELTA * 100, 0.5, key="d_H1",
                      help="The smallest change in the chance of success that would matter to a club. Effects smaller than this are treated as 'no meaningful effect'. Default is 5 points.") / 100
    sign = st.radio("Direction the myth claims", ["Harmful (-)", "Helpful (+)"], index=0, key="s_H1", horizontal=True,
                    help="'Harmful' means the myth says a league change lowers the chance of success. The verdict rule reads the result against this claim.")
    s = -1 if sign.startswith("Harm") else 1
    v = final_verdict(rec, delta, s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Effect on P(success)", f"{pts(b['effect'])} pts",
              help="Average change in a player's chance of success if he changes league compared with staying, over all 517 moves. Plus means a league change goes with better success.")
    c2.metric("95% interval", f"{pts(b['low'])} to {pts(b['high'])}",
              help="The range the true effect plausibly lies in, from 200 resamples of whole club-seasons. If it includes 0, we cannot tell whether the effect is real.")
    c3.metric("Moves analysed", res["n_moves"], help="Summer moves in 2023-24 and 2024-25 where the player had at least 450 minutes at his previous club.")
    verdict_badge(v)
    st.caption(f"Estimates come from {best}, picked before looking at any test results: it had the lowest cross-validated error on 2023-24 moves. "
               "The verdict is also checked against the other four learners (see Robustness below).")
    with st.expander("What do the verdicts mean?"):
        st.markdown("- **Supported:** the whole interval lies beyond the smallest effect that matters, in the direction the myth claims.\n"
                    "- **Busted: no meaningful effect:** the whole interval lies inside the grey zone around 0.\n"
                    "- **Busted: opposite direction:** the whole interval lies beyond the smallest effect in the opposite direction.\n"
                    "- **Inconclusive:** none of these, so the data cannot settle it. With 517 moves the interval is simply too wide.")
    effect_chart(b, delta)
 
    st.subheader("How league changes turned out for all players")
    c = helpful_counts(dm)
    (n1, h1), (n0, h0) = c["League changers"], c["Same-league movers"]
    m1, m2, m3 = st.columns(3)
    m1.metric("League-changing moves", n1, help="Moves where the player's new club is in a different league from his old club.")
    m2.metric("Helpful", f"{h1} ({h1 / n1 * 100:.0f}%)", help=HELP_HELPFUL)
    m3.metric("Not helpful", f"{n1 - h1} ({(n1 - h1) / n1 * 100:.0f}%)", help="Moves that did not end in success: he did not play at least half the minutes, or he played but was not above the median.")
    helpful_chart(dm, "h1_total")
    st.markdown(f"Of {n1} league changes, {h1} ({h1 / n1 * 100:.0f}%) were helpful, against {h0} of {n0} ({h0 / n0 * 100:.0f}%) for moves within a league. "
                "The myth says league changes hurt, but the raw numbers do not show harm. Players who change league also differ in other ways, "
                f"so the adjusted effect above ({pts(b['effect'])} points, interval {pts(b['low'])} to {pts(b['high'])}) is the fairer test, and its interval still includes 0.")
 
    _player_check(best)
 
    with st.expander("Robustness: how the learner was chosen and all five learners"):
        st.markdown("**Selection rule (fixed in advance):** lowest cross-validated Brier error on the 2023-24 moves, folds split by destination club-season. Lower is better.")
        st.dataframe(pd.DataFrame([{"Learner": n, "CV Brier": round(x, 4), "Chosen": "yes" if n == best else ""} for n, x in cv.items()]
                                  + [{"Learner": "Base rate only (no model)", "CV Brier": round(base, 4), "Chosen": ""}]), hide_index=True, use_container_width=True)
        st.caption("A learner is only worth using if it beats the base rate. The margin is small here, so treat the per-player numbers as rough.")
        lr = pd.DataFrame([{"Learner": n, "Effect (pts)": round(x["effect"] * 100, 1), "Low": round(x["low"] * 100, 1), "High": round(x["high"] * 100, 1),
                            "Verdict": myth_verdict(x["low"], x["high"], delta, s)} for n, x in rec["learners"].items()]
                          + [{"Learner": "Ensemble (average)", "Effect (pts)": round(rec["effect"] * 100, 1), "Low": round(rec["low"] * 100, 1),
                              "High": round(rec["high"] * 100, 1), "Verdict": myth_verdict(rec["low"], rec["high"], delta, s)}])
        st.dataframe(lr, hide_index=True, use_container_width=True)
        st.caption("Every learner gives the same answer: a league change goes with a slightly higher chance of success, with an interval that does not settle it.")
    _whatif_section("H1", eq)
    return v
 
 
def side_by_side(h, v2_verdict):
    from . import legacy_ui
    o, n = OLD[h], results()["effects"][h]
    live = legacy_ui.v1_summary()[h]
    rows = [("Dissertation text (as reported)", o["finding"]), ("Previous method, rerun live on your data", live["v1"])]
    if live["v1c"]:
        rows.append(("Previous method on corrected Catapult data", live["v1c"]))
    rows.append(("New method: one equation, ensemble of learners", f"{pts(n['effect'])} points [{pts(n['low'])}, {pts(n['high'])}]"))
    rows.append(("New method verdict (all learners must agree)", v2_verdict))
    st.table(pd.DataFrame(rows, columns=["", h]).set_index(""))
    if o["check"]:
        st.warning(o["check"])
    st.caption("The methods answer different questions, so compare conclusions rather than numbers. v1 used a different outcome for each hypothesis; the new method uses one.")
 
 
def hypothesis_page(h, legacy_fn):
    spec = HYP[h]
    st.title(spec["title"])
    t1, t2, t3 = st.tabs(["New method (v2: learners + one equation)", "Previous method (v1, live)", "Side by side"])
    with t1:
        v = _h1_body() if h == "H1" else _new_body(h)
    with t2:
        legacy_fn()
    with t3:
        side_by_side(h, v)
 
Claude finished the response
