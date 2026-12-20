"""Streamlit renderers for the previous (v1) method of each hypothesis, running live on your data."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from . import legacy as lg
from . import data as dt

METRICS = {"sl_sum": "Sprint load", "a_sum": "Acceleration load", "pl_sum": "Player load", "hr_max": "Max heart rate"}
VERSION_HELP = ("Original = the Catapult columns used in the dissertation (pl_sum is a running total, a_sum cancels positive and negative acceleration). "
                "Corrected = rebuilt sessions: player load, accel_m, sprint_m, with sensor errors removed and 24 linked athletes.")


def pick_version(key):
    opts = ["Original Catapult (as in the dissertation)"] + (["Corrected Catapult"] if dt.has_corrected() else [])
    ch = st.radio("Catapult data", opts, horizontal=True, key=key, help=VERSION_HELP)
    if len(opts) == 1:
        st.caption("Corrected data not found. Put catapult_sessions_v2.parquet, injuries_v2.parquet and catapult_links_v2.csv in the data folder to compare.")
    return "original" if ch.startswith("Original") else "corrected"


# ------------------------------------------------------------------ H1
def h1():
    r = dt.raw()
    ps = dt.ps_v1()
    pool = dt.h1_pool()
    st.markdown("**Method:** for each cross-league move, the % change in xG/90, pass success and events/90, summarised as Positive (all up), Negative (all down) or Mixed; plus style similarity and team points-per-game before and after.")
    vc = pool.verdict.fillna("Not classified").value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected moves", len(pool)); c2.metric("Players", pool.player_id.nunique())
    c3.metric("Mixed", int(vc.get("Mixed", 0))); c4.metric("Mean team PPG change", f"{pool.ppg_change.mean():+.3f}")
    f = go.Figure(go.Bar(x=list(vc.index), y=list(vc.values)))
    f.update_layout(height=260, title="Verdicts across all detected moves", margin=dict(l=10, r=10, t=40, b=20))
    st.plotly_chart(f, use_container_width=True)
    st.caption("Counts every detected switch (a player with two moves counts twice), so totals can differ slightly from the number of players in the dissertation text.")
    movers = pool.merge(r["lineups"].drop_duplicates("player_id")[["player_id", "player_name"]], on="player_id").sort_values("player_name")
    movers["label"] = movers.player_name + " | " + movers.from_league + " -> " + movers.to_league + " | " + movers.to_season
    pick = st.selectbox("Single move (as on the original page)", list(movers.label), key="h1_pick")
    row = movers[movers.label == pick].iloc[0]
    sw = [s for s in lg.all_switches(r["lineups"], r["matches"])[int(row.player_id)] if s["to_season"] == row.to_season][0]
    m = lg.h1_move(ps, r["lineups"], r["matches"], int(row.player_id), sw)
    if m["pct"]:
        names = {"xg_90": "xG / 90", "pass_success_avg": "Pass success", "events_90": "Events / 90"}
        fig = go.Figure(go.Bar(x=list(m["pct"].values()), y=[names[k] for k in m["pct"]], orientation="h"))
        fig.update_layout(height=240, xaxis_title="% change after the move", margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Verdict", m["verdict"] or "n/a")
    b.metric("Style similarity", f"{m['style_similarity']:.2f}" if m["style_similarity"] is not None else "n/a")
    c.metric("Team PPG", f"{m['ppg_before']:.2f} -> {m['ppg_after']:.2f}" if m["ppg_before"] is not None and m["ppg_after"] is not None else "n/a")
    st.caption("Known limits of v1: style similarity is near 1 because the three inputs are unscaled; the verdict uses only the sign of each change; there is no comparison group.")


# ------------------------------------------------------------------ H2
def h2():
    version = pick_version("h2_ver")
    win = st.slider("Window (days)", 3, 60, 14, key="h2_w")
    fol = st.slider("Follow-up (days)", 1, 14, 3, key="h2_f")
    t = dt.h2_run(version, win, fol)
    st.caption(f"{t['n_windows']} player-windows, {t['n_injury']} labelled as preceding an injury.")
    if t["n_injury"] < 10:
        st.warning("Too few injury windows for the tests at these settings.")
        return
    rows = [{"Metric": METRICS[k], "p-value": round(v["p"], 4), "Effect (rank-biserial)": round(v["effect"], 3), "Verdict": v["verdict"]} for k, v in t["mw"].items()]
    st.markdown("**Mann-Whitney U: load before injury vs normal windows**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if t.get("logit") is not None:
        st.markdown("**Logistic regression: all four metrics together**")
        st.dataframe(t["logit"][["odds_ratio", "pval", "or_ci_low", "or_ci_high"]].round(4), use_container_width=True)
        st.caption(f"Significant predictors: {', '.join(t['significant']) or 'none'}. Verdict: {t['logit_verdict']}.")
    elif t.get("error"):
        st.info(f"Logistic regression not run here ({t['error']}). Mann-Whitney results above are unaffected.")
    col = st.radio("ACWR metric", list(METRICS), format_func=lambda k: METRICS[k], horizontal=True, key="h2_acwr")
    b = dt.h2_acwr_run(version, col, fol)
    if b is None:
        st.warning("Not enough data for the ACWR curve.")
    else:
        fig = go.Figure(go.Bar(x=list(b.bin.astype(str)), y=list(b.rate), error_y=dict(type="data", array=list(b.ci95)), text=[f"n={n}, inj={i}" for n, i in zip(b.n, b.inj)]))
        fig.update_layout(height=320, title="Injury rate by ACWR bin", yaxis_title="Share of windows before an injury", margin=dict(l=10, r=10, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Exploratory: sparse bins, very wide intervals.")


# ------------------------------------------------------------------ H3
def h3():
    version = pick_version("h3_ver")
    res, s = dt.h3_run(version)
    if not res:
        st.warning("Not enough sessions to run the analysis.")
        return
    rows = [{"Domain": d, "Peak age": round(v["peak_age"], 1), "Clusters": v["n_clusters"], "ANOVA p": round(v["anova_p"], 4),
             "eta squared": round(v["eta_sq"], 3), "Cluster mean ages": ", ".join(map(str, v["cluster_mean_ages"])), "Sessions": v["n_sessions"]} for d, v in res.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Peak age is the mean age of the cluster with the higher mean z-score. The clusters are formed from the same z-score that is then tested, so ANOVA p and eta squared are circular. "
               "Cluster mean ages that are close together mean the peak is weakly identified.")
    for d, v in res.items():
        if v.get("mixed") is not None:
            st.markdown(f"**{d}: mixed-effects age effects (independent check)**")
            st.dataframe(v["mixed"].round(4), hide_index=True, use_container_width=True)
        elif v.get("mixed_error"):
            st.info(f"Mixed model not run here ({v['mixed_error']}).")
            break
    d0 = list(res)[0]
    sd = s.dropna(subset=[lg.DOMAINS[d0]])
    fig = go.Figure(go.Scatter(x=list(sd.age), y=list(sd[lg.DOMAINS[d0]]), mode="markers", marker=dict(size=4, opacity=.3)))
    fig.add_vline(x=res[d0]["peak_age"], line_dash="dash")
    fig.update_layout(height=300, title=f"{d0}: sessions by age", xaxis_title="Age", margin=dict(l=10, r=10, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ H4
def h4():
    h = dt.h4_run()
    c1, c2, c3 = st.columns(3)
    c1.metric("Spearman rho (diversity vs PPG)", f"{h['rho']:+.3f}"); c2.metric("p-value", f"{h['p']:.4f}"); c3.metric("Team-seasons", h["n_team_seasons"])
    ts = h["team_season"]
    z = np.polyfit(ts.blau_diversity, ts.ppg, 1)
    xs = np.linspace(ts.blau_diversity.min(), ts.blau_diversity.max(), 50)
    f = go.Figure(go.Scatter(x=list(ts.blau_diversity), y=list(ts.ppg), mode="markers", marker=dict(opacity=.6)))
    f.add_trace(go.Scatter(x=list(xs), y=list(np.poly1d(z)(xs)), mode="lines"))
    f.update_layout(height=320, xaxis_title="Squad diversity (Blau)", yaxis_title="Points per game", showlegend=False, margin=dict(l=10, r=10, t=20, b=20))
    st.plotly_chart(f, use_container_width=True)
    st.markdown(f"**Individual level (newcomers, n={h['n_newcomers']}):** {h['ind_verdict']}")
    if "ols" in h:
        st.dataframe(h["ols"].round(4), use_container_width=True)
    elif h.get("ols_error"):
        st.info(f"Regression not run here ({h['ols_error']}).")
    st.caption("Team level is a correlation across team-seasons and says nothing about how a newcomer fares. v2 tests diversity on the newcomer's own outcome.")


# ------------------------------------------------------------------ one-line summaries used by the comparison pages
def v1_summary():
    """Short v1 finding per hypothesis, computed live (original data), plus H2/H3 on corrected data."""
    out = {}
    pool = dt.h1_pool()
    vc = pool.verdict.fillna("Not classified").value_counts().to_dict()
    out["H1"] = {"v1": f"{len(pool)} moves: " + ", ".join(f"{k} {v}" for k, v in vc.items()), "v1c": None}

    def h2s(ver):
        t = dt.h2_run(ver, 14, 3)
        parts = [f"{METRICS[k]} p={v['p']:.3f}" for k, v in t["mw"].items()]
        sig = [METRICS[k] for k, v in t["mw"].items() if v["verdict"] == "SUPPORTED"]
        return f"{t['n_injury']} injury windows. Significant (higher before injury): {', '.join(sig) or 'none'}. " + "; ".join(parts)
    out["H2"] = {"v1": h2s("original"), "v1c": h2s("corrected") if dt.has_corrected() else None}

    def h3s(ver):
        res, _ = dt.h3_run(ver)
        return ", ".join(f"{d} {v['peak_age']:.1f}y" for d, v in res.items()) or "n/a"
    out["H3"] = {"v1": "Peak ages: " + h3s("original"), "v1c": ("Peak ages: " + h3s("corrected")) if dt.has_corrected() else None}
    h = dt.h4_run()
    out["H4"] = {"v1": f"rho={h['rho']:+.3f}, p={h['p']:.4f} (team level); individual level: {h['ind_verdict']}", "v1c": None}
    return out
