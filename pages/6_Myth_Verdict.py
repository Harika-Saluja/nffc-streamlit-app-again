import pandas as pd
import streamlit as st
from mv2 import data as dt, legacy_ui, player_ui
from mv2.ui import results, moves, equation, pts, HYP
from mv2.verdict import myth_verdict, final_verdict, DELTA, CLAIMED

st.title("Myth Verdict (v2)")
st.caption("New method = five learners (logistic regression, gradient boosting, SVM, neural net, kNN) in one outcome equation. A firm verdict needs the ensemble and every learner to agree.")
res = results()
tab1, tab2, tab3 = st.tabs(["Scorecard: v1 vs new method", "How well does the new method predict?", "Players"])

with tab1:
    delta = st.slider("Smallest effect that matters (points)", 1.0, 10.0, DELTA * 100, 0.5) / 100
    live = legacy_ui.v1_summary()
    rows = []
    for h, rec in res["effects"].items():
        sg = CLAIMED[h]
        rows.append({"Hypothesis": HYP[h]["title"], "v1 (previous method, live)": live[h]["v1"],
                     "v1 on corrected Catapult": live[h]["v1c"] or "same as v1 (no Catapult)",
                     "New method effect (pts, ensemble)": f"{pts(rec['effect'])} [{pts(rec['low'])}, {pts(rec['high'])}]",
                     "New method verdict": final_verdict(rec, delta, sg)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Rule: Supported if the whole interval is beyond {delta*100:.0f} points in the claimed direction; Busted if inside +/-{delta*100:.0f} or the other way; otherwise Inconclusive. "
               "With several learners, a firm verdict needs the ensemble and all learners to give the same one. "
               "v1 produced a different kind of label for each hypothesis, so they could not be combined by one rule.")
    st.markdown("**Learner by learner**")
    lrows = []
    for h, rec in res["effects"].items():
        for n, x in rec["learners"].items():
            lrows.append({"Hypothesis": h, "Learner": n, "Effect (pts)": round(x["effect"] * 100, 1), "Low": round(x["low"] * 100, 1),
                          "High": round(x["high"] * 100, 1), "Verdict": myth_verdict(x["low"], x["high"], delta, CLAIMED[h])})
    st.dataframe(pd.DataFrame(lrows), hide_index=True, use_container_width=True)

with tab2:
    acc = pd.DataFrame(res["accuracy"]).rename(columns={"model": "Model", "brier": "Brier (lower is better)", "logloss": "Log loss", "auc": "AUC"})
    st.dataframe(acc.round(4), hide_index=True, use_container_width=True)
    g, gl = res["brier_gain_vs_base"], res["brier_gain_vs_logistic"]
    st.caption(f"Trained on {res['train_season']} moves ({res['n_train']}), tested on {res['test_season']} ({res['n_test']}). Settings of every learner were fixed in advance and no test data was used to tune them. "
               f"Brier gain of the ensemble over the base rate: {g[1]:.4f} (95% interval {g[0]:.4f} to {g[2]:.4f}); over logistic regression alone: {gl[1]:.4f} ({gl[0]:.4f} to {gl[2]:.4f}). "
               "If an interval includes 0, the gain is not established. v1 has no prediction accuracy to compare because it never predicted an outcome.")

with tab3:
    mv = moves()
    ids = sorted(set(mv.player_id))
    nm = mv.drop_duplicates("player_id").set_index("player_id").player_name
    lab = {i: f"{nm[i]}" for i in ids}
    version = "original"
    if dt.has_corrected():
        version = "corrected" if st.radio("Catapult data for v1 score", ["Original", "Corrected"], horizontal=True) == "Corrected" else "original"
    a, b = st.columns(2)
    with a:
        pa = st.selectbox("Player A", ids, format_func=lambda i: lab[i], key="pa")
    with b:
        pb = st.selectbox("Player B", ids, index=1, format_func=lambda i: lab[i], key="pb")
    for pid, col in ((pa, a), (pb, b)):
        with col:
            st.subheader(lab[pid])
            player_ui.panel(pid, lab[pid], version)
    st.caption("Anonymise player names before anything leaves your machine or goes into the paper.")