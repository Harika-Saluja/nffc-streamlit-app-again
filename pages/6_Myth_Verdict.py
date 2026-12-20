import pandas as pd
import streamlit as st
from mv2 import data as dt, legacy_ui, player_ui
from mv2.ui import results, moves, equation, pts, HYP
from mv2.verdict import myth_verdict, DELTA, CLAIMED

st.title("Myth Verdict (v2)")
res = results()
tab1, tab2, tab3 = st.tabs(["Scorecard: v1 vs v2", "How well does v2 predict?", "Players"])

with tab1:
    delta = st.slider("Smallest effect that matters (points)", 1.0, 10.0, DELTA * 100, 0.5) / 100
    live = legacy_ui.v1_summary()
    rows = []
    for h, rec in res["effects"].items():
        sg = CLAIMED[h]
        rows.append({"Hypothesis": HYP[h]["title"], "v1 (previous method, live)": live[h]["v1"],
                     "v1 on corrected Catapult": live[h]["v1c"] or "same as v1 (no Catapult)",
                     "v2 effect (pts)": f"{pts(rec['effect'])} [{pts(rec['low'])}, {pts(rec['high'])}]",
                     "v2 verdict": myth_verdict(rec["low"], rec["high"], delta, sg)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"v2 rule: Supported if the whole interval is beyond {delta*100:.0f} points in the claimed direction; Busted if inside +/-{delta*100:.0f} or the other way; otherwise Inconclusive. "
               "v1 produced a different kind of label for each hypothesis, so they could not be combined by one rule.")

with tab2:
    acc = pd.DataFrame(res["accuracy"]).rename(columns={"model": "Model", "brier": "Brier (lower is better)", "logloss": "Log loss", "auc": "AUC"})
    st.dataframe(acc.round(4), hide_index=True, use_container_width=True)
    g = res["brier_gain_vs_base"]
    st.caption(f"Trained on {res['train_season']} moves ({res['n_train']}), tested on {res['test_season']} ({res['n_test']}). Brier gain over the base rate: {g[1]:.4f} (95% interval {g[0]:.4f} to {g[2]:.4f}). "
               "The gain over the prior-output-and-minutes model is small and not established. v1 has no prediction accuracy to compare because it never predicted an outcome.")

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
