import pandas as pd
import streamlit as st
from mv2 import legacy_ui
from mv2.ui import results, pts, OLD, HYP

st.title("Dissertation vs research paper")
res = results()
live = legacy_ui.v1_summary()
rows = []
for h in ["H1", "H2", "H3", "H4"]:
    n = res["effects"][h]
    rows.append({"Hypothesis": HYP[h]["title"], "v1 method": OLD[h]["method"], "v1 result (live)": live[h]["v1"],
                 "v1 on corrected Catapult": live[h]["v1c"] or "n/a",
                 "v2 effect (pts)": f"{pts(n['effect'])} [{pts(n['low'])}, {pts(n['high'])}]", "v2 verdict": n["verdict"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

st.subheader("What changed and why")
st.markdown("""
- **One outcome for all four hypotheses.** v1 used a different outcome each time (post-move metric changes, injury windows, physical clusters, team points per game). v2 uses one: P(success) = P(plays at least half the minutes) x P(above-median output | plays).
- **One method per hypothesis, one verdict rule.** Each hypothesis is one contrast in the same equation, judged by the same interval rule.
- **Intervals, not only p-values.** A verdict can say "no meaningful effect", which a non-significant p-value cannot.
- **Catapult correction.** The raw player-load column is a running total and the acceleration column sums positive and negative values. The corrected columns fix both. Compare the "v1 on corrected Catapult" column with the v1 column: where they differ, the earlier result depended on the uncorrected measure. The dissertation should say so.
- **Catapult in v2.** Not used in the equation, because only 5 of the 517 moves involve a player with Catapult data.
""")
st.subheader("Items to settle before comparing numbers")
for h in ["H1", "H2", "H3", "H4"]:
    if OLD[h]["check"]:
        st.warning(f"{HYP[h]['title']}: {OLD[h]['check']}")
st.caption(f"Dissertation wording is paraphrased from the PDF: {OLD['_source']}")
