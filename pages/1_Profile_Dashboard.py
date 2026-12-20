import pandas as pd
import streamlit as st
from mv2 import data as dt, player_ui
from mv2.ui import moves

st.title("Player profile (v2)")
r = dt.raw()
L, M = r["lineups"], r["matches"]
mv_ids = set(moves().player_id)
players = L.drop_duplicates("player_id")[["player_id", "player_name"]].sort_values("player_name")
players["label"] = players.player_name + players.player_id.map(lambda i: " 🟢" if i in mv_ids else " ⚪")
st.sidebar.caption("🟢 has a summer move analysed by v2 · ⚪ none")
label = st.sidebar.selectbox("Select player", list(players.label))
row = players[players.label == label].iloc[0]
pid, name = int(row.player_id), row.player_name
version = "original"
if dt.has_corrected():
    version = "corrected" if st.sidebar.radio("Catapult data for v1 score", ["Original", "Corrected"]) == "Corrected" else "original"

st.header(name)
career = L[L.player_id == pid].merge(M[["match_id", "season", "competition"]], on="match_id")[["season", "competition", "team_name"]].drop_duplicates().sort_values("season", ascending=False)
bd = L[L.player_id == pid].birth_date.iloc[0]
c1, c2 = st.columns(2)
with c1:
    st.write(f"**Player ID:** {pid}")
    st.write(f"**Birth date:** {bd}")
    s = L[L.player_id == pid]
    st.write(f"**Matches:** {s.match_id.nunique()}   **Minutes:** {int(s.minutes_played.sum())}")
with c2:
    st.write("**Teams and leagues (most recent first):**")
    for x in career.itertuples():
        st.write(f"- {x.season}: **{x.team_name}** ({x.competition})")
st.markdown("---")
player_ui.panel(pid, name, version)
st.caption("v1 averages up to four components with equal weights. v2 gives probabilities from the fitted equation. Their scores are on different scales, so look at the ranking of players, not the numbers.")
