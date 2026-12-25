"""Build player-level data: output score Y per player-season, and the table of summer moves.
New columns for the learned features: Ld (league style distance), Dom and NatN (squad composition)."""
import numpy as np
import pandas as pd

SPEC = {
    "FWD": ["npxg", "xa", "shots", "obv", "dribbles_completed"],
    "WNG": ["npxg", "xa", "dribbles_completed", "progressive_carries", "passes_into_box", "obv"],
    "MID": ["progressive_passes", "passes_into_box", "xa", "progressive_carries", "recoveries", "pressures", "obv"],
    "FB": ["progressive_passes", "progressive_carries", "passes_into_box", "tackles", "interceptions", "obv"],
    "CB": ["aerials_won", "clearances", "interceptions", "blocks", "progressive_passes", "obv"],
}
MEAS = ["npxg", "xa", "shots", "dribbles_completed", "obv", "progressive_carries", "progressive_passes",
        "passes_into_box", "recoveries", "pressures", "tackles", "interceptions", "aerials_won", "clearances", "blocks"]
HOME = {"Premier League": "England", "La Liga": "Spain", "Serie A": "Italy", "1. Bundesliga": "Germany", "Ligue 1": "France"}


def _group(p):
    if pd.isna(p):
        return None
    if p == "Goalkeeper":
        return "GK"
    if "Center Back" in p:
        return "CB"
    if "Back" in p:
        return "FB"
    if "Midfield" in p:
        return "MID"
    if "Wing" in p:
        return "WNG"
    return "FWD"


def build_moves(matches, lineups, events):
    """matches, lineups, events_v2 -> (moves, player_season). Same logic as the validated analysis."""
    M = matches.copy()
    M["date"] = pd.to_datetime(M.match_date)
    L = lineups.merge(M[["match_id", "date", "season", "competition"]], on="match_id")
    L["grp"] = L.primary_position.map(_group)

    ts = L.groupby(["season", "team_name"]).agg(n_matches=("match_id", "nunique"), league=("competition", "first")).reset_index()
    pts = []
    for r in M.itertuples():
        h, a = r.home_score, r.away_score
        pts += [(r.season, r.home_team, 3 if h > a else 1 if h == a else 0),
                (r.season, r.away_team, 3 if a > h else 1 if h == a else 0)]
    pts = pd.DataFrame(pts, columns=["season", "team_name", "pts"]).groupby(["season", "team_name"]).pts.sum().reset_index()
    ts = ts.merge(pts, on=["season", "team_name"])
    ts["ppg"] = ts.pts / ts.n_matches

    rank = L.drop_duplicates(["match_id", "team_name"])[["season", "team_name", "match_id", "date"]].sort_values("date")
    rank["rk"] = rank.groupby(["season", "team_name"]).cumcount() + 1
    L = L.merge(rank[["season", "team_name", "match_id", "rk"]], on=["season", "team_name", "match_id"])

    V = events.drop(columns=["season", "competition"], errors="ignore").merge(
        L[["match_id", "player_id", "team_name", "season", "competition", "minutes_played"]],
        on=["match_id", "player_id"], how="inner")
    ps = V.groupby(["player_id", "season", "team_name", "competition"])[MEAS + ["minutes_played"]].sum().reset_index()
    pos = (L[L.minutes_played > 0].groupby(["player_id", "season", "team_name", "grp"]).minutes_played.sum().reset_index()
           .sort_values("minutes_played").drop_duplicates(["player_id", "season", "team_name"], keep="last")
           [["player_id", "season", "team_name", "grp"]])
    ps = ps.merge(pos, on=["player_id", "season", "team_name"])
    ps = ps[ps.grp != "GK"].copy()
    for m in MEAS:
        ps[m] = ps[m] / ps.minutes_played * 90

    ref = ps[ps.minutes_played >= 450]
    ps["Y"] = np.nan
    for (g, se, lg), d in ref.groupby(["grp", "season", "competition"]):
        idx = ps[(ps.grp == g) & (ps.season == se) & (ps.competition == lg)].index
        z = pd.DataFrame({m: (ps.loc[idx, m] - d[m].mean()) / d[m].std() for m in SPEC[g]})
        ps.loc[idx, "Y"] = z.mean(axis=1)
    med = (ps[ps.minutes_played >= 450].groupby(["grp", "season", "competition"]).Y.median()
           .rename("Ymed").reset_index())
    ps = ps.merge(med, on=["grp", "season", "competition"], how="left")

    mins = L.groupby(["player_id", "season", "team_name"]).agg(m=("minutes_played", "sum"), c=("country", "first")).reset_index()

    def blau(d):
        p = d.c.value_counts(normalize=True)
        return 1 - (p ** 2).sum()
    div = mins[mins.m >= 450].groupby(["season", "team_name"]).apply(blau, include_groups=False).rename("blau").reset_index()

    # squad composition of each club-season (feeds the H4 squad-type clustering)
    mm = mins[mins.m >= 450].merge(ts[["season", "team_name", "league"]], on=["season", "team_name"], how="left")
    mm["dom"] = (mm.c == mm.league.map(HOME)).astype(float)
    comp = mm.groupby(["season", "team_name"]).agg(Dom=("dom", "mean"), NatN=("c", "nunique")).reset_index()

    # league style profile per league-season (H1): mean per-90 output of regular players, standardised across league-seasons
    refp = ps[ps.minutes_played >= 450]
    prof = refp.groupby(["season", "competition"])[MEAS].mean()
    prof = (prof - prof.mean()) / prof.std().replace(0, 1)
    style = {k: v.values for k, v in prof.iterrows()}

    fa = (L.sort_values(["date", "match_id"]).drop_duplicates(["player_id", "season"])
          [["player_id", "season", "team_name", "rk", "birth_date", "country", "competition"]]
          .rename(columns={"team_name": "B", "rk": "first_rk", "competition": "Bleague"}))
    prevteams = L.groupby(["player_id", "season"]).team_name.agg(set).rename("teams").reset_index()
    order = sorted(L.season.unique())
    prv = dict(zip(order[1:], order[:-1]))
    fa["prev"] = fa.season.map(prv)
    fa = fa[fa.prev.notna()].merge(prevteams.rename(columns={"season": "prev", "teams": "prevteams"}),
                                   on=["player_id", "prev"], how="left")
    fa["arrival"] = fa.apply(lambda r: (r.first_rk <= 5) and (not isinstance(r.prevteams, set) or r.B not in r.prevteams), axis=1)
    ncnt = fa[fa.arrival].groupby(["season", "B"]).size().rename("n_arr").reset_index()

    main = ps.sort_values("minutes_played").drop_duplicates(["player_id", "season"], keep="last")
    A = (main[main.minutes_played >= 450][["player_id", "season", "team_name", "competition", "minutes_played", "Y", "grp"]]
         .rename(columns={"season": "prev", "team_name": "A", "competition": "Aleague", "minutes_played": "A_min", "Y": "Y_prior"}))
    mv = fa[fa.arrival & fa.prevteams.notna()].merge(A, on=["player_id", "prev"])
    mv = mv[mv.A != mv.B]
    mv = mv.merge(ts[["season", "team_name", "n_matches", "league"]].rename(
        columns={"team_name": "B", "n_matches": "B_matches", "league": "Bl"}), on=["season", "B"])
    mv = mv.merge(ts[["season", "team_name", "n_matches"]].rename(
        columns={"season": "prev", "team_name": "A", "n_matches": "A_matches"}), on=["prev", "A"])
    mv["M_prior"] = (mv.A_min / (90 * mv.A_matches)).clip(0, 1.2)
    bm = (L.groupby(["player_id", "season", "team_name"]).minutes_played.sum().rename("B_min").reset_index()
          .rename(columns={"team_name": "B"}))
    mv = mv.merge(bm, on=["player_id", "season", "B"], how="left")
    mv["B_min"] = mv.B_min.fillna(0)
    mv["share"] = mv.B_min / (90 * mv.B_matches)
    mv["R"] = (mv.share >= 0.5).astype(int)
    mv = mv.merge(ps[["player_id", "season", "team_name", "Y", "Ymed"]].rename(
        columns={"team_name": "B", "Y": "Y_new", "Ymed": "Ymed_new"}), on=["player_id", "season", "B"], how="left")
    mv["Q"] = np.where(mv.R == 1, (mv.Y_new > mv.Ymed_new).astype(float), np.nan)
    mv.loc[(mv.R == 1) & mv.Y_new.isna(), "Q"] = np.nan
    mv["L"] = (mv.Aleague != mv.Bleague).astype(int)
    mv["age"] = (pd.to_datetime(mv.season.str[:4] + "-08-01") - pd.to_datetime(mv.birth_date)).dt.days / 365.25
    mv["F"] = (mv.country != mv.Bleague.map(HOME)).astype(int)
    mv = mv.merge(div.rename(columns={"season": "prev", "team_name": "B", "blau": "D"}), on=["prev", "B"], how="left")
    mv = mv.merge(comp.rename(columns={"season": "prev", "team_name": "B"}), on=["prev", "B"], how="left")

    def _ld(r):
        a, b = style.get((r.prev, r.Aleague)), style.get((r.prev, r.Bleague))
        if r.Aleague == r.Bleague:
            return 0.0
        return float(np.sqrt(np.mean((a - b) ** 2))) if a is not None and b is not None else np.nan
    mv["Ld"] = mv.apply(_ld, axis=1)  # style distance between origin and destination league, season before the move
    pp = ts[["season", "team_name", "ppg"]].rename(columns={"season": "prev", "team_name": "B", "ppg": "B_ppg_prev"})
    mv = mv.merge(pp, on=["prev", "B"], how="left")
    mv = mv.merge(ncnt, on=["season", "B"], how="left")
    mv["N"] = mv.n_arr.fillna(1) - 1
    mv["B_prev_missing"] = mv.D.isna().astype(int)

    # workload: appearances in the previous season within <=3 days of the one before, >=45 min
    a = L[L.minutes_played > 0].sort_values(["player_id", "date"]).copy()
    a["gap"] = a.groupby(["player_id", "season"]).date.diff().dt.days
    a["cong"] = ((a.gap <= 3) & (a.minutes_played >= 45)).astype(int)
    cg = a.groupby(["player_id", "season"]).agg(W_cong=("cong", "sum")).reset_index().rename(columns={"season": "prev"})
    mv = mv.merge(cg, on=["player_id", "prev"], how="left")
    mv.loc[mv.B_prev_missing == 1, "N"] = np.nan
    mv.loc[mv.B_prev_missing == 1, ["Dom", "NatN"]] = np.nan
    names = lineups.drop_duplicates("player_id")[["player_id", "player_name"]]
    mv = mv.merge(names, on="player_id", how="left")
    return mv.reset_index(drop=True), ps