"""The dissertation's methods (v1), ported from the original dashboard pages so they can run next to v2.

Logic is the same as the page code you supplied; only the plumbing changed (pandas instead of DuckDB, no Streamlit).
`load` frames use the original column names: player_id, date, hr_max, sl_sum, a_sum, pl_sum.
Corrected Catapult data is mapped onto those names by `corrected_load` (sl_sum <- sprint_m, a_sum <- accel_m, pl_sum <- player_load).
"""
import numpy as np
import pandas as pd
from scipy import stats

LEAGUE_COUNTRY = {"Premier League": "England", "La Liga": "Spain", "Serie A": "Italy", "1. Bundesliga": "Germany", "Ligue 1": "France"}
STYLE_COLS = ["xg_90", "pass_success_avg", "events_90"]
AGE_BANDS = [15, 23, 28, 33, 100]
AGE_BAND_LABELS = ["≤22", "23-27", "28-32", "33+"]
BUCKET_REP_AGE = {"≤22": 20, "23-27": 25, "28-32": 30, "33+": 35}
DOMAINS = {"Speed": "v_max", "Endurance": "pl_sum", "Explosiveness": "a_sum"}


# ---------------------------------------------------------------- shared tables
def player_seasons(L, M, E):
    X = L.merge(M[["match_id", "season", "competition"]], on="match_id")
    X = X.merge(E[["match_id", "player_id", "xg_sum", "pass_success_mean", "event_count"]], on=["match_id", "player_id"], how="left")
    X["xg_sum"] = X.xg_sum.fillna(0)
    X["event_count"] = X.event_count.fillna(0)
    ps = X.groupby(["player_id", "player_name", "season", "competition"]).agg(
        minutes=("minutes_played", "sum"), xg_total=("xg_sum", "sum"),
        pass_success_avg=("pass_success_mean", "mean"), events_total=("event_count", "sum")).reset_index()
    ok = ps.minutes > 0
    ps["xg_90"] = np.where(ok, ps.xg_total / ps.minutes * 90, np.nan)
    ps["events_90"] = np.where(ok, ps.events_total / ps.minutes * 90, np.nan)
    return ps


def lightweight(L, M):
    return L.merge(M[["match_id", "season", "competition"]], on="match_id")[["player_id", "team_name", "season", "competition"]].drop_duplicates()


def detect_switches(rows):
    seasons = sorted(rows.season.dropna().unique())
    out = []
    for i in range(1, len(seasons)):
        a, b = rows[rows.season == seasons[i - 1]], rows[rows.season == seasons[i]]
        pa, pb = set(a.competition.dropna()), set(b.competition.dropna())
        if pa and pb and not (pa & pb):
            ta, tb = a.team_name.mode(), b.team_name.mode()
            out.append({"from_league": list(pa)[0], "to_league": list(pb)[0], "from_season": seasons[i - 1], "to_season": seasons[i],
                        "from_team": ta.iloc[0] if not ta.empty else None, "to_team": tb.iloc[0] if not tb.empty else None})
    return out


def all_switches(L, M):
    lw = lightweight(L, M)
    return {pid: detect_switches(g) for pid, g in lw.groupby("player_id")}


def ppg_team(M, team, season):
    m = M[(M.season == season) & ((M.home_team == team) | (M.away_team == team))]
    if m.empty:
        return None
    pts = []
    for r in m.itertuples():
        gf, ga = (r.home_score, r.away_score) if r.home_team == team else (r.away_score, r.home_score)
        pts.append(3 if gf > ga else 1 if gf == ga else 0)
    return float(np.mean(pts))


def ppg_player(L, M, pid, season):
    tm = L[L.player_id == pid].merge(M[["match_id", "season", "home_team", "away_team", "home_score", "away_score"]], on="match_id")
    tm = tm[tm.season == season]
    if tm.empty:
        return None
    pts = []
    for r in tm.itertuples():
        gf, ga = (r.home_score, r.away_score) if r.team_name == r.home_team else (r.away_score, r.home_score)
        pts.append(3 if gf > ga else 1 if gf == ga else 0)
    return float(np.mean(pts))


# ---------------------------------------------------------------- H1
def h1_move(ps, L, M, pid, sw):
    p = ps[ps.player_id == pid]
    before, after = p[p.season == sw["from_season"]], p[p.season == sw["to_season"]]
    out = {"pid": pid, **sw, "verdict": None, "style_similarity": None, "ppg_before": None, "ppg_after": None, "pct": {}}
    if before.empty or after.empty:
        return out
    ps_ = ps[ps.season == sw["to_season"]]
    a = before[STYLE_COLS].iloc[0].fillna(0).values
    b = ps_[STYLE_COLS].mean().fillna(0).values
    if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
        out["style_similarity"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out["ppg_before"] = ppg_player(L, M, pid, sw["from_season"])
    out["ppg_after"] = ppg_player(L, M, pid, sw["to_season"])
    for c in STYLE_COLS:
        x, y = before[c].iloc[0], after[c].iloc[0]
        if pd.notna(x) and pd.notna(y) and x != 0:
            out["pct"][c] = (y - x) / abs(x) * 100
    v = list(out["pct"].values())
    if v:
        out["verdict"] = "Positive" if all(x > 0 for x in v) else "Negative" if all(x < 0 for x in v) else "Mixed"
    return out


def h1_pooled(ps, L, M):
    sw = all_switches(L, M)
    rows = []
    for pid, lst in sw.items():
        for s in lst:
            r = h1_move(ps, L, M, pid, s)
            rows.append({"player_id": pid, **{k: r[k] for k in ("from_league", "to_league", "from_season", "to_season", "verdict", "ppg_before", "ppg_after")}})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["ppg_change"] = d.ppg_after - d.ppg_before
    return d


# ---------------------------------------------------------------- H2
def _to_day(x):
    """activity_start is stored as epoch seconds; accept real timestamps too."""
    if pd.api.types.is_numeric_dtype(x):
        t = pd.to_datetime(x, unit="s")
    else:
        t = pd.to_datetime(x)
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_localize(None)
    return t.dt.normalize()


def corrected_load(C, links):
    """Corrected Catapult sessions -> original column names, linked to StatsBomb ids via the v2 links file."""
    lk = links.dropna(subset=["statsbomb_player_id"]).copy()
    lk["statsbomb_player_id"] = lk.statsbomb_player_id.astype(int)
    d = C.merge(lk[["athlete_id", "statsbomb_player_id"]], on="athlete_id")
    return pd.DataFrame({"player_id": d.statsbomb_player_id, "date": _to_day(d.activity_start),
                         "hr_max": d.hr_max, "sl_sum": d.sprint_m, "a_sum": d.accel_m, "pl_sum": d.player_load, "v_max": d.v_max})


def original_load(Cold, xwalk):
    x = xwalk.dropna(subset=["statsbomb_player_id"])
    d = Cold.merge(x[["athlete_id", "statsbomb_player_id"]], on="athlete_id")
    d = d.rename(columns={"statsbomb_player_id": "player_id"})
    d["date"] = pd.to_datetime(d["date"])
    return d[["player_id", "date", "hr_max", "sl_sum", "a_sum", "pl_sum", "v_max"]]


def injury_frame(I):
    d = I.dropna(subset=["statsbomb_id"]).drop(columns=["player_id"], errors="ignore").rename(columns={"statsbomb_id": "player_id", "from": "injury_start", "until": "injury_end"})
    d = d[["player_id", "injury_start", "injury_end"]].reset_index(drop=True)
    d["injury_start"] = pd.to_datetime(d.injury_start)
    d["injury_end"] = pd.to_datetime(d.injury_end)
    return d


def h2_windows(load, inj, window_days, follow_days):
    load = load.copy()
    load["date"] = pd.to_datetime(load["date"])
    rows = []
    for pid, s in load.groupby("player_id"):
        s = s.sort_values("date").set_index("date")
        pi = inj[inj.player_id == pid]
        w = s[["sl_sum", "a_sum", "pl_sum"]].rolling(f"{window_days}D").sum()
        w["hr_max"] = s["hr_max"].rolling(f"{window_days}D").max().values  # values: same-day sessions give duplicate dates
        w = w.reset_index()
        w["player_id"] = pid
        for r in pi.itertuples():
            w = w[~((w.date >= r.injury_start) & (w.date <= r.injury_end))]
        w["injury_occurred"] = 0
        for r in pi.itertuples():
            w.loc[(w.date < r.injury_start) & (w.date >= r.injury_start - pd.Timedelta(days=follow_days)), "injury_occurred"] = 1
        rows.append(w)
    w = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return w.dropna(subset=["sl_sum", "a_sum", "pl_sum", "hr_max"]) if not w.empty else w


def h2_tests(w):
    """Mann-Whitney per metric and the four-metric logistic regression (statsmodels, as in the dissertation)."""
    out = {"n_windows": len(w), "n_injury": int(w.injury_occurred.sum()), "mw": {}, "logit": None}
    if out["n_injury"] < 10 or len(w) - out["n_injury"] < 10:
        return out
    for c in ["sl_sum", "a_sum", "pl_sum", "hr_max"]:
        a, b = w[w.injury_occurred == 1][c], w[w.injury_occurred == 0][c]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rb = 1 - 2 * u / (len(a) * len(b))
        out["mw"][c] = {"p": float(p), "effect": float(rb), "verdict": "SUPPORTED" if p < .05 and rb > 0 else "NOT SUPPORTED" if p < .05 else "INCONCLUSIVE"}
    import statsmodels.formula.api as smf
    m = smf.logit("injury_occurred ~ sl_sum + a_sum + pl_sum + hr_max", data=w).fit(disp=0)
    ci = m.conf_int()
    t = pd.DataFrame({"coef": m.params, "pval": m.pvalues, "ci_low": ci[0], "ci_high": ci[1]}).drop("Intercept")
    t["odds_ratio"] = np.exp(t.coef)
    t["or_ci_low"] = np.exp(t.ci_low)
    t["or_ci_high"] = np.exp(t.ci_high)
    out["logit"] = t
    sig = t[t.pval < .05]
    out["significant"] = sig.index.tolist()
    out["logit_verdict"] = "SUPPORTED" if len(sig) and (sig.odds_ratio > 1).any() else "NOT SUPPORTED" if len(sig) else "INCONCLUSIVE"
    return out


def h2_acwr(load, inj, col, follow_days):
    load = load.copy()
    load["date"] = pd.to_datetime(load["date"])
    rows = []
    for pid, s in load.groupby("player_id"):
        s = s.sort_values("date").set_index("date")
        pi = inj[inj.player_id == pid]
        acute = s[[col]].rolling("7D").sum() / 7
        chronic = s[[col]].shift(freq="7D").rolling("21D").sum() / 21
        acute, chronic = acute.groupby(level=0).last(), chronic.groupby(level=0).last()  # one row per date
        a = acute.join(chronic, lsuffix="_acute", rsuffix="_chronic").reset_index()
        a.columns = ["date", "acute", "chronic"]
        a["acwr"] = a.acute / a.chronic
        a["player_id"] = pid
        a = a.replace([np.inf, -np.inf], np.nan).dropna(subset=["acwr"])
        for r in pi.itertuples():
            a = a[~((a.date >= r.injury_start) & (a.date <= r.injury_end))]
        a["injury_occurred"] = 0
        for r in pi.itertuples():
            a.loc[(a.date < r.injury_start) & (a.date >= r.injury_start - pd.Timedelta(days=follow_days)), "injury_occurred"] = 1
        rows.append(a)
    a = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if a.empty or len(a) < 50:
        return None
    labels = ["<0.8 (undertrained)", "0.8-1.0", "1.0-1.3 (safe)", "1.3-1.5 (caution)", "1.5-2.0 (spike)", ">2.0 (high spike)"]
    a["bin"] = pd.cut(a.acwr, bins=[0, .8, 1.0, 1.3, 1.5, 2.0, 10], labels=labels)
    b = a.groupby("bin", observed=True).agg(rate=("injury_occurred", "mean"), n=("injury_occurred", "count"), inj=("injury_occurred", "sum")).reset_index()
    b["ci95"] = 1.96 * np.sqrt(b.rate * (1 - b.rate) / b.n)
    return b


# ---------------------------------------------------------------- H3
def age_sessions(load, L):
    bd = L.drop_duplicates("player_id")[["player_id", "birth_date"]].copy()
    bd["birth_date"] = pd.to_datetime(bd.birth_date)
    s = load.merge(bd, on="player_id", how="left")
    s["date"] = pd.to_datetime(s.date)
    s["age"] = (s.date - s.birth_date).dt.days / 365.25
    s = s.dropna(subset=["age"])
    s = s[(s.age >= 15) & (s.age <= 45)].copy()
    s["age_bucket"] = pd.cut(s.age, bins=AGE_BANDS, labels=AGE_BAND_LABELS, right=False)
    pos = L[L.primary_position.notna()].groupby(["player_id", "primary_position"]).size().reset_index(name="n")
    modal = pos.sort_values("n", ascending=False).drop_duplicates("player_id").set_index("player_id").primary_position
    s["position"] = s.player_id.map(modal)
    return s


def h3_domains(sessions, mixed=True):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    res = {}
    for dom, col in DOMAINS.items():
        d = sessions.dropna(subset=[col, "position"]).copy()
        if d.empty:
            continue
        d["z"] = d.groupby("position")[col].transform(lambda s: (s - s.mean()) / s.std() if s.std() > 0 else 0)
        d = d[d.z.abs() < 3]
        if len(d) < 30 or d.player_id.nunique() < 10:
            continue
        X = d[["z"]].values
        sil = {}
        for k in [2, 3, 4]:
            lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
            if len(set(lab)) > 1:
                sil[k] = silhouette_score(X, lab)
        k = max(sil, key=sil.get) if sil else 3
        d["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        cs = d.groupby("cluster").agg(mean_age=("age", "mean"), mean_z=("z", "mean"), n=("z", "count")).sort_values("mean_z", ascending=False)
        peak = float(cs.iloc[0].mean_age)
        groups = [d[d.cluster == c].z.values for c in cs.index]
        f, p = stats.f_oneway(*groups)
        gm = d.z.mean()
        eta = sum(len(g) * (g.mean() - gm) ** 2 for g in groups) / sum((d.z - gm) ** 2)
        r = {"peak_age": peak, "n_clusters": int(k), "anova_p": float(p), "eta_sq": float(eta), "cluster_mean_ages": cs.mean_age.round(1).tolist(), "n_sessions": int(len(d)), "mixed": None}
        if mixed:
            try:
                import statsmodels.formula.api as smf
                m = smf.mixedlm("z ~ C(age_bucket) + C(position)", data=d, groups=d["player_id"]).fit()
                rows = [{"Age bucket": i.split("T.")[-1].rstrip("]"), "Effect vs <=22": float(m.params[i]), "p": float(m.pvalues[i])} for i in m.params.index if i.startswith("C(age_bucket)")]
                r["mixed"] = pd.DataFrame(rows)
            except Exception as e:
                r["mixed_error"] = str(e)
        res[dom] = r
    return res


# ---------------------------------------------------------------- H4
def h4_all(L, M, E, metric="xg_90"):
    raw = L[L.minutes_played >= 45].merge(M[["match_id", "season", "competition", "match_date"]], on="match_id")
    raw = raw.merge(E[["match_id", "player_id", "xg_sum", "pass_success_mean", "event_count"]], on=["match_id", "player_id"], how="left")
    raw["xg_sum"] = raw.xg_sum.fillna(0)
    raw["match_date"] = pd.to_datetime(raw.match_date)
    raw["birth_date"] = pd.to_datetime(raw.birth_date)
    raw["age_at_match"] = (raw.match_date - raw.birth_date).dt.days / 365.25
    raw["xg_90"] = raw.xg_sum / raw.minutes_played * 90
    raw["home_country"] = raw.competition.map(LEAGUE_COUNTRY)
    raw["is_foreign"] = raw.country.notna() & (raw.country != raw.home_country)
    ts = raw.groupby(["team_name", "season", "competition"]).country.apply(lambda s: 1 - sum(s.value_counts(normalize=True) ** 2)).reset_index(name="blau_diversity")
    ppg = {}
    for r in M.itertuples():
        for t, gf, ga in ((r.home_team, r.home_score, r.away_score), (r.away_team, r.away_score, r.home_score)):
            ppg.setdefault((t, r.season), []).append(3 if gf > ga else 1 if gf == ga else 0)
    ts["ppg"] = [float(np.mean(ppg[(a, b)])) if (a, b) in ppg else np.nan for a, b in zip(ts.team_name, ts.season)]
    ts = ts.dropna(subset=["ppg", "blau_diversity"])
    out = {"n_team_seasons": len(ts)}
    if len(ts) >= 10:
        rho, p = stats.spearmanr(ts.blau_diversity, ts.ppg)
        out.update(rho=float(rho), p=float(p), team_verdict="SIGNIFICANT RELATIONSHIP" if p < .05 else "NO SIGNIFICANT RELATIONSHIP")
    first = raw.groupby(["player_id", "team_name"]).season.min().reset_index(name="first_season_at_team")
    nc = raw.merge(first, on=["player_id", "team_name"])
    nc = nc[nc.season == nc.first_season_at_team]
    sg = nc.groupby(["team_name", "season"]).player_id.nunique().reset_index(name="n_new_signings")
    nc = nc.merge(sg, on=["team_name", "season"])
    ind = nc.groupby(["player_id", "player_name", "team_name", "season", "is_foreign", "n_new_signings"]).agg(performance=(metric, "mean"), age=("age_at_match", "mean")).reset_index().dropna(subset=["performance", "age"])
    ind["is_foreign_int"] = ind.is_foreign.astype(int)
    out["n_newcomers"] = len(ind)
    out["ind_verdict"] = "NOT COMPUTED"
    if len(ind) >= 30 and ind.team_name.nunique() >= 5:
        try:
            import statsmodels.formula.api as smf
            m = smf.ols("performance ~ is_foreign_int * age + is_foreign_int * n_new_signings", data=ind).fit(cov_type="cluster", cov_kwds={"groups": ind.team_name})
            out["ols"] = pd.DataFrame({"coef": m.params, "std_err": m.bse, "pval": m.pvalues}).drop("Intercept")
            p1, p2 = m.pvalues.get("is_foreign_int:age"), m.pvalues.get("is_foreign_int:n_new_signings")
            out["ind_verdict"] = "SIGNIFICANT INTERACTION FOUND" if (p1 < .05 or p2 < .05) else "NO SIGNIFICANT INTERACTION"
        except Exception as e:
            out["ols_error"] = str(e)
    out["team_season"] = ts
    return out


# ---------------------------------------------------------------- v1 signing score (Profile / Myth Verdict pages)
def v1_signing_score(pid, ps, L, M, sessions_age, load_for_acwr):
    """Same four components and equal-weight average as the original pages."""
    comps, detail = {}, {}
    sw = detect_switches(lightweight(L[L.player_id == pid], M))
    if sw:
        mv = sw[-1]
        r = h1_move(ps, L, M, pid, mv)
        sub = []
        if r["style_similarity"] is not None:
            sub.append(r["style_similarity"] * 100)
        o, n = ppg_team(M, mv["from_team"], mv["from_season"]), ppg_team(M, mv["to_team"], mv["to_season"])
        if o is not None and n is not None:
            sub.append(100 if n >= o else 30)
        if r["pct"]:
            sub.append(min(100, max(0, 50 + float(np.mean(list(r["pct"].values()))))))
        comps["League move quality"] = float(np.mean(sub)) if sub else 50.0
        detail["move"] = mv
    s = sessions_age
    if s is not None and (s.player_id == pid).any():
        pa = s[s.player_id == pid].age.max()
        pb = str(pd.cut([pa], bins=AGE_BANDS, labels=AGE_BAND_LABELS, right=False)[0])
        sc = {}
        for dom, col in DOMAINS.items():
            bm = s.dropna(subset=[col]).groupby("age_bucket", observed=True)[col].mean()
            if bm.empty:
                continue
            sc[dom] = max(0, 100 - abs(BUCKET_REP_AGE[str(bm.idxmax())] - BUCKET_REP_AGE[pb]) * 10)
        if sc:
            comps["Age readiness"] = float(np.mean(list(sc.values())))
            detail["age"] = pa
    if load_for_acwr is not None:
        x = load_for_acwr[load_for_acwr.player_id == pid].sort_values("date")
        if len(x) >= 28:
            x = x.set_index("date")
            acute = x.sl_sum.rolling("7D").sum().iloc[-1] / 7
            chronic = x.sl_sum.rolling("21D").sum().iloc[-1] / 21
            if pd.notna(chronic) and chronic != 0:
                a = acute / chronic
                comps["Injury-risk safety"] = 100 if 1.0 <= a <= 1.3 else 65 if (0.8 <= a < 1.0 or 1.3 < a <= 1.5) else 25
                detail["acwr"] = float(a)
    pdt = ps[ps.player_id == pid].sort_values("season")
    if not pdt.empty:
        last = pdt.iloc[-1]
        peers = ps[(ps.season == last.season) & (ps.competition == last.competition)].xg_90.dropna()
        if len(peers) >= 5 and pd.notna(last.xg_90):
            comps["Current performance percentile"] = float((peers < last.xg_90).mean() * 100)
    overall = float(np.mean(list(comps.values()))) if comps else None
    return {"overall": overall, "components": comps, "detail": detail}
