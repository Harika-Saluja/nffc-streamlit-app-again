"""Cached loaders for the original and rebuilt parquet files. Folder: MV2_DATA (default ./data)."""
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from . import legacy as lg

DATA = Path(os.environ.get("MV2_DATA", "data"))


def _p(name):
    return DATA / name


@st.cache_data
def raw():
    rd = lambda n: pd.read_parquet(_p(n)) if _p(n).exists() else None
    d = dict(lineups=rd("lineups.parquet"), matches=rd("matches.parquet"), events=rd("events.parquet"), catapult=rd("catapult.parquet"),
             xwalk=rd("identity_crosswalk.parquet"), injuries=rd("injuries.parquet"), catapult_v2=rd("catapult_sessions_v2.parquet"),
             injuries_v2=rd("injuries_v2.parquet"))
    d["links"] = pd.read_csv(_p("catapult_links_v2.csv")) if _p("catapult_links_v2.csv").exists() else None
    return d


def has_corrected():
    r = raw()
    return all(r[k] is not None for k in ("catapult_v2", "injuries_v2", "links"))


@st.cache_data
def ps_v1():
    r = raw()
    return lg.player_seasons(r["lineups"], r["matches"], r["events"])


@st.cache_data
def loads():
    """{'original': (load, injuries), 'corrected': (load, injuries) or None}"""
    r = raw()
    out = {"original": (lg.original_load(r["catapult"], r["xwalk"]), lg.injury_frame(r["injuries"]))}
    out["corrected"] = (lg.corrected_load(r["catapult_v2"], r["links"]), lg.injury_frame(r["injuries_v2"])) if has_corrected() else None
    return out


@st.cache_data
def h1_pool():
    r = raw()
    return lg.h1_pooled(ps_v1(), r["lineups"], r["matches"])


@st.cache_data
def h2_run(version, window, follow):
    load, inj = loads()[version]
    w = lg.h2_windows(load, inj, window, follow)
    try:
        t = lg.h2_tests(w)
    except Exception as e:  # statsmodels missing, etc.
        t = {"n_windows": len(w), "n_injury": int(w.injury_occurred.sum()), "mw": {}, "logit": None, "error": str(e)}
        for c in ["sl_sum", "a_sum", "pl_sum", "hr_max"]:
            from scipy import stats
            a, b = w[w.injury_occurred == 1][c], w[w.injury_occurred == 0][c]
            if len(a) >= 10:
                u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                rb = 1 - 2 * u / (len(a) * len(b))
                t["mw"][c] = {"p": float(p), "effect": float(rb), "verdict": "SUPPORTED" if p < .05 and rb > 0 else "NOT SUPPORTED" if p < .05 else "INCONCLUSIVE"}
    return t


@st.cache_data
def h2_acwr_run(version, col, follow):
    load, inj = loads()[version]
    return lg.h2_acwr(load, inj, col, follow)


@st.cache_data
def h3_run(version):
    load, _ = loads()[version]
    s = lg.age_sessions(load, raw()["lineups"])
    return lg.h3_domains(s), s


@st.cache_data
def h4_run():
    r = raw()
    return lg.h4_all(r["lineups"], r["matches"], r["events"])
