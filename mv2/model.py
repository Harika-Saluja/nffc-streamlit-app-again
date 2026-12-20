"""Outcome equation:  P(success) = P(R=1 | x) * P(Q=1 | R=1, x).

R = plays at least half of the new club's league minutes.
Q = output score above the median for position x league x season (defined when R=1).
Each part is an L2-regularised logistic regression on standardised features.
"""
import numpy as np
import pandas as pd
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from .verdict import myth_verdict, DELTA, CLAIMED

warnings.filterwarnings("ignore")
GR = ["CB", "FB", "WNG", "FWD"]
LG = ["La Liga", "Serie A", "1. Bundesliga", "Ligue 1"]
IMPUTE = ["D", "B_ppg_prev", "N", "W_cong"]

EFFECTS = {  # key -> (hypothesis, label)
    "H1": "League change (moved league vs stayed)",
    "H2": "Schedule congestion last season (p90 vs p10)",
    "H3": "Age 31 vs age 25",
    "H4": "Squad diversity of new club (p90 vs p10)",
}


class Equation:
    """Fit once on a move table; predict P(R), P(Q|R), P(S) for any rows."""

    def __init__(self, mv, C=0.3):
        mv = mv.reset_index(drop=True)
        self.C = C
        self.imp = {c: mv[c].median() for c in IMPUTE}
        f = self._X(mv)
        self.mu, self.sd = f.mean(), f.std().replace(0, 1)
        self.cols = list(f.columns)

    def _X(self, d):
        d = d.copy()
        for c, v in self.imp.items():
            d[c] = d[c].fillna(v)
        f = pd.DataFrame({"Y_prior": d.Y_prior, "M_prior": d.M_prior, "L": d.L, "age": d.age - 26,
                          "age2": (d.age - 26) ** 2 / 10, "D": d.D, "ppg": d.B_ppg_prev,
                          "logN": np.log1p(d.N), "F": d.F, "Bmiss": d.B_prev_missing, "W_cong": d.W_cong})
        for g in GR:
            f["g_" + g] = (d.grp == g).astype(float)
        for l in LG:
            f["l_" + l] = (d.Bleague == l).astype(float)
        return f

    def Z(self, d):
        return (self._X(d) - self.mu) / self.sd

    def fit(self, d):
        d = d[~((d.R == 1) & d.Q.isna())]
        self.r = LogisticRegression(C=self.C, max_iter=2000).fit(self.Z(d), d.R)
        q = d[(d.R == 1) & d.Q.notna()]
        self.q = LogisticRegression(C=self.C, max_iter=2000).fit(self.Z(q), q.Q.astype(int))
        return self

    def parts(self, d):
        z = self.Z(d)
        pr = self.r.predict_proba(z)[:, 1]
        pq = self.q.predict_proba(z)[:, 1]
        return pr, pq, pr * pq

    def p(self, d):
        return self.parts(d)[2]


def prepare(mv):
    mv = mv.reset_index(drop=True).copy()
    mv["S"] = ((mv.R == 1) & (mv.Q == 1)).astype(int)
    return mv


def drop_bad(mv):
    return mv[~((mv.R == 1) & mv.Q.isna())].reset_index(drop=True)


def contrasts(mv):
    """The four effect contrasts as functions that set a variable to two values."""
    q = {"W_cong": mv.W_cong.quantile([.1, .9]).values, "D": mv.D.quantile([.1, .9]).values}
    return {
        "H1": ("L", 1, 0),
        "H2": ("W_cong", q["W_cong"][1], q["W_cong"][0]),
        "H3": ("age", 31, 25),
        "H4": ("D", q["D"][1], q["D"][0]),
    }


def effects(eq, d, ref):
    """Average marginal effect of each contrast on P(success), over rows d."""
    out = {}
    for h, (col, hi, lo) in contrasts(ref).items():
        a, b = d.copy(), d.copy()
        a[col], b[col] = hi, lo
        out[h] = eq.p(a).mean() - eq.p(b).mean()
    return out


def run_all(mv, reps=400, seed=2, delta=DELTA, progress=None):
    """Accuracy on a time split + effects with a club-clustered bootstrap. Returns a JSON-ready dict."""
    mv = prepare(mv)
    ref = mv
    full = Equation(mv).fit(mv)
    pt = effects(full, drop_bad(mv), ref)
    cl = (mv.B + "|" + mv.season).values
    uc = np.unique(cl)
    ix = {c: np.where(cl == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    bs = []
    dm = drop_bad(mv)
    for i in range(reps):
        pick = rng.choice(uc, len(uc))
        ii = np.concatenate([ix[c] for c in pick])
        try:
            sub = mv.iloc[ii]
            bs.append(effects(Equation(sub).fit(sub), dm, ref))
        except Exception:
            pass
        if progress:
            progress(i + 1, reps)
    bs = pd.DataFrame(bs)
    eff = {}
    for h in EFFECTS:
        lo, hi = float(bs[h].quantile(.025)), float(bs[h].quantile(.975))
        eff[h] = {"label": EFFECTS[h], "effect": float(pt[h]), "low": lo, "high": hi,
                  "claimed_sign": CLAIMED[h], "delta": delta,
                  "verdict": myth_verdict(lo, hi, delta, CLAIMED[h])}
    # accuracy: train on first season, test on last
    seasons = sorted(mv.season.unique())
    tr, te = dm[dm.season == seasons[0]], dm[dm.season == seasons[-1]]
    m = Equation(tr).fit(tr)
    p = m.p(te)
    base = np.full(len(te), tr.S.mean())
    ps_ = Equation(tr).fit(tr)
    prior = LogisticRegression(C=1).fit(ps_.Z(tr)[["Y_prior", "M_prior"]], tr.S)
    pb = prior.predict_proba(ps_.Z(te)[["Y_prior", "M_prior"]])[:, 1]
    rr = np.random.default_rng(seed)
    gain = []
    for _ in range(2000):
        i = rr.integers(0, len(te), len(te))
        y = te.S.values[i]
        gain.append(np.mean((base[i] - y) ** 2) - np.mean((p[i] - y) ** 2))
    acc = [
        {"model": "Base rate only", "brier": brier_score_loss(te.S, base), "logloss": log_loss(te.S, base), "auc": None},
        {"model": "Prior output + minutes only", "brier": brier_score_loss(te.S, pb), "logloss": log_loss(te.S, pb), "auc": roc_auc_score(te.S, pb)},
        {"model": "Final model (one measure per hypothesis)", "brier": brier_score_loss(te.S, p), "logloss": log_loss(te.S, p), "auc": roc_auc_score(te.S, p)},
    ]
    return {"n_moves": int(len(dm)), "n_train": int(len(tr)), "n_test": int(len(te)), "train_season": seasons[0], "test_season": seasons[-1],
            "reps": int(len(bs)), "effects": eff, "accuracy": acc,
            "brier_gain_vs_base": [float(x) for x in np.percentile(gain, [2.5, 50, 97.5])],
            "rates": {"R": float(mv.R.mean()), "Q_given_R": float(mv.Q.mean()), "S": float(mv.S.mean())}}
