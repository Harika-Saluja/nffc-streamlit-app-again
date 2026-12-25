"""Outcome equation:  P(success) = P(R=1 | x) * P(Q=1 | R=1, x).

R = plays at least half of the new club's league minutes.
Q = output score above the median for position x league x season (defined when R=1).

Each factor is estimated by five fixed learners (logistic regression, gradient boosting, SVM, small neural net, kNN)
and the equation uses the equal-weight average of their probabilities (the ensemble).
Learned feature builders, fitted on the rows given to Equation only and never on outcomes:
  H1  league style distance Ld (distance between the origin and destination league profiles)
  H3  a flexible age curve, read from the learners (age and age^2 inputs, boosting/SVM/NN/kNN bend freely)
  H4  squad type: k-means on the destination club's composition (Blau diversity, domestic share, number of nations)
  H2  schedule congestion W_cong (a count, no learning needed)
Each hypothesis is one contrast: switch the input, average the change in predicted P(success).
"""
import numpy as np
import pandas as pd
import warnings
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from .verdict import myth_verdict, agreement_verdict, DELTA, CLAIMED

warnings.filterwarnings("ignore")
GR = ["CB", "FB", "WNG", "FWD"]
LG = ["La Liga", "Serie A", "1. Bundesliga", "Ligue 1"]
IMPUTE = ["D", "B_ppg_prev", "N", "W_cong", "Dom", "NatN"]
K_TYPES = 3
ENSEMBLE = "Ensemble"

# Fixed in advance. No tuning on any test data.
LEARNERS = {
    "Logistic regression": lambda: LogisticRegression(C=0.3, max_iter=2000),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.08, min_samples_leaf=20,
                                                                l2_regularization=1.0, random_state=0),
    "SVM (RBF)": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0),
    "Neural net": lambda: MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0, max_iter=600, random_state=0),
    "kNN": lambda: KNeighborsClassifier(n_neighbors=25),
}

EFFECTS = {
    "H1": "League change (moved league vs stayed)",
    "H2": "Schedule congestion last season (p90 vs p10)",
    "H3": "Age 31 vs age 25",
    "H4": "Squad composition of new club (high vs low diversity)",
}


def _clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


class Equation:
    """Fit once on a move table; predict P(R), P(Q|R), P(S) for any rows, per learner and as an ensemble."""

    def __init__(self, mv, learners=None):
        mv = mv.reset_index(drop=True)
        self.names = list(learners or LEARNERS)
        self.imp = {c: mv[c].median() for c in IMPUTE}
        # H4: squad types, learned from the destination clubs' composition (unsupervised, no outcomes)
        comp = self._comp(mv).drop_duplicates()
        self.cm, self.cs = comp.mean(), comp.std().replace(0, 1)
        self.km = KMeans(n_clusters=K_TYPES, n_init=10, random_state=0).fit(((comp - self.cm) / self.cs).values)
        f = self._X(mv)
        self.mu, self.sd = f.mean(), f.std().replace(0, 1)
        self.cols = list(f.columns)

    def _filled(self, d):
        d = d.copy()
        for c, v in self.imp.items():
            d[c] = d[c].fillna(v)
        return d

    def _comp(self, d):
        d = self._filled(d)
        return d[["D", "Dom", "NatN"]].astype(float).reset_index(drop=True)

    def _X(self, d):
        d = self._filled(d).reset_index(drop=True)
        f = pd.DataFrame({"Y_prior": d.Y_prior, "M_prior": d.M_prior, "L": d.L, "Ld": d.Ld.fillna(0), "age": d.age - 26,
                          "age2": (d.age - 26) ** 2 / 10, "D": d.D, "Dom": d.Dom, "NatN": d.NatN,
                          "ppg": d.B_ppg_prev, "logN": np.log1p(d.N), "F": d.F, "Bmiss": d.B_prev_missing, "W_cong": d.W_cong})
        t = self.km.predict(((self._comp(d) - self.cm) / self.cs).values)
        for k in range(K_TYPES):
            f[f"type_{k}"] = (t == k).astype(float)
        for g in GR:
            f["g_" + g] = (d.grp == g).astype(float)
        for l in LG:
            f["l_" + l] = (d.Bleague == l).astype(float)
        return f

    def Z(self, d):
        return (self._X(d) - self.mu) / self.sd

    def fit(self, d):
        d = d[~((d.R == 1) & d.Q.isna())]
        z = self.Z(d).values
        q = d[(d.R == 1) & d.Q.notna()]
        zq = self.Z(q).values
        self.r = {n: LEARNERS[n]().fit(z, d.R.values) for n in self.names}
        self.q = {n: LEARNERS[n]().fit(zq, q.Q.astype(int).values) for n in self.names}
        return self

    def parts_by(self, d):
        """{learner or Ensemble: (P(R), P(Q|R), P(S))}"""
        z = self.Z(d).values
        out = {}
        for n in self.names:
            pr, pq = self.r[n].predict_proba(z)[:, 1], self.q[n].predict_proba(z)[:, 1]
            out[n] = (pr, pq, pr * pq)
        pr = np.mean([v[0] for v in out.values()], axis=0)
        pq = np.mean([v[1] for v in out.values()], axis=0)
        out[ENSEMBLE] = (pr, pq, pr * pq)
        return out

    def parts(self, d):
        return self.parts_by(d)[ENSEMBLE]

    def p(self, d):
        return self.parts(d)[2]

    def p_by(self, d):
        return {k: v[2] for k, v in self.parts_by(d).items()}


def prepare(mv):
    mv = mv.reset_index(drop=True).copy()
    mv["S"] = ((mv.R == 1) & (mv.Q == 1)).astype(int)
    return mv


def drop_bad(mv):
    return mv[~((mv.R == 1) & mv.Q.isna())].reset_index(drop=True)


def contrasts(mv):
    """The four contrasts: hypothesis -> (columns set to the 'high' values, columns set to the 'low' values)."""
    ch = mv[mv.L == 1].Ld.mean()
    lo, hi = mv.D.quantile([.1, .9]).values
    low_g, high_g = mv[mv.D <= lo], mv[mv.D >= hi]
    comp = lambda g: {c: float(g[c].mean()) for c in ["D", "Dom", "NatN"]}
    w = mv.W_cong.quantile([.1, .9]).values
    return {
        "H1": ({"L": 1, "Ld": ch}, {"L": 0, "Ld": 0.0}),
        "H2": ({"W_cong": w[1]}, {"W_cong": w[0]}),
        "H3": ({"age": 31}, {"age": 25}),
        "H4": (comp(high_g), comp(low_g)),
    }


def effects(eq, d, ref):
    """Average marginal effect of each contrast on P(success), over rows d, for every learner and the ensemble."""
    out = {}
    for h, (hi, lo) in contrasts(ref).items():
        a, b = d.copy(), d.copy()
        for c, v in hi.items():
            a[c] = v
        for c, v in lo.items():
            b[c] = v
        pa, pb = eq.p_by(a), eq.p_by(b)
        out[h] = {k: float(pa[k].mean() - pb[k].mean()) for k in pa}
    return out


def _scores(y, p, auc=True):
    p = _clip(p)
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, p), "auc": roc_auc_score(y, p) if auc else None}


def run_all(mv, reps=200, seed=2, delta=DELTA, progress=None):
    """Accuracy on a time split + effects with a club-clustered bootstrap. Returns a JSON-ready dict."""
    mv = prepare(mv)
    dm = drop_bad(mv)
    full = Equation(mv).fit(mv)
    pt = effects(full, dm, mv)
    cl = (mv.B + "|" + mv.season).values
    uc = np.unique(cl)
    ix = {c: np.where(cl == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    bs = []
    for i in range(reps):
        pick = rng.choice(uc, len(uc))
        ii = np.concatenate([ix[c] for c in pick])
        try:
            sub = mv.iloc[ii]
            bs.append(effects(Equation(sub).fit(sub), dm, mv))
        except Exception:
            pass
        if progress:
            progress(i + 1, reps)
    names = list(LEARNERS) + [ENSEMBLE]
    eff = {}
    for h in EFFECTS:
        per = {}
        for n in names:
            v = np.array([b[h][n] for b in bs])
            lo, hi = float(np.quantile(v, .025)), float(np.quantile(v, .975))
            per[n] = {"effect": float(pt[h][n]), "low": lo, "high": hi, "verdict": myth_verdict(lo, hi, delta, CLAIMED[h])}
        ens = per.pop(ENSEMBLE)
        final = agreement_verdict([ens["verdict"]] + [per[n]["verdict"] for n in per])
        eff[h] = {"label": EFFECTS[h], "effect": ens["effect"], "low": ens["low"], "high": ens["high"], "claimed_sign": CLAIMED[h],
                  "delta": delta, "ensemble_verdict": ens["verdict"], "verdict": final, "learners": per}

    # accuracy: train on the first season, test on the last
    seasons = sorted(mv.season.unique())
    tr, te = dm[dm.season == seasons[0]], dm[dm.season == seasons[-1]]
    m = Equation(tr).fit(tr)
    by = m.p_by(te)
    base = np.full(len(te), tr.S.mean())
    z = m.Z(tr)[["Y_prior", "M_prior"]]
    prior = LogisticRegression(C=1).fit(z.values, tr.S)
    pb = prior.predict_proba(m.Z(te)[["Y_prior", "M_prior"]].values)[:, 1]
    rr = np.random.default_rng(seed)
    g_base, g_log = [], []
    y = te.S.values
    for _ in range(2000):
        i = rr.integers(0, len(te), len(te))
        g_base.append(np.mean((base[i] - y[i]) ** 2) - np.mean((by[ENSEMBLE][i] - y[i]) ** 2))
        g_log.append(np.mean((by["Logistic regression"][i] - y[i]) ** 2) - np.mean((by[ENSEMBLE][i] - y[i]) ** 2))
    acc = [{"model": "Base rate only", **_scores(te.S, base, auc=False)},
           {"model": "Prior output + minutes only", **_scores(te.S, pb)}]
    for n in LEARNERS:
        acc.append({"model": n, **_scores(te.S, by[n])})
    acc.append({"model": "Ensemble (used for the verdicts)", **_scores(te.S, by[ENSEMBLE])})
    return {"n_moves": int(len(dm)), "n_train": int(len(tr)), "n_test": int(len(te)), "train_season": seasons[0], "test_season": seasons[-1],
            "reps": int(len(bs)), "learners": list(LEARNERS), "effects": eff, "accuracy": acc,
            "brier_gain_vs_base": [float(x) for x in np.percentile(g_base, [2.5, 50, 97.5])],
            "brier_gain_vs_logistic": [float(x) for x in np.percentile(g_log, [2.5, 50, 97.5])],
            "rates": {"R": float(mv.R.mean()), "Q_given_R": float(mv.Q.mean()), "S": float(mv.S.mean())}}