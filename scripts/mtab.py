"""Monotone threshold-augmented boosting (MTAB): a censoring-consistent CDF learner.

Final configuration: MTAB(ipcw=True, jitter=1.0) - IPCW-weighted, continuous-threshold,
monotone exceedance curve (see the IPCW and jitter notes below).

Each training record (x, C, censor flag, permit limit L) is expanded into K pairs
(x, T_k) with label 1[C > T_k]. A non-detect "<DL" yields label 0 for T_k >= DL and
is dropped for T_k < DL (its label is undefined) - no substitution is needed.
A LightGBM binary model receives ln T and ln(T/L) as features with a monotone
decreasing constraint, so P(C > T | x) is a coherent, non-increasing exceedance
curve that can be queried at any threshold, including limits never used in permits.

IPCW option (ipcw=True). Dropping label-undefined pairs is a complete-case rule: below a
record's DL only detects survive, so P(C > T) would be biased upward at low T. Left-censoring
of C is right-censoring of Y = -ln C with censoring time -ln DL, so the survival IPCW argument
(Graf et al. 1999) applies with the detection curve H(u) = P(DL < u | group), estimated by a
reverse Kaplan-Meier within permit (pooled fallback). Pairs labelled 1 (detect with C > T) get
weight 1/H(C); pairs labelled 0 (C known to be <= T) get weight 1/H(T). With conditionally
independent detection limits the weighted pair loss is unbiased for the full-data loss.
For T above every DL all weights equal 1, so the correction only acts at low thresholds.
"""
import numpy as np
import lightgbm as lgb

ABS_GRID = np.exp(np.linspace(np.log(0.03), np.log(20.0), 14))
REL_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])


def augment(X, v, c, L, abs_grid=ABS_GRID, rel_grid=REL_GRID, with_label=True, jitter=0.0, rng=None):
    """jitter > 0 draws each record's thresholds uniformly within +/- jitter/2 grid steps on the
    log scale (continuous threshold augmentation), so trees can split on ln T anywhere instead of
    only between fixed grid points; jitter = 0 reproduces the fixed grid."""
    n = X.shape[0]
    Ls = np.where(np.isnan(L), np.nanmedian(L), L)
    T = np.c_[np.tile(abs_grid, (n, 1)), Ls[:, None] * rel_grid[None, :]]
    if jitter > 0:
        rng = np.random.default_rng(0) if rng is None else rng
        step = np.r_[np.full(len(abs_grid), np.diff(np.log(abs_grid)).mean()),
                     np.full(len(rel_grid), np.diff(np.log(rel_grid)).mean())]
        T = T * np.exp(rng.uniform(-0.5, 0.5, size=T.shape) * jitter * step[None, :])
    k = T.shape[1]
    rows = np.repeat(np.arange(n), k)
    Tf = T.ravel()
    if with_label:
        vv, cc = v[rows], c[rows]
        lab = np.where(cc, np.where(vv <= Tf, 0, -1), (vv > Tf).astype(int))
        keep = lab >= 0
        rows, Tf, lab = rows[keep], Tf[keep], lab[keep]
    else:
        lab = None
    Z = np.c_[X[rows], np.log(Tf), np.log(Tf / Ls[rows])]
    return Z, lab, rows


class DetectionCurve:
    """Reverse Kaplan-Meier estimate of H(u) = P(DL < u): the chance that a sample with true
    concentration u is reported as a detect (censoring survival function of Y = -ln C)."""

    def __init__(self, min_n=30, floor=0.05):
        self.min_n, self.floor = min_n, floor

    @staticmethod
    def _km(v, c):
        dl = np.unique(v[c])
        if len(dl) == 0:
            return np.array([np.inf]), np.array([1.0, 1.0])
        d = np.array([np.sum(c & (v == u)) for u in dl], float)
        n = np.array([np.sum(v <= u) for u in dl], float)
        f = 1.0 - d / np.maximum(n, 1.0)
        suffix = np.r_[np.cumprod(f[::-1])[::-1], 1.0]   # suffix[j] = prod_{k>=j} f_k
        return dl, suffix

    def fit(self, v, c, groups=None):
        v = np.asarray(v, float); c = np.asarray(c, bool)
        self.pooled = self._km(v, c)
        self.table = {}
        if groups is not None:
            groups = np.asarray(groups)
            for g in np.unique(groups):
                m = groups == g
                if m.sum() >= self.min_n:
                    self.table[g] = self._km(v[m], c[m])
        return self

    def __call__(self, u, groups=None):
        u = np.asarray(u, float)
        out = np.empty(len(u))
        if groups is None:
            groups = np.full(len(u), None, dtype=object)
        keys, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
        for j, g in enumerate(keys):
            idx = order[bounds[j]:bounds[j + 1]]
            dl, suffix = self.table.get(g, self.pooled)
            out[idx] = suffix[np.searchsorted(dl, u[idx], side="left")]
        return np.maximum(out, self.floor)


def ipcw_weights(det, v, c, rows, lab, Tf, groups=None):
    g = None if groups is None else np.asarray(groups)[rows]
    w_pos = 1.0 / det(v[rows], g)          # label 1: detect with C > T -> 1 / H(C)
    w_neg = 1.0 / det(Tf, g)               # label 0: C known <= T       -> 1 / H(T)
    return np.where(lab == 1, w_pos, w_neg)


class MTAB:
    def __init__(self, n_estimators=3000, learning_rate=0.03, num_leaves=31,
                 min_child_samples=100, subsample=0.8, colsample_bytree=0.7, seed=0,
                 n_jobs=8, early_stopping_rounds=150, monotone=True, ipcw=True, jitter=1.0):
        # final configuration (2026-11-28): IPCW with a pooled detection curve + continuous
        # threshold augmentation (jitter = 1 grid step). ipcw=False / jitter=0 give the
        # development version (complete-case drop rule on a fixed grid) used in ablations.
        self.kw = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                       min_child_samples=min_child_samples, subsample=subsample, subsample_freq=1,
                       colsample_bytree=colsample_bytree, random_state=seed, n_jobs=n_jobs, verbose=-1)
        self.esr = early_stopping_rounds
        self.monotone = monotone  # False only for the ablation without the threshold constraint
        self.ipcw = ipcw
        self.jitter, self.seed = jitter, seed

    def fit(self, X, v, c, L, Xv=None, vv=None, cv=None, Lv=None, groups=None, groups_val=None):
        Z, lab, rows = augment(X, v, c, L, jitter=self.jitter, rng=np.random.default_rng(self.seed))
        w = wv = None
        if self.ipcw:
            self.det = DetectionCurve().fit(v, c, groups)
            w = ipcw_weights(self.det, np.asarray(v, float), c, rows, lab, np.exp(Z[:, -2]), groups)
        nf = X.shape[1]
        mono_kw = dict(monotone_constraints=[0] * nf + [-1, -1],
                       monotone_constraints_method="advanced") if self.monotone else {}
        self.model = lgb.LGBMClassifier(**mono_kw, **self.kw)
        if Xv is not None:
            Zv, labv, rv = augment(Xv, vv, cv, Lv)
            if self.ipcw:
                wv = ipcw_weights(self.det, np.asarray(vv, float), cv, rv, labv, np.exp(Zv[:, -2]), groups_val)
            self.model.fit(Z, lab, sample_weight=w, eval_set=[(Zv, labv)],
                           eval_sample_weight=None if wv is None else [wv], eval_metric="binary_logloss",
                           callbacks=[lgb.early_stopping(self.esr, verbose=False)])
        else:
            self.model.fit(Z, lab, sample_weight=w)
        return self

    def prob_exceed(self, X, thr, L):
        Ls = np.where(np.isnan(L), np.nanmedian(L), L)
        Z = np.c_[X, np.log(thr), np.log(thr / Ls)]
        return self.model.predict_proba(Z)[:, 1]
