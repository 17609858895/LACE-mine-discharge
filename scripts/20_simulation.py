"""Step 20: simulation with known exceedance curves (does the estimator recover P(C > T | x)?).

Data-generating process (n_train 6,000; n_test 4,000; 5 seeds; two error laws):
  x ~ N(0, I_6);  ln C = mu(x) + sigma(x) * e
  mu = -1.2 + 0.8 x1 + 0.5 sin(2 x2) + 0.3 x3 x4,  sigma = 0.45 + 0.5 / (1 + exp(-1.5 x5))
  e ~ N(0,1) ("normal")  or  standardized skew mixture 0.8 N(-0.25, 0.6^2) + 0.2 N(1.0, 1.2^2) ("skewed")
  Detection limit by laboratory group (12 groups, DL in {0.03,...,0.8} mg/L), independent of C and
  x; the laboratory is not a model input.  Permit-like limit L = 2 mg/L for all records.
Estimators: MTAB with the complete-case drop rule, MTAB-IPCW, MTAB after DL/2 or DL substitution,
MTAB with non-detects dropped, CHD-Boost (Tobit, heteroscedastic), their LACE fusions, and a
per-threshold LightGBM classifier (complete-case labels).
Metrics vs the true curve on test points at T in a 0.03-3 mg/L grid: bias, mean absolute error,
and crossing rate over the grid.
Output: results/simulation_curves.csv, results/simulation_summary.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit, ndtr

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RES
from csdb import CHDBoost
from mtab import MTAB

warnings.filterwarnings("ignore")
NJ = int(os.environ.get("NJ", "4"))
TGRID = np.exp(np.linspace(np.log(0.03), np.log(3.0), 15))
DLS = np.array([0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8])
MIX = dict(w=0.8, m1=-0.25, s1=0.6, m2=1.0, s2=1.2)
_mix_mean = MIX["w"] * MIX["m1"] + (1 - MIX["w"]) * MIX["m2"]
_mix_sd = np.sqrt(MIX["w"] * (MIX["s1"] ** 2 + MIX["m1"] ** 2) + (1 - MIX["w"]) * (MIX["s2"] ** 2 + MIX["m2"] ** 2) - _mix_mean ** 2)


def sim(n, rng, law):
    X = rng.normal(size=(n, 6))
    mu = -1.2 + 0.8 * X[:, 0] + 0.5 * np.sin(2 * X[:, 1]) + 0.3 * X[:, 2] * X[:, 3]
    sg = 0.45 + 0.5 / (1 + np.exp(-1.5 * X[:, 4]))
    if law == "normal":
        e = rng.normal(size=n)
    else:
        comp = rng.random(n) < MIX["w"]
        e = np.where(comp, rng.normal(MIX["m1"], MIX["s1"], n), rng.normal(MIX["m2"], MIX["s2"], n))
        e = (e - _mix_mean) / _mix_sd
    C = np.exp(mu + sg * e)
    grp = rng.integers(0, len(DLS), n)
    DL = DLS[grp]
    c = C < DL
    v = np.where(c, DL, C)
    return X, mu, sg, v, c, grp


def true_curve(mu, sg, T, law):
    z = (np.log(T) - mu) / sg
    if law == "normal":
        return 1 - ndtr(z)
    zz = z * _mix_sd + _mix_mean
    F = MIX["w"] * ndtr((zz - MIX["m1"]) / MIX["s1"]) + (1 - MIX["w"]) * ndtr((zz - MIX["m2"]) / MIX["s2"])
    return 1 - F


def fuse(a, b):
    return expit(0.5 * logit(np.clip(a, 1e-6, 1 - 1e-6)) + 0.5 * logit(np.clip(b, 1e-6, 1 - 1e-6)))


def features(X):
    return X.astype(np.float32)


def run_one(seed, law):
    rng = np.random.default_rng(seed)
    Xtr, _, _, v, c, g = sim(6000, rng, law)
    Xva, _, _, vv, cv, gv = sim(2000, rng, law)
    Xte, mte, ste, _, _, gte = sim(4000, rng, law)
    F, Fv, Ft = features(Xtr), features(Xva), features(Xte)
    L, Lv, Lt = np.full(len(v), 2.0), np.full(len(vv), 2.0), np.full(len(Ft), 2.0)
    mk = dict(n_jobs=NJ, seed=seed, min_child_samples=50)
    M = {}
    M["MTAB (drop pairs)"] = MTAB(**mk, ipcw=False).fit(F, v, c, L, Fv, vv, cv, Lv)
    M["MTAB-IPCW"] = MTAB(**mk, ipcw=True).fit(F, v, c, L, Fv, vv, cv, Lv)
    M["MTAB (sub DL/2)"] = MTAB(**mk).fit(F, np.where(c, v / 2, v), np.zeros_like(c), L, Fv, np.where(cv, vv / 2, vv), np.zeros_like(cv), Lv)
    M["MTAB (sub DL)"] = MTAB(**mk).fit(F, v, np.zeros_like(c), L, Fv, vv, np.zeros_like(cv), Lv)
    M["MTAB (drop ND)"] = MTAB(**mk).fit(F[~c], v[~c], c[~c], L[~c], Fv[~cv], vv[~cv], cv[~cv], Lv[~cv])
    chd = CHDBoost(learning_rate=0.05, n_estimators=1500, n_jobs=NJ, seed=seed).fit(F, np.log(v), c, Fv, np.log(vv), cv)
    mu_h, sg_h = chd.predict_dist(Ft)
    rows, curves = [], {}
    for T in TGRID:
        thr = np.full(len(Ft), T)
        truth = true_curve(mte, ste, T, law)
        P = {k: m.prob_exceed(Ft, thr, Lt) for k, m in M.items()}
        P["CHD-Boost"] = 1 - ndtr((np.log(T) - mu_h) / sg_h)
        P["LACE (drop pairs)"] = fuse(P["MTAB (drop pairs)"], P["CHD-Boost"])
        P["LACE-IPCW"] = fuse(P["MTAB-IPCW"], P["CHD-Boost"])
        lab = np.where(c, np.where(v <= T, 0, -1), (v > T).astype(int)); ok = lab >= 0
        if 5 <= lab[ok].sum() <= ok.sum() - 5:
            clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=NJ,
                                     verbose=-1, random_state=seed).fit(F[ok], lab[ok])
            P["Per-threshold classifier"] = clf.predict_proba(Ft)[:, 1]
        for k, p in P.items():
            curves.setdefault(k, []).append(p)
            rows.append(dict(seed=seed, law=law, T=T, model=k, bias=float(np.mean(p - truth)),
                             mae=float(np.mean(np.abs(p - truth))), frac_below_DL=float(np.mean(DLS[gte] > T))))
    for k, lst in curves.items():
        if len(lst) == len(TGRID):
            A = np.c_[lst].T
            rows.append(dict(seed=seed, law=law, T=np.nan, model=k,
                             cross_rate=float((np.diff(A, axis=1) > 1e-6).any(axis=1).mean())))
    return rows


def main():
    rows = []
    for law in ["normal", "skewed"]:
        for seed in range(5):
            t0 = time.time()
            rows += run_one(seed, law)
            print(law, seed, f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(RES / "simulation_curves.csv", index=False)
    R = pd.DataFrame(rows)
    S = R[R["T"].notna()].groupby(["law", "model"]).agg(
        MAE=("mae", "mean"), abs_bias_lowT=("bias", lambda b: np.nan)).reset_index()
    low = R[R["T"].notna() & (R["T"] < 0.3)].groupby(["law", "model"]).bias.mean().rename("bias_T<0.3")
    hi = R[R["T"].notna() & (R["T"] >= 0.3)].groupby(["law", "model"]).bias.mean().rename("bias_T>=0.3")
    cr = R[R["T"].isna()].groupby(["law", "model"]).cross_rate.mean()
    S = S.drop(columns="abs_bias_lowT").set_index(["law", "model"]).join([low, hi, cr]).reset_index()
    S.to_csv(RES / "simulation_summary.csv", index=False)
    print(S.round(4).to_string())


if __name__ == "__main__":
    main()
