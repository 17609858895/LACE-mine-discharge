"""Step 24: cross-state external validation (train Pennsylvania, apply unchanged to WV, KY, VA).

Every model is fitted once on PA with the main temporal protocol (train FY21-23; early stopping,
stacking and sigma calibration on FY24) and applied to the coal-mining outfalls of the other
states without retraining.  The location coordinates (lat, lon) are removed from the feature set of
every model, because the target states lie outside the PA coordinate range; all other features come
from the unchanged steps 02-03.  The PA FY25 test is re-scored with the same no-coordinate models as
the in-state reference.

Thresholds: each record's own permit limit L (each state's own limit regime) and the fixed policy
thresholds of common.THRESHOLDS.  Periods: target FY2025 (new state + future, strictly after all PA
data used for fitting) and all target years FY2021-25 (new state, more events).

  exceed  : results/xstate_pred_{m}.parquet  row-level predictions (permit-cluster bootstrap)
            results/xstate_metrics_{m}.csv   metrics per state x period x threshold x model
            results/xstate_cond_{m}.parquet  LACE conditional exceedance at L for reported months
                                             FY24-25 (input to 'alarm')
  alarm   : results/xstate_alarm.csv  hurdle any-metal risk; conformal miss-rate control with the
            threshold calibrated on PA FY24 (transferred) or on the target state's own FY24 (local
            recalibration, no retraining), evaluated on target FY25
  summary : results/xstate_boot.csv (pooled-over-metals at L, permit-cluster bootstrap, paired
            delta vs LACE), results/xstate_regret_cells.csv, results/xstate_regret_summary.csv
Usage: python 24_cross_state.py exceed [Mn Fe Al] | alarm | summary | regret
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import importlib
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (load_features, metal_frame, temporal_masks, thr_array, exceed_label, cls_metrics,
                    gauss_exceed, recall_control_threshold, alarm_eval, THRESHOLDS, METALS, RES, ROOT)
from csdb import CHDBoost, censored_nll
from mtab import MTAB

warnings.filterwarnings("ignore")
NJ = int(os.environ.get("NJ", "3"))
EXT = ROOT / "data_external"
STATES = ["WV", "KY", "VA"]
DROP = {"lat", "lon"}
classifiers = importlib.import_module("13_generalization_plus").classifiers
boot = importlib.import_module("18_supp_summary").boot


def fuse(a, b):
    return expit(0.5 * logit(np.clip(a, 1e-6, 1 - 1e-6)) + 0.5 * logit(np.clip(b, 1e-6, 1 - 1e-6)))


def fit_sigma(y, c, mu):
    grid = np.exp(np.linspace(-2.5, 1.5, 160))
    return grid[int(np.argmin([censored_nll(y, c, mu, np.full(len(y), np.log(g))).mean() for g in grid]))]


def lgbc(**kw):
    base = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.7, n_jobs=NJ, verbose=-1)
    base.update(kw)
    return lgb.LGBMClassifier(**base)


def feature_cols():
    F, X_cols = load_features()
    return F, [c for c in X_cols if c not in DROP]


def load_target(st, XC):
    E = pd.read_parquet(EXT / st / "features_outfall_month.parquet")
    for col in XC:
        if col not in E:
            E[col] = np.nan
    E[XC] = E[XC].replace([np.inf, -np.inf], np.nan)   # e.g. log10 of a zero limit on non-metal rows
    return E


def reported_months(R, m, ref_L):
    """Permit limit for reported months without a value: carry the outfall's last known limit."""
    LR = R.groupby("sid")[f"{m}_avg_lim"].ffill().to_numpy(float)
    return np.where(np.isnan(LR), ref_L, LR)


# ----------------------------------------------------------------------------- exceed
def exceed(m):
    t0 = time.time()
    F, XC = feature_cols()
    d, v, c = metal_frame(F, m)
    X = d[XC].to_numpy(np.float32); L = d[f"{m}_avg_lim"].to_numpy(float); y = np.log(v)
    tr, va, te = temporal_masks(d)
    chd = CHDBoost(learning_rate=0.05, n_estimators=1500, n_jobs=NJ).fit(X[tr], y[tr], c[tr], X[va], y[va], c[va])
    mt = MTAB(n_jobs=NJ).fit(X[tr], v[tr], c[tr], L[tr], X[va], v[va], c[va], L[va])
    reg = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=NJ,
                            verbose=-1, random_state=0).fit(X[tr], y[tr])
    s_reg = fit_sigma(y[va], c[va], reg.predict(X[va]))
    ybar = np.nanmean(y[tr])
    pers = d[f"{m}_avg_last"].to_numpy(float) * np.log(10)
    pers = np.where(np.isnan(pers), ybar, pers)
    s_p = fit_sigma(y[va], c[va], pers[va])
    print(m, "distributional models fitted", f"{time.time() - t0:.0f}s", flush=True)

    T = {"PA": dict(d=d[te].reset_index(drop=True), X=X[te], v=v[te], c=c[te], L=L[te])}
    cond = []
    R_pa = F[(F.norep == 0) & F.fy.isin([2024, 2025])].reset_index(drop=True)
    targets_R = {"PA": R_pa}
    for st in STATES:
        E = load_target(st, XC)
        de, ve, ce = metal_frame(E, m)
        if len(de) < 50 or de[f"{m}_avg_lim"].notna().sum() == 0:
            print(m, st, "skipped: metal not reported with a limit", flush=True)
            continue
        T[st] = dict(d=de, X=de[XC].to_numpy(np.float32), v=ve, c=ce, L=de[f"{m}_avg_lim"].to_numpy(float))
        targets_R[st] = E[(E.norep == 0) & E.fy.isin([2024, 2025])].reset_index(drop=True)
    for st, t in T.items():
        t["mu"], t["sg"] = chd.predict_dist(t["X"])
        t["mu_reg"] = reg.predict(t["X"])
        pp = t["d"][f"{m}_avg_last"].to_numpy(float) * np.log(10)
        t["pp"] = np.where(np.isnan(pp), ybar, pp)
        # conditional exceedance at L for every reported month (hurdle input)
        R = targets_R[st]
        XR = R[XC].to_numpy(np.float32)
        LR = reported_months(R, m, np.nanmedian(t["L"]))
        muR, sgR = chd.predict_dist(XR)
        cond.append(pd.DataFrame({"state": st, "sid": R.sid.values, "month_ts": R.month_ts.values,
                                  f"pcond_{m}": fuse(mt.prob_exceed(XR, LR, LR), gauss_exceed(muR, sgR, LR))}))
    pd.concat(cond, ignore_index=True).to_parquet(RES / f"xstate_cond_{m}.parquet", index=False)

    preds = []
    for tn in THRESHOLDS[m]:
        thr_all = thr_array(d, m, tn); lab_all = exceed_label(v, c, thr_all)
        trm = tr & (lab_all >= 0); vam = va & (lab_all >= 0)
        fitted = {}
        for name, clf in classifiers().items():
            fitted[name] = clf.fit(X[trm], lab_all[trm])
        Zv = logit(np.clip(np.c_[[f.predict_proba(X[vam])[:, 1] for f in fitted.values()]].T, 1e-6, 1 - 1e-6))
        meta = LogisticRegression(C=0.1, max_iter=2000).fit(Zv, lab_all[vam]) \
            if 0 < lab_all[vam].sum() < vam.sum() else None
        for st, t in T.items():
            thr = thr_array(t["d"], m, tn); lab = exceed_label(t["v"], t["c"], thr)
            P = {"CHD-Boost": gauss_exceed(t["mu"], t["sg"], thr), "MTAB": mt.prob_exceed(t["X"], thr, t["L"]),
                 "LightGBM-sub+N": gauss_exceed(t["mu_reg"], s_reg, thr),
                 "Persistence+N": gauss_exceed(t["pp"], s_p, thr)}
            P["LACE"] = fuse(P["MTAB"], P["CHD-Boost"])
            for name, f in fitted.items():
                P[name] = f.predict_proba(t["X"])[:, 1]
            if meta is not None:
                Zt = logit(np.clip(np.c_[[P[n] for n in fitted]].T, 1e-6, 1 - 1e-6))
                P["Stacking-c"] = meta.predict_proba(Zt)[:, 1]
            out = pd.DataFrame({"state": st, "metal": m, "threshold": str(tn), "fy": t["d"].fy.values,
                                "permit": t["d"].permit.values, "sid": t["d"].sid.values,
                                "month_ts": t["d"].month_ts.values, "lab": lab, "L": t["L"], "v": t["v"],
                                "cens": t["c"]})
            for name, p in P.items():
                out[f"p__{name}"] = p
            preds.append(out)
        print(m, "threshold", tn, f"{time.time() - t0:.0f}s", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(RES / f"xstate_pred_{m}.parquet", index=False)
    M = metrics_table(P)
    M.to_csv(RES / f"xstate_metrics_{m}.csv", index=False)
    show = M[(M.threshold == "L") & M.model.isin(["LACE", "XGBoost-c", "LightGBM-c", "CatBoost-c", "Stacking-c",
                                                    "Persistence+N"])]
    print(show.pivot_table(index="model", columns=["state", "period"], values="AUC").round(3).to_string(), flush=True)


def periods(g):
    if (g.state.iloc[0] == "PA"):
        yield "FY25", g
    else:
        yield "FY25", g[g.fy == 2025]
        yield "all", g


def metrics_table(P):
    rows = []
    for (st, m, tn), g0 in P.groupby(["state", "metal", "threshold"]):
        for per, g in periods(g0):
            for col in [cc for cc in g.columns if cc.startswith("p__")]:
                ok = g[col].notna().to_numpy()
                rows.append(dict(state=st, metal=m, threshold=tn, period=per, model=col[3:],
                                 **cls_metrics(g.lab.to_numpy()[ok], g[col].to_numpy()[ok])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- alarm
def alarm():
    F, XC = feature_cols()
    R = F[F.norep == 0].reset_index(drop=True)
    XR = R[XC].to_numpy(np.float32)
    trR = (R.fy <= 2023).to_numpy()
    dis = lgbc().fit(XR[trR], R.discharge[trR].astype(int))
    direct = lgbc(n_estimators=400).fit(XR[trR], R.any_exc[trR].astype(int))
    C = {m: pd.read_parquet(RES / f"xstate_cond_{m}.parquet") for m in METALS if (RES / f"xstate_cond_{m}.parquet").exists()}
    scores = {}
    for st in ["PA"] + STATES:
        RR = R[R.fy.isin([2024, 2025])].reset_index(drop=True) if st == "PA" else \
            (lambda E: E[(E.norep == 0) & E.fy.isin([2024, 2025])].reset_index(drop=True))(load_target(st, XC))
        X_ = RR[XC].to_numpy(np.float32)
        pdis = dis.predict_proba(X_)[:, 1]
        keep = RR[["sid", "month_ts"]].copy()
        surv, used = np.ones(len(RR)), []
        for m, cm in C.items():
            cm = cm[cm.state == st]
            if cm.empty:
                continue
            pc = keep.merge(cm[["sid", "month_ts", f"pcond_{m}"]], on=["sid", "month_ts"], how="left")[f"pcond_{m}"]
            surv *= 1 - pdis * pc.fillna(0).to_numpy()
            used.append(m)
        scores[st] = pd.DataFrame({
            "state": st, "fy": RR.fy.values, "permit": RR.permit.values, "lab": RR.any_exc.astype(int).values,
            "p_LACE_hurdle": 1 - surv, "p_direct": direct.predict_proba(X_)[:, 1],
            "p_history": (RR.any_exc_sum12.fillna(0) + 0.01 * RR.discharge_sum12.fillna(0)).to_numpy(),
            "p_discharge_only": pdis})
        print(st, "metals combined", used, "reported months", len(RR), "events FY25",
              int(scores[st].lab[scores[st].fy == 2025].sum()), flush=True)
    S = pd.concat(scores.values(), ignore_index=True)
    S.to_parquet(RES / "xstate_alarm_scores.parquet", index=False)
    pa_va = S[(S.state == "PA") & (S.fy == 2024)]
    rows = []
    for st in ["PA"] + STATES:
        g = S[S.state == st]
        cal_local, test = g[g.fy == 2024], g[g.fy == 2025]
        for name in ["p_LACE_hurdle", "p_direct", "p_history", "p_discharge_only"]:
            mt = cls_metrics(test.lab.to_numpy(), test[name].to_numpy())
            for alpha in [0.2, 0.1, 0.05]:
                for cal, src in [("PA FY24", pa_va), ("own FY24", cal_local)]:
                    if st == "PA" and cal == "own FY24":
                        continue
                    tau = recall_control_threshold(src.lab.to_numpy(), src[name].to_numpy(), alpha)
                    ae = alarm_eval(test.lab.to_numpy(), test[name].to_numpy(), tau)
                    rows.append(dict(state=st, model=name, calibration=cal, alpha=alpha, target_recall=1 - alpha,
                                     n_test=mt["n"], pos_test=mt["pos"], AUC=mt["AUC"], AP=mt["AP"], tau=tau,
                                     n_cal_pos=int(src.lab.sum()), recall=ae["recall"],
                                     alarm_rate=ae["alarm_rate"], precision=ae["precision"]))
    A = pd.DataFrame(rows)
    A.to_csv(RES / "xstate_alarm.csv", index=False)
    print(A[A.alpha == 0.1].round(3).to_string())


# ----------------------------------------------------------------------------- summary
CLS = ["XGBoost-c", "LightGBM-c", "CatBoost-c", "Stacking-c", "RF-c", "ExtraTrees-c", "HistGB-c", "LogReg"]


def summary():
    P = pd.concat([pd.read_parquet(RES / f"xstate_pred_{m}.parquet") for m in METALS
                   if (RES / f"xstate_pred_{m}.parquet").exists()], ignore_index=True)
    cols = ["p__LACE", "p__CHD-Boost", "p__MTAB"] + [f"p__{k}" for k in CLS[:4]] + ["p__LightGBM-sub+N", "p__Persistence+N"]
    cols = [c for c in cols if c in P]
    rows = []
    for st in ["PA"] + STATES:
        for tn_group, sel in [("L", P.threshold == "L"), ("policy", P.threshold != "L")]:
            g0 = P[(P.state == st) & sel]
            if g0.empty:
                continue
            for per, g in periods(g0):
                if tn_group == "policy" and per == "all":
                    continue   # policy thresholds: FY25 only (the pooled years add ~10^5 rows per resample)
                b = boot(g.assign(lab=g.lab.astype(int)), cols)
                rows.append(b.assign(state=st, thresholds=tn_group, period=per))
                print(st, tn_group, per, "events", int((g.lab == 1).sum()), flush=True)
    Bt = pd.concat(rows, ignore_index=True)
    Bt.to_csv(RES / "xstate_boot.csv", index=False)
    print(Bt[Bt.model.isin(["LACE", "XGBoost-c", "LightGBM-c", "Stacking-c", "Persistence+N"])]
          [["state", "thresholds", "period", "model", "pos", "AUC", "AUC_lo", "AUC_hi", "dAUC_lo", "dAUC_hi"]]
          .round(3).to_string())
    regret(P)


def regret(P=None):
    """Minimax regret over target cells (state x metal x threshold), LACE vs the classifiers."""
    if P is None:
        P = pd.concat([pd.read_parquet(RES / f"xstate_pred_{m}.parquet") for m in METALS
                       if (RES / f"xstate_pred_{m}.parquet").exists()], ignore_index=True)
    cand = ["LACE"] + [k for k in CLS if f"p__{k}" in P]
    reg = []
    for per in ["FY25", "all"]:
        for (st, m, tn), g0 in P[P.state != "PA"].groupby(["state", "metal", "threshold"]):
            g = g0[g0.fy == 2025] if per == "FY25" else g0
            ok = (g.lab >= 0).to_numpy()
            if (g.lab[ok] == 1).sum() < 5:
                continue
            # evaluable rows only (rows without a limit have lab = -1 and no LACE score at L)
            d = {k: cls_metrics(g.lab.to_numpy()[ok], g[f"p__{k}"].to_numpy()[ok])["AUC"] for k in cand
                 if g[f"p__{k}"].to_numpy()[ok].size and not np.isnan(g[f"p__{k}"].to_numpy()[ok]).any()}
            best = max(d.values()); srt = sorted(d.values(), reverse=True)
            for k, a in d.items():
                reg.append(dict(period=per, state=st, metal=m, threshold=tn, model=k, AUC=a, regret=best - a,
                                rank=srt.index(a) + 1, pos=int((g.lab == 1).sum())))
    Rg = pd.DataFrame(reg)
    Rg.to_csv(RES / "xstate_regret_cells.csv", index=False)
    S = Rg.groupby(["period", "model"]).agg(cells=("regret", "size"), first=("rank", lambda r: int((r == 1).sum())),
                                            mean_regret=("regret", "mean"), max_regret=("regret", "max"),
                                            mean_rank=("rank", "mean")).reset_index().sort_values(["period", "mean_regret"])
    S.to_csv(RES / "xstate_regret_summary.csv", index=False)
    print(S.round(4).to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "exceed"
    if mode == "exceed":
        for m in sys.argv[2:] or METALS:
            exceed(m)
    elif mode == "alarm":
        alarm()
    elif mode == "regret":
        regret()
    else:
        summary()
