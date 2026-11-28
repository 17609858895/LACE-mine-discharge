"""Step 5: hurdle composition and recall-controlled alarms at the outfall-month level.

Population: every reported outfall-month in FY2024/FY2025. Monthly risk multiplies
the probability of a numeric report for any retained parameter by the metal-specific
concentration tail fitted to quantified values and numerical upper bounds. The any-metal
score combines these marginal risks using 1 - prod(1 - p_m). The event outcome includes
monthly averages, maxima and reported E90 flags.
Competitors (same information, same years): direct any-exceedance classifier trained on all
reported months; history rule (exceeded in last 12 months); discharge-only ranking.
Alarm thresholds come from conformal risk control of the miss rate on FY24 and are then
applied unchanged to FY25 (alpha = 0.20, 0.10, 0.05).
Outputs: results/hurdle_alarm_metrics.csv, results/hurdle_risk_FY24_25.parquet
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
import sys, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (load_features, metal_frame, temporal_masks, cls_metrics, gauss_exceed,
                    recall_control_threshold, alarm_eval, METALS, RES)
from csdb import CHDBoost
from mtab import MTAB

warnings.filterwarnings("ignore")
NJ = int(os.environ.get("NJ", "4"))
SCEN = {"Mn": [0.3, 1.0], "Fe": [1.5], "Al": [0.75]}
# Mn policy-response grid (hypothetical limits, mg/L); 2.0 = federal ELG 30-day average for Mn
MN_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


def lgbc(**kw):
    base = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=NJ, verbose=-1)
    base.update(kw)
    return lgb.LGBMClassifier(**base)


def main():
    if "--metrics-only" in sys.argv:
        return metrics(pd.read_parquet(RES / "hurdle_risk_FY24_25.parquet"))
    F, X_cols = load_features()
    R = F[F.norep == 0].reset_index(drop=True)          # reported outfall-months
    XR = R[X_cols].to_numpy(np.float32)
    trR, vaR, teR = (R.fy <= 2023).to_numpy(), (R.fy == 2024).to_numpy(), (R.fy == 2025).to_numpy()
    evalR = vaR | teR
    out = R.loc[evalR, ["sid", "permit", "month_ts", "fy", "sic", "lat", "lon", "discharge",
                        "any_exc"] + [f"{m}_exc" for m in METALS]
                + [f"{m}_avg" for m in METALS] + [f"{m}_avg_cens" for m in METALS]].copy()

    # Probability of a numerical report for any retained parameter.
    pdis = lgbc().fit(XR[trR], R.discharge[trR].astype(int)).predict_proba(XR[evalR])[:, 1]
    out["p_dis"] = pdis
    print("discharge AUC FY25", cls_metrics(R.discharge[teR].astype(int).to_numpy(),
                                            pdis[teR[evalR]])["AUC"], flush=True)

    # Metal-specific tails fitted to quantified concentrations and numerical bounds.
    pm_cond = {}
    for m in METALS:
        d, v, c = metal_frame(F, m)
        y = np.log(v); tr, va, te = temporal_masks(d)
        X = d[X_cols].to_numpy(np.float32); L = d[f"{m}_avg_lim"].to_numpy(float)
        chd = CHDBoost(learning_rate=0.05, n_estimators=1500, n_jobs=NJ).fit(
            X[tr], y[tr], c[tr], X[va], y[va], c[va])
        mt = MTAB(n_jobs=NJ).fit(X[tr], v[tr], c[tr], L[tr], X[va], v[va], c[va], L[va])
        LR = R.loc[evalR, f"{m}_avg_lim"].to_numpy(float)
        # limit for months without a reported value: carry the outfall's last known limit
        LR = pd.Series(LR).fillna(R.loc[evalR].groupby("sid")[f"{m}_avg_lim"].transform("ffill")
                                  .reset_index(drop=True)).fillna(np.nanmedian(L)).to_numpy()
        mu, sg = chd.predict_dist(XR[evalR])
        out[f"mu_{m}"], out[f"sg_{m}"] = mu, sg
        grid = [g for g in MN_GRID if g not in SCEN[m]] if m == "Mn" else []
        for t in ["L"] + SCEN[m] + grid:
            thr = LR if t == "L" else np.full(evalR.sum(), t)
            a = np.clip(mt.prob_exceed(XR[evalR], thr, LR), 1e-6, 1 - 1e-6)
            b = np.clip(gauss_exceed(mu, sg, thr), 1e-6, 1 - 1e-6)
            pc = expit(0.5 * logit(a) + 0.5 * logit(b))
            out[f"pcond_{m}@{t}"] = pc
            out[f"phurdle_{m}@{t}"] = pdis * pc
        pm_cond[m] = out[f"phurdle_{m}@L"].to_numpy()
        print(m, "conditional models done", flush=True)
    out["p_LACE_hurdle"] = 1 - np.prod([1 - pm_cond[m] for m in METALS], axis=0)

    # direct any-exceedance classifier on all reported months (same information)
    clf = lgbc(n_estimators=400).fit(XR[trR], R.any_exc[trR].astype(int))
    out["p_direct"] = clf.predict_proba(XR[evalR])[:, 1]
    # history rule and discharge-only ranking
    out["p_history"] = (R.loc[evalR, "any_exc_sum12"].fillna(0) + 0.01 * R.loc[evalR, "discharge_sum12"].fillna(0)).to_numpy()
    out["p_discharge_only"] = pdis
    out.to_parquet(RES / "hurdle_risk_FY24_25.parquet", index=False)
    metrics(out)


def metrics(out):
    lab = out.any_exc.astype(int).to_numpy()
    isva, iste = (out.fy == 2024).to_numpy(), (out.fy == 2025).to_numpy()
    rows = []
    for name in ["p_LACE_hurdle", "p_direct", "p_history", "p_discharge_only"]:
        p = out[name].to_numpy()
        mt = cls_metrics(lab[iste], p[iste])
        base = dict(model=name, **{f"test_{k}": v for k, v in mt.items()})
        for alpha in [0.2, 0.1, 0.05]:
            tau = recall_control_threshold(lab[isva], p[isva], alpha)
            ae = alarm_eval(lab[iste], p[iste], tau)
            rows.append(dict(base, alpha=alpha, target_recall=1 - alpha, tau=tau,
                             test_recall=ae["recall"], test_alarm_rate=ae["alarm_rate"],
                             test_precision=ae["precision"]))
    M = pd.DataFrame(rows)
    print(M.round(4).to_string())
    M.to_csv(RES / "hurdle_alarm_metrics.csv", index=False)


if __name__ == "__main__":
    main()
