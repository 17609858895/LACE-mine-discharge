"""Step 13: future+unseen-facility test with the strongest per-threshold classifiers added.

Same 5 permit folds as 08 (GroupKFold on permit, deterministic): train FY21-23 of 4/5 permits,
early-stop / stack on their FY24, test FY25 of held-out permits.
Models: LACE, CHD-Boost, MTAB, XGBoost-c, LightGBM-c, CatBoost-c and Stacking-c
(logistic meta-learner over 7 classifiers, fitted on FY24 of the training permits).
Row-level predictions are saved so differences can be bootstrapped by permit.
Output: results/genplus_pred_{m}.parquet, results/genplus_metrics_{m}.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from scipy.special import logit, expit

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (load_features, metal_frame, thr_array, exceed_label, cls_metrics,
                    gauss_exceed, THRESHOLDS, RES)
from csdb import CHDBoost
from mtab import MTAB

warnings.filterwarnings("ignore")
NJ = int(os.environ.get("NJ", "4"))


def classifiers():
    return {
        "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        "RF-c": make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.3,
                                                     n_jobs=NJ, random_state=0)),
        "ExtraTrees-c": make_pipeline(SimpleImputer(strategy="median"),
                                      ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3,
                                                           max_features=0.4, n_jobs=NJ, random_state=0)),
        "HistGB-c": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                                   min_samples_leaf=40, random_state=0),
        "XGBoost-c": xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                                       colsample_bytree=0.7, min_child_weight=5, n_jobs=NJ,
                                       tree_method="hist", random_state=0),
        "LightGBM-c": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                         min_child_samples=40, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.7, n_jobs=NJ, verbose=-1, random_state=0),
        "CatBoost-c": CatBoostClassifier(iterations=600, learning_rate=0.05, depth=5, verbose=0,
                                         thread_count=NJ, random_seed=0, allow_writing_files=False),
    }


def run(m):
    F, X_cols = load_features()
    d, v, c = metal_frame(F, m)
    X = d[X_cols].to_numpy(np.float32); L = d[f"{m}_avg_lim"].to_numpy(float); y = np.log(v)
    preds = []
    for k, (gtr, gte) in enumerate(GroupKFold(5).split(X, v, d.permit)):
        t0 = time.time()
        intr = np.zeros(len(d), bool); intr[gtr] = True
        tr = intr & (d.fy <= 2023).to_numpy(); va = intr & (d.fy == 2024).to_numpy()
        te = (~intr) & (d.fy == 2025).to_numpy()
        chd = CHDBoost(learning_rate=0.05, n_estimators=1500, n_jobs=NJ).fit(X[tr], y[tr], c[tr], X[va], y[va], c[va])
        mu, sg = chd.predict_dist(X[te])
        mt = MTAB(n_jobs=NJ).fit(X[tr], v[tr], c[tr], L[tr], X[va], v[va], c[va], L[va])
        for t in THRESHOLDS[m]:
            thr_all = thr_array(d, m, t)
            lab_all = exceed_label(v, c, thr_all)
            thr = thr_all[te]
            P = {"CHD-Boost": gauss_exceed(mu, sg, thr), "MTAB": mt.prob_exceed(X[te], thr, L[te])}
            P["LACE"] = expit(0.5 * logit(np.clip(P["MTAB"], 1e-6, 1 - 1e-6))
                              + 0.5 * logit(np.clip(P["CHD-Boost"], 1e-6, 1 - 1e-6)))
            trm = tr & (lab_all >= 0); vam = va & (lab_all >= 0)
            Zv, Zt = [], []
            for name, clf in classifiers().items():
                clf.fit(X[trm], lab_all[trm])
                P[name] = clf.predict_proba(X[te])[:, 1]
                Zv.append(clf.predict_proba(X[vam])[:, 1]); Zt.append(P[name])
            Zv = logit(np.clip(np.c_[Zv].T, 1e-6, 1 - 1e-6)); Zt = logit(np.clip(np.c_[Zt].T, 1e-6, 1 - 1e-6))
            if 0 < lab_all[vam].sum() < vam.sum():
                meta = LogisticRegression(C=0.1, max_iter=2000).fit(Zv, lab_all[vam])
                P["Stacking-c"] = meta.predict_proba(Zt)[:, 1]
            out = pd.DataFrame({"metal": m, "fold": k, "threshold": str(t), "permit": d.permit.values[te],
                                "sid": d.sid.values[te], "lab": lab_all[te]})
            for name, p in P.items():
                out[f"p__{name}"] = p
            preds.append(out)
        print(m, "fold", k, f"{time.time() - t0:.0f}s", flush=True)
        pd.concat(preds).to_parquet(RES / f"genplus_pred_{m}.parquet", index=False)
    P = pd.concat(preds)
    rows = []
    for t, g in P.groupby("threshold"):
        for col in [cc for cc in g.columns if cc.startswith("p__")]:
            ok = g[col].notna().to_numpy()
            rows.append(dict(metal=m, threshold=t, model=col[3:],
                             **cls_metrics(g.lab.to_numpy()[ok], g[col].to_numpy()[ok])))
    R = pd.DataFrame(rows)
    R.to_csv(RES / f"genplus_metrics_{m}.csv", index=False)
    print(R.round(3).to_string(), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["Mn", "Fe", "Al"]:
        run(m)
