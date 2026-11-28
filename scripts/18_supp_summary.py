"""Step 18: summarise the supplementary experiments (13-17) into compact tables.

  supp_genplus.csv     : unseen-facility metrics per metal/threshold + pooled-over-metals at L with
                         permit-cluster bootstrap CI and paired delta (LACE minus each classifier)
  supp_rolling.csv     : rolling-origin (FY23/24/25) pooled metrics with permit-cluster bootstrap CI,
                         per-year metrics, new-exceedance subgroup, paired deltas
  supp_learning.csv    : learning-curve means/SD over seeds
  supp_nd_ablation.csv : non-detect handling ablation + XGBoost-AFT
  supp_sensitivity.csv : DL substitution levels (regressors) and loc-1-only refit
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RES, METALS, cls_metrics

B = 1000
RNG = np.random.default_rng(7)


def boot(df, cols, ref="p__LACE", strata=("metal",)):
    """Permit-cluster bootstrap of AUC/AP for each column and paired delta vs ref."""
    df = df[df.lab >= 0].reset_index(drop=True)
    groups = df.groupby("permit").indices
    keys = np.array(list(groups))
    out = {c: {"AUC": [], "AP": [], "dAUC": [], "dAP": []} for c in cols}
    for _ in range(B):
        pick = RNG.choice(keys, len(keys), replace=True)
        idx = np.concatenate([groups[k] for k in pick])
        y = df.lab.to_numpy()[idx]
        if y.sum() < 2 or y.sum() == len(y):
            continue
        ref_auc = roc_auc_score(y, df[ref].to_numpy()[idx]); ref_ap = average_precision_score(y, df[ref].to_numpy()[idx])
        for c in cols:
            p = df[c].to_numpy()[idx]
            ok = ~np.isnan(p)
            if y[ok].sum() < 2:
                continue
            a = roc_auc_score(y[ok], p[ok]); ap = average_precision_score(y[ok], p[ok])
            out[c]["AUC"].append(a); out[c]["AP"].append(ap)
            out[c]["dAUC"].append(ref_auc - a); out[c]["dAP"].append(ref_ap - ap)
    rows = []
    for c in cols:
        ok = df[c].notna().to_numpy()
        pt = cls_metrics(df.lab.to_numpy()[ok], df[c].to_numpy()[ok])
        r = dict(model=c[3:], n=pt["n"], pos=pt["pos"], AUC=pt["AUC"], AP=pt["AP"], ECE=pt["ECE"])
        for k in ["AUC", "AP", "dAUC", "dAP"]:
            v = np.array(out[c][k])
            r[f"{k}_lo"], r[f"{k}_hi"] = (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
        r["P(LACE better AUC)"] = float(np.mean(np.array(out[c]["dAUC"]) > 0)) if out[c]["dAUC"] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def genplus():
    P = pd.concat([pd.read_parquet(RES / f"genplus_pred_{m}.parquet") for m in METALS], ignore_index=True)
    cols = [c for c in P.columns if c.startswith("p__")]
    rows = []
    for (m, t), g in P.groupby(["metal", "threshold"]):
        for c in cols:
            ok = g[c].notna().to_numpy()
            rows.append(dict(metal=m, threshold=t, model=c[3:], **cls_metrics(g.lab.to_numpy()[ok], g[c].to_numpy()[ok])))
    per = pd.DataFrame(rows)
    pooled = boot(P[P.threshold == "L"], cols).assign(metal="pooled", threshold="L")
    out = pd.concat([per, pooled], ignore_index=True)
    out.to_csv(RES / "supp_genplus.csv", index=False)
    print(out[out.threshold == "L"].pivot_table(index="model", columns="metal", values=["AUC", "AP"]).round(3))
    print(pooled[["model", "AUC", "AUC_lo", "AUC_hi", "dAUC_lo", "dAUC_hi", "AP", "dAP_lo", "dAP_hi"]].round(3))


def rolling():
    P = pd.concat([pd.read_parquet(RES / f"rolling_pred_{m}.parquet") for m in METALS], ignore_index=True)
    cols = [c for c in P.columns if c.startswith("p__")]
    rows = []
    for (m, t, y), g in P.groupby(["metal", "threshold", "test_fy"]):
        for c in cols:
            ok = g[c].notna().to_numpy()
            rows.append(dict(metal=m, threshold=t, test_fy=y, model=c[3:], **cls_metrics(g.lab.to_numpy()[ok], g[c].to_numpy()[ok])))
    per = pd.DataFrame(rows)
    L = P[P.threshold == "L"]
    pooled = boot(L, cols).assign(metal="pooled", threshold="L", test_fy="all")
    new = L[L.new_exc.astype(bool)]
    pooled_new = boot(new, cols).assign(metal="pooled-new", threshold="L", test_fy="all")
    pm = []
    for m in METALS:
        pm.append(boot(L[L.metal == m], cols).assign(metal=m, threshold="L", test_fy="all"))
    out = pd.concat([per, pooled, pooled_new] + pm, ignore_index=True)
    out.to_csv(RES / "supp_rolling.csv", index=False)
    print(pd.concat([pooled, pooled_new] + pm)[["metal", "model", "pos", "AUC", "AUC_lo", "AUC_hi", "AP", "dAUC_lo", "dAUC_hi"]].round(3).to_string())


def learning():
    R = pd.concat([pd.read_csv(RES / f"learning_curve_{m}.csv") for m in METALS], ignore_index=True)
    g = R.groupby(["metal", "threshold", "model", "frac"]).agg(
        AUC=("AUC", "mean"), AUC_sd=("AUC", "std"), AP=("AP", "mean"), AP_sd=("AP", "std"),
        cNLL=("cNLL", "mean"), n_permits=("n_permits", "mean"), train_pos=("train_pos", "mean")).reset_index()
    g.to_csv(RES / "supp_learning.csv", index=False)
    print(g[g.threshold == "L"].pivot_table(index=["metal", "model"], columns="frac", values="AUC").round(3).to_string())


def nd():
    R = pd.concat([pd.read_csv(RES / f"nd_ablation_{m}.csv") for m in METALS], ignore_index=True)
    R.to_csv(RES / "supp_nd_ablation.csv", index=False)
    print(R[R.threshold == "-"].pivot_table(index="model", columns="metal", values="cNLL").round(3))


def sens():
    parts = []
    for m in METALS:
        for f in [f"sens_dl_{m}.csv", f"sens_e1_{m}.csv"]:
            if (RES / f).exists():
                parts.append(pd.read_csv(RES / f).assign(source=f.split("_")[1]))
    S = pd.concat(parts, ignore_index=True)
    S.to_csv(RES / "supp_sensitivity.csv", index=False)
    if "substitution" in S:
        print(S[S.source == "dl"].pivot_table(index=["model", "substitution"], columns="metal", values=["cNLL", "AUC@L"]).round(3))


if __name__ == "__main__":
    for part in sys.argv[1:] or ["genplus", "rolling", "learning", "nd", "sens"]:
        try:
            globals()[{"genplus": "genplus", "rolling": "rolling", "learning": "learning", "nd": "nd", "sens": "sens"}[part]]()
        except FileNotFoundError as e:
            print(part, "not ready:", e)
