"""Step 12: manganese criterion stress test from the hurdle-LACE risks (FY25).

Uses results/hurdle_risk_FY24_25.parquet (written by 05_hurdle_alarm.py). For each outfall,
expected exceedance-months in FY25 = sum_t p_t, the sum of the fitted monthly crossing risks.
Scenarios: current permit limit L, 1.0 mg/L (current PA Mn criterion, 25 Pa. Code 93.7), 0.3 mg/L
(human-health criterion in PA's 2022 final-form rule #7-553, disapproved by IRRC on 2022-09-15 and
withdrawn on 2022-11-18; applied hypothetically at the outfall without dilution credit).
Expected outfalls with >=1 exceedance = sum over outfalls of 1 - prod_t(1 - p_t) under within-series independence; conditional 95%
intervals use the Poisson-binomial variance sum p(1-p).
Observed counterparts are computed from reported values (non-detects with DL above T are
excluded as undefined) to check calibration of the scenario totals.
Outputs: results/policy_mn_outfall_FY25.csv, results/policy_mn_summary.csv
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import RES

H = pd.read_parquet(RES / "hurdle_risk_FY24_25.parquet")
H = H[H.fy == 2025].copy()
v, c = H["Mn_avg"].to_numpy(), (H["Mn_avg_cens"] == 1).to_numpy()
rows = []
for t, col in [("L", "phurdle_Mn@L"), ("1.0", "phurdle_Mn@1.0"), ("0.3", "phurdle_Mn@0.3")]:
    if t == "L":   # observed exceedance of the permit limit (any statistical base)
        H[f"obs_exc@{t}"] = H["Mn_exc"].fillna(0).astype(int)
    else:          # monthly-average value above the scenario threshold; non-detects count as 0
        T = float(t)
        H[f"obs_exc@{t}"] = np.where(np.isnan(v) | c, 0, (v > T).astype(int))
    H[f"exp_exc@{t}"] = H[col]
    H[f"log1m@{t}"] = np.log1p(-np.clip(H[col].to_numpy(), 0, 1 - 1e-12))
    H[f"var@{t}"] = H[col] * (1 - H[col])
agg = H.groupby(["sid", "permit", "sic"]).agg(
    lat=("lat", "first"), lon=("lon", "first"), months=("sid", "size"), dis_months=("discharge", "sum"),
    **{f"exp@{t}": (f"exp_exc@{t}", "sum") for t in ["L", "1.0", "0.3"]},
    **{f"obs@{t}": (f"obs_exc@{t}", "sum") for t in ["L", "1.0", "0.3"]},
    **{f"log1m@{t}": (f"log1m@{t}", "sum") for t in ["L", "1.0", "0.3"]},
    **{f"var@{t}": (f"var@{t}", "sum") for t in ["L", "1.0", "0.3"]}).reset_index()
for t in ["L", "1.0", "0.3"]:
    agg[f"pany@{t}"] = 1 - np.exp(agg.pop(f"log1m@{t}"))
agg.to_csv(RES / "policy_mn_outfall_FY25.csv", index=False)
for t in ["L", "1.0", "0.3"]:
    for grp, g in [("all", agg)] + [(f"SIC {s}", agg[agg.sic == s]) for s in ["1221", "1222", "1231"]]:
        rows.append(dict(scenario=t, group=grp, outfalls=len(g), discharge_months=int(g.dis_months.sum()),
                         expected_exceed_months=g[f"exp@{t}"].sum(), observed_exceed_months=int(g[f"obs@{t}"].sum()),
                         expected_months_lo=g[f"exp@{t}"].sum() - 1.96 * np.sqrt(g[f"var@{t}"].sum()),
                         expected_months_hi=g[f"exp@{t}"].sum() + 1.96 * np.sqrt(g[f"var@{t}"].sum()),
                         outfalls_expected_any=g[f"pany@{t}"].sum(),
                         outfalls_expected_any_lo=g[f"pany@{t}"].sum() - 1.96 * np.sqrt((g[f"pany@{t}"] * (1 - g[f"pany@{t}"])).sum()),
                         outfalls_expected_any_hi=g[f"pany@{t}"].sum() + 1.96 * np.sqrt((g[f"pany@{t}"] * (1 - g[f"pany@{t}"])).sum()),
                         outfalls_observed_ge1=int((g[f"obs@{t}"] >= 1).sum())))
S = pd.DataFrame(rows)
S.to_csv(RES / "policy_mn_summary.csv", index=False)
print(S.round(1).to_string())
