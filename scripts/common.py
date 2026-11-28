"""Shared data access, splits, thresholds and censoring-aware metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

METALS = ["Fe", "Mn", "Al"]
META = ["sid", "permit", "loc", "month_ts", "discharge", "nodiC", "norep", "any_exc",
        "Fe_exc", "Mn_exc", "Al_exc", "Fe_avg", "Mn_avg", "Al_avg", "Fe_avg_cens",
        "Mn_avg_cens", "Al_avg_cens", "Fe_avg_lim", "Mn_avg_lim", "Al_avg_lim", "sic",
        "county", "fy"]
# policy / scenario thresholds (mg/L) in addition to each record's own permit limit "L"
#   Mn 0.3  : human-health criterion in PA's 2022 final-form rule #7-553 (disapproved by IRRC
#             2022-09-15, withdrawn 2022-11-18) - hypothetical scenario only
#   Mn 1.0  : current PA Mn criterion (25 Pa. Code 93.7)
#   Fe 1.5  : PA total-iron aquatic-life criterion (30-day average)
#   Fe 0.3 / Al 0.2 : secondary drinking-water levels (reference only)
#   Al 0.75 : PA aluminium acute criterion
THRESHOLDS = {"Mn": ["L", 0.3, 1.0], "Fe": ["L", 0.3, 1.5], "Al": ["L", 0.2, 0.75]}
SWEEP = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]  # multiples of the permit limit


def load_features():
    F = pd.read_parquet(P / "features_outfall_month.parquet")
    X_cols = [c for c in F.columns if c not in META]
    return F, X_cols


def metal_frame(F, m):
    d = F[F[f"{m}_avg"].notna() & (F[f"{m}_avg"] > 0)].reset_index(drop=True)
    v = d[f"{m}_avg"].to_numpy(float)
    c = (d[f"{m}_avg_cens"] == 1).to_numpy()
    return d, v, c


def temporal_masks(d):
    return (d.fy <= 2023).to_numpy(), (d.fy == 2024).to_numpy(), (d.fy == 2025).to_numpy()


def thr_array(d, m, t, idx=None):
    dd = d if idx is None else d.loc[idx]
    if t == "L":
        return dd[f"{m}_avg_lim"].to_numpy(float)
    return np.full(len(dd), float(t))


def exceed_label(v, c, thr):
    """1 exceed, 0 not, -1 undefined (non-detect with DL above threshold, or no threshold)."""
    lab = np.where(c, np.where(v <= thr, 0, -1), (v > thr).astype(int))
    lab = np.where(np.isnan(thr), -1, lab)
    return lab


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    idx = np.digitize(p, q[1:-1])
    e = 0.0
    for b in range(bins):
        mk = idx == b
        if mk.any():
            e += mk.mean() * abs(y[mk].mean() - p[mk].mean())
    return e


def cls_metrics(lab, p):
    ok = lab >= 0
    y, pp = lab[ok], p[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return dict(n=len(y), pos=int(y.sum()), AUC=np.nan, AP=np.nan, Brier=np.nan, ECE=np.nan)
    is_prob = (pp.min() >= 0) and (pp.max() <= 1)   # rank-only scores get no Brier/ECE
    return dict(n=int(len(y)), pos=int(y.sum()), AUC=roc_auc_score(y, pp),
                AP=average_precision_score(y, pp),
                Brier=brier_score_loss(y, pp) if is_prob else np.nan,
                ECE=ece(y, pp) if is_prob else np.nan)


def gauss_exceed(mu, sig, thr):
    return 1.0 - ndtr((np.log(thr) - mu) / sig)


def recall_control_threshold(lab_cal, p_cal, alpha=0.1):
    """Conformal risk control for the miss (false-negative) rate.
    Largest tau such that (#pos with p<tau + 1)/(n_pos + 1) <= alpha."""
    pos = np.sort(p_cal[lab_cal == 1])
    n = len(pos)
    k = int(np.floor(alpha * (n + 1) - 1))  # number of positives allowed below tau
    if k < 0:
        return 0.0
    return pos[k] if k < n else pos[-1]


def alarm_eval(lab, p, tau):
    ok = lab >= 0
    y, pp = lab[ok], p[ok]
    flag = pp >= tau
    rec = (flag & (y == 1)).sum() / max(y.sum(), 1)
    return dict(recall=rec, alarm_rate=flag.mean(), precision=(flag & (y == 1)).sum() / max(flag.sum(), 1))
