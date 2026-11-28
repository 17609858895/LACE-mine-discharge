"""Compute FY2025 manganese screening counts from monthly crossing probabilities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = ("L", "1.0", "0.3")


def footprint(risks):
    months = risks.loc[risks["fy"] == 2025]
    if months.empty or months["sid"].isna().any():
        raise ValueError("Expected identified outfall series in FY2025")
    rows = []
    for threshold in THRESHOLDS:
        p = months["phurdle_Mn@" + threshold]
        if not p.between(0, 1).all():
            raise ValueError(f"Missing or invalid monthly probability at {threshold}")
        groups = p.groupby(months["sid"])
        lower = groups.max().sum()
        # Per-group evaluation handles probabilities equal to 0 or 1 exactly.
        with np.errstate(divide="ignore"):
            log_survival = np.log1p(-p)
        survival = log_survival.groupby(months["sid"]).agg(lambda values: values.to_numpy().sum())
        independence = (-np.expm1(survival)).sum()
        upper = groups.sum().clip(upper=1).sum()
        rows.append((threshold, len(months), groups.ngroups, p.sum(), lower, independence, upper))
    return pd.DataFrame(rows, columns=[
        "threshold", "reported_months", "series", "expected_months",
        "lower_expected_series", "independent_expected_series", "upper_expected_series",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("risks", type=Path)
    args = parser.parse_args()
    cols = ["sid", "fy", *["phurdle_Mn@" + t for t in THRESHOLDS]]
    print(footprint(pd.read_parquet(args.risks, columns=cols)).to_csv(index=False), end="")
