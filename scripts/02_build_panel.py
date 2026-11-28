"""Step 2: build the outfall-month panel.

Series key  : permit + outfall number + monitoring location (1 = effluent gross, E1).
Time index  : MONITORING_PERIOD_END_DATE month.
Per parameter x statistical base we keep: reported value in standard units, the
censoring qualifier ("<" = left-censored at the reported value), the permit limit,
the NODI code and the EPA violation code. Nothing is imputed here.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_processed"

PARAMS = {  # code -> short name
    "01045": "Fe", "01055": "Mn", "01105": "Al", "00530": "TSS", "00400": "pH",
    "00410": "Alk", "00435": "Acid", "51922": "NetAlk", "00945": "SO4",
    "50050": "Flow", "70295": "TDS", "82550": "Osm", "00095": "SC",
}
STATS = {"MK": "avg", "DD": "dmax", "IA": "imax", "IB": "imin"}
LOCS = {"1", "E1"}


def main(pdir=P):
    d = pd.read_parquet(pdir / "dmr_all.parquet")
    d = d[d.MONITORING_LOCATION_CODE.isin(LOCS) & d.PARAMETER_CODE.isin(PARAMS)
          & d.STATISTICAL_BASE_CODE.isin(STATS)].copy()
    # exclude mass loadings (lb/d) for metals: keep concentration units only
    conc_mask = ~d.DMR_UNIT_DESC.fillna("").str.contains("lb", case=False) & \
                ~d.LIMIT_UNIT_DESC.fillna("").str.contains("lb", case=False)
    d = d[conc_mask]
    d["month"] = d.MONITORING_PERIOD_END_DATE.dt.to_period("M")
    d["sid"] = d.EXTERNAL_PERMIT_NMBR + "|" + d.PERM_FEATURE_NMBR + "|" + d.MONITORING_LOCATION_CODE
    d["var"] = d.PARAMETER_CODE.map(PARAMS) + "_" + d.STATISTICAL_BASE_CODE.map(STATS)
    d["val"] = d.DMR_VALUE_STANDARD_UNITS.fillna(d.DMR_VALUE_NMBR)
    d["cens"] = (d.DMR_VALUE_QUALIFIER_CODE == "<").astype(float)
    d.loc[d.val.isna(), "cens"] = np.nan
    d["lim"] = d.LIMIT_VALUE_STANDARD_UNITS.fillna(d.LIMIT_VALUE_NMBR)
    d["e90"] = (d.VIOLATION_CODE == "E90").astype(int)
    d["nodiC"] = (d.NODI_CODE == "C").astype(int)
    d["nodi_any"] = d.NODI_CODE.notna().astype(int)

    key = ["sid", "month", "var"]
    # duplicates: prefer rows with a value; take the most stringent limit
    d = d.sort_values(key + ["val"], na_position="last")
    agg = d.groupby(key, observed=True).agg(
        val=("val", "first"), cens=("cens", "first"), lim=("lim", "min"),
        e90=("e90", "max"), nodiC=("nodiC", "max"), nodi_any=("nodi_any", "max"),
        days_late=("DAYS_LATE", "max"), recv=("VALUE_RECEIVED_DATE", "max"),
        permit=("EXTERNAL_PERMIT_NMBR", "first"), loc=("MONITORING_LOCATION_CODE", "first"),
    ).reset_index()
    print("long rows", len(agg))

    wide_val = agg.pivot(index=["sid", "month"], columns="var", values="val")
    wide_cen = agg.pivot(index=["sid", "month"], columns="var", values="cens").add_suffix("_cens")
    wide_lim = agg.pivot(index=["sid", "month"], columns="var", values="lim").add_suffix("_lim")
    wide_e90 = agg.pivot(index=["sid", "month"], columns="var", values="e90").add_suffix("_e90")
    meta = agg.groupby(["sid", "month"]).agg(
        permit=("permit", "first"), loc=("loc", "first"), nodiC=("nodiC", "max"),
        nodi_any=("nodi_any", "max"), days_late=("days_late", "max"), recv=("recv", "max"),
        n_vals=("val", lambda x: x.notna().sum()), e90_any=("e90", "max"))
    panel = pd.concat([meta, wide_val, wide_cen, wide_lim, wide_e90], axis=1).reset_index()
    panel["discharge"] = (panel.n_vals > 0).astype(int)
    panel = panel.sort_values(["sid", "month"]).reset_index(drop=True)
    panel["month_ts"] = panel.month.dt.to_timestamp()
    panel["month"] = panel.month.astype(str)
    panel.to_parquet(pdir / "panel_outfall_month.parquet", index=False)
    print(panel.shape)
    print("series", panel.sid.nunique(), "permits", panel.permit.nunique())
    print("discharge months", panel.discharge.sum(), "no-discharge", (panel.nodiC == 1).sum())
    for m in ["Fe", "Mn", "Al"]:
        v = panel[f"{m}_avg"]
        lim = panel[f"{m}_avg_lim"]
        exc = (v > lim) & (panel[f"{m}_avg_cens"] == 0)
        print(m, "avg reported", v.notna().sum(), "censored frac",
              round(panel.loc[v.notna(), f"{m}_avg_cens"].mean(), 3),
              "has limit", lim.notna().sum(), "exceed(avg>lim)", int(exc.sum()),
              "E90 any statbase", int(panel[[c for c in panel if c.startswith(m + "_") and c.endswith("_e90")]].max(axis=1).sum()))


if __name__ == "__main__":
    main()
