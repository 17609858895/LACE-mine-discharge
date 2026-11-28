"""Step 3: forecasting features on a complete monthly grid per outfall series.

Every feature for target month t uses only months <= t-1 (one-month-ahead forecast).
Permit limits for month t are treated as known in advance (they are written in the
permit). Static permit/facility attributes are joined by permit number.
Non-detects keep their reported value plus a censoring indicator; no substitution.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_processed"

DYN = ["Fe_avg", "Mn_avg", "Al_avg", "TSS_avg", "Fe_imax", "Mn_imax", "Al_imax",
       "pH_imin", "pH_imax", "Alk_imax", "Acid_imax", "NetAlk_imin", "SO4_imax",
       "Flow_avg", "Osm_avg", "TDS_avg", "SC_avg"]
METALS = ["Fe", "Mn", "Al"]


def log_tr(v, name):
    if name.startswith("pH") or name.startswith("NetAlk"):
        return v
    return np.log10(v.clip(lower=0) + 1e-3)


def build(pdir=P, static=ROOT / "data_raw" / "PA" / "PA_Coal_Mining"):
    """pdir: folder with panel_outfall_month.parquet; static: prefix of the permit/facility CSVs."""
    p = pd.read_parquet(pdir / "panel_outfall_month.parquet")
    p["month_ts"] = pd.to_datetime(p["month_ts"])
    # cohorts that never report a variable (e.g. no Al in VA) get all-missing columns
    need = DYN + [f"{m}_{sb}{suf}" for m in METALS for sb in ("avg", "dmax", "imax") for suf in ("", "_lim")]
    for col in need:
        if col not in p:
            p[col] = np.nan
        if f"{col}_cens" not in p and not col.endswith("_lim"):
            p[f"{col}_cens"] = np.nan
    # complete monthly grid per series between its first and last record
    grids = []
    for sid, g in p.groupby("sid", sort=False):
        idx = pd.date_range(g.month_ts.min(), g.month_ts.max(), freq="MS")
        gg = g.set_index("month_ts").reindex(idx)
        gg["sid"] = sid
        gg["permit"] = g.permit.iloc[0]
        gg["loc"] = g["loc"].iloc[0]
        gg.index.name = "month_ts"
        grids.append(gg.reset_index())
    g = pd.concat(grids, ignore_index=True)
    g["reported"] = g["n_vals"].notna() | g["nodiC"].notna()
    g["discharge"] = g["discharge"].fillna(0)
    g["nodiC"] = g["nodiC"].fillna(0)
    g["norep"] = (~g["reported"]).astype(int)

    # exceedance flag per metal (any statistical base, value > limit and not censored)
    for m in METALS:
        ex = np.zeros(len(g), dtype=bool)
        for sb in ["avg", "dmax", "imax"]:
            v, lim, c = g.get(f"{m}_{sb}"), g.get(f"{m}_{sb}_lim"), g.get(f"{m}_{sb}_cens")
            if v is None or lim is None:
                continue
            ex |= ((v > lim) & (c == 0)).fillna(False).to_numpy()
        e90 = g[[c for c in g.columns if c.startswith(m + "_") and c.endswith("_e90")]].fillna(0).max(axis=1) > 0
        g[f"{m}_exc"] = (ex | e90.to_numpy()).astype(int)
    g["any_exc"] = g[[f"{m}_exc" for m in METALS]].max(axis=1)

    gb = g.groupby("sid", sort=False)
    feats = {}
    for v in DYN:
        x = log_tr(g[v], v)
        sh = x.groupby(g.sid).shift(1)
        feats[f"{v}_lag1"] = sh
        feats[f"{v}_last"] = sh.groupby(g.sid).ffill()
        obs = g[v].notna().astype(float).groupby(g.sid).shift(1)
        # months since last observation of v
        cnt = obs.groupby(g.sid).cumsum()
        feats[f"{v}_msince"] = g.groupby([g.sid, cnt]).cumcount().where(cnt > 0)
        for w in (3, 12):
            feats[f"{v}_mean{w}"] = sh.groupby(g.sid).transform(lambda s: s.rolling(w, min_periods=1).mean())
        feats[f"{v}_max12"] = sh.groupby(g.sid).transform(lambda s: s.rolling(12, min_periods=1).max())
        feats[f"{v}_std12"] = sh.groupby(g.sid).transform(lambda s: s.rolling(12, min_periods=2).std())
        feats[f"{v}_mean_all"] = sh.groupby(g.sid).transform(lambda s: s.expanding().mean())
        cen = f"{v}_cens"
        if cen in g:
            csh = g[cen].groupby(g.sid).shift(1)
            feats[f"{v}_cens_last"] = csh.groupby(g.sid).ffill()
            feats[f"{v}_cfrac12"] = csh.groupby(g.sid).transform(lambda s: s.rolling(12, min_periods=1).mean())
    # metal-to-limit ratios (last observed) and compliance history
    for m in METALS:
        r = (g[f"{m}_avg"] / g[f"{m}_avg_lim"]).groupby(g.sid).shift(1)
        feats[f"{m}_ratio_last"] = r.groupby(g.sid).ffill()
        ex = g[f"{m}_exc"].groupby(g.sid).shift(1)
        feats[f"{m}_exc_cum"] = ex.groupby(g.sid).cumsum()
        feats[f"{m}_exc_12"] = ex.groupby(g.sid).transform(lambda s: s.rolling(12, min_periods=1).sum())
        feats[f"{m}_lim_now"] = np.log10(g[f"{m}_avg_lim"])
    for flag in ["discharge", "nodiC", "norep", "any_exc"]:
        sh = g[flag].groupby(g.sid).shift(1)
        feats[f"{flag}_lag1"] = sh
        feats[f"{flag}_sum3"] = sh.groupby(g.sid).transform(lambda s: s.rolling(3, min_periods=1).sum())
        feats[f"{flag}_sum12"] = sh.groupby(g.sid).transform(lambda s: s.rolling(12, min_periods=1).sum())
        feats[f"{flag}_cum"] = sh.groupby(g.sid).cumsum()
    dsh = g["discharge"].groupby(g.sid).shift(1).fillna(0)
    c2 = dsh.groupby(g.sid).cumsum()
    feats["months_since_discharge"] = g.groupby([g.sid, c2]).cumcount().where(c2 > 0)
    feats["series_age"] = gb.cumcount()
    feats["late_last"] = g["days_late"].groupby(g.sid).shift(1).groupby(g.sid).ffill()
    F = pd.DataFrame(feats)
    F["moy_sin"] = np.sin(2 * np.pi * g.month_ts.dt.month / 12)
    F["moy_cos"] = np.cos(2 * np.pi * g.month_ts.dt.month / 12)
    F["loc_E1"] = (g["loc"] == "E1").astype(int)

    out = pd.concat([g[["sid", "permit", "loc", "month_ts", "discharge", "nodiC", "norep",
                        "any_exc"] + [f"{m}_exc" for m in METALS]
                       + [f"{m}_{s}" for m in METALS for s in ["avg"]]
                       + [f"{m}_avg_cens" for m in METALS] + [f"{m}_avg_lim" for m in METALS]],
                     F], axis=1)

    # static attributes
    ind = pd.read_csv(f"{static}_Permit_Industry_Codes.csv", dtype=str)
    ind = ind[(ind.PRIMARY_INDICATOR_FLAG == "Y") & (ind.CODE_SYSTEM == "SIC")]
    ind = ind.drop_duplicates("NPDES_ID").set_index("NPDES_ID").INDUSTRY_CODE
    out["sic"] = out.permit.map(ind).fillna("other")
    for code in ["1221", "1222", "1231"]:
        out[f"sic_{code}"] = (out.sic == code).astype(int)
    fac = pd.read_csv(f"{static}_ICIS_FACILITIES.csv", dtype=str)
    fac = fac.drop_duplicates("NPDES_ID").set_index("NPDES_ID")
    out["lat"] = out.permit.map(pd.to_numeric(fac.GEOCODE_LATITUDE, errors="coerce"))
    out["lon"] = out.permit.map(pd.to_numeric(fac.GEOCODE_LONGITUDE, errors="coerce"))
    out["county"] = out.permit.map(fac.COUNTY_CODE)
    per = pd.read_csv(f"{static}_ICIS_PERMITS.csv", dtype=str)
    per = per.sort_values("VERSION_NMBR").drop_duplicates("EXTERNAL_PERMIT_NMBR", keep="last")
    per = per.set_index("EXTERNAL_PERMIT_NMBR")
    out["gp_permit"] = (out.permit.map(per.PERMIT_TYPE_CODE) == "GPC").astype(int)
    out["n_outfalls"] = out.permit.map(out.groupby("permit").sid.nunique())
    out["fy"] = out.month_ts.dt.year + (out.month_ts.dt.month >= 10).astype(int)
    out.to_parquet(pdir / "features_outfall_month.parquet", index=False)
    print(out.shape)
    print(out.groupby("fy").agg(rows=("sid", "size"), dis=("discharge", "sum"),
                                exc=("any_exc", "sum")))


if __name__ == "__main__":
    build()
