"""Step 23: build the cross-state external cohorts (WV, KY, VA) with the unchanged PA protocol.

Raw inputs are kept outside the project (SHA-256 recorded in data_external/SOURCES.md):
  npdes_downloads.zip                          ECHO national permit index (SIC/NAICS, permits,
                                               facilities, outfall coordinates)
  {ST}_FY{2021..2025}_NPDES_DMRS_LIMITS.zip     ECHO state-year DMR and limit tables
Coal permits follow the PA rule: PRIMARY_INDICATOR_FLAG == "Y" and SIC 1221/1222/1231 or
NAICS 212111-212115; only external outfalls (PERM_FEATURE_TYPE_CODE == "EXO") are kept.
DMR rows (17 columns used downstream) are pre-filtered to the parameters / locations / statistical bases that step 02 uses
(memory only; step 02 applies the same filter) after the code aliases below, then steps 02 and 03
run unchanged on the
cohort folder data_external/{ST}/.
Usage: python 23_external_build.py RAW_DIR [WV KY VA]
"""
import importlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
EXT = ROOT / "data_external"
step02 = importlib.import_module("02_build_panel")
step03 = importlib.import_module("03_features")

COAL_SIC = {"1221", "1222", "1231"}
COAL_NAICS = {str(x) for x in range(212111, 212116)}
FYS = range(2021, 2026)
# KY coal permits report metals only as total recoverable (00980 Fe, 11123 Mn, 01104 Al); they are
# mapped to the total codes used in PA (an analyte-definition shift, reported separately).
PARAM_ALIAS = {"KY": {"00980": "01045", "11123": "01055", "01104": "01105"}}
# WV codes the monthly maximum as MN instead of the daily maximum DD used in PA/VA.
STAT_ALIAS = {"MN": "DD"}
# the DMR columns that steps 02-03 read (the limits table is not used downstream)
SLIM = ["EXTERNAL_PERMIT_NMBR", "PERM_FEATURE_NMBR", "MONITORING_LOCATION_CODE", "PARAMETER_CODE",
        "STATISTICAL_BASE_CODE", "DMR_UNIT_DESC", "LIMIT_UNIT_DESC", "MONITORING_PERIOD_END_DATE",
        "DMR_VALUE_STANDARD_UNITS", "DMR_VALUE_NMBR", "DMR_VALUE_QUALIFIER_CODE",
        "LIMIT_VALUE_STANDARD_UNITS", "LIMIT_VALUE_NMBR", "VIOLATION_CODE", "NODI_CODE", "DAYS_LATE",
        "VALUE_RECEIVED_DATE"]


def read_zip_csv(z, member, **kw):
    with z.open(member) as fh:
        return pd.read_csv(fh, dtype=str, encoding="utf-8-sig", low_memory=False, **kw)


def iter_zip_csv(z, member, chunksize=200_000, **kw):
    """Yield chunks while the zip member stays open."""
    with z.open(member) as fh:
        yield from pd.read_csv(fh, dtype=str, encoding="utf-8-sig", chunksize=chunksize, **kw)


def coal_index(raw):
    with zipfile.ZipFile(raw / "npdes_downloads.zip") as z:
        sic = read_zip_csv(z, "NPDES_SICS.csv")
        nai = read_zip_csv(z, "NPDES_NAICS.csv")
        sic = sic[(sic.PRIMARY_INDICATOR_FLAG == "Y") & sic.SIC_CODE.isin(COAL_SIC)]
        nai = nai[(nai.PRIMARY_INDICATOR_FLAG == "Y") & nai.NAICS_CODE.isin(COAL_NAICS)]
        ind = pd.concat([
            sic.rename(columns={"SIC_CODE": "INDUSTRY_CODE", "SIC_DESC": "INDUSTRY_DESC"}).assign(CODE_SYSTEM="SIC"),
            nai.rename(columns={"NAICS_CODE": "INDUSTRY_CODE", "NAICS_DESC": "INDUSTRY_DESC"}).assign(CODE_SYSTEM="NAICS"),
        ], ignore_index=True)[["NPDES_ID", "CODE_SYSTEM", "INDUSTRY_CODE", "INDUSTRY_DESC", "PRIMARY_INDICATOR_FLAG"]]
        coal = set(ind.NPDES_ID)
        fac = filtered(z, "ICIS_FACILITIES.csv", "NPDES_ID", coal)
        per = filtered(z, "ICIS_PERMITS.csv", "EXTERNAL_PERMIT_NMBR", coal)
        out = filtered(z, "NPDES_PERM_FEATURE_COORDS.csv", "EXTERNAL_PERMIT_NMBR", coal)
    return ind, fac, per, out


def filtered(z, member, key, ids):
    """Chunked read of a large index table keeping only rows whose key is in ids."""
    return pd.concat([ch[ch[key].isin(ids)] for ch in iter_zip_csv(z, member)],
                     ignore_index=True)


def load_state(raw, st, coal):
    keep_par, keep_loc, keep_sb = set(step02.PARAMS), step02.LOCS, set(step02.STATS)
    dmr_parts, n_raw = [], {}
    for fy in FYS:
        zpath = raw / f"{st}_FY{fy}_NPDES_DMRS_LIMITS.zip"
        with zipfile.ZipFile(zpath) as z:
            nd = 0
            for ch in iter_zip_csv(z, f"{st}_FY{fy}_NPDES_DMRS.csv",
                                   usecols=SLIM + ["PERM_FEATURE_TYPE_CODE"]):
                ch = ch[ch.EXTERNAL_PERMIT_NMBR.isin(coal) & (ch.PERM_FEATURE_TYPE_CODE == "EXO")]
                nd += len(ch)
                if st in PARAM_ALIAS:
                    ch["PARAMETER_CODE"] = ch.PARAMETER_CODE.replace(PARAM_ALIAS[st])
                ch["STATISTICAL_BASE_CODE"] = ch.STATISTICAL_BASE_CODE.replace(STAT_ALIAS)
                ch = ch[ch.PARAMETER_CODE.isin(keep_par) & ch.MONITORING_LOCATION_CODE.isin(keep_loc)
                        & ch.STATISTICAL_BASE_CODE.isin(keep_sb)]
                dmr_parts.append(ch.drop(columns="PERM_FEATURE_TYPE_CODE").assign(SOURCE_FY=fy))
        n_raw[fy] = nd
        print(st, fy, "coal EXO DMR rows", nd, flush=True)
    dmr = pd.concat(dmr_parts, ignore_index=True)
    del dmr_parts
    for c in ["DMR_VALUE_NMBR", "DMR_VALUE_STANDARD_UNITS", "LIMIT_VALUE_NMBR",
              "LIMIT_VALUE_STANDARD_UNITS", "DAYS_LATE"]:
        dmr[c] = pd.to_numeric(dmr[c], errors="coerce")
    for c in ["MONITORING_PERIOD_END_DATE", "VALUE_RECEIVED_DATE"]:
        dmr[c] = pd.to_datetime(dmr[c], format="%m/%d/%Y", errors="coerce")
    return dmr, n_raw


def main():
    raw = Path(sys.argv[1])
    states = sys.argv[2:] or ["WV", "KY", "VA"]
    ind, fac, per, outf = coal_index(raw)
    rows = []
    for st in states:
        pdir = EXT / st
        pdir.mkdir(parents=True, exist_ok=True)
        dmr, n_raw = load_state(raw, st, set(ind.NPDES_ID))
        permits = set(dmr.EXTERNAL_PERMIT_NMBR)
        pre = pdir / f"{st}_Coal_Mining"
        i2 = ind[ind.NPDES_ID.isin(permits)].copy()
        i2["HAS_DMR_ROWS"] = True
        i2["HAS_LIMIT_ROWS"] = i2.NPDES_ID.isin(set(dmr.EXTERNAL_PERMIT_NMBR[dmr.LIMIT_VALUE_NMBR.notna()]))
        i2.to_csv(f"{pre}_Permit_Industry_Codes.csv", index=False)
        fac[fac.NPDES_ID.isin(permits)][["NPDES_ID", "FACILITY_UIN", "FACILITY_TYPE_CODE", "FACILITY_NAME", "CITY",
                                         "COUNTY_CODE", "STATE_CODE", "ZIP", "GEOCODE_LATITUDE",
                                         "GEOCODE_LONGITUDE"]].to_csv(f"{pre}_ICIS_FACILITIES.csv", index=False)
        per[per.EXTERNAL_PERMIT_NMBR.isin(permits)].to_csv(f"{pre}_ICIS_PERMITS.csv", index=False)
        outf[outf.EXTERNAL_PERMIT_NMBR.isin(permits)].to_csv(f"{pre}_Outfalls.csv", index=False)
        dmr.to_parquet(pdir / "dmr_all.parquet", index=False)
        print(st, "DMR (model params)", dmr.shape, "permits", len(permits), flush=True)
        n_model = len(dmr)
        del dmr
        step02.main(pdir)
        step03.build(pdir, pre)
        rows.append(dict(state=st, coal_exo_dmr_rows=sum(n_raw.values()), model_param_rows=n_model,
                         permits=len(permits), **{f"rows_FY{k}": v for k, v in n_raw.items()}))
    s = pd.DataFrame(rows)
    f = EXT / "build_summary.csv"
    if f.exists():
        s = pd.concat([pd.read_csv(f), s]).drop_duplicates("state", keep="last")
    s.to_csv(f, index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
