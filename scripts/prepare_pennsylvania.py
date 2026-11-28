"""Build the Pennsylvania feature panel from unfiltered EPA ECHO ZIP downloads."""
import argparse
import importlib
import zipfile
from pathlib import Path

import pandas as pd

cohorts = importlib.import_module("23_external_build")
panel = importlib.import_module("02_build_panel")
features = importlib.import_module("03_features")


def build(raw, out):
    industry, facilities, permits, _ = cohorts.coal_index(raw)
    selected = set(industry.NPDES_ID)
    blocks = []
    row_count = 0
    for year in cohorts.FYS:
        archive = raw / f"PA_FY{year}_NPDES_DMRS_LIMITS.zip"
        with zipfile.ZipFile(archive) as source:
            stream = cohorts.iter_zip_csv(source, f"PA_FY{year}_NPDES_DMRS.csv",
                                         usecols=cohorts.SLIM + ["PERM_FEATURE_TYPE_CODE"])
            for chunk in stream:
                matches = chunk.EXTERNAL_PERMIT_NMBR.isin(selected) & chunk.PERM_FEATURE_TYPE_CODE.eq("EXO")
                row_count += int(matches.sum())
                sample = chunk.loc[matches & chunk.PARAMETER_CODE.isin(panel.PARAMS)
                                   & chunk.MONITORING_LOCATION_CODE.isin(panel.LOCS)
                                   & chunk.STATISTICAL_BASE_CODE.isin(panel.STATS), cohorts.SLIM]
                blocks.append(sample.assign(SOURCE_FY=year))
    records = pd.concat(blocks, ignore_index=True)
    for col in ["DMR_VALUE_NMBR", "DMR_VALUE_STANDARD_UNITS", "LIMIT_VALUE_NMBR",
                "LIMIT_VALUE_STANDARD_UNITS", "DAYS_LATE"]:
        records[col] = pd.to_numeric(records[col], errors="coerce")
    for col in ["MONITORING_PERIOD_END_DATE", "VALUE_RECEIVED_DATE"]:
        records[col] = pd.to_datetime(records[col], format="%m/%d/%Y", errors="coerce")
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "PA_Coal_Mining"
    ids = set(records.EXTERNAL_PERMIT_NMBR)
    for frame, key, suffix in [(industry, "NPDES_ID", "Permit_Industry_Codes"),
                               (facilities, "NPDES_ID", "ICIS_FACILITIES"),
                               (permits, "EXTERNAL_PERMIT_NMBR", "ICIS_PERMITS")]:
        frame.loc[frame[key].isin(ids)].to_csv(f"{prefix}_{suffix}.csv", index=False)
    records.to_parquet(out / "dmr_all.parquet", index=False)
    panel.main(out)
    features.build(out, prefix)
    print(f"Coal-mine external-outfall records before parameter selection: {row_count:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory with the national index and five PA ZIPs")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data_processed")
    args = parser.parse_args()
    build(args.raw, args.out)
