# Metal exceedance curves for coal mine discharge

Core analysis code for *Learning metal exceedance curves for permit and screening thresholds from censored coal mine discharge records*. The model combines a censored distribution of log concentration with monotone threshold comparisons. The Pennsylvania cohort spans fiscal years 2021–2025. External tests use West Virginia, Kentucky and Virginia.

## Run the small example

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/example_curve.py
```

The example generates a small censored dataset, fits both component models and verifies that risk decreases or stays constant as the threshold increases. It requires no EPA downloads. The full simulation with known concentration distributions runs with `python scripts/20_simulation.py`.

## Reconstruct the cohorts

Download the national permit index and relevant state-by-year ZIP files to a single directory. The 21 archive URLs and study-snapshot hashes are listed in [epa_sources.tsv](epa_sources.tsv). EPA refreshes the downloads. Compare their checksums before attempting an exact numerical replication. The index and monitoring records are distributed by [EPA ECHO](https://echo.epa.gov/tools/data-downloads/icis-npdes-dmr-and-limit-data-set).

```sh
python scripts/prepare_pennsylvania.py /path/to/epa-zips
python scripts/23_external_build.py /path/to/epa-zips WV KY VA
```

The first command constructs the training panel in `data_processed/`. The second creates the three state panels in `data_external/`. Both preserve numerical laboratory upper bounds. The stored field `discharge` indicates a numerical report for any retained parameter. A metal concentration is usable when the relevant metal itself has a positive numerical value or upper bound.

## Reproduce the comparisons

```sh
python scripts/05_hurdle_alarm.py
python scripts/12_policy_scenario.py
python scripts/mn_footprint.py results/hurdle_risk_FY24_25.parquet
python scripts/24_cross_state.py exceed Fe Mn Al
python scripts/24_cross_state.py alarm
python scripts/24_cross_state.py summary
```

The first two commands fit metal-specific curves and compute monthly alarm and manganese scenario results. The third prints the expected crossing months, the bounds on expected affected series and the within-series independence estimate for each threshold. For the study snapshot, the 0.3 mg/L screen gives approximately 703 crossing months, 237.0 expected series under independence and dependence bounds of 120.8–266.1 series. The cross-state commands refit in Pennsylvania with coordinates omitted and apply those models to the three external cohorts.

The two model components are in [csdb.py](scripts/csdb.py) and [mtab.py](scripts/mtab.py). Shared threshold definitions and scoring are in [common.py](scripts/common.py). The comparison-model factory and paired bootstrap used by the external tests are in [13_generalization_plus.py](scripts/13_generalization_plus.py) and [18_supp_summary.py](scripts/18_supp_summary.py).
