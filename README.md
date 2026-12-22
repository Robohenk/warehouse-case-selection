# Which warehouse orders count?

Reproduction package for the public-log experiment in *Which warehouse orders count? Case selection in remaining-time prediction*. All data in this directory concern the anonymised public outbound warehouse. No proprietary event records or forecast pairs are included.

Version 1.1 preserves the original experiment. It adds timing, duration, clock, training and calendar checks, plus an independent implementation. The added comparisons were developed after the main results. Version 1.2 adds a review-stage independent check (`review/`), three leakage tests and a content-based comparison of regenerated results. It changes no estimate. For a concise account read PROTOCOL.md and VALIDATION.md.

## Reproduce the study

Use 64-bit Linux on x86-64 and CPython 3.12. The reference build used Python 3.12.16 and the CPU-only XGBoost wheel. Start in the extracted project directory.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python run.py
```

The runner verifies the input package, runs the test suite, performs the validation and final fits, retrains 30 controls, calculates the paired uncertainty intervals, runs the exploratory refits and checks the results independently. The complete run includes about 100 single-threaded model fits. It took about 15 minutes on a two-core x86-64 virtual machine. The output goes to a new directory named `rerun`. Pass `--out another_run` for later repetitions. The program preserves the included reference results. A different operating system may change binary model files or floating-point results. Gzip files are compared after decompression, because their compressed bytes depend on the zlib build.

For a faster check after installation use `.venv/bin/python run.py --verify-only`. This reconstructs the test features from the original CSV and checks the supplied models, forecasts, errors, reporting-hour calculations and primary intervals without training again. In this Git repository the input file is not stored. On the first run it is downloaded from Figshare into `data/` and checked against the SHA-256 in `source.json`. The archived package version includes the file. To test retrieval into another location, pass `--data fresh_data` with an empty directory. An exact input checksum is required. Internet access is needed for dependency installation or a fresh download.

## Central comparison

All errors below are in minutes. Each order has equal weight regardless of the number of predictions. Both tree models forecast all 71,746 test observations before any reporting filter.

| Orders scored | Trained on all 29,009 orders | Trained on 15,626 same-day orders | Change from refitting |
| --- | ---: | ---: | ---: |
| All 12,582 later arrivals | 765.87 | 870.91 | +105.04 |
| 6,572 same-day arrivals | 198.03 | 117.48 | −80.55 |
| 6,010 arrivals crossing midnight | 1,386.81 | 1,694.79 | +307.99 |

The apparent improvement on same-day orders changes sign on all arrivals. A day is the UTC calendar day in the released records. This is a retrospective screen. It depends on a completion time unknown at arrival. None of the scores estimates service-level compliance or the effect of a live intervention.

## Contents

| File | Purpose |
| --- | --- |
| `source.json`, `data/` | Versioned Figshare attribution, field mappings and digests; `data/` receives the unaltered selected file on first run |
| `plan.json`, `PROTOCOL.md` | Experimental decisions, independent random streams and supplementary checks |
| `warehouse.py`, `fit.py` | Input checks, order construction, feature encoding, tree and median fits, fixed predictions, size controls |
| `estimate.py` | Paired score changes, bootstrap, weighting, boundary and observation-window checks |
| `supplement.py` | Data for the refitting figure and descriptive duration and mixture calculations |
| `verify.py`, `tests/` | Terminal-code replay and 21 unit tests |
| `audit_scores.py`, `short_orders.py` | Arrival-date forecast comparisons, edge checks and the under-24-hour fit |
| `alternatives.py`, `refit_checks.py` | Baselines, training weights, validation, rolling windows and clock refits |
| `audit/` | Standalone reimplementation and comparison, source checks and independent rescoring |
| `review/` | Review-stage independent check from the raw CSV, with its recorded output (version 1.2) |
| `results/` | Frozen complete results, fitted models, prediction keys and column definitions |
| `SHA256SUMS` | Checksums of the distributed inputs, code and outputs |

For an editable copy, keep an untouched package as the reference. If changing the analysis, call the analysis scripts in the order shown in `run.py` with a separate output directory. The integrity check in `run.py` intentionally checks the original files.

## Reading the outputs

- `ingestion.json`, `cohorts.csv` and `orders.csv.gz` document initial counts, ties, start dates, endpoints, prediction counts and partitions. Order IDs are text. All absolute times labelled `utc_s` are seconds since the Unix epoch. The development and final partitions overlap by design. Only B is a total, with S and X as disjoint subsets.
- `validation.csv` gives the validation scores. `model_B.json` and `model_S.json` record feature order and the actual booster configuration. Corresponding `.ubj` files contain the final fitted XGBoost models.
- `predictions.csv.gz` has one row per order and prediction index. The target and all four forecast columns are minutes. The final letter is the training group. `order_losses.csv.gz` contains mean absolute errors per order, plus first-forecast losses. `daily.csv` reports descriptive results by UTC start date.
- `all_scores.csv` contains full-precision cell results. `intervals.csv` adds percentile intervals. Each two-letter term gives training membership first, evaluation membership second. B denotes all eligible orders, S completion on the day of arrival and X crossing midnight. E, T, D and I follow the definitions in `PROTOCOL.md`. T_S and T_X compare fits on S and X. Gap means boosted trees minus the historical median.
- `order` is the primary analysis. `prefix` weights each forecast equally. `first` uses each order's first forecast. `without_edge` excludes late arrivals at a fixed 192-hour cutoff. `weekly_blocks` changes the resampling scheme only. All intervals are conditional on fitted models. Dates are resampled together across the two fits and predictors. Undefined cells, if any, are counted as unsupported.
- `volume.csv` contains the 30 size-matched refits and hashes of the order lists. `clock_full.csv` contains the retained counts, percentages, MAE, differences and continuous reference for each hour. `diagnostics.json` records selected checks. `duration_groups.csv` and `composition.json` provide the explicitly exploratory calculations.
- Only `scores.csv`, `contrasts.csv`, `refit.csv`, `clock.csv`, `timing.csv` and `subday.csv` feed the LaTeX displays. Copy these six files together into the manuscript directory after a successful run. Round only at export. Prose must be checked separately if the data or model change.

## Audit and sensitivity results

- `raw_audit.json` reports the ledger, source checks, tied timestamps, actual maximum span and end-of-file diagnostics. `phases.csv` and `timing.csv` cover forecasts issued at different times. The column `contribution` retains original weights. Use the distinct `difference` column for the per-order comparison within a time period. Positive values indicate more error under same-day training.
- `predictions_H.csv.gz` adds the under-24-hour model on the identical forecast keys. Join to the main predictions by order ID and index. `subday_full.csv` and `subday.csv` compare it with same-day training. The S minus H interval concerns the additional restriction after excluding all spans of at least 24 hours.
- `dependence.csv`, `signs.csv` and `placement.csv` record deletion and grouping checks, direction by order and date, and resampled differences between midnight and the pooled clock. `refit_hours.csv` varies eligibility in both training and evaluation. The original `clock_full.csv` holds the broad model fixed.
- `capacity.csv`, `rolling.csv`, `validation_gap.csv` and `alternative_fit.csv` cover tree counts, later scoring windows, a shifted validation window and alternative weighting. `baselines.csv` compares 12 median specifications. The original baseline is the unweighted index-only row. `T` always compares restricted and broad fits on the same broad scoring population for its row.

## Run the independent reimplementation

The ordinary runner compares the stored independent estimates with newly computed results. To regenerate those estimates from scratch in a second code path, use the commands below from the extracted directory. The checked-in implementation imports no primary analysis module. It needs the same packages. Do not use Python's assertion-disabling optimization flags.

```sh
.venv/bin/python audit/independent.py data/outbound_2024_06_10_obfuscated.csv plan.json --volume > independent_run.jsonl
.venv/bin/python audit/compare.py independent_run.jsonl results
```

Omit `--volume` for 126 comparisons or include it for all 156. The check fails at an absolute discrepancy of 1e-9 or more. The included record is `audit/reconstruction.jsonl`. The uncompressed input is about 73 MB. No network connection is needed after installing dependencies.

## Provenance and reuse

P, E (2025). [Warehouse outbound event log, version 1](https://doi.org/10.6084/m9.figshare.29500898.v1). Figshare. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original file is unmodified. The accompanying predictions and analysis tables are derived from it. The [source study](https://doi.org/10.48550/arXiv.2509.18986) describes the warehouse and original preprocessing. This study uses its selected time period with new prediction, weighting and selection rules. See `NOTICE.md` for details.

The implementation and verification were developed with OpenAI Codex. The version 1.2 review checks were written with Anthropic's Claude. The source authors are credited for the original data and their study. They have not endorsed this secondary analysis.
