# ECE 225A Team 15 — Forecasting Bitcoin returns and realized variance

This package reproduces a chronological study of BTC/USD minute bars. The return analysis tests whether recent prices and volume improve forecasts of the next minute, hour, and day. The variance analysis predicts the next UTC day's sum of squared minute returns. A separate hourly backtest measures the effect of turnover and trading costs.

## Raw data and attribution

Download Prasoon Kottarathil's **Bitcoin Historical Dataset**, Kaggle dataset `prasoonkottarathil/btcinusd`, as a ZIP. Kaggle's metadata identifies version 4, updated March 1, 2022, and lists the license as **CC BY-SA 4.0**. The archive used here is 84,059,816 bytes, with SHA-256 `dbbd75c0137a199f4357f7ec17ed991abdc12db7a8ed9f85a34e818fd8c04086`. [Dataset page](https://www.kaggle.com/datasets/prasoonkottarathil/btcinusd) · [Download ZIP](https://www.kaggle.com/api/v1/datasets/download/prasoonkottarathil/btcinusd) · [Publisher metadata](https://api.kaggle.com/v1/datasets/view/prasoonkottarathil/btcinusd) · [License](https://creativecommons.org/licenses/by-sa/4.0/).

The results derive from the five files named `BTC-2017min.csv` through `BTC-2021min.csv`. The final file includes January and February 2022 and a partial March 1. Across the five files there are 2,675,301 time stamps. They span 2017-01-01 00:01 through 2022-03-01 03:43 UTC. The code sorts the reverse-chronological rows, validates the time grid, constructs features, forecasts and return paths, and aggregates forecast errors. The raw ZIP stays separate from these derived outputs.

## Reproduce the analysis

Use Python 3.11. Run the following in the directory containing this README. For a virtual environment, activate `.venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell before the installation step.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py /path/to/btcinusd.zip --out results
python code/make_report.py --results results --output Team15_Report.pdf
```

Supply the original ZIP path as one argument. For a separate run, choose an empty directory with `--out` and pass that same directory to `--results` when rendering the report. The runner writes forecasts and tables to disk at each stage and prints the archive checksum. Use `--save-minute` to retain the complete minute-level prediction table in addition to the default hourly and daily tables. The default run still fits and scores every eligible one-minute forecast.

On the reference macOS arm64 machine, the seven-stage analysis ran from the original ZIP to an empty output directory in 67.2 seconds using Python 3.11.8. All 22 outputs matched the reference run. Numeric CSVs agreed within an absolute difference of 2.7 × 10⁻¹⁵, JSON numbers within 9.1 × 10⁻¹³, and the volatility figure matched pixel for pixel. The two volume-ablation tables and the predictions used by the backtest matched exactly after decompression.

## Source files and outputs

| Source | Computation | Main outputs in the results directory |
| --- | --- | --- |
| `run_all.py` | Runs the seven analysis stages in dependency order using the active interpreter and a headless plotting backend. | Prints checksum, progress, and elapsed time. |
| `code/explore.py` | Audits source coverage, invalid bars, missing minutes, zero volume and unchanged closes. Computes training-window moments, dependence and variance ratios. | `audit_*.csv`, `audit_summary.json`, `training_diagnostics.json` |
| `code/returns.py` | Makes quarterly, expanding-window zero, historical-mean, Ridge, and gradient-boosted forecasts. Scores non-overlapping horizons and runs a paired block bootstrap. | `returns_metrics.csv`, `returns_bootstrap.csv`, `returns_*_predictions.csv.gz`, `returns_hourly_signals.csv.gz` |
| `code/ablation.py` | Refits price-only and price-plus-volume Ridge on identical origins. Uses the main return metrics to check agreement with the full model. | `returns_ablation.csv` |
| `code/volatility.py` | Builds complete-day realized variance, fits HAR and GARCH, compares four forecasts on common days, and runs paired block inference. | `vol_daily_predictions.csv`, `vol_quarterly_fits.csv`, `vol_scores.csv`, `vol_inference.csv`, `volatility.png` |
| `code/vol_volume.py` | Compares HAR with and without lagged volume on identical dates. Adds a positive log-HAR specification with a training-only retransformation correction. | `vol_volume.csv`, `vol_volume_predictions.csv` |
| `code/sensitivity.py` | Recomputes the realized-variance target using 1-minute and 5-minute sampling, then evaluates on common days. | `sampling_sensitivity.csv` |
| `code/backtest.py` | Uses causal hourly Ridge signals to compare cash/long, buy-and-hold and cash at 0, 1, 5 and 10 basis points per side. | `cost_summary.csv`, `cost_metadata.json`, `cost_paths.csv.gz` |
| `code/make_report.py` | Builds the course report from the result tables and figure. | PDF at the supplied `--output` path. |

For a single analysis stage, run `python code/SCRIPT.py /path/to/btcinusd.zip --out results`. Run `returns.py` first for `ablation.py` and `backtest.py`. The two ablation scripts import utilities from adjacent source files. Running from an extracted code package preserves those relative imports.

## Reading the results

- All timestamps use UTC. A source minute label marks the opening of a bar. The `timestamp` in the scored return prediction files marks the bar's closing boundary. `origin_bar` records its original label. In the separate hourly signals file, `timestamp` records the original bar's **opening** time. A signal derived from a 09:59 bar becomes observable at 10:00 and is eligible to trade starting at 10:01.
- Model fitting starts from the 2017–2019 history. Each quarterly refit uses available earlier outcomes. A return label requires consecutive observed minute returns throughout its horizon. A daily realized-variance label requires 1,440 observed returns. Calendar gaps affect the number of eligible origins.
- `r2_vs_zero` is one minus model mean squared error divided by the zero-return benchmark's mean squared error. Positive values favor the model. In the variance results, lower MSE and QLIKE indicate better forecasts. The year labeled 2022 covers only the available partial year.
- The strategy allocates all wealth either to cash or to BTC. The first recorded trade in a positive-volume bar supplies a proxy execution price. An unfilled hourly order expires at the end of its one-hour window. Missing signals or expired orders leave the prior position in place. Cash and buy-and-hold span the same period. The backtest measures costs on actual position changes and settles all holdings at the end.
- Random seeds are fixed in the tree fit, training subsample and bootstraps. The runner requests single-threaded numerical libraries. Different numerical libraries or platforms may change low-order digits in regressions and constrained optimization. Compare decompressed tables for numerical reproducibility. Gzip timestamps and graphical renderers can change file bytes even when the numbers agree.
