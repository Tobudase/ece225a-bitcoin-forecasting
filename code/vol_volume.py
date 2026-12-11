"""Does past-day Bitcoin trading volume improve HAR forecasts? Descriptive ablation."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from volatility import FEATURES, load_daily, loss_vectors


def prior_volume_anomaly(archive):
    frames = []
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("min.csv")):
            frame = pd.read_csv(z.open(name), usecols=["unix", "Volume BTC"])
            frame.index = pd.to_datetime(frame.pop("unix"), unit="s", utc=True)
            frames.append(frame["Volume BTC"].where(frame["Volume BTC"] >= 0))
    volume = pd.concat(frames).sort_index()
    if volume.index.has_duplicates:
        raise ValueError("Duplicate volume timestamps")
    # Yesterday compared with the trailing 30 complete calendar days ending yesterday.
    prior_log_volume = np.log1p(volume.asfreq("min").resample("D").sum(min_count=1440)).shift()
    return prior_log_volume - prior_log_volume.rolling(30).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results")
    args = parser.parse_args()
    daily = load_daily(args.archive)
    daily["volume_anomaly"] = prior_volume_anomaly(args.archive)
    design = daily.dropna(subset=["actual", *FEATURES])
    if design["volume_anomaly"].isna().any():
        raise ValueError("Volume support differs from primary HAR model; review common dates.")
    if (design[["actual", *FEATURES]] <= 0).any().any():
        raise ValueError("Nonpositive RV encountered on the common log-HAR sample.")
    log_features = ["log_" + name for name in FEATURES]
    design = design.copy()
    design[log_features] = np.log(design[FEATURES])
    forecasts = []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    for origin in pd.date_range(start, daily.index[-1], freq="QS"):
        train = design.loc[design.index < origin]
        test = design.loc[(design.index >= origin) & (design.index < origin + pd.DateOffset(months=3))].copy()
        if test.empty:
            continue
        for model, variables in [("har", FEATURES), ("har_volume", [*FEATURES, "volume_anomaly"])]:
            x = np.column_stack([np.ones(len(train)), train[variables]])
            coef = np.linalg.lstsq(x, train.actual, rcond=None)[0]
            test[model] = np.maximum(np.column_stack([np.ones(len(test)), test[variables]]) @ coef, 1e-12)
        # Post-hoc positive-model sensitivity. The training residuals alone determine
        # Duan's smearing factor that converts log predictions to variance units.
        for model, variables in [("log_har", log_features),
                                 ("log_har_volume", [*log_features, "volume_anomaly"])]:
            x = np.column_stack([np.ones(len(train)), train[variables]])
            log_target = np.log(train.actual)
            coef = np.linalg.lstsq(x, log_target, rcond=None)[0]
            smearing_factor = np.exp(log_target - x @ coef).mean()
            x_test = np.column_stack([np.ones(len(test)), test[variables]])
            test[model] = np.exp(x_test @ coef) * smearing_factor
        forecasts.append(test[["actual", "rolling30", "volume_anomaly", "har", "har_volume",
                               "log_har", "log_har_volume"]])
    scores = pd.concat(forecasts)
    records = []
    for period, part in [("all", scores), *scores.groupby(scores.index.year)]:
        base = loss_vectors(part, "har")
        for model in ["rolling30", "har", "har_volume", "log_har", "log_har_volume"]:
            losses = loss_vectors(part, model)
            comparator = "log_har" if model.startswith("log_") else "har"
            reference = loss_vectors(part, comparator)
            records.append({"period": period, "n_days": len(part), "model": model,
                            "mse": losses["mse"].mean(), "qlike": losses["qlike"].mean(),
                            "mse_gain_vs_har": 1-losses["mse"].mean()/base["mse"].mean(),
                            "qlike_gain_vs_har": base["qlike"].mean()-losses["qlike"].mean(),
                            "within_family_comparator": comparator,
                            "mse_gain_within_family": 1-losses["mse"].mean()/reference["mse"].mean(),
                            "qlike_gain_within_family": reference["qlike"].mean()-losses["qlike"].mean()})
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out/"vol_volume_predictions.csv", index_label="utc_target_day")
    report = pd.DataFrame(records)
    report.to_csv(args.out/"vol_volume.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
