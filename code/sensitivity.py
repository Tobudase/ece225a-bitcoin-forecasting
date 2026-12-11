"""Daily variance comparisons under two sampling frequencies on identical days."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def daily_variance(log_close, minutes):
    # Use the final bar of each UTC-aligned interval; never bridge a missing interval.
    changes = log_close.diff().rolling(minutes, min_periods=minutes).sum()
    endings = (log_close.index.minute + 1) % minutes == 0
    return changes.loc[endings].pow(2).resample("D").sum(min_count=1440 // minutes)


def forecast(v):
    frame = pd.DataFrame({"actual": v, "lag1": v.shift(), "lag7": v.shift().rolling(7).mean(),
                          "lag30": v.shift().rolling(30).mean()}).dropna()
    out = []
    for origin in pd.date_range(pd.Timestamp("2020-01-01", tz="UTC"), frame.index.max(), freq="QS"):
        train = frame.loc[frame.index < origin]
        test = frame.loc[(frame.index >= origin) & (frame.index < origin + pd.DateOffset(months=3))].copy()
        if test.empty:
            continue
        def design(df):
            return np.column_stack([np.ones(len(df)), df[["lag1", "lag7", "lag30"]]])
        coef = np.linalg.lstsq(design(train), train.actual, rcond=None)[0]
        test["har"] = np.maximum(design(test) @ coef, 1e-12)
        out.append(test)
    return pd.concat(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        bars = pd.concat(pd.read_csv(archive.open(n), usecols=["unix", "close"])
                         for n in sorted(archive.namelist()) if n.endswith("min.csv"))
    bars.index = pd.to_datetime(bars.unix, unit="s", utc=True)
    log_close = np.log(bars.close.sort_index().asfreq("min"))
    sets = {h: forecast(daily_variance(log_close, h)) for h in [1, 5]}
    common = sets[1].index.intersection(sets[5].index)
    rows = []
    for h, dataset in sets.items():
        f = dataset.loc[common]
        for model in ["lag1", "lag30", "har"]:
            q = f.actual / f[model]
            mse = np.mean((f.actual - f[model])**2)
            rows.append(dict(minutes=h, n_days=len(f), model=model, mse=mse,
                             reduction_vs_lag30=1-mse/np.mean((f.actual-f.lag30)**2),
                             qlike=np.mean(q-np.log(q)-1)))
    args.out.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame(rows)
    output.to_csv(args.out / "sampling_sensitivity.csv", index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
