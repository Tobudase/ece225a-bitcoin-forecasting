"""Quarterly walk-forward return forecasts for Team 15. See CLI help."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FEATURES = ["ret1", "ret5", "ret60", "ret1440", "rv60", "rv1440", "volume_anomaly", "volume_ratio"]
MODELS = ["zero", "historical", "ridge", "boost"]
START = pd.Timestamp("2020-01-01", tz="UTC")


def load_features(archive):
    tables = []
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("min.csv")):
            tables.append(pd.read_csv(z.open(name), usecols=["unix", "close", "Volume BTC"]))
    bars = pd.concat(tables)
    # Source timestamps mark candle START. A close price is available at the RIGHT endpoint.
    bars.index = pd.to_datetime(bars.pop("unix"), unit="s", utc=True) + pd.Timedelta(minutes=1)
    if bars.index.has_duplicates:
        raise ValueError("Duplicate bar timestamps; adjudicate the source before forecasting.")
    bars = bars.sort_index().asfreq("min")
    close = bars.close.where(bars.close > 0)
    vol = bars["Volume BTC"].where(bars["Volume BTC"] >= 0)
    log_price = np.log(close)
    ret = log_price.diff()
    features = pd.DataFrame(index=bars.index)
    for lag in [1, 5, 60, 1440]:
        features[f"ret{lag}"] = log_price.diff(lag)
    for lag in [60, 1440]:
        features[f"rv{lag}"] = np.sqrt(ret.pow(2).rolling(lag).sum())
    features["volume_anomaly"] = np.log1p(vol) - np.log1p(vol.rolling(60).mean())
    features["volume_ratio"] = np.log1p(vol.rolling(60).mean()) - np.log1p(vol.rolling(1440).mean())
    return log_price, ret, features


def predict_horizon(log_price, ret, features, h):
    # Origins on a fixed UTC grid give non-overlapping targets at each horizon.
    grid = (features.index.asi8 // (60 * 10**9)) % h == 0
    frame = features.loc[grid].dropna().copy()
    target = (log_price.shift(-h) - log_price).where(ret.rolling(h).count().shift(-h) == h)
    frame["actual"] = target.reindex(frame.index)
    horizon = pd.Timedelta(minutes=h)
    first_features = frame.index.min()
    if first_features >= START:
        raise ValueError("No pre-test training observations.")
    out = []
    for start in pd.date_range(START, frame.index.max(), freq="QS"):
        end = start + pd.DateOffset(months=3)
        train = frame.loc[frame.index + horizon < start].dropna(subset=["actual"])
        test = frame.loc[(frame.index >= start) & (frame.index < end)]
        if test.empty:
            continue
        x, y = train[FEATURES], train.actual
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(x, y)
        # Uniform random subset of already observed training rows caps tree fitting cost.
        sample_indices = np.sort(np.random.default_rng(225).choice(len(train), min(100_000, len(train)), replace=False))
        boost = HistGradientBoostingRegressor(
            max_iter=50, learning_rate=.07, max_leaf_nodes=7, max_bins=64,
            min_samples_leaf=35, l2_regularization=1.0, early_stopping=False, random_state=225)
        boost.fit(x.iloc[sample_indices], y.iloc[sample_indices])
        part = test[["actual"]].copy()
        part["zero"] = 0.
        part["historical"] = y.mean()
        part["ridge"] = ridge.predict(test[FEATURES])
        part["boost"] = boost.predict(test[FEATURES])
        part["fold"] = start.strftime("%Y-%m-%d")
        out.append(part)
    result = pd.concat(out).rename_axis("timestamp")
    return result


def metrics(pred, h):
    data = pred.dropna(subset=["actual"])
    rows = []
    for period, part in [("all", data), *data.groupby(data.index.year)]:
        a = part.actual
        for m in MODELS:
            err = np.mean((a - part[m])**2)
            rows.append(dict(horizon_min=h, period=period, model=m, n=len(a), rmse=np.sqrt(err),
                             mse=err, r2_vs_zero=1 - err/np.mean(a**2)))
    return rows


def paired_blocks(pred, h, length, reps=1999):
    """Bootstrap daily loss totals within contiguous observed calendar-day segments."""
    cols = ["ridge", "boost"]
    data = pred.dropna(subset=["actual"])
    losses = pd.DataFrame({"zero": data.actual**2}, index=data.index)
    for m in cols:
        losses[m] = (data.actual - data[m])**2
    daily = losses.groupby(losses.index.normalize()).sum()
    breaks = daily.index.to_series().diff().gt(pd.Timedelta(days=1)).cumsum()
    observed = 1 - daily[cols].sum().to_numpy() / daily.zero.sum()
    rng = np.random.default_rng(225 + h + length)
    totals = np.zeros((reps, len(cols)+1))
    for _, part in daily.groupby(breaks):
        # Non-circular moving blocks: all sampled days within one continuous calendar run.
        arr = part.to_numpy()
        n = len(arr)
        b = min(length, n)
        count, remain = divmod(n, b)
        cumulative = np.vstack((np.zeros((1, arr.shape[1])), arr.cumsum(axis=0)))
        starts = rng.integers(0, n - b + 1, size=(reps, count))
        totals += (cumulative[starts+b] - cumulative[starts]).sum(axis=1)
        if remain:
            last = rng.integers(0, n-remain+1, size=reps)
            totals += cumulative[last+remain] - cumulative[last]
    boot = 1 - totals[:, 1:] / totals[:, :1]
    rows = []
    for i, name in enumerate(cols):
        # Center bootstrap errors at their bootstrap mean (accounts for segment end weights).
        sample = boot[:, i]
        observed_r2 = observed[i]
        lo, hi = np.quantile(sample, [.025, .975])
        p = (1 + np.sum(sample - sample.mean() >= observed_r2)) / (reps + 1)
        rows.append(dict(horizon_min=h, model=name, block_days=length, replicates=reps,
                         days=len(daily), r2_vs_zero=observed_r2, lo=lo, hi=hi, p_positive=p))
    return rows


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p), 0, -1)))
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", default=Path(__file__).resolve().parents[1]/"results", type=Path)
    parser.add_argument("--save-minute", action="store_true", help="Also retain full minute predictions")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("Source SHA256", hashlib.sha256(args.archive.read_bytes()).hexdigest(), flush=True)
    log_price, ret, features = load_features(args.archive)
    stats, intervals = [], []
    with threadpool_limits(limits=1):
        for horizon in [60, 1440, 1]:
            result = predict_horizon(log_price, ret, features, horizon)
            if horizon == 60:
                signal = result[["ridge"]].copy()
                signal.index -= pd.Timedelta(minutes=1)  # exchange source label for trading module
                signal.to_csv(args.out/"returns_hourly_signals.csv.gz")
            if horizon != 1 or args.save_minute:
                label = {1: "minute", 60: "hourly", 1440: "daily"}[horizon]
                result["origin_bar"] = result.index - pd.Timedelta(minutes=1)
                result.to_csv(args.out/f"returns_{label}_predictions.csv.gz")
            stats.extend(metrics(result, horizon))
            for days in [7, 14]:
                intervals.extend(paired_blocks(result, horizon, days))
            print("Completed", horizon, "minutes, scored", result.actual.notna().sum(), flush=True)
    metrics_frame = pd.DataFrame(stats).sort_values(["horizon_min", "period", "model"], key=lambda s: s if s.name != "period" else s.astype(str))
    metrics_frame.to_csv(args.out/"returns_metrics.csv", index=False)
    intervals = pd.DataFrame(intervals)
    intervals["p_holm"] = intervals.groupby("block_days").p_positive.transform(holm)
    intervals.to_csv(args.out/"returns_bootstrap.csv", index=False)
    print(metrics_frame.loc[metrics_frame.period == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
