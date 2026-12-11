"""Assess incremental volume in Ridge return forecasts on exactly matched origins."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from returns import FEATURES, START, load_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results")
    args = parser.parse_args()
    log_price, returns, features = load_features(args.archive)
    full = pd.read_csv(args.out/"returns_metrics.csv", dtype={"period": str})
    result = []
    with threadpool_limits(limits=1):
        for h in [1, 60, 1440]:
            grid = (features.index.asi8 // (60 * 10**9)) % h == 0
            # Drop unsupported origins using all eight predictors before the ablation.
            frame = features.loc[grid].dropna().copy()
            target = (log_price.shift(-h) - log_price).where(returns.rolling(h).count().shift(-h) == h)
            frame["actual"] = target.reindex(frame.index)
            frame = frame.dropna(subset=["actual"])
            parts = []
            for start in pd.date_range(START, frame.index.max(), freq="QS"):
                train = frame.loc[frame.index + pd.Timedelta(minutes=h) < start]
                test = frame.loc[(frame.index >= start) & (frame.index < start+pd.DateOffset(months=3))]
                if test.empty:
                    continue
                part = test[["actual"]].copy()
                sets = {"price": FEATURES[:-2], "full": FEATURES}
                for name, columns in sets.items():
                    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.))
                    ridge.fit(train[columns], train.actual)
                    part[name] = ridge.predict(test[columns])
                parts.append(part)
            pred = pd.concat(parts)
            for label, part in [("all", pred), *pred.groupby(pred.index.year)]:
                check = full.loc[(full.horizon_min == h) & (full.model == "ridge") & (full.period == str(label))].iloc[0]
                zero_mse = part.actual.pow(2).mean()
                error = (part[["price","full"]].sub(part.actual, axis=0)**2).mean()
                r2 = 1 - error / zero_mse
                assert len(part) == check.n and np.isclose(r2.full, check.r2_vs_zero, atol=1e-11, rtol=1e-9)
                result.append(dict(horizon_min=h,period=label,n=len(part),r2_vs_zero_price_only=r2.price,
                                   r2_vs_zero_plus_volume=r2.full,change_in_r2=r2.full-r2.price,
                                   mse_reduction_relative_to_price_only=1-error.full/error.price))
    summary = pd.DataFrame(result)
    summary.to_csv(args.out/"returns_ablation.csv",index=False)
    print(summary.loc[summary.period=="all"].to_string(index=False))


if __name__=="__main__":
    main()
