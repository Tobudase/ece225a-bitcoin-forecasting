"""Quarterly, expanding-origin forecasts of next UTC day's realized variance.

Run: python code/volatility.py /path/to/btcinusd.zip --out results
Daily bins refer to the dates on the original minute bars. A forecast for D uses
data only through the last bar labeled D-1. No artificial bars span data gaps.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

MODELS = ["yesterday", "rolling30", "har", "garch"]
FEATURES = ["yesterday", "week", "rolling30"]


def load_daily(archive):
    """A day is eligible only with 1440 adjacent same-grid minute returns."""
    frames = []
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("min.csv")):
            bars = pd.read_csv(z.open(name), usecols=["unix", "open", "high", "low", "close"])
            bars.index = pd.to_datetime(bars.pop("unix"), unit="s", utc=True)
            invalid = (bars.isna().any(axis=1) | (bars <= 0).any(axis=1)
                       | (bars.high < bars.max(axis=1)) | (bars.low > bars.min(axis=1)))
            frames.append(bars.close.mask(invalid))
    close = pd.concat(frames).sort_index()
    changes = np.log(close.loc[~close.index.duplicated(keep=False)].asfreq("min")).diff()
    rv = changes.pow(2).resample("D").sum(min_count=1440)
    returns_pct = 100 * changes.resample("D").sum(min_count=1440)
    return pd.DataFrame({"actual": rv, "return_pct": returns_pct,
                         "yesterday": rv.shift(), "week": rv.shift().rolling(7).mean(),
                         "rolling30": rv.shift().rolling(30).mean()})


def runs(index):
    """Slices for consecutive calendar days; no block or recursion spans a gap."""
    cut = np.flatnonzero(np.diff(index.to_numpy()) != pd.Timedelta(days=1)) + 1
    bounds = np.r_[0, cut, len(index)]
    return [slice(i, j) for i, j in zip(bounds[:-1], bounds[1:]) if j > i]


def garch_variance(params, squared_returns, segments):
    """Gaussian zero-mean GARCH. State on the first day per run is unconditional."""
    log_longrun, alpha, beta = params
    longrun = np.exp(log_longrun)
    omega = longrun * (1 - alpha - beta)
    result = np.empty(len(squared_returns))
    for section in segments:
        squared = squared_returns[section]
        variances = result[section]
        variances[0] = longrun
        if len(squared) > 1:
            variances[1:], _ = lfilter([1.0], [1.0, -beta], omega + alpha*squared[:-1],
                                       zi=[beta*longrun])
    return result


def fit_garch(returns_pct):
    """QMLE for proportional squared log daily returns; impose stationarity."""
    squared = returns_pct.to_numpy()**2
    segments = runs(returns_pct.index)

    def objective(params):
        variance = garch_variance(params, squared, segments)
        if (variance <= 0).any():
            return 1e8
        return 0.5*np.mean(np.log(variance) + squared/variance)

    fits = []
    for alpha, beta in [(0.08, 0.85), (0.18, 0.73), (0.05, 0.93)]:
        start = [np.log(np.mean(squared)), alpha, beta]
        fit = minimize(objective, start, method="SLSQP",
                       bounds=[(-12, 12), (0, 0.9998), (0, 0.9998)],
                       constraints=[{"type": "ineq", "fun": lambda x: 0.9999-x[1]-x[2]}],
                       options={"ftol": 1e-10, "maxiter": 400})
        if fit.success and fit.x[1] + fit.x[2] <= 0.99991:
            fits.append(fit)
    if not fits:
        raise RuntimeError("No valid GARCH fit. Check inputs.")
    return min(fits, key=lambda f: f.fun).x


def quarterly_predictions(daily):
    design = daily.dropna(subset=["actual", *FEATURES])
    forecasts, parameters = [], []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    for origin in pd.date_range(start, daily.index[-1], freq="QS"):
        end = origin + pd.DateOffset(months=3)
        train = design.loc[design.index < origin]
        test = design.loc[(design.index >= origin) & (design.index < end)].copy()
        if test.empty:
            continue
        x = np.column_stack([np.ones(len(train)), train[FEATURES]])
        coefficients = np.linalg.lstsq(x, train.actual, rcond=None)[0]
        prediction = np.column_stack([np.ones(len(test)), test[FEATURES]]) @ coefficients
        test["har"] = np.maximum(prediction, 1e-12)
        past = daily.loc[daily.index < origin, "return_pct"].dropna()
        params = fit_garch(past)
        # Filter is strictly one-step-ahead: h[d] uses epsilon[d-1], never epsilon[d].
        observations = daily.loc[daily.index < end, "return_pct"].dropna()
        pct_variances = garch_variance(params, observations.to_numpy()**2, runs(observations.index))
        test["garch"] = pd.Series(pct_variances/10000, index=observations.index).reindex(test.index)
        test["quarter_start"] = origin
        forecasts.append(test[["quarter_start", "actual", *MODELS]])
        longrun = np.exp(params[0])
        parameters.append({"quarter_start": origin, "har_training_days": len(train),
                           "garch_training_days": len(past), "garch_omega_pct2": longrun*(1-params[1]-params[2]),
                           "garch_alpha": params[1], "garch_beta": params[2],
                           "har_floor_count": int((prediction < 1e-12).sum()),
                           **dict(zip(["har_intercept", "har_day", "har_week", "har_month"], coefficients))})
    return pd.concat(forecasts), pd.DataFrame(parameters)


def loss_vectors(frame, model):
    ratio = (frame.actual / frame[model]).to_numpy()
    return {"mse": (frame.actual-frame[model]).to_numpy()**2,
            "qlike": ratio-np.log(ratio)-1}


def metrics(frame):
    records = []
    for period, rows in [("all", frame), *frame.groupby(frame.index.year)]:
        base = loss_vectors(rows, "rolling30")
        for model in MODELS:
            scores = loss_vectors(rows, model)
            records.append({"period": period, "model": model, "n_days": len(rows),
                            "mse": scores["mse"].mean(), "qlike": scores["qlike"].mean(),
                            "mse_gain_vs_rolling30": 1-scores["mse"].mean()/base["mse"].mean()})
    return pd.DataFrame(records)


def bootstrap(frame, block_size, reps=5000):
    """Paired MBB within each continuous calendar run; preserve run lengths.
    Differences are benchmark loss minus model loss. Basic intervals and two-sided
    centered-bootstrap p-values use one resampling schedule for all comparisons.
    """
    base = loss_vectors(frame, "rolling30")
    comparisons = [(m, metric) for m in ["har", "garch"] for metric in ["mse", "qlike"]]
    diff = np.column_stack([base[metric]-loss_vectors(frame, model)[metric]
                            for model, metric in comparisons])
    delta = diff.mean(axis=0)
    gen = np.random.default_rng(20261211)
    total = np.zeros((reps, len(comparisons)))
    for section in runs(frame.index):
        segment = diff[section]
        n = len(segment)
        width = min(n, block_size)
        prefix = np.vstack([np.zeros(diff.shape[1]), segment.cumsum(axis=0)])
        blocks, extra = divmod(n, width)
        starts = gen.integers(0, n-width+1, size=(reps, blocks))
        total += (prefix[starts+width]-prefix[starts]).sum(axis=1)
        if extra:
            start = gen.integers(0, n-extra+1, size=reps)
            total += prefix[start+extra]-prefix[start]
    draw = total/len(frame)
    # Center on the bootstrap expectation to remove finite endpoint weighting.
    centered = draw-draw.mean(axis=0)
    lo, hi = np.quantile(centered, [0.025, 0.975], axis=0)
    p = (1+(np.abs(centered)>=np.abs(delta)).sum(axis=0))/(1+reps)
    order = np.argsort(p)
    adjusted = np.zeros_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return [{"block_days": block_size, "reps": reps, "model": model, "metric": metric,
             "n": len(frame), "mean_loss_gain": delta[i], "ci_lo": delta[i]-hi[i],
             "ci_hi": delta[i]-lo[i], "p": p[i], "holm_p_across_four": adjusted[i]}
            for i, (model, metric) in enumerate(comparisons)]


def draw_plot(frame, path):
    # Calendar reindex preserves actual gaps as visible line breaks.
    series = frame[["actual", "har"]].asfreq("D")
    with plt.rc_context({"font.size": 11, "axes.spines.right": False, "axes.spines.top": False}):
        fig, ax = plt.subplots(figsize=(8.1, 2.5), constrained_layout=True)
        ax.plot(series.index, series.actual*10000, color="#9daab2", lw=0.9, label="Observed daily variance")
        ax.plot(series.index, series.har*10000, color="#176b74", lw=1.4, label="HAR forecast")
        ax.set_yscale("log")
        ax.set_ylabel("Daily variance\n(% return squared)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.grid(axis="y", color="#dddddd", alpha=0.7)
        ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
        fig.savefig(path, dpi=210)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original Kaggle BTC in USD ZIP")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent/"results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    daily = load_daily(args.archive)
    forecasts, params = quarterly_predictions(daily)
    if not np.isfinite(forecasts[["actual", *MODELS]]).all().all() or (forecasts[["actual", *MODELS]] <= 0).any().any():
        raise ValueError("Invalid forecast or target in common scoring sample")
    forecasts.to_csv(args.out/"vol_daily_predictions.csv", index_label="utc_target_day")
    params.to_csv(args.out/"vol_quarterly_fits.csv", index=False)
    scores = metrics(forecasts)
    scores.to_csv(args.out/"vol_scores.csv", index=False)
    ci = pd.DataFrame(bootstrap(forecasts, 7)+bootstrap(forecasts, 14))
    ci.to_csv(args.out/"vol_inference.csv", index=False)
    draw_plot(forecasts, args.out/"volatility.png")
    print(scores.to_string(index=False))
    print(ci.to_string(index=False))


if __name__ == "__main__":
    main()
