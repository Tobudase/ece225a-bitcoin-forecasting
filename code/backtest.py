"""Reproduce the hourly lagged Ridge backtest. Requires pandas and NumPy."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


START = pd.Timestamp("2020-01-01 00:01", tz="UTC")
STOP = pd.Timestamp("2022-03-01 00:01", tz="UTC")
COST_BPS = [0, 1, 5, 10]


def traded_minutes(archive):
    columns = ["unix", "open", "close", "Volume BTC"]
    with ZipFile(archive) as bundle:
        tables = [
            pd.read_csv(bundle.open(name), usecols=columns)
            for name in sorted(bundle.namelist()) if name.endswith("min.csv")
        ]
    quotes = pd.concat(tables, ignore_index=True)
    quotes.index = pd.to_datetime(quotes.pop("unix"), unit="s", utc=True)
    quotes = quotes.sort_index()
    if quotes.index.has_duplicates:
        raise ValueError("Duplicate raw timestamps: audit data before running backtest")
    return quotes.loc[(quotes["Volume BTC"] > 0) & (quotes.open > 0) & (quotes.close > 0)]


def schedule(signals, quotes):
    # Source timestamps label the start of the feature candle. The close becomes
    # observable a minute later; wait one further full minute before execution.
    if signals.index.has_duplicates or not (signals.index.minute == 59).all():
        raise ValueError("Expected unique HH:59 UTC feature-bar timestamps")
    if not np.isfinite(signals.ridge).all():
        raise ValueError("Backtest requires finite causal predictions")
    eligible = signals.index + pd.Timedelta(minutes=2)
    keep = (eligible >= START) & (eligible < STOP)
    signals = signals.loc[keep]
    eligible = eligible[keep]
    quotes_at = quotes.index
    first = quotes_at[quotes_at.searchsorted(START)]
    last = quotes_at[quotes_at.searchsorted(STOP)]
    # An order needs an observed trade to assign a price. The first printed
    # trade in a nonzero-volume bar is proxied by that bar's open. Expire
    # unfilled orders after an hour; missing signals leave the position intact.
    positions = quotes_at.searchsorted(eligible)
    fills = quotes_at[positions]
    filled = (fills < eligible + pd.Timedelta(hours=1)) & (fills < last)
    selected = signals.loc[filled]
    executed = pd.Series(
        (selected.ridge > 0).astype(int).to_numpy(), index=fills[filled], name="target"
    )
    if executed.index.has_duplicates:
        raise ValueError("Unexpected overlapping order windows")
    annual_marks = pd.date_range("2021-01-01", "2022-01-01", freq="YS", tz="UTC")
    idx = executed.index.union(annual_marks).union(pd.DatetimeIndex([first, last])).sort_values()
    # At year boundaries value existing holdings at the last observed close
    # strictly before the boundary. At fill bars, use the actual execution open.
    prices = pd.Series(index=idx, dtype=float)
    marks = idx.difference(executed.index.union(pd.DatetimeIndex([first, last])))
    prices.loc[marks] = quotes.close.iloc[quotes_at.searchsorted(marks) - 1].to_numpy()
    fill_times = idx.difference(marks)
    prices.loc[fill_times] = quotes.open.loc[fill_times]
    ridge_positions = executed.reindex(idx).ffill().fillna(0).astype(int)
    ridge_positions.iloc[-1] = 0
    bench_positions = pd.Series(1, index=idx)
    bench_positions.iloc[-1] = 0
    stats = {
        "scheduled_start": str(START), "scheduled_liquidation": str(STOP),
        "first_benchmark_trade": str(first), "liquidation_fill": str(last),
        "causal_hourly_signals_in_window": len(eligible), "fillable_signal_orders": int(filled.sum()),
        "expired_or_superseded_orders": int((~filled).sum()),
        "fillable_orders_delayed_by_no_print": int((fills[filled] > eligible[filled]).sum()),
        "expected_hourly_decisions": int((STOP-START)/pd.Timedelta(hours=1)),
        "source_minute_to_earliest_fill_minutes": 2,
    }
    return prices, {"ridge": ridge_positions, "buy_hold": bench_positions,
                    "cash": pd.Series(0, index=idx)}, stats


def evaluate(prices, allocations):
    output, paths = [], pd.DataFrame({"mark_usd": prices})
    for strategy, current in allocations.items():
        previous = current.shift(1, fill_value=0)
        delta = current - previous
        gross_log = previous * np.log(prices / prices.shift(1, fill_value=prices.iloc[0]))
        paths[strategy + "_position"] = current
        paths[strategy + "_switch"] = delta
        for bps in COST_BPS:
            c = bps / 10000
            # Self-financing all-in purchases pay P*(1+c) per coin, sales
            # receive P*(1-c). There is no cost when the target is unchanged.
            fee_log = -delta.clip(lower=0)*np.log1p(c) + (-delta.clip(upper=0))*np.log1p(-c)
            net_log = gross_log + fee_log
            paths[f"{strategy}_{bps}bp_wealth"] = np.exp(net_log.cumsum())
            period = pd.Series(prices.index.year, index=prices.index)
            # The mark at precisely January 1 midnight closes the prior year.
            boundary = ((prices.index.month == 1) & (prices.index.day == 1)
                        & (prices.index.hour == 0) & (prices.index.minute == 0))
            period.loc[boundary] -= 1
            periods = [("all", np.ones(len(period), dtype=bool))]
            periods += [(str(year), (period == year).to_numpy()) for year in sorted(period.unique())]
            for label, subset in periods:
                buys = int((delta[subset] > 0).sum())
                sells = int((delta[subset] < 0).sum())
                output.append({
                    "strategy": strategy, "period": label, "cost_oneway_bps": bps,
                    "entries": buys, "exits": sells, "sum_abs_position_changes": buys + sells,
                    "net_total_return": np.expm1(net_log[subset].sum()),
                    "gross_total_return": np.expm1(gross_log[subset].sum()),
                })
    return pd.DataFrame(output), paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--signals", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results")
    args = parser.parse_args()
    signals_path = args.signals or args.out/"returns_hourly_signals.csv.gz"
    signals = pd.read_csv(signals_path)
    signals.index = pd.to_datetime(signals.pop("timestamp"), utc=True)
    prices, positions, meta = schedule(signals.sort_index(), traded_minutes(args.archive))
    summary, paths = evaluate(prices, positions)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out/"cost_summary.csv", index=False)
    paths.to_csv(args.out/"cost_paths.csv.gz", index_label="utc")
    for strategy in positions:
        s = summary.query("strategy == @strategy and period == 'all' and cost_oneway_bps == 0").iloc[0]
        if s.entries != s.exits:
            raise ValueError("Open position after final liquidation")
        # W(c) = W(0)*((1-c)/(1+c))**entries. Negative root means a
        # subsidy would be needed; no nonnegative fee is break-even.
        meta[strategy + "_break_even_oneway_bps"] = (
            float(10000*np.tanh(np.log1p(s.gross_total_return)/(2*s.entries)))
            if s.entries > 0 and s.gross_total_return >= 0 else None
        )
    (args.out/"cost_metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(summary.loc[summary.period == "all"].to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
