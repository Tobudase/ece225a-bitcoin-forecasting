"""Audit the BTC/USD minute bars and compute training-period diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pieces, summary = [], []
    with ZipFile(args.archive) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith("min.csv")):
            part = pd.read_csv(archive.open(name))
            dates = pd.to_datetime(part.pop("date"), utc=True)
            epoch = pd.to_datetime(part.pop("unix"), unit="s", utc=True)
            if not dates.equals(epoch) or not part["symbol"].eq("BTC/USD").all():
                raise ValueError(f"Timestamp or instrument mismatch in {name}")
            summary.append(dict(file=name, rows=len(part), first=dates.min().isoformat(),
                                last=dates.max().isoformat(), descending=bool(dates.is_monotonic_decreasing)))
            pieces.append(part.set_axis(dates))
    pd.DataFrame(summary).to_csv(args.out / "audit_files.csv", index=False)
    data = pd.concat(pieces).sort_index()
    del pieces
    bounds = data.index.unique().sort_values()
    delta = (bounds[1:] - bounds[:-1]) / pd.Timedelta(minutes=1)
    gaps = pd.DataFrame({"last_seen": bounds[:-1], "next_seen": bounds[1:], "missing_minutes": delta - 1})
    gaps = gaps.loc[gaps.missing_minutes > 0]
    gaps.to_csv(args.out / "audit_gaps.csv", index=False)
    values = data[["open", "high", "low", "close"]]
    bad = (values.isna().any(axis=1) | (values <= 0).any(axis=1)
           | (values.max(axis=1) > values.high) | (values.min(axis=1) < values.low))
    # A streak starts at every changed close or non-adjacent timestamp.
    adjacent = data.index.to_series().diff().eq(pd.Timedelta(minutes=1))
    unchanged = adjacent & data.close.eq(data.close.shift())
    starts = np.flatnonzero(~unchanged.to_numpy())
    lengths = np.diff(np.r_[starts, len(data)])
    peak = lengths.argmax()
    longest_start = starts[peak]
    longest_end = longest_start + lengths[peak] - 1
    zero_volume = data["Volume BTC"].eq(0)
    audit = dict(archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(), rows=len(data),
                 first=bounds.min().isoformat(), last=bounds.max().isoformat(),
                 duplicate_rows=len(data)-len(bounds), invalid_ohlc=int(bad.sum()),
                 zero_btc_volume=int(zero_volume.sum()),
                 unchanged_close_transitions=int(unchanged.sum()),
                 unchanged_transitions_with_zero_volume=int((unchanged & zero_volume).sum()),
                 unchanged_transitions_with_positive_volume=int((unchanged & data["Volume BTC"].gt(0)).sum()),
                 longest_equal_close_run_bars=int(lengths[peak]),
                 longest_equal_close_run_elapsed_minutes=int(lengths[peak] - 1),
                 longest_equal_close_run_utc_start=data.index[longest_start].isoformat(),
                 longest_equal_close_run_utc_end=data.index[longest_end].isoformat(),
                 missing_btc_volume=int(data["Volume BTC"].isna().sum()),
                 negative_btc_volume=int(data["Volume BTC"].lt(0).sum()),
                 missing_minutes=int(gaps.missing_minutes.sum()), gaps=len(gaps))
    (args.out / "audit_summary.json").write_text(json.dumps(audit, indent=2) + "\n")
    if audit["duplicate_rows"] or audit["invalid_ohlc"]:
        raise ValueError("Input differs from the audited dataset; review duplicates and invalid bars.")
    close = data.close.asfreq("min")
    train = close.loc[:"2019"]
    r = np.log(train).diff()
    diag = dict(training_minutes=int(r.count()), mean=r.mean(), std=r.std(),
                q01=r.quantile(0.01), q99=r.quantile(0.99), excess_kurtosis=r.kurt(),
                acf1_return=r.autocorr(1), acf1_abs_return=r.abs().autocorr(1))
    for h in [60, 1440]:
        # Require h consecutive valid minutes. VR(h) = Var(h-minute return)/(h Var(1-minute return)).
        rh = r.rolling(h, min_periods=h).sum()
        diag[f"vr_{h}"] = rh.var() / (h*r.var())
    (args.out / "training_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
    # For plotting, represent calendar months with missing minutes explicitly.
    by_month = pd.DataFrame({"observed": close.notna().resample("MS").sum(),
                             "on_grid": close.resample("MS").size()})
    by_month.to_csv(args.out / "audit_months.csv")
    print(json.dumps(audit, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
