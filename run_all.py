"""Recreate the complete BTC/USD analysis and all result tables from the raw ZIP."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "dbbd75c0137a199f4357f7ec17ed991abdc12db7a8ed9f85a34e818fd8c04086"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original, unextracted Kaggle dataset ZIP.")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Output directory.")
    parser.add_argument("--save-minute", action="store_true", help="Also save minute-level return forecasts.")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    if not archive.is_file():
        parser.error(f"Dataset ZIP not found at {archive}")
    with archive.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    print("Archive SHA-256:", sha, flush=True)
    if sha != ARCHIVE_SHA256:
        print("The archive checksum differs from the published run. Compare the audit before interpreting results.", flush=True)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="btc-matplotlib-") as mpl_cache:
        env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": mpl_cache,
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
        for task in ["explore", "returns", "ablation", "volatility", "vol_volume", "sensitivity", "backtest"]:
            command = [sys.executable, str(ROOT/"code"/f"{task}.py"), str(archive), "--out", str(out)]
            if task == "returns" and args.save_minute:
                command.append("--save-minute")
            print(f"Running {task} ...", flush=True)
            subprocess.run(command, check=True, env=env)
    print(f"Analysis complete in {time.monotonic() - start:.1f} seconds. Results: {out}", flush=True)


if __name__ == "__main__":
    main()
