"""Experiment 3: how often does the explorer's 12-period comparison pick the better method?

    python experiments/run_explorer_check.py [--seeds 1000]

No model is fitted, so this runs in a few minutes on one core. Writes
results/exp3_explorer.csv.gz, one row per dataset, aggregation and topic.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    frame = pd.concat([study.explorer_check(s) for s in range(1, args.seeds + 1)], ignore_index=True)
    out = study.ROOT / "results" / "exp3_explorer.csv.gz"
    out.parent.mkdir(exist_ok=True)
    frame.to_csv(out, index=False, float_format="%.10g")
    print(f"{len(frame)} rows written to {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
