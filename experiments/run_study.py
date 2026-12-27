"""Run the forecasting study on many synthetic datasets in parallel.

    python experiments/run_study.py [--seeds 40] [--partial-seeds 20] [--workers 7]

Experiment 1 (rolling-origin accuracy and calibration) runs on seeds 1..--seeds of the
sample-data generator; experiment 2 (data that end part-way through a period) on seeds
1..--partial-seeds. If seed 42, the dataset bundled with the app, is among the seeds, every
one of its forecasts is kept as well (Figure 1 recomputes its own). Each finished seed is saved under results/work/, so an interrupted
run resumes where it stopped. When all seeds are done the script writes

    results/exp1_by_horizon.csv.gz   sums of every score by seed, aggregation, topic, method, horizon
    results/exp1_choices.csv.gz      the model the automatic procedure chose at every origin
    results/exp1_seed42_origins.csv.gz  every scored forecast for seed 42, when it is run
    results/exp2_partial.csv.gz      experiment 2, one row per forecast
    results/run_meta.json            seeds, design, software versions and computing time
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# One linear-algebra thread per worker: the models are small, and several thread pools
# competing for the same cores make the run several times slower.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study  # noqa: E402

ROOT = study.ROOT
RESULTS = ROOT / "results"
WORK = RESULTS / "work"
CASE_SEED = 42


def _exp1(seed: int):
    r = study.run_task(seed, keep_origins=seed == CASE_SEED)
    out = WORK / f"exp1_{seed:04d}"
    r["agg"].to_csv(f"{out}_agg.csv.gz", index=False)
    r["choices"].to_csv(f"{out}_choices.csv.gz", index=False)
    if "origins" in r:
        r["origins"].to_csv(f"{out}_origins.csv.gz", index=False)
    Path(f"{out}.done").write_text(json.dumps({"cpu_seconds": r["cpu_seconds"]}))
    return "exp1", seed, r["cpu_seconds"]


def _exp2(seed: int):
    t0 = time.process_time()
    frame = study.run_partial_task(seed)
    out = WORK / f"exp2_{seed:04d}"
    frame.to_csv(f"{out}.csv.gz", index=False)
    cpu = time.process_time() - t0
    Path(f"{out}.done").write_text(json.dumps({"cpu_seconds": cpu}))
    return "exp2", seed, cpu


def combine(seeds: list[int], partial_seeds: list[int], meta: dict) -> None:
    def read(pattern, ids):
        return pd.concat([pd.read_csv(pattern.format(s=s)) for s in ids], ignore_index=True)

    read(str(WORK / "exp1_{s:04d}_agg.csv.gz"), seeds).to_csv(
        RESULTS / "exp1_by_horizon.csv.gz", index=False, float_format="%.10g")
    read(str(WORK / "exp1_{s:04d}_choices.csv.gz"), seeds).to_csv(RESULTS / "exp1_choices.csv.gz", index=False)
    if CASE_SEED in seeds:
        pd.read_csv(WORK / f"exp1_{CASE_SEED:04d}_origins.csv.gz").to_csv(
            RESULTS / "exp1_seed42_origins.csv.gz", index=False, float_format="%.10g")
    read(str(WORK / "exp2_{s:04d}.csv.gz"), partial_seeds).to_csv(
        RESULTS / "exp2_partial.csv.gz", index=False, float_format="%.10g")
    cpu = {k: sum(json.loads((WORK / f"{k}_{s:04d}.done").read_text())["cpu_seconds"] for s in ids)
           for k, ids in (("exp1", seeds), ("exp2", partial_seeds))}
    meta["cpu_hours"] = {k: round(v / 3600, 2) for k, v in cpu.items()}
    (RESULTS / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--partial-seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1, args.seeds + 1))
    partial_seeds = list(range(1, args.partial_seeds + 1))
    jobs = [("exp1", s) for s in seeds if not (WORK / f"exp1_{s:04d}.done").exists()]
    jobs += [("exp2", s) for s in partial_seeds if not (WORK / f"exp2_{s:04d}.done").exists()]
    print(f"{len(jobs)} tasks to run on {args.workers} workers", flush=True)
    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_exp1 if kind == "exp1" else _exp2, s): (kind, s) for kind, s in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                kind, seed, cpu = fut.result()
            except Exception as exc:  # report and keep going; the run stops before combining
                failed.append(futures[fut])
                print(f"[{i}/{len(jobs)}] {futures[fut][0]} seed {futures[fut][1]} FAILED: {exc!r}", flush=True)
                continue
            print(f"[{i}/{len(jobs)}] {kind} seed {seed} done in {cpu:.0f} s CPU "
                  f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} tasks failed: {failed}. Fix them and rerun; finished tasks are kept.")
    import numpy, scipy, statsmodels  # noqa: E401
    meta = {
        "experiment_1": {"seeds": [seeds[0], seeds[-1]], "design": study.DESIGN, "levels": study.LEVELS,
                         "methods": study.METHODS, "case_seed": CASE_SEED},
        "experiment_2": {"seeds": [partial_seeds[0], partial_seeds[-1]],
                         "design": {k: {"origins": list(v["origins"]), "extra_days": list(v["extra"])}
                                    for k, v in study.PARTIAL.items()}},
        "workers": args.workers,
        "wall_hours_this_run": round((time.time() - t0) / 3600, 2),
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "packages": {"numpy": numpy.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "statsmodels": statsmodels.__version__},
        "platform": platform.platform(),
    }
    combine(seeds, partial_seeds, meta)
    print("results written to", RESULTS)


if __name__ == "__main__":
    main()
