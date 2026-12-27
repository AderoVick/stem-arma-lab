"""Summarise the study's raw results into tables and the named numbers the paper uses.

    python experiments/summarize.py

Reads results/exp1_by_horizon.csv.gz, exp1_choices.csv.gz, exp2_partial.csv.gz and
exp3_explorer.csv.gz, and writes

    results/summary_main.csv      every method and aggregation: accuracy and calibration,
                                  with Monte Carlo standard errors across datasets
    results/summary_topic.csv     the same by topic
    results/summary_horizon.csv   the same by forecast horizon
    results/summary_choices.csv   which model the automatic procedure chose
    results/summary_partial.csv   experiment 2 by days observed in the last period
    results/summary_explorer.csv  experiment 3
    results/key_numbers.json      every number quoted in the paper, README, brief and site

Standard errors treat the synthetic dataset (the seed) as the unit, because forecasts from
one dataset share its history.
"""
from __future__ import annotations

import json
import os
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("TEXTPULSE_RESULTS", ROOT / "results"))
sys.path.insert(0, str(ROOT))
from scripts.generate_sample_data import TOPICS  # noqa: E402
sys.path.insert(0, str(ROOT / "experiments"))
import study  # noqa: E402

FREQS = ["D", "W", "ME"]
FREQ_WORD = {"D": "daily", "W": "weekly", "ME": "monthly"}
METHODS = ["auto", "naive", "mean4", "oracle"]
MEANS = ["e_abs", "e_sq", "sig_sq", "bias", "scaled_abs", "r_abs", "r_sq", "y", "mu", "var",
         "cov80", "rcov80", "w80", "is80", "ris80", "cov95", "rcov95", "w95", "is95", "ris95"]


def seed_means(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean of every score per seed and group (sums divided by counts)."""
    s = frame.groupby(["seed", *by])[MEANS + ["n"]].sum()
    for c in MEANS:
        s[c] = s[c] / s["n"]
    return s.reset_index()


def summarise(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pooled means with standard errors across seeds; RMSE by the delta method."""
    per_seed = seed_means(frame, by)
    pooled = frame.groupby(by)[MEANS + ["n"]].sum()
    for c in MEANS:
        pooled[c] = pooled[c] / pooled["n"]
    se = per_seed.groupby(by)[MEANS].agg(lambda x: x.std(ddof=1) / math.sqrt(len(x)))
    out = pooled.join(se.add_suffix("_se"))
    out["seeds"] = per_seed.groupby(by).size()
    out["mae"], out["mae_se"] = out["e_abs"], out["e_abs_se"]
    out["rmse"] = np.sqrt(out["e_sq"])
    out["rmse_se"] = out["e_sq_se"] / (2 * out["rmse"])
    out["signal_rmse"] = np.sqrt(out["sig_sq"])
    out["mase"] = out["scaled_abs"]
    return out.reset_index()


def relative_to(frame: pd.DataFrame, by: list[str], base: str = "naive") -> pd.DataFrame:
    """Ratio of each method's MAE and MSE to the base method's, with seed-level SEs."""
    per_seed = seed_means(frame, by + ["method"])
    keys = ["seed", *by]
    b = per_seed[per_seed.method == base].set_index(keys)[["e_abs", "e_sq"]]
    rows = []
    for method in METHODS:
        m = per_seed[per_seed.method == method].set_index(keys)[["e_abs", "e_sq"]]
        ratio = (m / b).reset_index()
        pooled_m = frame[frame.method == method].groupby(by)[["e_abs", "e_sq", "n"]].sum()
        pooled_b = frame[frame.method == base].groupby(by)[["e_abs", "e_sq", "n"]].sum()
        for key, g in ratio.groupby(by):
            key = key if isinstance(key, tuple) else (key,)
            pm, pb = pooled_m.loc[key], pooled_b.loc[key]
            rows.append({**dict(zip(by, key)), "method": method,
                         "rel_mae": pm.e_abs / pb.e_abs, "rel_mae_se": g.e_abs.std(ddof=1) / math.sqrt(len(g)),
                         "rel_rmse": math.sqrt(pm.e_sq / pb.e_sq),
                         "rel_rmse_se": (g.e_sq.std(ddof=1) / math.sqrt(len(g))) / (2 * math.sqrt(pm.e_sq / pb.e_sq)),
                         "share_seeds_better_mae": float((g.e_abs < 1).mean())})
    return pd.DataFrame(rows)


def flag(frame: pd.DataFrame, column: str) -> pd.Series:
    """A True/False column that may be missing or partly empty (files written before it existed)."""
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return frame[column].map({True: True, False: False, "True": True, "False": False}).eq(True)


def fmt(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace("-", "\u2212")


def pct(x: float, d: int = 1) -> str:
    return fmt(100 * x, d)


def main() -> None:
    e1 = pd.read_csv(RESULTS / "exp1_by_horizon.csv.gz")
    choices = pd.read_csv(RESULTS / "exp1_choices.csv.gz")
    e2 = pd.read_csv(RESULTS / "exp2_partial.csv.gz")
    e3 = pd.read_csv(RESULTS / "exp3_explorer.csv.gz")
    meta = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))

    main_t = summarise(e1, ["freq", "method"]).merge(relative_to(e1, ["freq"]), on=["freq", "method"])
    topic_t = summarise(e1, ["freq", "topic", "method"]).merge(
        relative_to(e1, ["freq", "topic"]), on=["freq", "topic", "method"])
    horizon_t = summarise(e1, ["freq", "h", "method"])
    main_t.to_csv(RESULTS / "summary_main.csv", index=False, float_format="%.6g")
    topic_t.to_csv(RESULTS / "summary_topic.csv", index=False, float_format="%.6g")
    horizon_t.to_csv(RESULTS / "summary_horizon.csv", index=False, float_format="%.6g")

    ch = choices.groupby(["freq", "model"]).size().rename("n").reset_index()
    ch["share"] = ch["n"] / ch.groupby("freq")["n"].transform("sum")
    ch.to_csv(RESULTS / "summary_choices.csv", index=False, float_format="%.6g")

    # Experiment 2: bias of the next-period forecast relative to the true mean.
    per_seed2 = e2.groupby(["seed", "freq", "method", "extra"]).agg(
        bias=("bias", "sum"), mu=("mu", "sum"), cov95=("cov95", "mean"), e_abs=("e_abs", "mean"),
        n=("bias", "size")).reset_index()
    per_seed2["rel_bias"] = per_seed2["bias"] / per_seed2["mu"]
    part = per_seed2.groupby(["freq", "method", "extra"]).agg(
        rel_bias_seed_mean=("rel_bias", "mean"),
        rel_bias_se=("rel_bias", lambda x: x.std(ddof=1) / math.sqrt(len(x))),
        cov95=("cov95", "mean"), cov95_se=("cov95", lambda x: x.std(ddof=1) / math.sqrt(len(x))),
        mae=("e_abs", "mean"), seeds=("seed", "nunique"), forecasts=("n", "sum")).reset_index()
    pooled2 = e2.groupby(["freq", "method", "extra"]).agg(bias=("bias", "sum"), mu=("mu", "sum")).reset_index()
    part = part.merge(pooled2, on=["freq", "method", "extra"])
    part["rel_bias"] = part["bias"] / part["mu"]
    # the last value's bias is also known exactly; the simulation should agree with it
    exact = study.expected_naive_partial_bias()
    part = part.merge(exact.assign(method="naive"), on=["freq", "method", "extra"], how="left")
    part.to_csv(RESULTS / "summary_partial.csv", index=False, float_format="%.6g")

    # Experiment 3: does the explorer's 12-period comparison agree with the expected one?
    e3 = e3.assign(r_pick_mean4=e3.r_mae_mean4 < e3.r_mae_last, r_tie=e3.r_mae_mean4 == e3.r_mae_last,
                   e_pick_mean4=e3.e_mae_mean4 < e3.e_mae_last)
    e3["agree"] = (e3.r_pick_mean4 == e3.e_pick_mean4) & ~e3.r_tie
    h1 = horizon_t[(horizon_t.h == 1) & horizon_t.method.isin(["mean4", "naive"])].pivot_table(
        index="freq", columns="method", values="mae")
    explorer = e3.groupby("freq").agg(
        cases=("agree", "size"), agree=("agree", "mean"), ties=("r_tie", "mean"),
        realised_mean4=("r_pick_mean4", "mean"), expected_mean4=("e_pick_mean4", "mean")).reset_index()
    explorer.to_csv(RESULTS / "summary_explorer.csv", index=False, float_format="%.6g")

    # ------------------------------------------------------------------ key numbers
    k: dict[str, str | int | float] = {}
    m = main_t.set_index(["freq", "method"])
    for (f, meth), r in m.iterrows():
        tag = f"{f}_{meth}"
        k[f"mae_{tag}"] = fmt(r.mae, 2)
        k[f"rmse_{tag}"] = fmt(r.rmse, 2)
        k[f"mase_{tag}"] = fmt(r.mase, 2)
        k[f"srmse_{tag}"] = fmt(r.signal_rmse, 2)
        k[f"relmae_{tag}"] = fmt(r.rel_mae, 2)
        k[f"relrmse_{tag}"] = fmt(r.rel_rmse, 2)
        k[f"betterseeds_{tag}"] = pct(r.share_seeds_better_mae, 0)
        for lv in (80, 95):
            k[f"cov{lv}_{tag}"] = pct(r[f"cov{lv}"], 1)
            k[f"rcov{lv}_{tag}"] = pct(r[f"rcov{lv}"], 1)
            k[f"w{lv}_{tag}"] = fmt(r[f"w{lv}"], 2)
            k[f"is{lv}_{tag}"] = fmt(r[f"is{lv}"], 2)
        k[f"mu_{f}"] = fmt(r.mu, 2)
        # share of the oracle-to-method gap: how far each method is from the best possible
    for f in FREQS:
        orc = m.loc[(f, "oracle")]
        for meth in ("auto", "naive", "mean4"):
            r = m.loc[(f, meth)]
            k[f"excessrmse_{f}_{meth}"] = pct(r.rmse / orc.rmse - 1, 0)
            k[f"excessmae_{f}_{meth}"] = pct(r.mae / orc.mae - 1, 0)
        k[f"maxse_cov95_{f}"] = pct(m.loc[f]["cov95_se"].max(), 1)
        k[f"maxse_relmae_{f}"] = fmt(main_t[main_t.freq == f]["rel_mae_se"].max(), 3)
    for f in FREQS:
        c = ch[ch.freq == f].set_index("model")
        k[f"choose_naive_{f}"] = pct(c["share"].get("Naive", 0.0), 0)
        top = c.drop(index="Naive", errors="ignore").sort_values("n", ascending=False)
        k[f"choose_top_{f}"] = top.index[0] if len(top) else "none"
        k[f"choose_top_share_{f}"] = pct(top["share"].iloc[0], 0) if len(top) else "0"
        k[f"origins_{f}"] = f"{int(c['n'].sum()):,}"
        for model, row in c.iterrows():  # e.g. choose_W_001 for ARIMA(0, 0, 1)
            if model != "Naive":
                k[f"choose_{f}_{''.join(ch_ for ch_ in model if ch_.isdigit())}"] = pct(row["share"], 0)
    # Origins where the selected model could not be refitted, either on the data before the
    # final test or on the full history. Version 2.1
    # of the application stopped with an error there; 2.2.0 uses the next-ranked model. Seeds
    # finished before the fix have no "fallback" column and, having run without error, none.
    fb = choices.assign(fallback=flag(choices, "fallback"))
    k["fallback_origins"] = int(fb["fallback"].sum())
    k["origins_all"] = f"{len(fb):,}"
    k["fallback_share"] = fmt(100 * fb["fallback"].mean(), 2)
    k["fallback_seeds"] = int(fb.loc[fb["fallback"], "seed"].nunique())
    for f in FREQS:
        k[f"fallback_origins_{f}"] = int(fb.loc[fb.freq == f, "fallback"].sum())
    k["fallback_partial"] = int(flag(e2, "fallback")[e2.method == "auto"].sum())
    # horizons
    hz = horizon_t.set_index(["freq", "h", "method"])
    for f, H in (("D", 14), ("W", 8), ("ME", 3)):
        for meth in METHODS:
            k[f"cov95_h1_{f}_{meth}"] = pct(hz.loc[(f, 1, meth)].cov95, 1)
            k[f"cov95_hH_{f}_{meth}"] = pct(hz.loc[(f, H, meth)].cov95, 1)
            k[f"rmse_h1_{f}_{meth}"] = fmt(hz.loc[(f, 1, meth)].rmse, 2)
            k[f"rmse_hH_{f}_{meth}"] = fmt(hz.loc[(f, H, meth)].rmse, 2)
    # topics, weekly
    tt = topic_t[(topic_t.freq == "W")].set_index(["topic", "method"])
    k["auto_beats_naive_topics_W"] = int(sum(tt.loc[(t, "auto")].rel_mae < 1 for t in TOPICS))
    k["auto_beats_mean4_topics_W"] = int(sum(tt.loc[(t, "auto")].mae < tt.loc[(t, "mean4")].mae for t in TOPICS))
    # trend lag: weekly bias by topic as a percentage of the true expected count
    for t in TOPICS:
        for meth in ("auto", "naive", "mean4"):
            r = tt.loc[(t, meth)]
            k[f"tbias_W_{meth}_{t}"] = pct(r.bias / r.mu, 0)
            k[f"tcov95_W_{meth}_{t}"] = pct(r.cov95, 0)
    for f in FREQS:
        for meth in ("auto", "naive", "mean4"):
            k[f"bias_all_{f}_{meth}"] = pct(m.loc[(f, meth)].bias / m.loc[(f, meth)].mu, 1)
        c = ch[ch.freq == f]
        k[f"choose_stationary_{f}"] = pct(c[c.model.str.contains(r"\(\d, 0, \d\)")]["share"].sum(), 0)
    # experiment 2
    p = part.set_index(["freq", "method", "extra"])
    for f, extras in (("W", range(0, 7)), ("ME", (0, 7, 14, 21))):
        for meth in ("auto", "naive"):
            for x in extras:
                k[f"pbias_{f}_{meth}_{x}"] = pct(p.loc[(f, meth, x)].rel_bias, 0)
                k[f"pcov_{f}_{meth}_{x}"] = pct(p.loc[(f, meth, x)].cov95, 0)
        for x in extras:
            k[f"pexact_{f}_naive_{x}"] = pct(p.loc[(f, "naive", x)].rel_bias_exact, 0)
    k["pbias_se_max"] = pct(part["rel_bias_se"].max(), 1)
    # how closely the simulated last-value bias matches its exact expectation
    nv = part[part.method == "naive"]
    k["pexact_maxdiff"] = pct((nv.rel_bias - nv.rel_bias_exact).abs().max(), 1)
    k["pexact_maxz"] = fmt(((nv.rel_bias - nv.rel_bias_exact) / nv.rel_bias_se).abs().max(), 1)
    k["partial_seeds"] = int(part["seeds"].max())
    k["partial_forecasts"] = f"{len(e2):,}"
    # experiment 3
    ex = explorer.set_index("freq")
    for f in ("W", "ME"):
        k[f"explorer_agree_{f}"] = pct(ex.loc[f].agree, 0)
        k[f"explorer_ties_{f}"] = pct(ex.loc[f].ties, 0)
        k[f"explorer_realised_mean4_{f}"] = pct(ex.loc[f].realised_mean4, 0)
        k[f"explorer_expected_mean4_{f}"] = pct(ex.loc[f].expected_mean4, 0)
        k[f"h1_mae_mean4_{f}"] = fmt(h1.loc[f, "mean4"], 2)
        k[f"h1_mae_naive_{f}"] = fmt(h1.loc[f, "naive"], 2)
    k["explorer_seeds"] = f"{e3.seed.nunique():,}"
    k["explorer_cases"] = f"{int((e3['freq'] == 'W').sum()):,}"
    # bundled sample (seed 42) as shown by the website explorer, weekly traffic
    s42 = e3[(e3.seed == 42) & (e3.freq == "W") & (e3.topic == "traffic")].iloc[0]
    k["s42_traffic_mean4"] = fmt(s42.r_mae_mean4, 2)
    k["s42_traffic_last"] = fmt(s42.r_mae_last, 2)
    # design and run
    seeds = meta["experiment_1"]["seeds"]
    k["seeds"] = seeds[1] - seeds[0] + 1
    k["forecasts_scored"] = f"{int(e1[e1.method == 'auto']['n'].sum()):,}"
    k["series"] = f"{(seeds[1] - seeds[0] + 1) * len(TOPICS) * 3:,}"
    k["cpu_hours"] = fmt(sum(meta["cpu_hours"].values()), 1)
    k["cpu_hours_exp1"] = fmt(meta["cpu_hours"]["exp1"], 1)
    k["workers"] = meta["workers"]
    for name, v in meta["packages"].items():
        k[f"ver_{name}"] = v
    k["ver_python"] = meta["python"]
    (RESULTS / "key_numbers.json").write_text(json.dumps(k, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(k)} key numbers written")
    show = main_t[["freq", "method", "mae", "rmse", "rel_mae", "rel_rmse", "cov80", "cov95", "w80", "w95",
                   "is95", "rcov95", "bias"]]
    with pd.option_context("display.width", 200):
        print(show.round(3).to_string(index=False))
        print(part.pivot_table(index=["freq", "method"], columns="extra", values="rel_bias").round(3))
        print(explorer.round(3).to_string(index=False))
        print(ch.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
