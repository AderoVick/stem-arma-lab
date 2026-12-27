"""Fill the paper's numbers and tables from the study's outputs.

    python experiments/build_paper.py [--draft]

Reads paper/paper.template.md and results/ (summarize.py writes it), and writes
paper/paper.md, the version people read on GitHub and the one build_site.py turns into
the web page and PDF, and the key-results block of README.md. Every number comes through
a named placeholder, the same ones the website uses, so the paper cannot drift from the
study. Edit the template, not paper.md.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("TEXTPULSE_RESULTS", ROOT / "results"))
sys.path.insert(0, str(ROOT))
from scripts.generate_sample_data import TOPICS, topic_probabilities  # noqa: E402

PAPER_TITLE = ("Counting words, forecasting trends: a known-truth evaluation of automatic ARIMA "
               "forecasts for topic counts in dated text")
SHORT_TITLE = "Counting words, forecasting trends"
DATE_ISO, DATE_TEXT = "2026-12-27", "27 December 2026"
NAME = "stem-arma-lab"
BASE_URL = f"https://aderovick.github.io/{NAME}/"
REPO_URL = f"https://github.com/AderoVick/{NAME}"
METHOD_LABEL = {"auto": "Automatic ARIMA (app)", "naive": "Last value (app)", "mean4": "Mean of last four",
                "oracle": "Oracle (true process)"}
FREQ_LABEL = {"D": "Daily", "W": "Weekly", "ME": "Monthly"}
TOPIC_PATTERN = {
    "traffic": "rising trend with a cycle of about 88 days",
    "climate": "rising trend with a cycle of about 176 days",
    "outage": "low base rate with four 10-day bursts",
    "sales": "higher on 7 days of every 30",
    "health": "background; rises when other topics are absent",
    "parks": "background; rises when other topics are absent",
}
MINUS = "\u2212"


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def num(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace("-", MINUS)


def md_table(header, align, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_topics() -> str:
    p = topic_probabilities()
    w = p.resample("W").sum().iloc[:-1]
    m = p.resample("ME").sum().iloc[:-1]
    rows = []
    for t in TOPICS:
        rows.append([f"“{t}”", TOPIC_PATTERN[t], f"{p[t].min():.2f}–{p[t].max():.2f}", num(p[t].mean(), 2),
                     num(w[t].mean(), 2), num(m[t].mean(), 1)])
    return md_table(["Topic word", "Pattern", "Daily probability, range", "Daily mean", "Weekly mean count",
                     "Monthly mean count"], ["---", "---", "---:", "---:", "---:", "---:"], rows)


def table_design(meta: dict, choices: pd.DataFrame) -> str:
    design = meta["experiment_1"]["design"]
    n_periods = {"D": 730, "W": 104, "ME": 23}
    rows = []
    for f in ("D", "W", "ME"):
        d = design[f]
        per_series = int(choices[(choices.freq == f)].groupby(["seed", "topic"]).size().iloc[0])
        rows.append([FREQ_LABEL[f], str(n_periods[f]), str(d["first"]), str(d["step"]), str(d["horizon"]),
                     str(per_series)])
    return md_table(["Aggregation", "Complete periods", "First origin (periods of history)", "Spacing",
                     "Horizon H", "Origins per series"], ["---"] + ["---:"] * 5, rows)


def table_accuracy(main: pd.DataFrame) -> str:
    rows = []
    for f in ("D", "W", "ME"):
        for meth in ("auto", "naive", "mean4", "oracle"):
            r = main[(main.freq == f) & (main.method == meth)].iloc[0]
            rows.append([FREQ_LABEL[f] if meth == "auto" else "", METHOD_LABEL[meth], num(r.mae), num(r.rmse),
                         num(r.rel_mae), num(r.rel_rmse), num(r.mase), num(r.bias, 3)])
    return md_table(["Counts", "Method", "MAE", "RMSE", "MAE vs last value", "RMSE vs last value", "MASE",
                     "Mean bias"], ["---", "---"] + ["---:"] * 6, rows)


def table_intervals(main: pd.DataFrame) -> str:
    rows = []
    for f in ("D", "W", "ME"):
        for meth in ("auto", "naive", "mean4", "oracle"):
            r = main[(main.freq == f) & (main.method == meth)].iloc[0]
            rows.append([FREQ_LABEL[f] if meth == "auto" else "", METHOD_LABEL[meth],
                         num(100 * r.cov80, 1), num(r.w80), num(r.is80),
                         num(100 * r.cov95, 1), num(r.w95), num(r.is95)])
    return md_table(["Counts", "Method", "80%: coverage", "80%: width", "80%: score", "95%: coverage",
                     "95%: width", "95%: score"], ["---", "---"] + ["---:"] * 6, rows)


def table_choices(ch: pd.DataFrame) -> str:
    models = ["Naive", "ARIMA(1, 0, 0)", "ARIMA(0, 0, 1)", "ARIMA(1, 0, 1)", "ARIMA(1, 1, 0)", "ARIMA(0, 1, 1)"]
    rows = []
    for f in ("D", "W", "ME"):
        c = ch[ch.freq == f].set_index("model")["share"]
        rows.append([FREQ_LABEL[f]] + [num(100 * c.get(m, 0.0), 1) for m in models])
    head = ["Counts", "Last value"] + [m.replace("ARIMA", "ARIMA ").replace(", ", ",") for m in models[1:]]
    return md_table(head, ["---"] + ["---:"] * 6, rows)


def site_values() -> dict:
    project = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))
    doi = project.get("paperDoi", "")
    return {
        "paper_title": PAPER_TITLE, "short_title": SHORT_TITLE, "date_iso": DATE_ISO, "date_text": DATE_TEXT,
        "date_slash": DATE_ISO.replace("-", "/"), "base_url": BASE_URL, "repo_url": REPO_URL, "paper_doi": doi,
        "doi_line": f"[DOI {doi}](https://doi.org/{doi}) · " if doi else "",
    }


def paper_values() -> dict:
    k = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))
    main = pd.read_csv(RESULTS / "summary_main.csv")
    ch = pd.read_csv(RESULTS / "summary_choices.csv")
    choices = pd.read_csv(RESULTS / "exp1_choices.csv.gz")
    v = dict(k)
    v.update(site_values())
    w = main[(main.freq == "W") & (main.method == "auto")].iloc[0]
    v["rcov_gap_W_auto"] = num(abs(100 * (w.rcov95 - w.cov95)), 1)
    v["explorer_seeds_plain"] = k["explorer_seeds"]
    # Sentences say "too low" around these numbers: stop the build if one turns positive.
    low = {f"pbias_W_{meth}_1": k[f"pbias_W_{meth}_1"] for meth in ("auto", "naive")}
    low.update({f"tbias_W_auto_{t}": k[f"tbias_W_auto_{t}"] for t in ("traffic", "climate")})
    for key, text in low.items():
        if not text.startswith(MINUS):
            raise SystemExit(f"{key} = {text}: the text calls this bias 'too low'; revise the paper")
        v[f"{key}_abs"] = text.lstrip(MINUS)
    for t in ("health", "parks"):  # described as "too high"
        if k[f"tbias_W_auto_{t}"].startswith(MINUS):
            raise SystemExit(f"tbias_W_auto_{t} is negative: the text calls it 'too high'; revise the paper")
    # Section 5.4 describes the shape of the horizon curves and the weekly model choice.
    for f in ("D", "W"):
        for meth in ("auto", "naive", "mean4"):
            if float(k[f"rmse_hH_{f}_{meth}"]) <= float(k[f"rmse_h1_{f}_{meth}"]):
                raise SystemExit(f"{f} {meth}: error did not grow with the horizon; revise Section 5.4")
    if float(k["rmse_hH_ME_auto"]) >= float(k["rmse_h1_ME_auto"]):
        raise SystemExit("monthly error grew with the horizon; revise Section 5.4")
    tied = [float(k[f"choose_W_{m}"]) for m in ("001", "101", "011")]
    weekly = [float(x) for key, x in k.items() if key.startswith("choose_W_") and key[-3:].isdigit()]
    if max(tied) - min(tied) > 2 or min(tied) < sorted(weekly)[-3]:
        raise SystemExit("the weekly model choice is no longer a three-way tie; revise Section 5.4")
    tt = pd.read_csv(RESULTS / "summary_topic.csv")
    for _, r in tt[tt.freq == "W"].iterrows():
        v[f"trelmae_W_{r.method}_{r.topic}"] = num(r.rel_mae, 2)
    v.update(table_topics_md=table_topics(), table_design_md=table_design(meta, choices),
             table_accuracy_md=table_accuracy(main), table_intervals_md=table_intervals(main),
             table_choices_md=table_choices(ch))
    return v


README_RESULTS = """{{seeds}} synthetic datasets of two years, six topics each, scored against the known generating process ({{forecasts_scored}} forecasts per method). Ratios compare each method with the application's last-value forecast.

| Counts | Automatic ARIMA: MAE / RMSE vs last value | Mean of last four: MAE vs last value | Automatic ARIMA: 80% / 95% interval coverage | Last value: 80% / 95% coverage |
|---|---:|---:|---:|---:|
| Daily | {{relmae_D_auto}} / {{relrmse_D_auto}} | {{relmae_D_mean4}} | {{cov80_D_auto}}% / {{cov95_D_auto}}% | {{cov80_D_naive}}% / {{cov95_D_naive}}% |
| Weekly | {{relmae_W_auto}} / {{relrmse_W_auto}} | {{relmae_W_mean4}} | {{cov80_W_auto}}% / {{cov95_W_auto}}% | {{cov80_W_naive}}% / {{cov95_W_naive}}% |
| Monthly | {{relmae_ME_auto}} / {{relrmse_ME_auto}} | {{relmae_ME_mean4}} | {{cov80_ME_auto}}% / {{cov95_ME_auto}}% | {{cov80_ME_naive}}% / {{cov95_ME_naive}}% |

* **Weekly counts:** automatic ARIMA was the most accurate practical method, and its intervals were close to nominal.
* **Daily counts:** ARIMA had the lower squared error, but the last value had the lower absolute error ({{mae_D_naive}} against {{mae_D_auto}} mentions), because absolute error rewards forecasting 0 or 1.
* **Monthly counts:** 23 complete months were too few to tune a model; the automatic procedure used the last value at {{choose_naive_ME}}% of origins.
* **Data that end part-way through a week:** with one day of a new week in the data, next week's forecast was {{pbias_W_auto_1_abs}}% too low with automatic ARIMA and {{pbias_W_naive_1_abs}}% too low with the last value.
* **Trends are followed slowly:** the stationary models the procedure usually picks pulled weekly forecasts for rising topics down ({{tbias_W_auto_climate}}% for “climate”) and for falling ones up.
* **A 12-week scorecard is weak evidence:** the explorer's 12-week comparison agreed with the expected comparison over the same weeks in {{explorer_agree_W}}% of cases; the rest were wrong or tied.

All data are synthetic; the oracle that knows the true probabilities shows the error no method can remove."""


README_RUNTIME = ("Experiment 1 scores four methods at every origin of {{series}} series "
                  "({{seeds}} datasets × 6 topics × 3 aggregations); experiment 2 repeats the weekly and monthly "
                  "forecasts on {{partial_seeds}} datasets whose data stop part-way through a period. "
                  "Experiments 1 and 2 used about {{cpu_hours}} CPU hours in total.")


def fill_readme(values: dict) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- key-results:start -->).*?(<!-- key-results:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit("README.md is missing the key-results markers")
    body = fill(README_RESULTS, values)
    text = pattern.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), text, count=1)
    runtime = re.compile(r"(<!-- runtime:start -->).*?(<!-- runtime:end -->)", re.S)
    if not runtime.search(text):
        raise SystemExit("README.md is missing the runtime markers")
    line = fill(README_RUNTIME, values)
    text = runtime.sub(lambda m: m.group(1) + line + m.group(2), text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    src = (ROOT / "paper" / "paper.template.md").read_text(encoding="utf-8")
    values = paper_values()
    fill_readme(values)
    out = fill(src, values)
    left = re.findall(r"\{\{\w+\}\}|\[\[CHECK[^\]]*\]\]", out)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders or unchecked claims: {sorted(set(left))}")
    banner = ("<!-- Generated by experiments/build_paper.py from paper/paper.template.md and results/. "
              "Edit the template, not this file. -->\n")
    out = re.sub(r"\A(---\n.*?\n---\n)", lambda m: m.group(1) + banner, out, flags=re.S)
    (ROOT / "paper" / "paper.md").write_text(out, encoding="utf-8", newline="\n")
    print("paper/paper.md written,", len(out.split()), "words")


if __name__ == "__main__":
    main()
