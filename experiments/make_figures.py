"""Draw the paper's figures from results/ (and, for Figure 1, the bundled sample).

    python experiments/make_figures.py

Writes figures/fig1_case.png ... fig5_partial.png. Colours: the three forecasting
methods take the first three slots of a colour-blind-checked categorical palette in a
fixed order; the oracle, a reference rather than a competitor, is drawn in dark grey.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study  # noqa: E402

ROOT = study.ROOT
RESULTS = Path(os.environ.get("TEXTPULSE_RESULTS", ROOT / "results"))
FIGURES = ROOT / "figures"

COLOR = {"auto": "#257de0", "naive": "#f47230", "mean4": "#00b894", "oracle": "#3c3c3c"}
LABEL = {"auto": "Automatic ARIMA (app)", "naive": "Last value (app)", "mean4": "Mean of last four",
         "oracle": "Oracle (true process)"}
SHORT = {"auto": "Automatic\nARIMA", "naive": "Last\nvalue", "mean4": "Mean of\nlast four", "oracle": "Oracle"}
FREQ_TITLE = {"D": "Daily counts", "W": "Weekly counts", "ME": "Monthly counts"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", FIGURES / name)


def fig_case() -> None:
    """One-week-ahead forecasts on the bundled sample (seed 42) for two topics."""
    warnings.simplefilter("ignore")
    data, _ = study.load_text_data(study.generate_sample_data(seed=42))
    counts, days = study.complete_series(data, "W")
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True)
    for ax, topic in zip(axes, ("traffic", "outage")):
        y = counts[topic].astype(float)
        truth = study.truth_for(topic, days)
        mu = np.array([t.mean for t in truth])
        rows = []
        for T in range(52, len(y)):
            f = study.forecasts_at_origin(y.iloc[:T], 1, truth[T:T + 1])["auto"]
            rows.append((y.index[T], f["point"][0], f[0.95][0][0], f[0.95][1][0]))
        idx, pt, lo, hi = map(np.array, zip(*rows))
        ax.fill_between(idx, lo, hi, color=COLOR["auto"], alpha=.16, linewidth=0, label="95% interval (app)")
        ax.plot(y.index, mu, color=INK, linewidth=2, label="True expected count")
        ax.plot(idx, pt, color=COLOR["auto"], linewidth=2, label="Forecast one week ahead (app)")
        ax.scatter(y.index, y, s=12, color="#8a8a8a", zorder=3, label="Observed count", linewidths=0)
        ax.axvline(y.index[52], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(f"\u201c{topic}\u201d, mentions per week", loc="left")
        ax.set_ylabel("Mentions")
        ax.set_ylim(bottom=0)
        inside = np.mean((y.iloc[52:].to_numpy() >= lo) & (y.iloc[52:].to_numpy() <= hi))
        ax.set_title(f"{inside:.0%} of {len(idx)} forecast weeks inside the 95% interval", loc="right",
                     fontsize=8.5, color=INK2, fontweight="normal")
    axes[0].text(y.index[52], axes[0].get_ylim()[1] * 0.02, "  forecasts start", fontsize=8, color=INK2,
                 va="bottom")
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.3, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    save(fig, "fig1_case.png")


def fig_accuracy() -> None:
    m = pd.read_csv(RESULTS / "summary_main.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.9), sharey="row")
    order = ["auto", "naive", "mean4", "oracle"]
    for j, f in enumerate(("D", "W", "ME")):
        d = m[m.freq == f].set_index("method").loc[order]
        for i, (col, se, title) in enumerate((("rel_mae", "rel_mae_se", "MAE"), ("rel_rmse", "rel_rmse_se", "RMSE"))):
            ax = axes[i, j]
            x = np.arange(len(order))
            ax.bar(x, d[col], width=.62, color=[COLOR[k] for k in order], edgecolor="white", linewidth=2)
            ax.errorbar(x, d[col], yerr=1.96 * d[se], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
            ax.axhline(1, color=INK, linewidth=1)
            for xi, v in zip(x, d[col]):
                ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            ax.set_xticks(x, [SHORT[k] for k in order], fontsize=7.8)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(FREQ_TITLE[f])
            if j == 0:
                ax.set_ylabel(f"{title} relative to last value")
            ax.set_ylim(0, 1.25)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig2_accuracy.png")


def fig_coverage() -> None:
    m = pd.read_csv(RESULTS / "summary_main.csv")
    order = ["auto", "naive", "mean4", "oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharey=True)
    for ax, f in zip(axes, ("D", "W", "ME")):
        d = m[m.freq == f].set_index("method").loc[order]
        y = np.arange(len(order))[::-1]
        for lv, marker, nominal in ((80, "o", 0.80), (95, "D", 0.95)):
            ax.axvline(100 * nominal, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
            ax.scatter(100 * d[f"cov{lv}"], y, s=46, marker=marker, color=[COLOR[k] for k in order],
                       edgecolor="white", linewidth=1.5, zorder=3,
                       label=f"{lv}% interval" if f == "D" else None)
        for yi, k in zip(y, order):
            ax.plot([100 * d.loc[k, "cov80"], 100 * d.loc[k, "cov95"]], [yi, yi], color=COLOR[k], linewidth=2)
            ax.text(101.5, yi, f"{d.loc[k, 'w95']:.1f}", va="center", ha="left", fontsize=8, color=INK)
        ax.set_title(FREQ_TITLE[f])
        ax.set_xlim(60, 108)
        ax.set_xticks([60, 70, 80, 90, 100])
        ax.set_xlabel("Probability the interval\ncovers the count, %")
        ax.text(101.5, len(order) - .45, "95%\nwidth", fontsize=7.5, color=INK2, va="bottom")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(order))[::-1], [LABEL[k].replace(" (", "\n(") for k in order])
    handles = [plt.Line2D([], [], marker=mk, linestyle="", color=INK2, markersize=6) for mk in ("o", "D")]
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles, ["80% interval", "95% interval"], loc="lower center", ncol=2,
               bbox_to_anchor=(.6, -0.01))
    save(fig, "fig3_coverage.png")


def fig_horizon() -> None:
    h = pd.read_csv(RESULTS / "summary_horizon.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for f, ax_pair in (("W", axes),):
        d = h[h.freq == f]
        for k in ["auto", "naive", "mean4", "oracle"]:
            g = d[d.method == k].sort_values("h")
            style = dict(color=COLOR[k], linewidth=2, marker="o", markersize=4.5,
                         linestyle=(0, (4, 3)) if k == "oracle" else "-")
            ax_pair[0].plot(g.h, g.rmse, label=LABEL[k], **style)
            ax_pair[1].plot(g.h, 100 * g.cov95, **style)
        ax_pair[0].set_ylabel("RMSE, mentions per week")
        ax_pair[0].set_ylim(bottom=0)
        ax_pair[1].axhline(95, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        ax_pair[1].set_ylabel("95% interval coverage, %")
        for ax in ax_pair:
            ax.set_xlabel("Weeks ahead")
            ax.set_xticks(range(1, 9))
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set_title("Error by horizon", loc="left")
    axes[1].set_title("Coverage by horizon", loc="left")
    fig.tight_layout()
    save(fig, "fig4_horizon.png")


def fig_partial() -> None:
    p = pd.read_csv(RESULTS / "summary_partial.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    for ax, f, unit in ((axes[0], "W", "Days of the last week in the data"),
                        (axes[1], "ME", "Days of the last month in the data")):
        d = p[p.freq == f]
        for k in ("auto", "naive"):
            g = d[d.method == k].sort_values("extra")
            ax.errorbar(g.extra, 100 * g.rel_bias, yerr=196 * g.rel_bias_se, color=COLOR[k], linewidth=2,
                        marker="o", markersize=5, capsize=2, label=LABEL[k])
        ex = d[d.method == "naive"].sort_values("extra")
        ax.scatter(ex.extra, 100 * ex.rel_bias_exact, marker="_", s=160, color=INK, linewidths=1.6, zorder=4,
                   label="Last value, exact expectation")
        ax.axhline(0, color=INK, linewidth=1)
        ax.set_xlabel(unit + "\n(0 = data end with a complete period)")
        ax.set_xticks(sorted(d.extra.unique()))
        ax.set_title(FREQ_TITLE[f], loc="left")
    axes[0].set_ylabel("Bias of next-period forecast,\n% of the true expected count")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(.55, -0.01))
    save(fig, "fig5_partial.png")


def main() -> None:
    fig_accuracy()
    fig_coverage()
    fig_horizon()
    fig_partial()
    if "--no-case" not in sys.argv:
        fig_case()


if __name__ == "__main__":
    main()
