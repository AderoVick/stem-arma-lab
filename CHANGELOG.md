# Changelog

## 2.2.0 — 2026-12-27

- Added a working paper, *Counting words, forecasting trends*, with HTML and PDF versions, a two-page brief and citation files.
- Added a known-truth study in `experiments/`: rolling-origin tests of the automatic ARIMA forecasts, the last-value baseline and the website explorer on synthetic text with known topic probabilities.
- Fixed: automatic forecasting stopped with an error when the model chosen on the validation windows failed to converge when it was refitted, either on the data before the final test or on the full history. It now uses the next-ranked model and says which fit failed in the selection note (`ForecastBundle.skipped_models`). If no candidate can be fitted, the original error is still reported.
- Added exact scoring of count forecasts against a Poisson-binomial truth (`src/evaluation.py`).
- Made the sample-data generator expose its daily topic probabilities; the bundled CSV is unchanged byte for byte.
- Added a Research section and paper links to the website.
- Added tests for the scoring code, the study design and the explorer logic; CI now lints the experiment scripts.
- Added `CITATION.cff`, `CITATION.bib` and `project.json`.
- Rewrote the README around the study (key results, reproduction, layout, citation and licence); the CSV format and Docker commands are under *Try it*.
- `scipy` is now a runtime dependency (used by the exact scoring code).
- CI tests Python 3.11 to 3.13 (3.10 reached end of life in October 2026).

## 2.1.0 — 2026-07-20

- Added a dedicated responsive GitHub Pages landing page.
- Added project SEO metadata, structured data, social preview, favicon, sitemap, and robots file.
- Added a configurable live-dashboard URL and a complete deployment guide.
- Added accessible mobile navigation and lightweight scroll-reveal interactions.

## 2.0.0 — 2026-07-20

- Rebuilt the Streamlit dashboard with Overview, Explore, Forecast, and Diagnostics sections.
- Added robust CSV validation and a data-quality report.
- Removed shared on-disk upload handling.
- Added multi-topic analysis, topic suggestions, and exact/stem matching modes.
- Added model backtesting, automatic model selection, naive baseline comparison, and metrics.
- Added confidence intervals, non-negative forecast handling, residual diagnostics, and exports.
- Expanded the sample dataset and automated tests.
- Added CI, Docker, Streamlit configuration, architecture documentation, and an MIT license.
