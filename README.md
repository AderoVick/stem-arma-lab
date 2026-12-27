# TextPulse Forecast Lab

**Turn dated text into topic counts and short-term forecasts, and know how far to trust them**

Victor Odhiambo Adero · independent statistician · working paper, 27 December 2026

[Website and topic explorer](https://aderovick.github.io/stem-arma-lab/) · [Live dashboard](https://textpulse-forecast-lab.streamlit.app/) · [Paper (HTML)](https://aderovick.github.io/stem-arma-lab/paper.html) · [PDF](https://aderovick.github.io/stem-arma-lab/paper.pdf) · [Brief](https://aderovick.github.io/stem-arma-lab/brief.html)

[![Quality checks](https://github.com/AderoVick/stem-arma-lab/actions/workflows/python-package.yml/badge.svg)](https://github.com/AderoVick/stem-arma-lab/actions/workflows/python-package.yml)

TextPulse cleans a CSV of dated text, counts topic words (exact match or Porter stemming), aggregates the counts by day, week or month, and forecasts a topic with automatically selected ARIMA models and a last-value baseline, with prediction intervals, a separate final test, residual diagnostics and CSV exports. This repository has three parts:

1. **The application**: a Streamlit dashboard (`streamlit_app.py`, `ui/`, `src/`) and a command-line interface.
2. **A static website** (`index.html`, served by GitHub Pages) with an in-browser topic explorer on the bundled sample.
3. **A research study** (`experiments/`, `results/`, `paper/`): a rolling-origin evaluation of the application's forecasts on synthetic data whose generating process is known, written up as the working paper *Counting words, forecasting trends: a known-truth evaluation of automatic ARIMA forecasts for topic counts in dated text*.

**All data in this repository are synthetic.** `scripts/generate_sample_data.py` gives every topic a known daily probability of being mentioned, so each forecast can be scored against the true distribution of the count.

## Key results

<!-- key-results:start -->
40 synthetic datasets of two years, six topics each, scored against the known generating process (187,920 forecasts per method). Ratios compare each method with the application's last-value forecast.

| Counts | Automatic ARIMA: MAE / RMSE vs last value | Mean of last four: MAE vs last value | Automatic ARIMA: 80% / 95% interval coverage | Last value: 80% / 95% coverage |
|---|---:|---:|---:|---:|
| Daily | 1.06 / 0.75 | 1.01 | 84.2% / 93.7% | 96.8% / 99.4% |
| Weekly | 0.83 / 0.81 | 0.87 | 83.0% / 95.0% | 95.1% / 99.1% |
| Monthly | 0.96 / 0.96 | 0.81 | 87.6% / 97.1% | 88.7% / 97.6% |

* **Weekly counts:** automatic ARIMA was the most accurate practical method, and its intervals were close to nominal.
* **Daily counts:** ARIMA had the lower squared error, but the last value had the lower absolute error (0.33 against 0.35 mentions), because absolute error rewards forecasting 0 or 1.
* **Monthly counts:** 23 complete months were too few to tune a model; the automatic procedure used the last value at 77% of origins.
* **Data that end part-way through a week:** with one day of a new week in the data, next week's forecast was 34% too low with automatic ARIMA and 87% too low with the last value.
* **Trends are followed slowly:** the stationary models the procedure usually picks pulled weekly forecasts for rising topics down (−17% for “climate”) and for falling ones up.
* **A 12-week scorecard is weak evidence:** the explorer's 12-week comparison agreed with the expected comparison over the same weeks in 77% of cases; the rest were wrong or tied.

All data are synthetic; the oracle that knows the true probabilities shows the error no method can remove.
<!-- key-results:end -->

## Try it

* **In the browser:** the [topic explorer](https://aderovick.github.io/stem-arma-lab/#explorer) counts exact words in the 730 bundled synthetic documents and compares the mean of the last four weeks or months with the last value over the last 12 complete periods. Nothing is uploaded.
* **The dashboard:** open the [live app](https://textpulse-forecast-lab.streamlit.app/), or run it locally:

```bash
git clone https://github.com/AderoVick/stem-arma-lab.git
cd stem-arma-lab
python -m venv .venv
.venv\Scripts\activate          # Windows (cmd or PowerShell)
# source .venv/bin/activate    # macOS or Linux
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

* **The command line:**

```bash
python -m src.main --csv data/sample_text.csv --topic traffic --frequency W --steps 8 --output outputs/traffic.csv
python -m src.main --csv data/sample_text.csv --topic climate --manual --p 1 --d 1 --q 1 --steps 14
```

* **With Docker:**

```bash
docker build -t textpulse-forecast-lab .
docker run --rm -p 8501:8501 textpulse-forecast-lab   # then open http://localhost:8501
```

### Data format

Your own data need a CSV with `date` and `text` columns (names are case-insensitive); rows with invalid dates or blank text are removed and reported:

```csv
date,text
2026-01-01,"Traffic delays increased after the road closure."
2026-01-02,"New traffic signals improved vehicle flow downtown."
```

**Forecast from complete periods.** The study found that when the data end part-way through a week or month, the application counts the unfinished period as a full one and its forecasts are biased low. Remove the current, incomplete period before forecasting by week or month.

## Reproduce the study

<!-- runtime:start -->Experiment 1 scores four methods at every origin of 720 series (40 datasets × 6 topics × 3 aggregations); experiment 2 repeats the weekly and monthly forecasts on 20 datasets whose data stop part-way through a period. Experiments 1 and 2 used about 12.3 CPU hours in total.<!-- runtime:end -->

```bash
python -m pip install -r requirements-research.txt
python -m pytest
python experiments/run_study.py --workers 8        # experiments 1 and 2 (40 and 20 datasets); resumes if interrupted
python experiments/run_explorer_check.py           # experiment 3, a few minutes
python experiments/summarize.py
python experiments/make_figures.py
python experiments/build_paper.py
python experiments/build_site.py                   # add --no-pdf to skip printing the PDF
```

To rebuild the tables, figures, paper and website from the saved results, skip the two `run_` scripts. `build_site.py` prints the PDF with Edge or Chrome.

## Layout

| Path | What it is |
|---|---|
| `src/data_loader.py` | CSV validation and the data-quality report |
| `src/text_analysis.py` | tokenising, stemming and the topic count series |
| `src/forecasting.py` | ARIMA and last-value forecasts, model comparison, metrics |
| `src/evaluation.py` | exact scoring against a known count distribution (Poisson-binomial) |
| `src/main.py` | command-line interface |
| `ui/App.py`, `streamlit_app.py` | the Streamlit dashboard |
| `scripts/generate_sample_data.py` | the synthetic generator and its true topic probabilities |
| `data/sample_text.csv` | the bundled sample (seed 42) |
| `experiments/` | the study, summaries, figures, paper, site and PDF builders |
| `results/` | saved results of the study and the numbers quoted in the paper |
| `paper/` | the paper's template and the filled version |
| `figures/` | the paper's figures |
| `index.html`, `assets/` | the website and the in-browser explorer |
| `paper.html`, `paper.pdf`, `brief.html` | the published paper and brief |
| `tests/` | unit tests for the app, the scoring and the study; `topics.test.js` for the explorer |
| `deposit/zenodo.json` | metadata for the Zenodo deposit of the paper |

Deployment notes for GitHub Pages and Streamlit Community Cloud are in [DEPLOYMENT.md](DEPLOYMENT.md).

## Cite

The working paper and its reproducibility archive are available on [Zenodo (DOI 10.5281/zenodo.25690395)](https://doi.org/10.5281/zenodo.25690395).

```bibtex
@techreport{adero2026textpulse,
  author      = {Adero, Victor Odhiambo},
  title       = {Counting words, forecasting trends: a known-truth evaluation of automatic {ARIMA} forecasts for topic counts in dated text},
  institution = {AderoVick working papers},
  year        = {2026},
  type        = {Working paper},
  doi         = {10.5281/zenodo.25690395},
  url         = {https://aderovick.github.io/stem-arma-lab/paper.html},
  note        = {Simulation study with synthetic data. Software and data at https://github.com/AderoVick/stem-arma-lab}
}
```

## Licence

Code: [MIT](LICENSE). Paper, figures, synthetic data and saved results: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Use of AI tools.** An AI assistant helped draft the research code, figures and text. Every number in the paper is computed by the scripts in this repository from the saved results.
