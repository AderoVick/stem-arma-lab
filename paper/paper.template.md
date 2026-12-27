---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent statistician  
Working paper · {{date_text}} · Simulation study with known truth  
{{doi_line}}[Project website and live dashboard]({{base_url}}) · [Code and data]({{repo_url}})

## Abstract

Tools that turn dated text into topic counts and forecast them are usually judged by one backtest on one dataset, where the true process is unknown. I evaluate TextPulse Forecast Lab, an open-source application that counts topic words in dated documents and forecasts the counts with automatically selected ARIMA models, on synthetic data whose generating process is known. Every topic has a known daily probability of being mentioned, so each count has a known Poisson-binomial distribution and every forecast can be scored exactly against it. Across {{seeds}} synthetic two-year datasets (six topics; daily, weekly and monthly counts; {{forecasts_scored}} scored forecasts per method) I compare the application's automatic ARIMA procedure, its last-value method, the mean of the last four periods and an oracle that knows the truth. For weekly counts the automatic procedure had {{relmae_W_auto}} times the mean absolute error of the last value and {{relrmse_W_auto}} times its root mean squared error, and its 80% and 95% intervals covered the count with probability {{cov80_W_auto}}% and {{cov95_W_auto}}%. Its mostly stationary models lagged trends: forecasts for the two rising topics were {{tbias_W_auto_traffic_abs}}% and {{tbias_W_auto_climate_abs}}% too low. For daily counts ARIMA had the lower squared error but the last value the lower absolute error ({{mae_D_naive}} against {{mae_D_auto}} mentions), because absolute error rewards forecasting 0 or 1. Two years of monthly data were too short for automatic selection, and the mean of the last four months was the most accurate practical method. When the data ended one day into a week, the next week's forecast was {{pbias_W_auto_1_abs}}% too low with automatic ARIMA and {{pbias_W_naive_1_abs}}% too low with the last value, because the application counts the incomplete week as a full one. The study also exposed a failure, now fixed: the automatic procedure stopped with an error when its chosen model could not be refitted, which happened in {{fallback_seeds}} of the {{seeds}} datasets. All data are synthetic; the code, the data and an in-browser explorer are public.

**Keywords** · forecast evaluation, count time series, prediction intervals, calibration, ARIMA, rolling-origin backtest, topic monitoring, text analytics, Poisson-binomial distribution, simulation study

## 1. Introduction

Many organisations keep text with a date on it: support tickets, customer reviews, incident reports, survey comments, news items. A common first analysis counts how often a topic word appears in each day, week or month, and asks whether the topic is rising and how many mentions to expect next. Search and news counts have been used in this way to track influenza (Ginsberg et al. 2009) and economic activity (Choi and Varian 2012), and streams of documents have been mined for bursts of attention (Kleinberg 2003) and for topics that drift over time (Blei and Lafferty 2006).

TextPulse Forecast Lab is an open-source application by the author that does this in a dashboard. It cleans a file of dated text, counts topic words with or without Porter stemming (Porter 1980), aggregates the counts by day, week or month, and forecasts a topic with an ARIMA model (Box, Jenkins and Reinsel 2008) fitted with statsmodels (Seabold and Perktold 2010). In automatic mode it chooses among five low-order ARIMA models and the last observed value by their pooled error on earlier validation windows, then reports the chosen model's errors on a final test window that played no part in the choice, a design recommended for honest out-of-sample evaluation (Tashman 2000; Hewamalage, Ackermann and Bergmeir 2023). The project's website adds a lighter explorer that compares the mean of the last four periods with the last value over the last 12 weeks or months.

Two questions follow for anyone who uses such a tool. *How accurate are the forecasts, compared with simple alternatives?* And *can the prediction intervals be trusted?* Topic counts make both questions harder than they look. The counts are small, discrete and bounded below by zero, while ARIMA intervals assume continuous, normally distributed errors (Chatfield 1993; Davis et al. 2021). Accuracy measures disagree about which forecast is best: absolute error is minimised by the median of the predictive distribution and squared error by its mean (Kolassa 2020), and for counts that are often 0 or 1 these differ sharply. And a backtest on one dataset compares forecasts with one realisation of a noisy process, so a ranking based on a few periods may reflect luck rather than skill.

A synthetic process with known truth removes the last difficulty and exposes the first two. TextPulse ships with a generator of synthetic documents in which every topic sentence appears on a day with a probability that is a known function of the date: rising trends, slow cycles, repeated outages, a monthly sales cycle and two background topics whose rate falls slowly as the others rise. The count of a topic word in any period is therefore a sum of independent Bernoulli variables with known probabilities, a Poisson-binomial variable whose whole distribution can be computed (Hong 2013). Every forecast can be scored against that distribution, so the comparison is not blurred by the noise of a single future count, and the oracle that knows the probabilities shows how much error no method can remove.

This paper reports a rolling-origin evaluation of the application's forecasts on {{seeds}} independent synthetic datasets. It asks four questions:

1. How accurate are the automatic ARIMA forecasts, compared with the last value, the mean of the last four periods and the oracle, for daily, weekly and monthly counts?
2. How close is the coverage of the application's 80% and 95% prediction intervals to their nominal level?
3. What happens when the data end part-way through a week or month, as uploaded data usually do?
4. How reliably does a 12-period comparison, of the kind the website's explorer shows, identify the better of two methods?

All the data are synthetic, and the results describe this generator and this application. Real text has features the generator lacks (Section 7). The point of the exercise is to check, where the answer is known, what a forecasting tool of this kind can and cannot be trusted to do.

## 2. Related work

**Evaluating forecasts out of sample.** Tashman (2000) reviewed out-of-sample tests and recommended rolling forecast origins, which reuse a series for many forecasts while keeping each forecast's information set honest; Bergmeir, Hyndman and Koo (2018) examined when cross-validation is valid for time series, and Hewamalage, Ackermann and Bergmeir (2023) catalogue common pitfalls in forecast evaluation, including leakage from the test period into model selection. Large forecasting competitions and comparisons (Makridakis, Spiliotis and Assimakopoulos 2018, 2020, 2022) repeatedly found that simple benchmarks are hard to beat and that the ranking of methods depends on the error measure; Petropoulos et al. (2022) review the state of the field.

**Measures of accuracy and calibration.** Hyndman and Koehler (2006) compared measures of point accuracy and proposed scaling errors by the in-sample error of the naive forecast; the symmetric percentage error that many tools report is asymmetric and undefined for zero counts (Goodwin and Lawton 1999). Kolassa (2020) showed that the best point forecast depends on the measure: the median for absolute error, the mean for squared error. For probabilistic forecasts, Gneiting, Balabdaoui and Raftery (2007) set out the paradigm of maximising sharpness subject to calibration; Gneiting and Raftery (2007) describe proper scoring rules, among them the interval score that goes back to Winkler (1972). Chatfield (1993) explained why model-based prediction intervals are often too narrow in practice, and the M5 uncertainty competition evaluated quantile forecasts of retail counts at scale (Makridakis et al. 2022).

**Count and intermittent series.** Small counts call for their own models and checks. Croston (1972) and Syntetos and Boylan (2005) studied forecasts of intermittent demand; Kolassa (2016) evaluated predictive distributions of retail sales counts, Czado, Gneiting and Held (2009) gave tools for assessing predictive distributions of counts, and Davis et al. (2021) review models for count time series. Automatic forecasting software, such as the forecast package for R (Hyndman and Khandakar 2008) and Prophet (Taylor and Letham 2018), usually fits Gaussian models to such data anyway, which is what TextPulse does.

**Where this paper fits.** Most evaluations of forecasting methods use real series, where the truth is unknown and every score mixes method error with the noise of the outcome. Simulation studies with known truth are common for estimators but rarer for complete forecasting tools. This paper evaluates a working application, its automatic model choice included, against a known process, and scores the forecasts with exact expectations under that process.

## 3. Data

### 3.1 The synthetic generator

The generator (`scripts/generate_sample_data.py`) writes one short document per day for 730 days, from 1 January 2024 to 30 December 2025. Each day it decides, independently, whether to include a sentence about each of four topics, with a probability that depends on the day number *d* (Table 1). If none of the four is included, or otherwise with probability 0.35, it adds one of three general sentences, two of which mention "health" and "parks". Every template sentence contains its topic word exactly once, so a topic's count on a day is 1 or 0, and the count over a week or a month is the sum of independent Bernoulli variables with the known probabilities.

{{table_topics_md}}

*Table 1. The six topics. The probability is the chance that the topic word appears on a given day; the weekly and monthly means are averages of the true expected count over complete weeks and months. All six patterns are fixed functions of the date; only the random draws differ between datasets.*

The datasets differ only in the generator's random seed. Seed 42 produced the sample bundled with the application and shown on its website; the study uses seeds 1 to {{seeds}}, and experiment 3 uses seeds 1 to {{explorer_seeds_plain}}. Because the probabilities are fixed, the datasets are independent draws from one process, and differences between them are pure sampling noise.

**The data are synthetic.** Real topic counts have features this generator lacks: days are not independent, topics share shocks, the vocabulary changes, and the process itself can shift without warning. The results show how the application behaves on counts with smooth trends, cycles and short bursts, where the answer can be checked.

### 3.2 From text to counts

The study runs the application's own pipeline. `load_text_data` parses dates and removes blank and duplicate rows (none in these data); `build_topic_timeseries` tokenises the text, applies Porter stemming as the dashboard does by default, counts each topic word and aggregates the counts by calendar day, week (Monday to Sunday) or month. The application keeps the partial week and month at the end of the data (the data end on a Tuesday, and the last month is one day short). The main analysis keeps complete periods only: 730 days, 104 weeks and 23 months. Experiment 2 studies the partial periods.

## 4. Methods

### 4.1 Forecast origins

At each forecast origin, every method sees only the counts before it and forecasts the next *H* periods. Table 2 gives the design. Daily forecasts start after one year of history and use origins two weeks apart; weekly forecasts start after 52 weeks, with an origin every week; monthly forecasts start after 12 months, the minimum the application accepts. The last origins forecast fewer than *H* periods because the data end.

{{table_design_md}}

*Table 2. Rolling-origin design for each of the {{series}} series (six topics in {{seeds}} datasets, three aggregations).*

### 4.2 Forecasting methods

* **Automatic ARIMA (the application).** `create_forecast` in automatic mode, exactly as the dashboard runs it. It holds back the last min(14, max(2, ⌊*n*/5⌋)) periods as a final test, ranks the last value and ARIMA(1,0,0), (0,0,1), (1,0,1), (1,1,0) and (0,1,1) by pooled RMSE over up to three earlier validation windows, refits the winner on the latest 365 periods and forecasts with its Gaussian prediction interval, clipped at zero. Series shorter than 20 periods, or whose history before the final test is constant, get the last value. Models that fail to converge on the validation windows are skipped. A model can rank first there and still fail to converge when it is refitted, either to the data before the final test (to score it) or to the latest 365 periods (to forecast); version 2.1 of the application then stopped with an error. I changed it to fall back to the next-ranked model (version 2.2.0), and the study evaluates that version. The fallback was needed at {{fallback_origins}} of {{origins_all}} origins ({{fallback_share}}%), in {{fallback_seeds}} of the {{seeds}} datasets, and at {{fallback_partial}} forecasts in experiment 2.
* **Last value (the application).** The application's naive method: the last count, with the interval last ± *z*·*s*·√*h*, where *s* is the standard deviation of the first differences and *h* the horizon, clipped at zero.
* **Mean of the last four periods.** The website explorer's forecast. Because the explorer gives no interval, I attach the equal-tailed interval of a Poisson distribution with the same mean, a simple count-aware benchmark. This method is not part of the application's forecasting module.
* **Oracle.** The true predictive distribution: the Poisson-binomial distribution of the future count, computed from the known daily probabilities. Its mean is the best forecast under squared error, its median the best under absolute error, and its interval runs from the α/2 to the 1 − α/2 quantile. No method can do better on average; the oracle shows how much error is irreducible.

### 4.3 Scores

For a forecast *f* of a count *Y* with true distribution *P*, I compute the exact expectations under *P* rather than the score of the single realised count:

* absolute error E|*Y* − *f*| and squared error E(*Y* − *f*)² = (*f* − μ)² + σ², where μ and σ² are the true mean and variance; I report the mean absolute error (MAE) and the root mean squared error (RMSE) over origins, horizons, topics and datasets, and both relative to the last value;
* for a central interval [*l*, *u*] at level 1 − α: the coverage probability P(*l* ≤ *Y* ≤ *u*), the width *u* − *l*, and the expected interval score E[(*u* − *l*) + (2/α)(*l* − *Y*)₊ + (2/α)(*Y* − *u*)₊] (Winkler 1972; Gneiting and Raftery 2007), which rewards narrow intervals and penalises misses.

Because the counts are integers and the application's bounds are not, an interval covers a count when the count lies between the bounds. Exact expectations remove the noise of the outcome from each score; the realised scores, which the scripts also record, agree with them on average (the realised and exact 95% coverage of the automatic method differ by {{rcov_gap_W_auto}} percentage points for weekly counts).

Each dataset is one independent replicate, so standard errors are the standard deviation of the per-dataset means divided by √{{seeds}}, and the RMSE's by the delta method. The standard errors of the 95% coverages in Table 4 are at most {{maxse_cov95_D}}, {{maxse_cov95_W}} and {{maxse_cov95_ME}} percentage points for daily, weekly and monthly counts.

### 4.4 Experiment 2: data that end part-way through a period

Users upload data up to the day they export it, which is rarely the last day of a week or month. To measure the effect, I cut each of {{partial_seeds}} datasets at the end of a complete week (weeks 60, 68, ..., 100) and then 0 to 6 days later, ran the application's aggregation, which keeps the partial week as its last count, and scored the forecast for the first complete week after the data end. Monthly data were cut at the end of months 14, 16, 18 and 20 and then 0, 7, 14 or 21 days later. I report the bias of the forecast as a percentage of the true expected count.

### 4.5 Experiment 3: how much a 12-period comparison tells

The website explorer compares two one-step forecasts, the mean of the last four periods and the last value, by their mean absolute error over the last 12 complete weeks or months, and shows the two errors side by side. For {{explorer_seeds}} datasets and every topic, I noted which method had the smaller realised error and which had the smaller expected error, the expected absolute error of the same 12 forecasts under the true distribution of the 12 counts, and counted how often the two verdicts agree.

### 4.6 Software and computing

The study used Python {{ver_python}}, pandas {{ver_pandas}}, NumPy {{ver_numpy}}, SciPy {{ver_scipy}} and statsmodels {{ver_statsmodels}}, and experiments 1 and 2 took about {{cpu_hours}} CPU hours in total. The scripts in `experiments/` reproduce every number, table and figure from the seeds.

## 5. Results

### 5.1 A first look

Figure 1 shows one-week-ahead forecasts by the application for two topics in the bundled sample. For "traffic", whose expected count rises and falls smoothly, the forecast follows the true expected count with a lag and the interval contains most observed weeks. For "outage", whose rate jumps for ten days four times in two years, the forecast cannot anticipate a burst and is still raised for some weeks after one ends.

![Figure 1](../figures/fig1_case.png)

*Figure 1. Observed weekly counts (grey dots), the true expected count (black line), and the application's automatic forecast one week ahead with its 95% interval (blue), for two topics in the bundled sample (seed 42). Forecasts start after 52 weeks.*

### 5.2 Point accuracy

Table 3 and Figure 2 compare the methods. **Weekly counts.** The automatic procedure was the most accurate practical method on both measures: its MAE was {{relmae_W_auto}} and its RMSE {{relrmse_W_auto}} times the last value's, and it beat the mean of the last four on MAE ({{mae_W_auto}} against {{mae_W_mean4}} mentions). The oracle's MAE was {{mae_W_oracle}}, so the automatic method's absolute error was {{excessmae_W_auto}}% above the irreducible level, against {{excessmae_W_naive}}% for the last value. The automatic method had a lower MAE than the last value in {{betterseeds_W_auto}}% of datasets and for {{auto_beats_naive_topics_W}} of the six topics, and a lower MAE than the mean of the last four for {{auto_beats_mean4_topics_W}} of the six.

**Daily counts.** The ranking depends on the measure. ARIMA had the lowest RMSE of the practical methods ({{rmse_D_auto}} against {{rmse_D_naive}} for the last value), but the last value had a lower MAE ({{mae_D_naive}} against {{mae_D_auto}}). A day's count is 0 or 1, so the forecast that minimises absolute error is whichever of the two is more likely, and the last value, also 0 or 1, is closer to that rule than a smooth ARIMA forecast between them (Kolassa 2020). The oracle median's MAE was {{mae_D_oracle}}. A tool that reports MAE for daily counts, as TextPulse does alongside RMSE, can make a sound model look worse than a crude one.

**Monthly counts.** With 23 complete months, the automatic procedure used the last value at {{choose_naive_ME}}% of origins, because it needs 20 periods before it tunes, and its accuracy was close to the last value's (relative MAE {{relmae_ME_auto}}). The mean of the last four months was the most accurate practical method (relative MAE {{relmae_ME_mean4}}), but every practical method was far from the oracle (MAE {{mae_ME_mean4}} for the mean of four against {{mae_ME_oracle}}).

{{table_accuracy_md}}

*Table 3. Point accuracy. MAE and RMSE in mentions per period, averaged over topics, origins and horizons of {{seeds}} datasets. Relative values divide by the last value's; MASE scales each absolute error by the mean absolute one-step change in the history (Hyndman and Koehler 2006). The oracle uses its median for MAE and its mean for RMSE.*

![Figure 2](../figures/fig2_accuracy.png)

*Figure 2. MAE (top) and RMSE (bottom) of each method relative to the last value (horizontal line), by aggregation, with 95% Monte Carlo intervals across datasets.*

### 5.3 Prediction intervals

Table 4 and Figure 3 give the coverage, width and interval score of each method's intervals. **Weekly counts.** The application's ARIMA intervals were close to nominal: they covered the count with probability {{cov80_W_auto}}% at the 80% level and {{cov95_W_auto}}% at the 95% level. The last value's intervals over-covered ({{cov80_W_naive}}% and {{cov95_W_naive}}%) because they widen with the square root of the horizon as for a random walk, while these counts revert to a slowly moving mean; they were {{w95_W_naive}} mentions wide at 95% against {{w95_W_auto}} for ARIMA, and their interval score was worse. The Poisson intervals around the mean of the last four covered {{cov80_W_mean4}}% and {{cov95_W_mean4}}%. Even the oracle's interval covered {{cov80_W_oracle}}% at the 80% level: an interval between integer quantiles of a discrete distribution must cover at least the nominal probability, and usually more, while the application's continuous bounds can come closer to the nominal level.

**Daily counts.** An interval for a count that can only be 0 or 1 either covers both values, and is then uninformative, or covers one of them. ARIMA's 95% intervals covered {{cov95_D_auto}}% and its 80% intervals {{cov80_D_auto}}%; the last value's 95% intervals were {{w95_D_naive}} mentions wide on average, wider than the range of the data. The oracle's 95% interval covers both values almost always ({{cov95_D_oracle}}%), which shows that for daily topic counts an interval says little that the mean does not.

**Monthly counts.** The automatic procedure's intervals, which at this aggregation were mostly the last value's random-walk intervals (it chose the last value at {{choose_naive_ME}}% of origins), were wide rather than wrong: they covered {{cov80_ME_auto}}% at 80% and {{cov95_ME_auto}}% at 95%, with a 95% interval {{w95_ME_auto}} mentions wide against {{w95_ME_oracle}} for the oracle. The Poisson interval around the four-month mean was narrower ({{w95_ME_mean4}} mentions) but covered only {{cov80_ME_mean4}}% and {{cov95_ME_mean4}}%. It allows for the noise of the count but not for the error of the forecast mean, and with monthly counts that error is the larger part. For weekly counts the same interval was wide enough, because a Poisson-binomial count varies less than a Poisson count with the same mean, and that slack absorbed the smaller error of the four-week mean.

{{table_intervals_md}}

*Table 4. Prediction intervals: coverage probability (%), mean width and mean interval score at the 80% and 95% levels, by aggregation and method. Lower interval scores are better.*

![Figure 3](../figures/fig3_coverage.png)

*Figure 3. Probability that each method's 80% (circles) and 95% (diamonds) intervals cover the count; dashed lines mark the nominal levels. Numbers on the right give the mean width of the 95% interval in mentions.*

### 5.4 Horizon and model choice

For daily and weekly counts, every practical method's errors were larger at longer horizons (Figure 4); weekly errors rose over the first five or six weeks and then levelled off. For weekly counts the automatic method's RMSE rose from {{rmse_h1_W_auto}} one week ahead to {{rmse_hH_W_auto}} eight weeks ahead, against {{rmse_h1_W_oracle}} and {{rmse_hH_W_oracle}} for the oracle; its 95% coverage moved from {{cov95_h1_W_auto}}% to {{cov95_hH_W_auto}}%. Monthly errors were lower three months ahead than one month ahead ({{rmse_hH_ME_auto}} against {{rmse_h1_ME_auto}} for the automatic method), because the longer horizons drop the last origins of a short series and so average over different months.

The automatic procedure chose the last value at {{choose_naive_D}}% of daily origins and {{choose_naive_W}}% of weekly origins; its most frequent choice for daily counts was {{choose_top_D}} ({{choose_top_share_D}}% of origins), while for weekly counts ARIMA(0,0,1), (1,0,1) and (0,1,1) were chosen about equally often ({{choose_W_001}}%, {{choose_W_101}}% and {{choose_W_011}}%). Table 5 gives the full distribution.

A model without differencing, ARIMA(1,0,0), (0,0,1) or (1,0,1), was chosen at {{choose_stationary_W}}% of weekly origins. These models forecast a return towards the average of the fitting window, so they lag a trend. Over all weekly forecasts the automatic method's mean error was {{bias_all_W_auto}}% of the true expected count, against {{bias_all_W_naive}}% for the last value, but the average hides errors of opposite sign. Forecasts were too low for the rising topics “climate” ({{tbias_W_auto_climate}}%) and “traffic” ({{tbias_W_auto_traffic}}%), and too high for “health” ({{tbias_W_auto_health}}%) and “parks” ({{tbias_W_auto_parks}}%), whose rate falls as the other topics rise; the last value's errors for the same topics were {{tbias_W_naive_climate}}%, {{tbias_W_naive_traffic}}%, {{tbias_W_naive_health}}% and {{tbias_W_naive_parks}}%. The 95% interval of the automatic method covered {{tcov95_W_auto_climate}}% of “climate” counts. For these topics the automatic forecasts were still more accurate than the last value, because they varied less from week to week, but the bias is the price of that stability; for “climate” the mean of the last four weeks was more accurate still (relative MAE {{trelmae_W_mean4_climate}} against {{trelmae_W_auto_climate}}).

![Figure 4](../figures/fig4_horizon.png)

*Figure 4. Weekly counts: RMSE (left) and 95% interval coverage (right) by forecast horizon.*

{{table_choices_md}}

*Table 5. Model chosen by the automatic procedure, percentage of origins.*

### 5.5 Data that end part-way through a period

The last value's bias in this experiment can also be computed exactly, because its expectation is the true expected count of the last period in the data. Figure 5 marks that exact value. The simulated bias agreed with it to within {{pexact_maxdiff}} percentage points, at most {{pexact_maxz}} standard errors; the points share their datasets, so their deviations from the exact values are correlated.

With complete weeks, the forecasts for the next week were close to unbiased (automatic {{pbias_W_auto_0}}%, last value {{pbias_W_naive_0}}%). With complete months they were already low (automatic {{pbias_ME_auto_0}}%, last value {{pbias_ME_naive_0}}%, exact {{pexact_ME_naive_0}}%), because most of the months forecast have higher expected counts than the month before them, two of them because they contain an outage burst. When the data run into a new month, the forecast is for the month after that partial month, so each point in Figure 5 refers to its own target months; the black dashes give the exact level to read each point against.

With one day of the following week in the data, the application treated that day's count as a week's. A day holds about a seventh of a week's mentions, so the last value's bias was {{pbias_W_naive_1}}% (exact {{pexact_W_naive_1}}%). The automatic forecast, whose models give the last count less weight than the last value does, had a bias of {{pbias_W_auto_1}}%. The bias shrank as more of the week was observed: with six days it was {{pbias_W_naive_6}}% for the last value and {{pbias_W_auto_6}}% for the automatic forecast. For monthly data cut seven days into a month, the bias was {{pbias_ME_auto_7}}% for the automatic method and {{pbias_ME_naive_7}}% for the last value. After one extra day, the automatic method's 95% interval covered the next week's count with probability {{pcov_W_auto_1}}%, against {{pcov_W_auto_0}}% with complete data. The largest standard error in this experiment is {{pbias_se_max}} percentage points.

![Figure 5](../figures/fig5_partial.png)

*Figure 5. Bias of the forecast for the first complete period after the data end, as a percentage of its true expected count, when the data include 0 to 6 days of a new week (left) or 0 to 21 days of a new month (right). Bars are 95% Monte Carlo intervals across {{partial_seeds}} datasets; black dashes mark the exact expected bias of the last value.*

### 5.6 How much a 12-period comparison tells

On the bundled sample, the explorer reports that the four-week mean had an MAE of {{s42_traffic_mean4}} mentions for "traffic" over the last 12 weeks against {{s42_traffic_last}} for the last value. Across {{explorer_cases}} dataset-topic pairs (1,000 datasets, six topics), the realised 12-week comparison agreed with the expected comparison over the same 12 weeks in {{explorer_agree_W}}% of cases (ties: {{explorer_ties_W}}%); for 12 months the agreement was {{explorer_agree_ME}}%. Over all weekly origins, the four-week mean's one-step MAE was {{h1_mae_mean4_W}} against {{h1_mae_naive_W}} for the last value, so the four-week mean is usually better, but a 12-week window often cannot show it.

## 6. Discussion

The application's automatic ARIMA procedure did what it claims for weekly counts: it was more accurate than both simple methods, and its intervals were close to their nominal coverage. Separating tuning windows from a final test, as the application does, is the design the forecasting literature recommends, and with two years of weekly data it chose sensible models.

Four results qualify that. First, the choice of error measure decides the ranking for small counts. For daily counts the last value had the lower MAE and ARIMA the lower RMSE; both statements are true and the oracle explains why. The dashboard reports MAE, RMSE and sMAPE side by side; sMAPE is undefined or maximal whenever a count is zero (Goodwin and Lawton 1999), and MAE favours integer forecasts. RMSE and the interval score are the better guides for these data. Second, the application's random-walk interval for the last value is too wide for counts that revert to a slowly moving mean, so a comparison of the two methods' intervals, as in Table 4, favours ARIMA for a reason unrelated to the point forecast. Third, the partial final period is a practical hazard that no measure on complete data reveals: a user who exports data on a Tuesday and forecasts by week gets a forecast that is badly biased low. Fourth, the procedure's preference for stationary models trades bias for stability: weekly forecasts for rising topics ran low and for falling ones high, and the 95% interval for the rising topic “climate” covered {{tcov95_W_auto_climate}}% of counts. Differenced forecasts such as the last value follow a trend without this bias but vary more from week to week; for these data the stability was worth more.

## 7. Limitations

* **Synthetic data.** The generator draws each day independently from a fixed function of the date. Real topic counts are autocorrelated beyond their trend, overdispersed, correlated across topics, and subject to changes that no history predicts. The ranking of methods may differ on such data; the scripts can be pointed at a real dataset, but its truth would be unknown.
* **One generator and one application.** The six patterns span smooth trends, cycles, bursts and slowly changing background rates, but they are one design. The results describe TextPulse's procedure (its candidate models, its 365-period fitting window and its selection rule), not ARIMA in general.
* **Short monthly series.** Two years give 23 complete months, and the application tunes a model only when the history has at least 20 periods, so most monthly origins used the last value. Longer monthly histories might behave more like the weekly ones; this study does not test that.
* **Interval for the four-period mean.** The Poisson interval is my addition for comparison, not part of the explorer.
* **Equal weights.** The summaries weight every topic, origin and horizon equally; a user who cares about one topic or horizon should read the topic and horizon results in the repository.

## 8. Recommendations

For users of TextPulse and similar tools:

1. Forecast from complete periods only. Drop the current, unfinished week or month before aggregating, or forecast by day.
2. Judge forecasts of small counts by RMSE and the interval score rather than MAE or sMAPE, and look at the intervals as well as the point forecast.
3. Do not read much into a ranking from a dozen periods. Use the longest backtest the data allow, with many origins.
4. Prefer weekly aggregation for two years of data: a single topic's daily count is mostly 0 or 1, so its point forecasts and intervals say little, and 23 complete months are too few to tune a model.
5. For a topic with a clear trend, compare the automatic forecast with the last value: the stationary models the procedure usually picks pull the forecast back towards the historical average.

For the application, the results suggest two changes: drop an incomplete final period before forecasting, or warn when the data end part-way through one, and report the interval score of the final test alongside its point errors. A third change, the fallback when the selected model cannot be refitted (Section 4.2), is already in version 2.2.0: without it, the automatic forecast failed outright on some series.

## 9. Conclusion

On synthetic topic counts with known truth, TextPulse's automatic ARIMA forecasts were more accurate than simple benchmarks for weekly data and their prediction intervals were close to nominal. For daily counts the verdict depends on the error measure, and for two years of monthly counts there is too little history to choose a model. The automatic models lag trends, so forecasts for rising topics run low. An unfinished final week biases forecasts strongly, and a 12-week comparison of two methods matched the expected verdict in only {{explorer_agree_W}}% of cases. These are properties a user cannot see in a single backtest on real data, and they are cheap to avoid once known.

## Data and code availability

The code, the synthetic data generator, the saved results and the scripts that produce every number, table and figure are at {{repo_url}}. The code is under the MIT licence; the paper, figures, synthetic data and saved results are under CC BY 4.0. `python experiments/run_study.py` reruns experiments 1 and 2 from their seeds, `python experiments/run_explorer_check.py` reruns experiment 3, and `python experiments/summarize.py`, `make_figures.py`, `build_paper.py` and `build_site.py` rebuild the tables, figures, paper and website. The dashboard runs at https://textpulse-forecast-lab.streamlit.app/ and the explorer at {{base_url}}#explorer.

**Use of AI tools.** An AI assistant helped draft the code, figures and text. Every number in the paper is computed by the scripts in the repository from the saved results.

## References

Bergmeir, C., Hyndman, R. J., and Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis*, 120, 70–83. https://doi.org/10.1016/j.csda.2017.11.003

Blei, D. M., and Lafferty, J. D. (2006). Dynamic topic models. In *Proceedings of the 23rd International Conference on Machine Learning*, 113–120. https://doi.org/10.1145/1143844.1143859

Box, G. E. P., Jenkins, G. M., and Reinsel, G. C. (2008). *Time Series Analysis: Forecasting and Control* (4th ed.). Wiley. https://doi.org/10.1002/9781118619193

Chatfield, C. (1993). Calculating interval forecasts. *Journal of Business & Economic Statistics*, 11(2), 121–135. https://doi.org/10.1080/07350015.1993.10509938

Choi, H., and Varian, H. (2012). Predicting the present with Google Trends. *Economic Record*, 88(s1), 2–9. https://doi.org/10.1111/j.1475-4932.2012.00809.x

Croston, J. D. (1972). Forecasting and stock control for intermittent demands. *Operational Research Quarterly*, 23(3), 289–303. https://doi.org/10.1057/jors.1972.50

Czado, C., Gneiting, T., and Held, L. (2009). Predictive model assessment for count data. *Biometrics*, 65(4), 1254–1261. https://doi.org/10.1111/j.1541-0420.2009.01191.x

Davis, R. A., Fokianos, K., Holan, S. H., Joe, H., Livsey, J., Lund, R., Pipiras, V., and Ravishanker, N. (2021). Count time series: a methodological review. *Journal of the American Statistical Association*, 116(535), 1533–1547. https://doi.org/10.1080/01621459.2021.1904957

Ginsberg, J., Mohebbi, M. H., Patel, R. S., Brammer, L., Smolinski, M. S., and Brilliant, L. (2009). Detecting influenza epidemics using search engine query data. *Nature*, 457(7232), 1012–1014. https://doi.org/10.1038/nature07634

Gneiting, T., Balabdaoui, F., and Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society, Series B*, 69(2), 243–268. https://doi.org/10.1111/j.1467-9868.2007.00587.x

Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. https://doi.org/10.1198/016214506000001437

Goodwin, P., and Lawton, R. (1999). On the asymmetry of the symmetric MAPE. *International Journal of Forecasting*, 15(4), 405–408. https://doi.org/10.1016/S0169-2070(99)00007-2

Hewamalage, H., Ackermann, K., and Bergmeir, C. (2023). Forecast evaluation for data scientists: common pitfalls and best practices. *Data Mining and Knowledge Discovery*, 37(2), 788–832. https://doi.org/10.1007/s10618-022-00894-5

Hong, Y. (2013). On computing the distribution function for the Poisson binomial distribution. *Computational Statistics & Data Analysis*, 59, 41–51. https://doi.org/10.1016/j.csda.2012.10.006

Hyndman, R. J., and Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. *Journal of Statistical Software*, 27(3), 1–22. https://doi.org/10.18637/jss.v027.i03

Hyndman, R. J., and Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Kleinberg, J. (2003). Bursty and hierarchical structure in streams. *Data Mining and Knowledge Discovery*, 7(4), 373–397. https://doi.org/10.1023/A:1024940629314

Kolassa, S. (2016). Evaluating predictive count data distributions in retail sales forecasting. *International Journal of Forecasting*, 32(3), 788–803. https://doi.org/10.1016/j.ijforecast.2015.12.004

Kolassa, S. (2020). Why the “best” point forecast depends on the error or accuracy measure. *International Journal of Forecasting*, 36(1), 208–211. https://doi.org/10.1016/j.ijforecast.2019.02.017

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: concerns and ways forward. *PLOS ONE*, 13(3), e0194889. https://doi.org/10.1371/journal.pone.0194889

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting*, 36(1), 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). M5 accuracy competition: results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I., and Winkler, R. L. (2022). The M5 uncertainty competition: results, findings and conclusions. *International Journal of Forecasting*, 38(4), 1365–1385. https://doi.org/10.1016/j.ijforecast.2021.10.009

Petropoulos, F., et al. (2022). Forecasting: theory and practice. *International Journal of Forecasting*, 38(3), 705–871. https://doi.org/10.1016/j.ijforecast.2021.11.001

Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137. https://doi.org/10.1108/eb046814

Seabold, S., and Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference*, 92–96. https://doi.org/10.25080/Majora-92bf1922-011

Syntetos, A. A., and Boylan, J. E. (2005). The accuracy of intermittent demand estimates. *International Journal of Forecasting*, 21(2), 303–314. https://doi.org/10.1016/j.ijforecast.2004.10.001

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0

Taylor, S. J., and Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37–45. https://doi.org/10.1080/00031305.2017.1380080

Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *Journal of the American Statistical Association*, 67(337), 187–191. https://doi.org/10.1080/01621459.1972.10481224
