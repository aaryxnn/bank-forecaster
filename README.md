# bank-forecaster

Forecasts quarterly revenue and expenses for 10 large US banks.

**Main results**

- One quarter ahead, every model improves on the seasonal naive baseline, but only gradient
  boosting edges past simply repeating the last quarter.
- Four quarters ahead, no model beats the baseline at more than half the banks.
- 90% prediction intervals contain the real value 89% to 93% of the time overall, but as little
  as 65% in 2008-09.

- A Monte Carlo simulator in Rust, an AI agent that writes the variance report, and an AWS job
  that reruns the forecasts each quarter are built on top.

- Revenue = net interest income + noninterest income
- Expense = noninterest expense

## Set up

You need Python 3.11+, Docker and [Rust](https://rustup.rs).

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install ./rust -e ".[dev]"
```

Copy `.env.example` to `.env` and choose a password. No API keys are needed, except for the agent. Then:

```
docker compose up -d --wait
python -m bank_forecaster.load      # downloads and stores everything
python -m bank_forecaster.quality   # prints the data-quality report
python -m bank_forecaster.backtest  # every model and plot, about 6 minutes on 14 cores
python -m bank_forecaster.breaks    # structural-break tests
python -m bank_forecaster.intervals # 90% intervals, about 7 minutes on 14 cores
python -m bank_forecaster.scenarios # Monte Carlo scenarios, a few seconds
pytest                              # needs the database running
```

Loading is safe to repeat: existing rows are updated, not duplicated.

## Data

| Data | Source |
|---|---|
| Bank financials and mergers | [FDIC BankFind Suite API](https://api.fdic.gov/banks/docs/) |
| Fed funds rate, 10Y-2Y Treasury spread | [Federal Reserve Board H.15](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15) |
| Corporate credit spread (GZ spread) | [Federal Reserve Board](https://www.federalreserve.gov/econres/notes/feds-notes/updating-the-recession-risk-and-the-excess-bond-premium-20161006.html) |
| Real GDP growth, unemployment, CPI inflation | [Philadelphia Fed Real-Time Data Set](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history) |

FRED is not used because its [terms](https://fred.stlouisfed.org/legal/) prohibit machine
learning use and storing its content in a database.

Banks: JPMorgan Chase, Bank of America, Citibank, Wells Fargo, U.S. Bank, PNC, Truist,
TD Bank, Fifth Third and Huntington. These are the 10 largest by assets at 2026 Q3 after
leaving out Goldman Sachs, Morgan Stanley, State Street and BNY (different business models)
and Capital One (a 2022 internal merger makes its quarterly figures unreliable).

### Tables

- `banks`: FDIC certificate number and name.
- `bank_financials`: one row per bank and quarter, in thousands of dollars.
- `macro_series`: one row per series, quarter and publication date.

### Year-to-date figures

FDIC income fields are year-to-date. Subtracting the previous quarter gives a single quarter,
but this can fail when a bank absorbs another, because the new total may include the absorbed
bank's earlier quarters. For example, Bank of America's 2014 Q4 revenue is $27.1bn by
subtraction, against $16.2bn from FDIC's own single-quarter fields; the quarters either side
were $15.0bn and $16.7bn.

The project therefore stores both. FDIC's single-quarter value is the forecast target, and
`ytd_mismatch` marks every quarter where the two differ by more than $10,000.

### Flags

`merged_banks`, `large_jump` (assets, revenue or expense moved more than 25% in a quarter) and
`ytd_mismatch` mark unusual quarters. Nothing is smoothed or deleted. The 56 large jumps with no
merger on record are explained, or marked as guesses, in [docs/jump_review.md](docs/jump_review.md).

### Avoiding data leakage

Every row has an `available_on` date, and a forecast may only use rows available by its date.

- A quarter's bank figures are treated as public two month-ends after it closes. This is an
  assumption: FDIC does not provide the original publication dates.
- GDP, unemployment and CPI are stored as they were published at the time, so later revisions
  cannot leak into earlier forecasts.
- If a figure was late, the last published one is used. This affects GDP for 2025 Q3 and Q4.

## Baseline and backtest

The baseline is **seasonal naive**: the forecast for a quarter is the value from the same quarter
one year earlier.

- **Expanding window:** the first forecast is made from 20 quarters (2002 Q1 to 2006 Q4), the next
  from 21, and so on. There are no random splits.
- **Forecast date:** a forecast from quarter Q is made two month-ends after Q closes, when Q's
  figures are assumed public. The 1-quarter forecast is therefore made about a month before its
  target quarter ends.
- **MASE:** each error is divided by the average seasonal naive error inside that forecast's own
  training data, then averaged. Above 1 means errors were larger than in the training period.

### Baseline results

MAE and RMSE are in millions of dollars. There are 79 one-quarter forecasts (2007 Q1 to 2026 Q3)
and 76 four-quarter forecasts (2007 Q4 to 2026 Q3) per row, using FDIC data downloaded on
2026-12-28. Later downloads can differ slightly because banks amend filings.

| Bank | Target | MAE, 1Q | RMSE, 1Q | MASE, 1Q | MAE, 4Q | RMSE, 4Q | MASE, 4Q |
|---|---|--:|--:|--:|--:|--:|--:|
| Bank of America | expense | 655 | 828 | 1.00 | 664 | 839 | 1.03 |
| Bank of America | revenue | 1,736 | 2,254 | 1.12 | 1,755 | 2,281 | 1.15 |
| Citibank | expense | 910 | 1,453 | 0.82 | 909 | 1,468 | 0.82 |
| Citibank | revenue | 1,175 | 1,520 | 0.90 | 1,157 | 1,511 | 0.89 |
| Fifth Third | expense | 102 | 197 | 1.34 | 102 | 200 | 1.39 |
| Fifth Third | revenue | 259 | 422 | 1.36 | 265 | 430 | 1.48 |
| Huntington | expense | 157 | 441 | 1.45 | 161 | 449 | 1.50 |
| Huntington | revenue | 132 | 210 | 1.71 | 134 | 213 | 1.84 |
| JPMorgan Chase | expense | 1,342 | 1,733 | 1.06 | 1,362 | 1,755 | 1.08 |
| JPMorgan Chase | revenue | 2,276 | 3,038 | 1.17 | 2,294 | 3,071 | 1.21 |
| PNC | expense | 208 | 345 | 1.41 | 213 | 351 | 1.67 |
| PNC | revenue | 345 | 575 | 1.60 | 355 | 586 | 2.03 |
| TD Bank | expense | 188 | 413 | 1.75 | 194 | 421 | 2.03 |
| TD Bank | revenue | 211 | 339 | 1.60 | 218 | 346 | 1.87 |
| Truist | expense | 391 | 1,170 | 2.38 | 401 | 1,193 | 2.69 |
| Truist | revenue | 345 | 610 | 1.85 | 343 | 618 | 2.01 |
| U.S. Bank | expense | 213 | 320 | 1.30 | 219 | 326 | 1.38 |
| U.S. Bank | revenue | 259 | 333 | 1.43 | 267 | 340 | 1.56 |
| Wells Fargo | expense | 796 | 1,204 | 1.06 | 809 | 1,224 | 1.15 |
| Wells Fargo | revenue | 1,294 | 1,942 | 0.98 | 1,317 | 1,974 | 1.07 |

Every forecast is in [results/forecasts.csv](results/forecasts.csv), and the plots are in
[results/plots](results/plots).

![Expense forecasts one quarter ahead](results/plots/seasonal_naive_expense_h1.png)

How to read these:

- **The two horizons give the same forecast for the same quarter**, because both use the value from
  a year before. Their scores differ only because the 4-quarter test starts three quarters later
  and its MASE uses an earlier training window.
- **One-off quarters count twice:** once when they happen and again a year later, when the baseline
  repeats them. Two such quarters make up 87% of Truist's squared expense error.
- **The baseline lags growth and mergers.** The actual value was above the 1-quarter forecast 70%
  of the time.

## Models

Each model is a function that takes the history so far and a horizon and returns one number.
Boosting is the exception, because it learns from all banks at once. All models are scored on
exactly the same windows, and all work on logs, so changes are percentage changes.

| Model | What it does |
|---|---|
| ARIMA | Fits three standard forms to quarterly growth and keeps the one with the lowest AICc |
| ARIMA + economic data | Adds the two economic series that best tracked that bank's past growth |
| Regime switching | Growth moves between two hidden states with different averages and volatility |
| Gradient boosting | One model for all 10 banks, using recent levels and all six economic series |
| Last value | Repeats the latest quarter. A second benchmark, explained below |

Scaling, series selection, model choice and tuning are redone inside every training window.
Tests scramble everything after the forecast date and check that forecasts do not change.

### Comparison

MASE is the median across banks. "Beats" counts the banks where a model's MAE is lower.

| Target, horizon | Model | MASE | Beats baseline | Beats last value |
|---|---|--:|--:|--:|
| Revenue, 1Q | Seasonal naive (baseline) | 1.40 | - | 1 of 10 |
| Revenue, 1Q | Last value | 0.85 | 9 of 10 | - |
| Revenue, 1Q | ARIMA | 0.90 | 9 of 10 | 4 of 10 |
| Revenue, 1Q | ARIMA + economic data | 1.02 | 8 of 10 | 1 of 10 |
| Revenue, 1Q | Regime switching | 0.85 | 10 of 10 | 4 of 10 |
| Revenue, 1Q | Gradient boosting | 0.84 | 10 of 10 | 5 of 10 |
| Revenue, 4Q | Seasonal naive (baseline) | 1.52 | - | same forecast |
| Revenue, 4Q | Last value | 1.52 | same forecast | - |
| Revenue, 4Q | ARIMA | 1.58 | 4 of 10 | 4 of 10 |
| Revenue, 4Q | ARIMA + economic data | 1.68 | 0 of 10 | 0 of 10 |
| Revenue, 4Q | Regime switching | 1.51 | 3 of 10 | 3 of 10 |
| Revenue, 4Q | Gradient boosting | 1.47 | 4 of 10 | 4 of 10 |
| Expense, 1Q | Seasonal naive (baseline) | 1.32 | - | 0 of 10 |
| Expense, 1Q | Last value | 0.91 | 10 of 10 | - |
| Expense, 1Q | ARIMA | 0.95 | 10 of 10 | 2 of 10 |
| Expense, 1Q | ARIMA + economic data | 1.17 | 7 of 10 | 0 of 10 |
| Expense, 1Q | Regime switching | 0.98 | 10 of 10 | 4 of 10 |
| Expense, 1Q | Gradient boosting | 0.86 | 10 of 10 | 8 of 10 |
| Expense, 4Q | Seasonal naive (baseline) | 1.38 | - | same forecast |
| Expense, 4Q | Last value | 1.38 | same forecast | - |
| Expense, 4Q | ARIMA | 1.54 | 2 of 10 | 2 of 10 |
| Expense, 4Q | ARIMA + economic data | 1.74 | 0 of 10 | 0 of 10 |
| Expense, 4Q | Regime switching | 1.53 | 3 of 10 | 3 of 10 |
| Expense, 4Q | Gradient boosting | 1.48 | 5 of 10 | 5 of 10 |

- **One quarter ahead, every model has a lower median MASE than the baseline.** Most of that is
  fresher data: the baseline uses a figure from a year before the target, the models see the
  latest quarter.
- **Simply repeating the last value is hard to beat.** Only boosting has a lower median MAE than
  it, by 4% for revenue and 8% for expense. That is too small and uneven to call a clear win.
- **Four quarters ahead, no model beats the baseline at more than half the banks.** At that
  horizon the baseline is the latest quarter. Boosting and regime switching have a slightly
  lower median MASE for revenue, but a higher MAE at most banks.
- **Economic data made ARIMA worse** in all four cases. A likely reason is that two extra
  coefficients are a lot to estimate from as few as 20 quarters.
- **No model saw 2008-09 or 2020 coming**, and none predicts mergers or one-off charges.

Results per bank are in [results/metrics.csv](results/metrics.csv).

### What drives the boosting model

![Average absolute SHAP values](results/plots/shap_importance.png)

The latest quarter relative to the bank's recent level matters most in all four models. Economic
data matters more four quarters ahead than one. SHAP describes what the model uses, not what
causes revenue or expenses to change.

### Structural breaks

[results/structural_breaks.csv](results/structural_breaks.csv) tests whether average growth
changed at 2008 Q4, at 2020 Q1, or at an unknown date. After correcting for testing 20 series,
one of 60 tests is significant: Wells Fargo's expense growth slowed from 2020 Q1. One-off quarters
make growth noisy, so these tests can easily miss real breaks. They use the whole history, so
they only describe the data and never feed a forecast.

## Prediction intervals

Each 90% interval should contain the real value 90% of the time. Three methods put an interval
around an ARIMA forecast, on the same windows as the models above:

| Method | How it sets the width |
|---|---|
| Normal | ARIMA's own interval, which assumes normally distributed errors |
| EnbPI | MAPIE method. Uses past errors on quarters that were held out of the fit |
| ACI | MAPIE method. Like EnbPI, but each miss widens the next intervals and each hit narrows them |

`ARIMARegressor` gives statsmodels' ARIMA the `fit(X, y)` and `predict(X)` form MAPIE needs. MAPIE
fits on random subsets of rows, but ARIMA needs its data in order. The wrapper solves this by
blanking the held-out quarters when it estimates parameters, then forecasting from the real
history up to the forecast date. It uses one fixed form, ARIMA(0,1,1) with a trend.

### Coverage and width

Width is a percentage of the forecast, averaged over all intervals.

| Target, horizon | Period | Intervals | Coverage: Normal | EnbPI | ACI | Width: Normal | EnbPI | ACI |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Revenue, 1Q | All | 790 | 93% | 92% | 92% | 42% | 40% | 41% |
| Revenue, 1Q | 2008-09 | 80 | 74% | 82% | 84% | 47% | 65% | 74% |
| Revenue, 1Q | 2020 | 40 | 92% | 95% | 82% | 39% | 31% | 29% |
| Revenue, 4Q | All | 760 | 89% | 89% | 89% | 58% | 60% | 57% |
| Revenue, 4Q | 2008-09 | 80 | 65% | 70% | 74% | 55% | 69% | 77% |
| Revenue, 4Q | 2020 | 40 | 85% | 80% | 75% | 55% | 55% | 43% |
| Expense, 1Q | All | 790 | 93% | 92% | 92% | 49% | 43% | 43% |
| Expense, 1Q | 2008-09 | 80 | 82% | 86% | 89% | 52% | 58% | 69% |
| Expense, 1Q | 2020 | 40 | 92% | 92% | 92% | 46% | 34% | 31% |
| Expense, 4Q | All | 760 | 90% | 90% | 90% | 61% | 62% | 59% |
| Expense, 4Q | 2008-09 | 80 | 78% | 88% | 89% | 56% | 79% | 81% |
| Expense, 4Q | 2020 | 40 | 90% | 90% | 90% | 58% | 57% | 47% |

![90% intervals for revenue one quarter ahead](results/plots/interval_aci_revenue_h1.png)

- **Overall, all three methods come close to 90%.** The conformal methods do not clearly beat
  ARIMA's simple interval, which is about as wide.
- **In 2008-09, coverage fell when it mattered most.** For revenue four quarters ahead it was
  65% to 74%. The conformal methods covered more than the normal interval, partly by being wider.
- **In 2020, ACI had the lowest coverage for revenue.** Calm years had narrowed its intervals.
- **The intervals are wide:** 40% to 62% of the forecast on average.
- **The crisis figures are rough.** 2020 has 40 intervals per row, and banks tend to miss together,
  so they hold less evidence than 40 independent results. Some misses are mergers, not the crisis.

Results per bank are in [results/coverage_by_bank.csv](results/coverage_by_bank.csv).

### Why standard conformal prediction does not fit this data

Standard conformal prediction guarantees 90% coverage if the data is **exchangeable**: shuffling
the order of the observations must not change their joint distribution. Past errors are then a
fair sample of the next error. That fails here for four reasons:

- **Order matters.** Each quarter depends on the one before, and errors four quarters ahead
  overlap in time.
- **The size of errors changes.** Errors from 2005 say little about errors in 2008.
- **The banks themselves change** through growth and mergers.
- **Only the past is available.** Calibration errors always come before the forecast, so they are
  never a random draw from the same period.

EnbPI and ACI are built for time series, but they do not restore that guarantee. EnbPI relies on
errors behaving similarly over time. ACI targets 90% on average over a long run, not in any given
year. The 2008-09 rows show the difference.

## Scenarios

`python -m bank_forecaster.scenarios` simulates each bank's next four quarters 100,000 times. The
simulator is written in Rust ([rust/src/lib.rs](rust/src/lib.rs)) and called from Python through
PyO3. Each path runs the ARIMA(0,1,1) model from the interval section forward. Every quarter, it
draws one past quarter's revenue and expense surprises together, so the two stay linked.

| Scenario | Revenue shock | Expense shock | Surprises drawn from |
|---|--:|--:|---|
| Baseline | 0% | 0% | the bank's own past |
| Crisis volatility | 0% | 0% | all banks in 2008-09 and 2020 |
| Revenue -10% | -10% | 0% | the bank's own past |
| Severe | -10% | +5% | all banks in 2008-09 and 2020 |

These are what-ifs, not forecasts: the shock sizes are assumptions. Results are in
[results/scenarios.csv](results/scenarios.csv).

- **Merger quarters are left out of the draws**, along with the quarter after each. Without this,
  2008-09 surprises average +6.6% for revenue, so a crisis would look like growth. The remaining
  surprises are centred on zero. FDIC's merger list is incomplete, so some mergers remain.
- **One quarter causes most simulated crisis losses.** Huntington's 2009 Q1 goodwill charge
  multiplied its expense by about nine, and crisis scenarios can apply a similar jump to any bank.
  Under crisis volatility, the chance that a bank's expense exceeds its revenue is 5% to 7% with
  that quarter in the draws and 0% to 3% without it.
- **Tests compare Rust with a separate NumPy version.** Percentiles agree within 1%.
- **Speed:** a million paths take 0.03s in Rust on 20 threads and 0.26s in NumPy, about 8 times
  faster. On one thread they are about equal, so the gain comes from using every core.
  `python tests/benchmark_simulator.py` measures it.

## Variance report agent

`python -m bank_forecaster.agent` explains the latest quarter's results against the forecasts
made one quarter earlier. It is a LangGraph graph that uses Claude:

```
variance table -> analyst <-> tools
                     |  ^
                     v  | numbers that do not match the data
                   check -> report
```

- **Code calculates every number.** Claude chooses which banks to look into, calls two tools (bank
  history and the Rust simulator) and writes the commentary.
- **The check step** compares every number in a bank's section with that bank's own data. A mismatch
  goes back to be fixed. After three failed drafts there is no report, only an error.
- **What the check misses:** it ignores signs and wording, so "rose 5%" would pass if the data says
  -5%. Read the report before relying on it.

It needs a Claude API account and each run costs money:

```
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m bank_forecaster.agent
```

The report is saved in `results/reports`. The tests use the real SDK with scripted replies, so they
need no key. **The agent has not yet been run against the live API.**

## AWS

[aws/template.yaml](aws/template.yaml) defines a Lambda function that runs four times a year. It
downloads the latest FDIC data, forecasts the next four quarters with 90% intervals, runs the
scenarios and saves both as CSV files in a private S3 bucket. It needs no database. It may only
write to that one bucket.

It runs ARIMA, not the full model comparison. To deploy it, install the
[SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html),
sign in to AWS and run:

```
sam build --template aws/template.yaml
sam deploy --guided --resolve-image-repos --capabilities CAPABILITY_IAM
```

At list prices this costs about $0.05 a month, almost all of it for storing the 0.46 GB image. Each
new deployment stores another image until the old one is deleted.

**It has not been deployed to AWS yet.** The container was tested on a PC under Lambda-like limits
(read-only disk, 2 GB of memory) with a stand-in for S3. It took 18 seconds, and its results matched
the PC's.

## Limitations

- FDIC data covers the insured bank, not the whole holding company. JPMorgan Chase Bank is not
  JPMorgan Chase & Co., so these figures will not match the group's earnings reports.
- FDIC serves only current figures. If a bank later corrected a filing, the corrected number
  appears here, which is a small leak that cannot be removed with this source.
- The GZ spread's whole history can be revised each month and no past versions are stored.
- FDIC's single-quarter values also look wrong in some merger quarters, such as Citibank
  2006 Q4 ($3.3bn revenue, between $10.5bn and $11.8bn).
- FDIC's merger history is incomplete. Washington Mutual's main bank, bought by JPMorgan in
  2008, is missing from it. `large_jump` helps catch such cases.
- Certificates can change identity. U.S. Bank's belonged to Firstar until 2001, so modelling
  starts in 2002 Q1 although data is loaded from 1984. The evidence is in
  [docs/jump_review.md](docs/jump_review.md).
- October 2025 CPI and unemployment do not exist in the source. That quarter is the average of
  the two months that do.
- The early windows are short. Boosting tunes on one year of data and starts with few examples.
- The regime model failed to find two stable regimes in 95 of 1,580 fits. It then uses average
  past growth instead.
- The first intervals are calibrated on only 16 to 19 past errors.
- ACI's step size (0.01) was chosen before seeing the results and was not tuned.
