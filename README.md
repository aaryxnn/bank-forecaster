# bank-forecaster

Forecasts quarterly revenue and expenses for 10 large US banks.

**Status:** the data layer, baseline and backtester are finished. The baseline is the only model
so far, and there are no uncertainty intervals yet.

- Revenue = net interest income + noninterest income
- Expense = noninterest expense

## Set up

You need Python 3.11+ and Docker.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and choose a password. No API keys are needed. Then:

```
docker compose up -d --wait
python -m bank_forecaster.load      # downloads and stores everything
python -m bank_forecaster.quality   # prints the data-quality report
python -m bank_forecaster.backtest  # writes the results and plots below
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

### Results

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
