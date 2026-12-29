"""Backtest forecasts the way they would have been made at the time.

python -m bank_forecaster.backtest    writes results/*.csv and results/plots/*.png

Expanding window: the first forecast sees 20 quarters, the next sees 21, and so on.
A model never sees a quarter later than the one it forecasts from.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from bank_forecaster.db import get_engine
from bank_forecaster.fdic import available_on
from bank_forecaster.plots import plot_forecasts

START = "2002-01-01"  # see docs/jump_review.md
MIN_TRAIN = 20  # five years, so that 2008-09 is inside the test period
HORIZONS = (1, 4)
RESULTS = Path("results")

# A model takes the history so far and a horizon, and returns one number.
Model = Callable[[pd.Series, int], float]


def seasonal_naive(train: pd.Series, horizon: int) -> float:
    """Forecast = the same quarter one year before the target. Works for horizons 1 to 4."""
    return train.iloc[horizon - 5]


def backtest(series: pd.Series, model: Model, horizon: int) -> pd.DataFrame:
    """Forecast every possible quarter of one series. The index holds quarterly periods."""
    expected = pd.period_range(series.index[0], series.index[-1], freq="Q")
    if not series.index.equals(expected) or series.isna().any():
        raise ValueError("The series must have every quarter, in order, with no missing values")

    rows = []
    for train_size in range(MIN_TRAIN, len(series) - horizon + 1):
        train = series.iloc[:train_size]
        target = train_size + horizon - 1
        rows.append(
            {
                "origin": train.index[-1],
                "quarter": series.index[target],
                "forecast": model(train, horizon),
                "actual": series.iloc[target],
                # MASE scale: average seasonal naive error inside the training data only.
                "scale": train.diff(4).abs().mean(),
            }
        )
    return pd.DataFrame(rows)


def score(forecasts: pd.DataFrame) -> pd.Series:
    error = forecasts["actual"] - forecasts["forecast"]
    return pd.Series(
        {
            "n": len(error),
            "mae": error.abs().mean(),
            "rmse": (error**2).mean() ** 0.5,
            "mase": (error.abs() / forecasts["scale"]).mean(),
        }
    )


def load_targets() -> pd.DataFrame:
    """Revenue and expense in millions of dollars, one row per bank and quarter."""
    df = pd.read_sql(
        "SELECT b.name AS bank, quarter_end, revenue / 1000.0 AS revenue, "
        "expense / 1000.0 AS expense FROM bank_financials JOIN banks b USING (cert) "
        f"WHERE quarter_end >= '{START}' ORDER BY bank, quarter_end",
        get_engine(),
    )
    df["quarter"] = pd.PeriodIndex(pd.to_datetime(df["quarter_end"]), freq="Q")
    return df


def run(targets: pd.DataFrame, models: dict[str, Model]) -> pd.DataFrame:
    """Every model, bank, target and horizon, all on the same windows."""
    results = []
    for bank, data in targets.groupby("bank"):
        for target in ("revenue", "expense"):
            series = data.set_index("quarter")[target]
            for horizon in HORIZONS:
                for name, model in models.items():
                    result = backtest(series, model, horizon)
                    labels = {"model": name, "bank": bank, "target": target, "horizon": horizon}
                    results.append(result.assign(**labels))
    df = pd.concat(results, ignore_index=True)
    df["forecast_date"] = available_on(pd.PeriodIndex(df["origin"]))
    keys = ["model", "bank", "target", "horizon", "origin", "forecast_date", "quarter"]
    return df[keys + ["forecast", "actual", "scale"]]


def main() -> None:
    forecasts = run(load_targets(), {"seasonal_naive": seasonal_naive})
    groups = forecasts.groupby(["model", "bank", "target", "horizon"])
    metrics = groups[["forecast", "actual", "scale"]].apply(score).reset_index()
    metrics["n"] = metrics["n"].astype(int)

    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(RESULTS / "forecasts.csv", index=False, float_format="%.3f")
    metrics.to_csv(RESULTS / "metrics.csv", index=False, float_format="%.3f")
    for (model, target, horizon), data in forecasts.groupby(["model", "target", "horizon"]):
        plot_forecasts(data, RESULTS / "plots" / f"{model}_{target}_h{horizon}.png")

    print("MAE and RMSE are in millions of dollars\n")
    print(metrics.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
