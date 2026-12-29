"""Backtest forecasts the way they would have been made at the time.

python -m bank_forecaster.backtest    writes results/*.csv and results/plots/*.png

Expanding window: the first forecast sees 20 quarters, the next sees 21, and so on.
A model never sees a quarter later than the one it forecasts from.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from bank_forecaster.boosting import explain, forecast_windows
from bank_forecaster.db import get_engine
from bank_forecaster.fdic import available_on
from bank_forecaster.models import arima, arima_macro, last_value, markov, seasonal_naive
from bank_forecaster.plots import plot_forecasts, plot_shap

START = "2002-01-01"  # see docs/jump_review.md
MIN_TRAIN = 20  # five years, so that 2008-09 is inside the test period
HORIZONS = (1, 4)
RESULTS = Path("results")

# A model takes the history so far and a horizon, and returns one number.
Model = Callable[[pd.Series, int], float]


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
    result = pd.DataFrame(rows)
    # pandas skips blanks when averaging, which would quietly drop a model's hardest windows.
    if result["forecast"].isna().any():
        raise ValueError("The model returned no forecast for some windows")
    return result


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
    tasks = [
        (series.set_index("quarter")[target], name, bank, target, horizon)
        for bank, series in targets.groupby("bank")
        for target in ("revenue", "expense")
        for horizon in HORIZONS
        for name in models
    ]
    results = Parallel(n_jobs=-2)(  # all processor cores but one
        delayed(backtest)(series, models[name], horizon) for series, name, _, _, horizon in tasks
    )
    df = pd.concat(
        [
            result.assign(model=name, bank=bank, target=target, horizon=horizon)
            for result, (_, name, bank, target, horizon) in zip(results, tasks, strict=True)
        ],
        ignore_index=True,
    )
    df["forecast_date"] = available_on(pd.PeriodIndex(df["origin"]))
    keys = ["model", "bank", "target", "horizon", "origin", "forecast_date", "quarter"]
    return df[keys + ["forecast", "actual", "scale"]]


def load_macro() -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM macro_series", get_engine(), parse_dates=["quarter_end", "available_on"]
    )


def compare(metrics: pd.DataFrame) -> pd.DataFrame:
    """Each model against the baseline and against simply repeating the last value."""
    keys = ["bank", "target", "horizon"]
    df = metrics.copy()
    for name in ("seasonal_naive", "last_value"):
        reference = metrics[metrics["model"] == name].set_index(keys)["mae"].rename("reference")
        ratio = df["mae"] / df.join(reference, on=keys)["reference"]
        df[f"mae_vs_{name}"] = ratio
        df[f"beats_{name}"] = ratio < 1
    return (
        df.groupby(["target", "horizon", "model"])
        .agg(
            median_mase=("mase", "median"),
            mae_vs_seasonal_naive=("mae_vs_seasonal_naive", "median"),
            banks_beating_seasonal_naive=("beats_seasonal_naive", "sum"),
            mae_vs_last_value=("mae_vs_last_value", "median"),
            banks_beating_last_value=("beats_last_value", "sum"),
        )
        .reset_index()
    )


def main() -> None:
    targets, macro = load_targets(), load_macro()
    models = {
        "seasonal_naive": seasonal_naive,
        "last_value": last_value,
        "arima": arima,
        "arima_macro": partial(arima_macro, macro=macro),
        "markov": markov,
    }
    forecasts = run(targets, models)
    windows = forecasts[forecasts["model"] == "seasonal_naive"].assign(model="boosting")
    boosted = forecast_windows(targets, macro, windows)
    forecasts = pd.concat([forecasts, boosted], ignore_index=True)

    groups = forecasts.groupby(["model", "bank", "target", "horizon"])
    metrics = groups[["forecast", "actual", "scale"]].apply(score).reset_index()
    metrics["n"] = metrics["n"].astype(int)
    comparison = compare(metrics)
    importance = pd.DataFrame(
        {
            (target, horizon): explain(targets, macro, target, horizon)
            for target in ("revenue", "expense")
            for horizon in HORIZONS
        }
    )

    (RESULTS / "plots").mkdir(parents=True, exist_ok=True)
    options = {"index": False, "float_format": "%.3f"}
    forecasts.to_csv(RESULTS / "forecasts.csv", **options)
    metrics.to_csv(RESULTS / "metrics.csv", **options)
    comparison.to_csv(RESULTS / "comparison.csv", **options)
    importance.to_csv(RESULTS / "shap_importance.csv", float_format="%.5f")
    plot_shap(importance, RESULTS / "plots" / "shap_importance.png")
    plotted = forecasts[forecasts["model"].isin(["seasonal_naive", "boosting"])]
    for (model, target, horizon), data in plotted.groupby(["model", "target", "horizon"]):
        plot_forecasts(data, RESULTS / "plots" / f"{model}_{target}_h{horizon}.png")

    print(comparison.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
