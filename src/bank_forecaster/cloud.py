"""AWS Lambda job: forecast the next four quarters from fresh FDIC data and save to S3.

It needs no database: the FDIC download already has everything ARIMA and the scenarios use.
"""

import os

import numpy as np
import pandas as pd

from bank_forecaster.backtest import START
from bank_forecaster.fdic import BANKS, build_financials, fetch_financials, fetch_mergers
from bank_forecaster.intervals import CONFIDENCE, fit_arima
from bank_forecaster.scenarios import QUARTERS, TARGETS, scenario_table


def download_history() -> pd.DataFrame:
    """The same table as scenarios.load_history, straight from FDIC."""
    df = pd.concat(
        build_financials(fetch_financials(cert), fetch_mergers(cert)).assign(bank=name)
        for cert, name in BANKS.items()
    )
    df = df[df["quarter_end"] >= START].sort_values(["bank", "quarter_end"], ignore_index=True)
    df["quarter"] = df["quarter_end"].dt.to_period("Q")
    for column in TARGETS:
        df[column] = df[column].astype(float) / 1000  # thousands to millions of dollars
    return df[["bank", "quarter", *TARGETS, "merged_banks"]]


def forecast_table(history: pd.DataFrame) -> pd.DataFrame:
    """ARIMA forecasts and 90% intervals for the next four quarters."""
    latest = history.groupby("bank")["quarter"].max()
    if latest.nunique() != 1:
        raise ValueError(f"Banks end in different quarters: {latest.to_dict()}")
    if history[TARGETS].isna().any().any():
        raise ValueError("Some revenue or expense figures are missing")
    rows = []
    for bank, series in history.groupby("bank"):
        for target in TARGETS:
            result = fit_arima(np.log(series[target].to_numpy()).tobytes()).get_forecast(QUARTERS)
            forecast = np.exp(result.predicted_mean)
            limits = np.exp(result.conf_int(alpha=1 - CONFIDENCE))
            for step in range(QUARTERS):
                rows.append(
                    {
                        "bank": bank,
                        "target": target,
                        "quarter": str(latest.iloc[0] + step + 1),
                        "forecast": forecast[step],
                        "lower": limits[step, 0],
                        "upper": limits[step, 1],
                    }
                )
    return pd.DataFrame(rows)


def handler(event, context) -> dict:
    """Lambda calls this. Files go in a folder named after the latest quarter of data."""
    import boto3  # already in the Lambda image, so not a dependency of the project

    history = download_history()
    folder = str(history["quarter"].max())
    tables = {"forecasts": forecast_table(history), "scenarios": scenario_table(history)}
    s3 = boto3.client("s3")
    for name, table in tables.items():
        s3.put_object(
            Bucket=os.environ["BUCKET"],
            Key=f"{folder}/{name}.csv",
            Body=table.round(3).to_csv(index=False).encode(),
            ContentType="text/csv",
        )
    return {"latest_quarter": folder, "rows": {name: len(df) for name, df in tables.items()}}
