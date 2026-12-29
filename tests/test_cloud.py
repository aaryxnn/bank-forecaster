import numpy as np
import pandas as pd
import pytest

from bank_forecaster.cloud import forecast_table

QUARTERS = pd.period_range("2015Q1", "2026Q3", freq="Q")
LOGS = 7 + np.random.default_rng(5).normal(0.01, 0.03, (len(QUARTERS), 2)).cumsum(axis=0)
HISTORY = pd.concat(
    pd.DataFrame(np.exp(LOGS), columns=["revenue", "expense"]).assign(bank=bank, quarter=QUARTERS)
    for bank in ("PNC", "Truist")
)


def test_forecasts_cover_the_next_four_quarters_and_widen():
    table = forecast_table(HISTORY)
    assert len(table) == 2 * 2 * 4
    one = table[(table["bank"] == "PNC") & (table["target"] == "revenue")]
    assert one["quarter"].tolist() == ["2026Q4", "2027Q1", "2027Q2", "2027Q3"]
    assert one["forecast"].between(one["lower"], one["upper"]).all()
    assert (one["upper"] / one["lower"]).is_monotonic_increasing


def test_a_bank_that_has_not_reported_stops_the_job():
    late = HISTORY[(HISTORY["bank"] == "PNC") | (HISTORY["quarter"] < "2026Q3")]
    with pytest.raises(ValueError, match="different quarters"):
        forecast_table(late)


def test_a_missing_figure_stops_the_job():
    gap = HISTORY.assign(expense=HISTORY["expense"].where(HISTORY["quarter"] != "2020Q1"))
    with pytest.raises(ValueError, match="missing"):
        forecast_table(gap)
