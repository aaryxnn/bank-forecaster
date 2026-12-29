import pandas as pd
import pytest

from bank_forecaster.macro import (
    cpi_inflation,
    gdp_growth,
    monthly_to_quarterly,
    vintage_quarter,
    vintages_to_long,
)


def test_vintage_names():
    assert vintage_quarter("CPI94Q3") == "1994Q3"
    assert vintage_quarter("ROUTPUT65Q4") == "1965Q4"
    assert vintage_quarter("RUC26Q4") == "2026Q4"


def test_quarter_needs_enough_months():
    months = pd.period_range("2025-07", "2025-12", freq="M")
    monthly = pd.DataFrame({"x": [1.0, 2.0, 3.0, None, 5.0, 7.0]}, index=months)
    assert monthly_to_quarterly(monthly, min_months=2)["x"].tolist() == [2.0, 6.0]
    assert pd.isna(monthly_to_quarterly(monthly, min_months=3)["x"]["2025Q4"])


def test_gdp_growth_is_annualised():
    gdp = pd.DataFrame({"v": [100.0, 101.0]}, index=pd.period_range("2020Q1", periods=2, freq="Q"))
    assert gdp_growth(gdp)["v"].iloc[1] == pytest.approx((1.01**4 - 1) * 100)


def test_cpi_inflation_compares_with_same_quarter_last_year():
    months = pd.period_range("2020-01", periods=15, freq="M")
    cpi = pd.DataFrame({"v": [100.0] * 12 + [103.0] * 3}, index=months)
    assert cpi_inflation(cpi)["v"]["2021Q1"] == pytest.approx(3.0)


def test_each_vintage_only_holds_quarters_finished_before_it():
    quarters = pd.period_range("2020Q1", "2020Q3", freq="Q")
    vintages = pd.PeriodIndex(["2020Q2", "2020Q3"], freq="Q")
    # The 2020Q3 vintage revises 2020Q1 from 1.0 to 1.5 and adds 2020Q2.
    table = pd.DataFrame([[1.0, 1.5], [9.0, 2.0], [None, 9.0]], index=quarters, columns=vintages)
    long = vintages_to_long(table, "gdp_growth")
    rows = {(str(r.quarter), f"{r.available_on:%Y-%m-%d}", r.value) for r in long.itertuples()}
    assert rows == {
        ("2020Q1", "2020-05-31", 1.0),
        ("2020Q1", "2020-08-31", 1.5),
        ("2020Q2", "2020-08-31", 2.0),
    }
