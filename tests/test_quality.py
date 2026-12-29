import pandas as pd

from bank_forecaster.quality import find_problems


def bank(quarters, revenue):
    return pd.DataFrame(
        {
            "name": "Test Bank",
            "quarter_end": pd.to_datetime(quarters),
            "assets": 100,
            "revenue": revenue,
            "expense": 5,
        }
    )


def test_clean_data_has_no_problems():
    assert find_problems(bank(["2020-03-31", "2020-06-30"], [1, 2])) == []


def test_gaps_and_missing_values_are_reported():
    assert find_problems(bank(["2020-03-31", "2020-09-30"], [1, None])) == [
        "Test Bank: no row for 2020-06-30",
        "Test Bank: revenue missing for 2020-09-30",
    ]
