import json
from pathlib import Path

import pandas as pd
import pytest

from bank_forecaster.fdic import build_financials, ytd_to_quarterly

# Real FDIC rows for JPMorgan, 2003 Q4 to 2005 Q1. Bank One merged in during 2004 Q4.
JPMORGAN = json.loads(
    (Path(__file__).parent / "fixtures" / "jpmorgan_2003q4_2005q1.json").read_text()
)
BANK_ONE = [{"OUT_INSTNAME": "Bank One, National Association", "EFFDATE": "2004-11-13T00:00:00"}]


def series(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.PeriodIndex(list(values), freq="Q"))


def test_ytd_becomes_single_quarters_and_resets_each_year():
    ytd = series({"2020Q1": 10, "2020Q2": 25, "2020Q3": 45, "2020Q4": 70, "2021Q1": 12})
    assert ytd_to_quarterly(ytd).tolist() == [10, 15, 20, 25, 12]


def test_ytd_after_a_missing_quarter_is_missing_not_guessed():
    result = ytd_to_quarterly(series({"2020Q1": 10, "2020Q3": 45, "2020Q4": 70}))
    assert result["2020Q1"] == 10
    assert pd.isna(result["2020Q3"])
    assert result["2020Q4"] == 25


def test_ytd_series_starting_mid_year_has_no_first_value():
    assert pd.isna(ytd_to_quarterly(series({"2020Q2": 25, "2020Q3": 45})).iloc[0])


def by_quarter(rows, mergers=()):
    return build_financials(rows, list(mergers)).set_index("quarter_end")


def test_our_quarters_match_fdic_outside_the_merger():
    df = by_quarter(JPMORGAN)
    for quarter in ["2004-03-31", "2004-06-30", "2004-09-30", "2005-03-31"]:
        assert df.loc[quarter, "revenue"] == pytest.approx(df.loc[quarter, "revenue_from_ytd"])
        assert not df.loc[quarter, "ytd_mismatch"]


def test_merger_quarter_is_flagged_and_both_values_are_kept():
    row = by_quarter(JPMORGAN, BANK_ONE).loc["2004-12-31"]
    assert row["ytd_mismatch"]
    assert row["large_jump"]
    assert row["merged_banks"] == "Bank One, National Association"
    assert row["revenue"] == 8_439_000
    assert row["revenue_from_ytd"] == 12_394_000


def test_quarter_is_not_available_until_two_month_ends_later():
    df = by_quarter(JPMORGAN)
    assert df.loc["2004-09-30", "available_on"] == pd.Timestamp("2004-11-30")
    assert df.loc["2004-12-31", "available_on"] == pd.Timestamp("2005-02-28")


def test_duplicate_quarters_are_rejected():
    with pytest.raises(ValueError, match="Duplicate quarters"):
        build_financials(JPMORGAN + JPMORGAN[:1], [])


def test_missing_income_stays_missing():
    rows = [dict(row) for row in JPMORGAN]
    rows[2]["NIM"] = rows[2]["NIMQ"] = None
    row = by_quarter(rows).iloc[2]
    assert pd.isna(row["revenue"])
    assert pd.notna(row["expense"])
