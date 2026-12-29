import pandas as pd
import pytest

from bank_forecaster.backtest import MIN_TRAIN, backtest, run, score
from bank_forecaster.models import seasonal_naive


def quarterly(values) -> pd.Series:
    index = pd.period_range("2002Q1", periods=len(values), freq="Q")
    return pd.Series([float(value) for value in values], index=index)


@pytest.mark.parametrize("horizon", [1, 2, 3, 4])
def test_seasonal_naive_uses_same_quarter_last_year(horizon):
    series = quarterly(range(30))
    result = backtest(series, seasonal_naive, horizon)
    for row in result.itertuples():
        assert row.forecast == series[row.quarter - 4]
        assert row.quarter == row.origin + horizon


@pytest.mark.parametrize("horizon", [1, 4])
def test_windows_expand_by_one_and_use_every_quarter(horizon):
    sizes = []

    def spy(train, h):
        sizes.append(len(train))
        return 0.0

    result = backtest(quarterly(range(30)), spy, horizon)
    assert sizes == list(range(MIN_TRAIN, 30 - horizon + 1))
    assert result["quarter"].iloc[-1] == pd.Period("2009Q2")


@pytest.mark.parametrize("horizon", [1, 4])
def test_changing_the_future_never_changes_a_forecast(horizon):
    def average(train, h):  # uses every value it is given, so any leak would show
        return train.mean()

    before = quarterly(range(30))
    after = before.copy()
    after.iloc[25:] = 1_000_000
    old, new = backtest(before, average, horizon), backtest(after, average, horizon)
    made_before_change = old["origin"] < before.index[25]
    columns = ["origin", "quarter", "forecast", "scale"]
    pd.testing.assert_frame_equal(
        old.loc[made_before_change, columns], new.loc[made_before_change, columns]
    )
    assert (old["forecast"] != new["forecast"]).any()  # the change does matter later


def test_scores_match_hand_calculation():
    forecasts = pd.DataFrame({"actual": [10, 10], "forecast": [7, 14], "scale": [1, 2]})
    result = score(forecasts)
    assert result["n"] == 2
    assert result["mae"] == 3.5  # (3 + 4) / 2
    assert result["rmse"] == pytest.approx(12.5**0.5)  # sqrt((9 + 16) / 2)
    assert result["mase"] == 2.5  # (3/1 + 4/2) / 2


def test_scale_is_the_training_seasonal_naive_error():
    # Growing by 1 a quarter means every seasonal naive error is 4.
    assert (backtest(quarterly(range(30)), seasonal_naive, 1)["scale"] == 4).all()


def test_gaps_and_missing_values_are_rejected():
    series = quarterly(range(30))
    with pytest.raises(ValueError):
        backtest(series.drop(series.index[10]), seasonal_naive, 1)
    series.iloc[10] = None
    with pytest.raises(ValueError):
        backtest(series, seasonal_naive, 1)


def test_all_models_get_identical_windows_and_dates():
    values = quarterly(range(30))
    targets = pd.DataFrame(
        {"bank": "A", "quarter": values.index, "revenue": values.values, "expense": values.values}
    )
    result = run(targets, {"naive": seasonal_naive, "zero": lambda train, h: 0.0})
    columns = ["target", "horizon", "origin", "quarter", "actual"]
    naive = result.loc[result["model"] == "naive", columns].reset_index(drop=True)
    zero = result.loc[result["model"] == "zero", columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(naive, zero)
    first = result.iloc[0]
    assert first["origin"] == pd.Period("2006Q4")
    assert first["forecast_date"] == pd.Timestamp("2007-02-28")


def test_backtest_rejects_a_model_that_returns_a_blank_forecast():
    series = pd.Series(range(1, 31), index=pd.period_range("2002Q1", periods=30, freq="Q"))
    with pytest.raises(ValueError, match="no forecast"):
        backtest(series, lambda train, horizon: float("nan"), 1)
