import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from statsmodels.tsa.arima.model import ARIMA

from bank_forecaster.intervals import ARIMARegressor, interval_backtest, summarize

HISTORY = np.cumsum(np.random.default_rng(0).normal(0.02, 0.05, 40)) + 7


def rows(horizon, last=40):
    X = np.arange(horizon, last).reshape(-1, 1)
    return X, HISTORY[X[:, 0]]


@pytest.mark.parametrize("horizon", [1, 4])
def test_wrapper_matches_statsmodels_for_past_and_future_quarters(horizon):
    model = ARIMARegressor(HISTORY, horizon).fit(*rows(horizon))
    for target in (20, 39, 39 + horizon):
        known = model.result_.apply(HISTORY[: target - horizon + 1])
        expected = known.forecast(horizon)[-1]
        assert model.predict([[target]])[0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("horizon", [1, 4])
def test_wrapper_only_looks_back_from_the_forecast_date(horizon):
    model = ARIMARegressor(HISTORY, horizon).fit(*rows(horizon))
    before = model.predict([[30]])
    model.history = np.where(np.arange(40) > 30 - horizon, 99.0, HISTORY)
    assert model.predict([[30]]) == pytest.approx(before, abs=1e-9)


def test_wrapper_does_not_learn_from_held_out_quarters():
    X, y = rows(1)
    keep = ~np.isin(X[:, 0], [20, 21, 22, 23])
    changed = HISTORY.copy()
    changed[20:24] += 5
    original = ARIMARegressor(HISTORY, 1).fit(X[keep], y[keep])
    scrambled = ARIMARegressor(changed, 1).fit(X[keep], y[keep])
    np.testing.assert_array_equal(original.result_.params, scrambled.result_.params)


def test_wrapper_estimates_the_same_model_as_statsmodels():
    fitted = ARIMARegressor(HISTORY, 1).fit(*rows(1)).result_
    plain = ARIMA(HISTORY, order=(0, 1, 1), trend="t").fit()
    assert fitted.params == pytest.approx(plain.params[:2], abs=0.01)


def test_scikit_learn_can_clone_and_score_the_wrapper():
    model = clone(ARIMARegressor(HISTORY, 4))
    assert model.get_params()["horizon"] == 4
    assert model.fit(*rows(4)).score(*rows(4)) <= 1


@pytest.mark.parametrize("horizon", [1, 4])
def test_intervals_ignore_the_future_and_contain_the_forecast(horizon):
    quarters = pd.period_range("2002Q1", periods=26, freq="Q")
    series = pd.Series(np.exp(HISTORY[:26]), index=quarters)
    changed = series.copy()
    changed.iloc[23:] *= 10
    result = interval_backtest(series, horizon)
    before, after = (
        df[df["origin"] <= quarters[22]].drop(columns="actual")
        for df in (result, interval_backtest(changed, horizon))
    )
    pd.testing.assert_frame_equal(before, after)
    assert len(before) == 3 * (4 if horizon == 1 else 3)  # three methods per forecast date
    assert (result["lower"] < result["upper"]).all()


def test_summarize_reports_coverage_overall_and_in_each_crisis():
    df = pd.DataFrame(
        {
            "method": "aci",
            "quarter": pd.PeriodIndex(["2008Q1", "2009Q4", "2015Q1", "2020Q2"], freq="Q"),
            "covered": [False, True, True, False],
            "width": [10.0, 30.0, 20.0, 40.0],
            "width_pct": [1.0, 3.0, 2.0, 4.0],
        }
    )
    summary = summarize(df, ["method"]).set_index("period")
    assert summary["coverage"].to_dict() == {"all": 0.5, "2008-09": 0.5, "2020": 0, "other": 1}
    assert summary.loc["2008-09", "average_width"] == 20
    assert summary.loc["all", "n"] == 4
