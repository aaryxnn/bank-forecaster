import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from bank_forecaster.backtest import compare
from bank_forecaster.boosting import build_rows, fit_at, forecast_at
from bank_forecaster.breaks import cusum, mean_shift_p_value
from bank_forecaster.fdic import available_on
from bank_forecaster.macro import as_of
from bank_forecaster.models import arima, arima_macro, markov

QUARTERS = pd.period_range("2002Q1", periods=48, freq="Q")
ORIGIN = QUARTERS[35]


@pytest.fixture
def macro():
    """Two made-up economic series, each published two months after its quarter."""
    quarters = pd.period_range("2000Q1", "2014Q4", freq="Q")
    rng = np.random.default_rng(1)
    return pd.concat(
        pd.DataFrame(
            {
                "series": name,
                "quarter_end": quarters.end_time.normalize(),
                "value": rng.normal(size=len(quarters)),
                "available_on": available_on(quarters),
            }
        )
        for name in ("rate", "spread", "growth")
    )


@pytest.fixture
def targets():
    """Three made-up banks of very different sizes, growing about 2% a quarter."""
    rng = np.random.default_rng(2)
    banks = []
    for bank, size in (("A", 1e3), ("B", 1e5), ("C", 1e7)):
        path = size * np.exp(np.cumsum(rng.normal(0.02, 0.03, len(QUARTERS))))
        banks.append(pd.DataFrame({"bank": bank, "quarter": QUARTERS, "revenue": path}))
    return pd.concat(banks, ignore_index=True)


def scramble_after(macro, date):
    changed = macro.copy()
    changed.loc[changed["available_on"] > date, "value"] = 999.0
    return changed


def test_as_of_uses_the_newest_value_published_by_the_date():
    macro = pd.DataFrame(
        {
            "series": "gdp",
            "quarter_end": pd.Timestamp("2008-12-31"),
            "value": [1.0, 2.0],
            "available_on": pd.to_datetime(["2009-02-28", "2009-05-31"]),
        }
    )
    assert as_of(macro, pd.Timestamp("2009-05-30"))["gdp"].item() == 1.0
    assert as_of(macro, pd.Timestamp("2009-05-31"))["gdp"].item() == 2.0
    assert as_of(macro, pd.Timestamp("2009-02-27")).empty


def test_as_of_carries_the_last_value_forward_when_a_release_is_late():
    macro = pd.DataFrame(
        {
            "series": ["gdp", "gdp", "rate", "rate"],
            "quarter_end": pd.to_datetime(["2025-06-30", "2025-09-30"] * 2),
            "value": [1.0, 2.0, 5.0, 6.0],
            "available_on": pd.to_datetime(
                ["2025-08-31", "2026-02-28", "2025-08-31", "2025-11-30"]
            ),
        }
    )
    latest = as_of(macro, pd.Timestamp("2025-11-30")).loc["2025Q3"]
    assert (latest["gdp"], latest["rate"]) == (1.0, 6.0)


@pytest.mark.parametrize("horizon", [1, 4])
def test_single_bank_models_follow_steady_growth(targets, macro, horizon):
    train = targets[targets["bank"] == "A"].set_index("quarter")["revenue"].loc[:ORIGIN]
    expected = train.iloc[-1] * np.exp(0.02 * horizon)
    for forecast in (
        arima(train, horizon),
        arima_macro(train, horizon, macro),
        markov(train, horizon),
    ):
        assert forecast == pytest.approx(expected, rel=0.15)


def test_markov_forecast_matches_statsmodels_next_quarter(targets):
    """Add one more quarter with fixed parameters: statsmodels' own prediction must agree."""
    train = targets[targets["bank"] == "A"].set_index("quarter")["revenue"].loc[:ORIGIN]
    growth = np.diff(np.log(train.to_numpy()))
    options = {"k_regimes": 2, "switching_exog": False, "switching_variance": True}
    fit = MarkovRegression(growth[1:], exog=growth[:-1], **options).fit(disp=False)
    extended = MarkovRegression(np.append(growth[1:], 0.0), exog=growth, **options)
    predicted = extended.smooth(fit.params).predict(probabilities="predicted")[-1]
    assert np.log(markov(train, 1) / train.iloc[-1]) == pytest.approx(predicted, abs=1e-8)


@pytest.mark.parametrize("horizon", [1, 4])
def test_arima_macro_ignores_economic_data_published_later(targets, macro, horizon):
    train = targets[targets["bank"] == "A"].set_index("quarter")["revenue"].loc[:ORIGIN]
    changed = scramble_after(macro, available_on(train.index[-1:])[0])
    assert arima_macro(train, horizon, macro) == arima_macro(train, horizon, changed)


@pytest.mark.parametrize("horizon", [1, 4])
def test_boosting_ignores_everything_after_the_origin(targets, macro, horizon):
    before = forecast_at(build_rows(targets, "revenue", horizon, macro), ORIGIN, horizon)

    future = targets.copy()
    future.loc[future["quarter"] > ORIGIN, "revenue"] *= 50
    changed = scramble_after(macro, available_on(pd.PeriodIndex([ORIGIN]))[0])
    after = forecast_at(build_rows(future, "revenue", horizon, changed), ORIGIN, horizon)

    assert len(before) == 3
    pd.testing.assert_frame_equal(before, after)


def test_boosting_trains_only_on_labels_known_at_the_origin(targets, macro):
    _, train = fit_at(build_rows(targets, "revenue", 4, macro), ORIGIN, 4)
    assert train["origin"].max() + 4 == ORIGIN


def test_break_tests_find_a_real_shift_and_ignore_steady_growth():
    noise = np.random.default_rng(3).normal(0, 0.02, len(QUARTERS))
    steady = pd.Series(noise, index=QUARTERS)
    shifted = steady + np.where(QUARTERS >= pd.Period("2008Q4"), 0.05, 0)
    assert mean_shift_p_value(shifted, "2008Q4") < 0.01 < mean_shift_p_value(steady, "2008Q4")
    assert cusum(shifted)[1] < 0.01 < cusum(steady)[1]
    assert abs((cusum(shifted)[0] - pd.Period("2008Q3")).n) <= 2


def test_markov_uses_average_growth_when_the_fit_fails(targets, monkeypatch):
    train = targets[targets["bank"] == "A"].set_index("quarter")["revenue"].loc[:ORIGIN]
    full_fit = MarkovRegression.fit
    monkeypatch.setattr(
        MarkovRegression, "fit", lambda self, disp: full_fit(self, maxiter=1, em_iter=0, disp=disp)
    )
    average_growth = np.diff(np.log(train.to_numpy())).mean()
    assert markov(train, 4) == pytest.approx(train.iloc[-1] * np.exp(4 * average_growth))


def test_compare_counts_banks_that_beat_each_benchmark():
    metrics = pd.DataFrame(
        {
            "model": ["seasonal_naive"] * 2 + ["last_value"] * 2 + ["arima"] * 2,
            "bank": ["A", "B"] * 3,
            "target": "revenue",
            "horizon": 1,
            "mae": [10.0, 10.0, 4.0, 4.0, 5.0, 20.0],
            "mase": [1.0, 1.0, 0.4, 0.4, 0.5, 2.0],
        }
    )
    row = compare(metrics).set_index("model").loc["arima"]
    assert (row["banks_beating_seasonal_naive"], row["mae_vs_seasonal_naive"]) == (1, 1.25)
    assert (row["banks_beating_last_value"], row["mae_vs_last_value"]) == (0, 3.125)
