"""Forecasting models that look at one bank at a time.

Each takes the history so far and a horizon, and returns one number. All of them
work on logs, so a change means a percentage change and forecasts stay positive.
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from bank_forecaster.fdic import available_on
from bank_forecaster.macro import as_of

# (order, seasonal order). All use quarterly growth (d=1) with an average trend.
ARIMA_ORDERS = [
    ((0, 1, 1), (0, 0, 0, 0)),
    ((1, 1, 0), (0, 0, 0, 0)),
    ((0, 1, 1), (1, 0, 0, 4)),
]


def seasonal_naive(train: pd.Series, horizon: int) -> float:
    """Forecast = the same quarter one year before the target. Works for horizons 1 to 4."""
    return train.iloc[horizon - 5]


def last_value(train: pd.Series, horizon: int) -> float:
    """Forecast = the latest quarter. At horizon 4 this is the same as seasonal naive."""
    return train.iloc[-1]


def arima(train: pd.Series, horizon: int) -> float:
    """ARIMA on log values, without economic data."""
    return _best_arima(np.log(train.to_numpy()), horizon)


def arima_macro(train: pd.Series, horizon: int, macro: pd.DataFrame) -> float:
    """The same ARIMA plus the two economic series that best tracked past growth.

    The value for quarter t is explained by the economy in quarter t - horizon. That is
    already published when the forecast is made, so the economy need not be forecast.
    """
    log_y = np.log(train.to_numpy())
    forecast_date = available_on(train.index[-1:])[0]
    known = as_of(macro, forecast_date)

    # One row per training quarter, then one per quarter still to be forecast.
    quarters = pd.period_range(train.index[0], train.index[-1] + horizon, freq="Q")
    lagged = known.reindex(quarters - horizon).to_numpy()
    n = len(train)

    # Scaling and selection use training rows only.
    scaled = (lagged - lagged[:n].mean(axis=0)) / lagged[:n].std(axis=0)
    growth, changes = np.diff(log_y), np.diff(scaled[:n], axis=0)
    correlation = [abs(np.corrcoef(growth, column)[0, 1]) for column in changes.T]
    chosen = np.argsort(correlation)[-2:]
    return _best_arima(log_y, horizon, scaled[:n, chosen], scaled[n:, chosen])


def _best_arima(log_y, horizon, past=None, future=None) -> float:
    """Fit each candidate order and forecast with the one that has the lowest AICc."""
    with warnings.catch_warnings():
        # Short windows often give weak starting values. AICc still ranks the fits.
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        fits = [
            ARIMA(log_y, exog=past, order=order, seasonal_order=seasonal, trend="t").fit()
            for order, seasonal in ARIMA_ORDERS
        ]
    best = min(fits, key=lambda fit: fit.aicc)
    return float(np.exp(best.forecast(horizon, exog=future)[-1]))


def markov(train: pd.Series, horizon: int) -> float:
    """Growth switches between two hidden regimes, each with its own level and variance.

    growth(t) = level of the current regime + phi * growth(t-1) + noise

    Some short or calm windows do not contain two clear regimes and the fit fails. The
    forecast is then the average past growth, so every window still gets a forecast.
    """
    log_y = np.log(train.to_numpy())
    growth = np.diff(log_y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", EstimationWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model = MarkovRegression(
            growth[1:],
            k_regimes=2,
            exog=growth[:-1],
            switching_exog=False,
            switching_variance=True,
        )
        fit = model.fit(disp=False)

    # Each regime's coefficients are [its own level, the shared phi].
    coefficients = [fit.params[model.parameters[regime, "exog"]] for regime in (0, 1)]
    levels, phi = np.array([c[0] for c in coefficients]), coefficients[0][1]
    if not (fit.mle_retvals["converged"] and np.isfinite(fit.params).all() and abs(phi) < 1):
        return float(np.exp(log_y[-1] + horizon * growth.mean()))

    transition = fit.regime_transition[:, :, 0]  # column = regime now, row = regime next
    probabilities = fit.filtered_marginal_probabilities[-1]  # uses data up to now only

    total, previous = 0.0, growth[-1]
    for _ in range(horizon):
        probabilities = transition @ probabilities
        previous = levels @ probabilities + phi * previous
        total += previous
    return float(np.exp(log_y[-1] + total))
