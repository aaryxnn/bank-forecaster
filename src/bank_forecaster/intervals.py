"""90% prediction intervals for ARIMA forecasts: python -m bank_forecaster.intervals

Three methods are scored on the same windows as the other models:
- arima_normal: ARIMA's own interval, which assumes normally distributed errors
- enbpi: MAPIE's EnbPI. Width comes from past errors on quarters held out of the fit
- aci: MAPIE's adaptive conformal inference. Like enbpi, but each miss widens the next
  intervals a little and each hit narrows them a little
"""

import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mapie.conformity_scores import AbsoluteConformityScore
from mapie.regression import TimeSeriesRegressor
from mapie.subsample import BlockBootstrap
from sklearn.base import BaseEstimator, RegressorMixin
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

from bank_forecaster.backtest import HORIZONS, MIN_TRAIN, RESULTS, load_targets
from bank_forecaster.plots import plot_forecasts

CONFIDENCE = 0.90
# How far ACI moves after each result. Small, because the first windows have only 16 past
# errors: a year of straight misses must not ask for more than those errors can supply.
ACI_STEP = 0.01


@lru_cache(maxsize=128)  # EnbPI and ACI use the same held-out quarters, so fit those once
def fit_arima(series: bytes):
    """Growth = average growth + a share of last quarter's surprise. Blanks are allowed."""
    model = ARIMA(np.frombuffer(series), order=(0, 1, 1), trend="t", concentrate_scale=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        return model.fit(cov_type="none")


class ARIMARegressor(RegressorMixin, BaseEstimator):
    """ARIMA(0,1,1) with a trend, in the fit(X, y) and predict(X) form scikit-learn expects.

    X has one column: the position of the target quarter in the series. y is its log value.
    history is every log value known on the forecast date.

    ARIMA needs its data in order, but MAPIE fits on random subsets of rows. So fit()
    blanks out the quarters it was not given, which statsmodels can handle, and uses the
    rest to estimate the parameters. predict() then applies those parameters to the real
    history, using only quarters up to `horizon` before each target.
    """

    def __init__(self, history=None, horizon=1):
        self.history = history
        self.horizon = horizon

    def fit(self, X, y):
        series = np.array(self.history, dtype=float)
        series[self.horizon :] = np.nan
        series[np.asarray(X, dtype=int)[:, 0]] = y
        self.result_ = fit_arima(series.tobytes())
        self.n_features_in_ = 1
        return self

    def predict(self, X):
        target = np.asarray(X, dtype=int)[:, 0]
        blanks = np.full(max(0, target.max() + 1 - len(self.history)), np.nan)
        # Entry t is the forecast of quarter t from data up to quarter t - 1.
        one_step = self.result_.apply(np.append(self.history, blanks)).predict()
        # For this ARIMA, each further quarter ahead only adds the average growth.
        average_growth = self.result_.params[0]
        return one_step[target - self.horizon + 1] + (self.horizon - 1) * average_growth


def new_mapie(method: str) -> TimeSeriesRegressor:
    return TimeSeriesRegressor(
        method=method,
        # Hold out whole years, because neighbouring quarters are related.
        cv=BlockBootstrap(n_resamplings=20, length=4, random_state=0),
        # One width for both sides. Separate sides would need 19 past errors, not 9.
        conformity_score=AbsoluteConformityScore(sym=True),
    )


def interval_backtest(series: pd.Series, horizon: int) -> pd.DataFrame:
    """Walk forward through one series, refitting and recalibrating every quarter."""
    log_y = np.log(series.to_numpy())
    enbpi, aci = new_mapie("enbpi"), new_mapie("aci")
    rows = []
    for size in range(MIN_TRAIN, len(series) - horizon + 1):
        history = log_y[:size]
        X, y = np.arange(horizon, size).reshape(-1, 1), history[horizon:]
        target = np.array([[size + horizon - 1]])

        if size > MIN_TRAIN:
            # The newest quarter is now known. Did last quarter's model cover it?
            aci.adapt_conformal_inference(
                X[-1:], y[-1:], gamma=ACI_STEP, confidence_level=CONFIDENCE
            )
            # An interval cannot be wider than the largest past error.
            for level, value in aci.current_alpha.items():
                aci.current_alpha[level] = max(value, 1.001 / (len(y) + 1))

        bounds = {}
        for name, mapie in (("enbpi", enbpi), ("aci", aci)):
            mapie.set_params(estimator=ARIMARegressor(history, horizon)).fit(X, y)
            _, interval = mapie.predict(target, confidence_level=CONFIDENCE)
            bounds[name] = interval[0, :, 0]
        arima = ARIMARegressor(history, horizon).fit(X, y)
        normal = arima.result_.get_forecast(horizon)
        bounds["arima_normal"] = normal.conf_int(alpha=1 - CONFIDENCE)[-1]

        rows += [
            {
                "method": name,
                "origin": series.index[size - 1],
                "quarter": series.index[target.item()],
                "forecast": np.exp(arima.predict(target).item()),
                "lower": np.exp(lower),
                "upper": np.exp(upper),
                "actual": series.iloc[target.item()],
            }
            for name, (lower, upper) in bounds.items()
        ]
    return pd.DataFrame(rows)


def run(targets: pd.DataFrame) -> pd.DataFrame:
    tasks = [
        (series.set_index("quarter")[target], bank, target, horizon)
        for bank, series in targets.groupby("bank")
        for target in ("revenue", "expense")
        for horizon in HORIZONS
    ]
    results = Parallel(n_jobs=-2)(delayed(interval_backtest)(s, h) for s, _, _, h in tasks)
    df = pd.concat(
        [
            result.assign(bank=bank, target=target, horizon=horizon)
            for result, (_, bank, target, horizon) in zip(results, tasks, strict=True)
        ],
        ignore_index=True,
    )
    if not np.isfinite(df[["forecast", "lower", "upper"]]).all().all():
        raise ValueError("Some intervals are missing or infinite")
    df["covered"] = df["actual"].between(df["lower"], df["upper"])
    df["width"] = df["upper"] - df["lower"]
    df["width_pct"] = 100 * df["width"] / df["forecast"]
    return df


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Coverage and average width overall and in each crisis."""
    year = df["quarter"].dt.year
    periods = {
        "all": year > 0,
        "2008-09": year.isin([2008, 2009]),
        "2020": year == 2020,
        "other": ~year.isin([2008, 2009, 2020]),
    }
    return pd.concat(
        df[rows]
        .groupby(keys)
        .agg(
            n=("covered", "size"),
            coverage=("covered", "mean"),
            average_width=("width", "mean"),
            average_width_pct=("width_pct", "mean"),
        )
        .reset_index()
        .assign(period=period)
        for period, rows in periods.items()
    )


def main() -> None:
    df = run(load_targets())
    summary = summarize(df, ["target", "horizon", "method"])
    options = {"index": False, "float_format": "%.3f"}
    df.to_csv(RESULTS / "intervals.csv", **options)
    summary.drop(columns="average_width").to_csv(RESULTS / "coverage.csv", **options)
    by_bank = summarize(df, ["bank", "target", "horizon", "method"])
    by_bank.to_csv(RESULTS / "coverage_by_bank.csv", **options)
    for (target, horizon), data in df[df["method"] == "aci"].groupby(["target", "horizon"]):
        path = RESULTS / "plots" / f"interval_aci_{target}_h{horizon}.png"
        plot_forecasts(data.assign(model="ACI 90% interval"), path)

    table = summary.pivot(
        index=["target", "horizon", "period"],
        columns="method",
        values=["coverage", "average_width_pct"],
    )
    print(table.round(2).to_string())


if __name__ == "__main__":
    # Import by full name: parallel workers cannot find a cached function in "__main__".
    from bank_forecaster import intervals

    intervals.main()
