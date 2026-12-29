"""Gradient boosting trained on all banks together, explained with SHAP.

Banks differ hugely in size, so the model predicts the log ratio between the future
value and the bank's own base level: the median of its last four quarters. A median
is used so that a single one-off quarter does not move the base.
"""

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor

from bank_forecaster.fdic import available_on
from bank_forecaster.macro import as_of

DEPTHS = (2, 3)
TREES = (50, 100, 200)
VALIDATION_ORIGINS = 4  # the last year of the training window


def build_rows(targets: pd.DataFrame, target: str, horizon: int, macro: pd.DataFrame):
    """One row per bank and origin quarter. Features use only what was known then."""
    economy = {
        quarter: as_of(macro, available_on(pd.PeriodIndex([quarter]))[0]).loc[quarter]
        for quarter in targets["quarter"].unique()
    }
    rows = []
    for bank, data in targets.groupby("bank"):
        log_y = np.log(data.set_index("quarter")[target])
        base = log_y.rolling(4).median()
        bank_rows = pd.DataFrame(
            {
                "latest_vs_base": log_y - base,
                "1q_ago_vs_base": log_y.shift(1) - base,
                "2q_ago_vs_base": log_y.shift(2) - base,
                "3q_ago_vs_base": log_y.shift(3) - base,
                "base_growth_1y": base - base.shift(4),
                "target_quarter": (log_y.index + horizon).quarter,
            }
        )
        bank_rows = bank_rows.join(pd.DataFrame(economy).T).dropna()
        bank_rows["bank"], bank_rows["base"] = bank, base
        bank_rows["label"] = log_y.shift(-horizon) - base
        rows.append(bank_rows.rename_axis("origin").reset_index())
    return pd.concat(rows, ignore_index=True)


def feature_names(rows: pd.DataFrame) -> list[str]:
    return [name for name in rows.columns if name not in ("origin", "bank", "base", "label")]


def new_model(depth: int, trees: int) -> GradientBoostingRegressor:
    # Huber loss limits the influence of one-off quarters.
    return GradientBoostingRegressor(
        loss="huber",
        learning_rate=0.05,
        min_samples_leaf=10,
        max_depth=depth,
        n_estimators=trees,
        random_state=0,
    )


def fit_at(rows: pd.DataFrame, origin: pd.Period, horizon: int):
    """Tune and fit using only labels already known at the origin quarter."""
    features = feature_names(rows)
    train = rows[rows["origin"] + horizon <= origin]

    # Tune on the last year of the window, trained on labels known before that year.
    first_validation = origin - horizon - VALIDATION_ORIGINS + 1
    validation = train[train["origin"] >= first_validation]
    earlier = train[train["origin"] + horizon <= first_validation]
    errors = {}
    for depth in DEPTHS:
        model = new_model(depth, max(TREES)).fit(earlier[features], earlier["label"])
        for trees, guess in enumerate(model.staged_predict(validation[features]), start=1):
            if trees in TREES:
                errors[depth, trees] = (validation["label"] - guess).abs().mean()
    depth, trees = min(errors, key=errors.get)
    return new_model(depth, trees).fit(train[features], train["label"]), train


def forecast_at(rows: pd.DataFrame, origin: pd.Period, horizon: int) -> pd.DataFrame:
    model, _ = fit_at(rows, origin, horizon)
    now = rows[rows["origin"] == origin]
    forecast = np.exp(now["base"] + model.predict(now[feature_names(rows)]))
    return pd.DataFrame({"bank": now["bank"], "origin": origin, "forecast": forecast})


def forecast_windows(targets, macro, windows: pd.DataFrame) -> pd.DataFrame:
    """Fill in forecasts for exactly the windows the other models used."""
    results = []
    for (target, horizon), group in windows.groupby(["target", "horizon"]):
        rows = build_rows(targets, target, horizon, macro)
        origins = group["origin"].unique()
        parts = Parallel(n_jobs=-2)(delayed(forecast_at)(rows, o, horizon) for o in origins)
        results.append(pd.concat(parts).assign(target=target, horizon=horizon))
    keys = ["bank", "target", "horizon", "origin"]
    filled = windows.drop(columns="forecast").merge(
        pd.concat(results), on=keys, how="left", validate="one_to_one"
    )
    if filled["forecast"].isna().any():
        raise ValueError("Boosting is missing forecasts for some windows")
    return filled


def explain(targets, macro, target: str, horizon: int) -> pd.Series:
    """Average absolute SHAP value of each feature in the most recent model."""
    rows = build_rows(targets, target, horizon, macro)
    model, train = fit_at(rows, rows["origin"].max(), horizon)
    features = feature_names(rows)
    values = shap.TreeExplainer(model).shap_values(train[features])
    return pd.Series(np.abs(values).mean(axis=0), index=features).sort_values(ascending=False)
