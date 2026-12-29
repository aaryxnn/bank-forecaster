"""Monte Carlo scenarios for the next four quarters: python -m bank_forecaster.scenarios

Rust simulates the paths (rust/src/lib.rs). This file chooses what goes in: the ARIMA model
from intervals.py and the past surprises it draws from.
"""

import numpy as np
import pandas as pd
from bank_simulator import simulate

from bank_forecaster.backtest import RESULTS, START
from bank_forecaster.db import get_engine
from bank_forecaster.intervals import fit_arima

TARGETS = ["revenue", "expense"]
QUARTERS = 4
PATHS = 100_000
SEED = 0

# Hypothetical what-ifs, not forecasts. The shock sizes are assumptions, not estimates.
SCENARIOS = {
    "baseline": {"revenue_shock": 0.0, "expense_shock": 0.0, "stress_probability": 0.0},
    "crisis volatility": {"revenue_shock": 0.0, "expense_shock": 0.0, "stress_probability": 1.0},
    "revenue -10%": {"revenue_shock": -0.10, "expense_shock": 0.0, "stress_probability": 0.0},
    "severe": {"revenue_shock": -0.10, "expense_shock": 0.05, "stress_probability": 1.0},
}


def load_history() -> pd.DataFrame:
    """Every bank and quarter, in millions of dollars, with the merger and mismatch flags."""
    df = pd.read_sql(
        "SELECT b.name AS bank, quarter_end, revenue / 1000.0 AS revenue, "
        "expense / 1000.0 AS expense, net_interest_income_ytd / 1000.0 AS interest_ytd, "
        "merged_banks, ytd_mismatch "
        "FROM bank_financials JOIN banks b USING (cert) "
        f"WHERE quarter_end >= '{START}' ORDER BY bank, quarter_end",
        get_engine(),
    )
    df["quarter"] = pd.PeriodIndex(pd.to_datetime(df["quarter_end"]), freq="Q")
    return df


def fit_banks(history: pd.DataFrame) -> dict[str, dict]:
    """The model inputs for every bank, ready for `simulate`."""
    models, crisis = {}, []
    for bank, rows in history.groupby("bank"):
        logs = np.log(rows[TARGETS].to_numpy(dtype=float))
        fits = [fit_arima(column.tobytes()) for column in logs.T]
        surprises = np.column_stack([fit.resid for fit in fits])

        # A merger is not a random surprise, so leave out its quarter and the next, which is
        # the first full quarter together. The first surprise is only the starting level.
        merger = rows["merged_banks"].notna().to_numpy()
        keep = ~(merger | np.append(False, merger[:-1]))
        keep[0] = False
        is_crisis = rows["quarter"].dt.year.isin([2008, 2009, 2020]).to_numpy()
        crisis.append(surprises[keep & is_crisis])

        models[bank] = {
            "level": logs[-1],
            "growth": [fit.params[0] for fit in fits],
            "carry_over": [fit.params[1] for fit in fits],
            "last_surprise": surprises[-1],
            "normal": centre(surprises[keep]),
        }
    # One bank has at most 12 crisis quarters, so all banks share theirs. That includes
    # Huntington's 2009 Q1 goodwill charge, which causes most simulated crisis losses.
    stress = centre(np.vstack(crisis))
    return {bank: {**model, "stress": stress} for bank, model in models.items()}


def centre(surprises: np.ndarray) -> np.ndarray:
    """Make surprises average zero, so they add spread and never extra growth."""
    return surprises - surprises.mean(axis=0)


def run_scenario(
    model: dict,
    revenue_shock: float,
    expense_shock: float,
    stress_probability: float,
    paths: int = PATHS,
) -> dict[str, float]:
    """Totals over the next four quarters in millions of dollars, except the probability.

    Shocks are fractions: -0.10 lowers every simulated quarter by 10%.
    """
    if min(revenue_shock, expense_shock) <= -1:
        raise ValueError("a shock must be above -1 (-100%)")
    totals = simulate(
        **{name: np.asarray(value).tolist() for name, value in model.items()},
        stress_probability=stress_probability,
        shock=np.log1p([revenue_shock, expense_shock]).tolist(),
        quarters=QUARTERS,
        paths=paths,
        seed=SEED,
    )
    revenue, expense = totals.T
    net = revenue - expense
    low, median, high = np.percentile(net, [10, 50, 90])
    return {
        "revenue_median": float(np.median(revenue)),
        "expense_median": float(np.median(expense)),
        "net_p10": float(low),
        "net_median": float(median),
        "net_p90": float(high),
        "chance_expense_exceeds_revenue": float((net < 0).mean()),
    }


def scenario_table(history: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"bank": bank, "scenario": name, **run_scenario(model, **settings)}
        for bank, model in fit_banks(history).items()
        for name, settings in SCENARIOS.items()
    )


def main() -> None:
    table = scenario_table(load_history())
    table.round(3).to_csv(RESULTS / "scenarios.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
