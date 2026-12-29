"""Test whether average growth changed: python -m bank_forecaster.breaks

These tests look at the whole history, so they describe the data. They are never
given to a forecasting model, because that would leak the future.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.stats.multitest import multipletests

from bank_forecaster.backtest import RESULTS, load_targets

KNOWN_DATES = {"2008Q4": "p_2008q4", "2020Q1": "p_2020q1"}


def mean_shift_p_value(growth: pd.Series, date: str) -> float:
    """Is average growth different from this date on? Robust to uneven, correlated noise."""
    after = (growth.index >= pd.Period(date)).astype(float)
    fit = sm.OLS(growth.to_numpy(), sm.add_constant(after)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4}
    )
    return float(fit.pvalues[1])


def cusum(growth: pd.Series) -> tuple[pd.Period, float]:
    """Search for a break at an unknown date. Returns the likeliest quarter and p-value."""
    residuals = (growth - growth.mean()).to_numpy()
    p_value = breaks_cusumolsresid(residuals, ddof=1)[1]
    return growth.index[np.abs(np.cumsum(residuals)).argmax()], float(p_value)


def main() -> None:
    rows = []
    for bank, data in load_targets().groupby("bank"):
        for target in ("revenue", "expense"):
            growth = np.log(data.set_index("quarter")[target]).diff().dropna()
            quarter, p_value = cusum(growth)
            row = {"bank": bank, "target": target, "cusum_quarter": quarter, "p_cusum": p_value}
            row |= {name: mean_shift_p_value(growth, d) for d, name in KNOWN_DATES.items()}
            rows.append(row)
    table = pd.DataFrame(rows)
    # With 20 series, some small p-values appear by chance. Holm's method corrects for that.
    for column in ["p_cusum", *KNOWN_DATES.values()]:
        table[f"{column}_holm"] = multipletests(table[column], method="holm")[1]

    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "structural_breaks.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
