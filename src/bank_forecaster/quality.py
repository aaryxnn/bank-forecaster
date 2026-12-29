"""Check the loaded data: python -m bank_forecaster.quality

Problems (missing quarters or values) make the command fail.
Flags (mergers, jumps, mismatches) are printed for a human to judge.
"""

import sys

import pandas as pd

from bank_forecaster.db import get_engine

MODEL_START = "2002-01-01"  # earlier certificates often belonged to a different bank


def find_problems(financials: pd.DataFrame) -> list[str]:
    """Missing quarters, missing values and impossible values, for each bank."""
    problems = []
    latest = financials["quarter_end"].max()
    for name, bank in financials.groupby("name"):
        expected = pd.date_range(bank["quarter_end"].min(), latest, freq="QE")
        for quarter in expected.difference(bank["quarter_end"]):
            problems.append(f"{name}: no row for {quarter:%Y-%m-%d}")
        for column in ("assets", "revenue", "expense"):
            for quarter in bank.loc[bank[column].isna(), "quarter_end"]:
                problems.append(f"{name}: {column} missing for {quarter:%Y-%m-%d}")
        for quarter in bank.loc[bank["assets"] <= 0, "quarter_end"]:
            problems.append(f"{name}: assets not positive for {quarter:%Y-%m-%d}")
    return problems


def main() -> None:
    engine = get_engine()
    financials = pd.read_sql(
        "SELECT b.name, f.* FROM bank_financials f JOIN banks b USING (cert) ORDER BY 1, 3",
        engine,
        parse_dates=["quarter_end"],
    )
    macro = pd.read_sql("SELECT * FROM macro_series", engine, parse_dates=["quarter_end"])

    recent = financials[financials["quarter_end"] >= MODEL_START]
    summary = recent.groupby("name").agg(
        quarters=("quarter_end", "size"),
        first=("quarter_end", "min"),
        last=("quarter_end", "max"),
        merger_quarters=("merged_banks", "count"),
        ytd_mismatches=("ytd_mismatch", "sum"),
        large_jumps=("large_jump", "sum"),
    )
    print(f"BANKS since {MODEL_START}\n{summary.to_string()}\n")

    if not macro.empty:
        macro_summary = macro.groupby("series").agg(
            rows=("value", "size"),
            quarters=("quarter_end", "nunique"),
            first=("quarter_end", "min"),
            last=("quarter_end", "max"),
            lowest=("value", "min"),
            highest=("value", "max"),
        )
        print(f"ECONOMIC DATA\n{macro_summary.to_string(float_format='%.2f')}\n")

    early = find_problems(financials[financials["quarter_end"] < MODEL_START])
    print(f"Problems before {MODEL_START} (not used for modelling): {len(early)}")
    problems = find_problems(recent)
    print(f"Problems since {MODEL_START}: {len(problems)}")
    for problem in early + problems:
        print("  ", problem)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
