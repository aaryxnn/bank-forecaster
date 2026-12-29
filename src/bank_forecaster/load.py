"""Load data into PostgreSQL. Safe to run again: existing rows are updated.

python -m bank_forecaster.load              all banks and economic data
python -m bank_forecaster.load --cert 628   one bank only
"""

import argparse

import pandas as pd

from bank_forecaster import db
from bank_forecaster.fdic import BANKS, build_financials, fetch_financials, fetch_mergers
from bank_forecaster.macro import build_macro


def main() -> None:
    parser = argparse.ArgumentParser(description="Load bank and economic data.")
    parser.add_argument("--cert", type=int, choices=BANKS, help="load only this bank")
    args = parser.parse_args()

    engine = db.get_engine()
    db.metadata.create_all(engine)

    for cert in [args.cert] if args.cert else BANKS:
        financials = build_financials(fetch_financials(cert), fetch_mergers(cert))
        # One transaction per bank: it is saved completely or not at all.
        with engine.begin() as conn:
            db.upsert(conn, db.banks, pd.DataFrame([{"cert": cert, "name": BANKS[cert]}]))
            db.upsert(conn, db.bank_financials, financials)
        print(f"{BANKS[cert]}: {len(financials)} quarters")

    if not args.cert:
        macro = build_macro()
        with engine.begin() as conn:
            db.upsert(conn, db.macro_series, macro)
        print(f"Economic data: {len(macro)} rows")


if __name__ == "__main__":
    main()
