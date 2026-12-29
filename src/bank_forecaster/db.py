"""Database tables, connection and the re-runnable write."""

import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    URL,
    BigInteger,
    Boolean,
    Column,
    Connection,
    Date,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import insert

metadata = MetaData()

banks = Table(
    "banks",
    metadata,
    Column("cert", Integer, primary_key=True, autoincrement=False),
    Column("name", Text, nullable=False),
)

# All money columns are in thousands of US dollars, as FDIC reports them.
bank_financials = Table(
    "bank_financials",
    metadata,
    Column("cert", ForeignKey("banks.cert"), primary_key=True),
    Column("quarter_end", Date, primary_key=True),
    Column("available_on", Date, nullable=False),
    Column("reported_name", Text, nullable=False),
    Column("assets", BigInteger),
    # Year-to-date values exactly as reported.
    Column("net_interest_income_ytd", BigInteger),
    Column("noninterest_income_ytd", BigInteger),
    Column("noninterest_expense_ytd", BigInteger),
    # Forecast targets: FDIC's own single-quarter values.
    Column("revenue", BigInteger),
    Column("expense", BigInteger),
    # The same quantities calculated by us from the year-to-date values.
    Column("revenue_from_ytd", BigInteger),
    Column("expense_from_ytd", BigInteger),
    # Flags. They mark rows for attention; they never change the numbers.
    Column("ytd_mismatch", Boolean, nullable=False),
    Column("large_jump", Boolean, nullable=False),
    Column("merged_banks", Text),
)

# One quarter can have many rows: one for each date on which a value was published.
macro_series = Table(
    "macro_series",
    metadata,
    Column("series", Text, primary_key=True),
    Column("quarter_end", Date, primary_key=True),
    Column("available_on", Date, primary_key=True),
    Column("value", Float, nullable=False),
)


def get_engine() -> Engine:
    load_dotenv()
    return create_engine(
        URL.create(
            "postgresql+psycopg",
            username=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            host="localhost",
            port=5432,
            database=os.environ["POSTGRES_DB"],
        )
    )


def upsert(conn: Connection, table: Table, df: pd.DataFrame) -> None:
    """Insert rows; if the primary key already exists, update that row instead."""
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    statement = insert(table)
    key = [column.name for column in table.primary_key]
    updates = {name: statement.excluded[name] for name in df.columns if name not in key}
    conn.execute(statement.on_conflict_do_update(index_elements=key, set_=updates), rows)
