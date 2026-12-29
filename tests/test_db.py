"""Needs the database: run `docker compose up -d --wait` first."""

import pandas as pd
import pytest
from sqlalchemy import select

from bank_forecaster import db


@pytest.fixture
def conn():
    """A connection whose changes are always rolled back, so real data is untouched."""
    engine = db.get_engine()
    with engine.connect() as connection:
        transaction = connection.begin()
        db.metadata.create_all(connection)
        yield connection
        transaction.rollback()


def test_loading_twice_updates_instead_of_duplicating(conn):
    key = {
        "series": "test_series",
        "quarter_end": pd.Timestamp("2020-03-31"),
        "available_on": pd.Timestamp("2020-05-31"),
    }
    db.upsert(conn, db.macro_series, pd.DataFrame([{**key, "value": 1.0}]))
    db.upsert(conn, db.macro_series, pd.DataFrame([{**key, "value": 2.0}]))
    table = db.macro_series
    values = conn.scalars(select(table.c.value).where(table.c.series == "test_series")).all()
    assert values == [2.0]
