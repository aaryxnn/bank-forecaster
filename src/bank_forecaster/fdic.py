"""Download bank financials from the FDIC BankFind Suite API and make them quarterly.

API documentation: https://api.fdic.gov/banks/docs/
"""

import json
from urllib.parse import urlencode

import pandas as pd

from bank_forecaster.download import download

API = "https://api.fdic.gov/banks"

# FDIC certificate number -> name.
BANKS = {
    628: "JPMorgan Chase",
    3510: "Bank of America",
    7213: "Citibank",
    3511: "Wells Fargo",
    6548: "U.S. Bank",
    6384: "PNC",
    9846: "Truist",
    18409: "TD Bank",
    6672: "Fifth Third",
    6560: "Huntington",
}

FIELDS = "CERT,NAME,REPDTE,ASSET,NIM,NONII,NONIX,NIMQ,NONIIQ,NONIXQ"
ROUNDING = 10  # thousands of dollars
LARGE_JUMP = 0.25  # 25% change from the previous quarter


def fetch(endpoint: str, **params) -> list[dict]:
    query = urlencode({**params, "limit": 10_000, "format": "json"})
    payload = json.loads(download(f"{API}/{endpoint}?{query}"))
    rows = [item["data"] for item in payload["data"]]
    if len(rows) != payload["meta"]["total"]:
        raise RuntimeError(f"FDIC {endpoint}: got {len(rows)} of {payload['meta']['total']} rows")
    return rows


def fetch_financials(cert: int) -> list[dict]:
    rows = fetch("financials", filters=f"CERT:{cert}", fields=FIELDS)
    if not rows:
        raise RuntimeError(f"FDIC returned no financials for certificate {cert}")
    return rows


def fetch_mergers(cert: int) -> list[dict]:
    """Banks absorbed by this one. FDIC codes 200-299 are mergers and failures."""
    return fetch(
        "history",
        filters=f"ACQ_CERT:{cert} AND CHANGECODE:[200 TO 299]",
        fields="OUT_INSTNAME,EFFDATE,CHANGECODE",
    )


def ytd_to_quarterly(ytd: pd.Series) -> pd.Series:
    """Turn year-to-date values into single quarters. The index holds quarterly periods.

    Q1 is used as is. Q2-Q4 are this quarter's total minus the previous quarter's.
    If the previous quarter is missing the answer is missing, not a guess.
    """
    every_quarter = pd.period_range(ytd.index.min(), ytd.index.max(), freq="Q")
    full = ytd.reindex(every_quarter)
    quarterly = full - full.shift(1)
    is_q1 = full.index.quarter == 1
    quarterly[is_q1] = full[is_q1]
    return quarterly.reindex(ytd.index)


def available_on(quarters: pd.PeriodIndex) -> pd.DatetimeIndex:
    """Date we assume a quarter's figures are public: two month-ends after it closes."""
    return quarters.to_timestamp(how="end").normalize() + pd.offsets.MonthEnd(2)


def build_financials(rows: list[dict], mergers: list[dict]) -> pd.DataFrame:
    """Combine one bank's raw FDIC rows and mergers into the bank_financials table."""
    raw = pd.DataFrame(rows)
    raw.index = pd.PeriodIndex(pd.to_datetime(raw["REPDTE"], format="%Y%m%d"), freq="Q")
    raw = raw.sort_index()
    if raw.index.has_duplicates:
        raise ValueError(f"Duplicate quarters: {raw.index[raw.index.duplicated()].tolist()}")
    money = raw.columns.drop(["CERT", "NAME", "REPDTE", "ID"], errors="ignore")
    raw[money] = raw[money].astype("Int64")  # whole numbers that may be missing

    df = pd.DataFrame(index=raw.index)
    df["cert"] = raw["CERT"].astype(int)
    df["quarter_end"] = raw.index.to_timestamp(how="end").normalize()
    df["available_on"] = available_on(raw.index)
    df["reported_name"] = raw["NAME"]
    df["assets"] = raw["ASSET"]
    df["net_interest_income_ytd"] = raw["NIM"]
    df["noninterest_income_ytd"] = raw["NONII"]
    df["noninterest_expense_ytd"] = raw["NONIX"]
    df["revenue"] = raw["NIMQ"] + raw["NONIIQ"]
    df["expense"] = raw["NONIXQ"]
    df["revenue_from_ytd"] = ytd_to_quarterly(raw["NIM"] + raw["NONII"])
    df["expense_from_ytd"] = ytd_to_quarterly(raw["NONIX"])

    revenue_gap = (df["revenue"] - df["revenue_from_ytd"]).abs()
    expense_gap = (df["expense"] - df["expense_from_ytd"]).abs()
    df["ytd_mismatch"] = (revenue_gap > ROUNDING).fillna(False) | (expense_gap > ROUNDING).fillna(
        False
    )

    values = df[["assets", "revenue", "expense"]].astype(float)
    change = (values / values.shift(1) - 1).abs()
    df["large_jump"] = (change > LARGE_JUMP).any(axis=1)

    names: dict[pd.Period, set[str]] = {}
    for merger in mergers:
        quarter = pd.Period(merger["EFFDATE"][:10], freq="Q")
        names.setdefault(quarter, set()).add(merger["OUT_INSTNAME"])
    df["merged_banks"] = [
        "; ".join(sorted(names[quarter])) if quarter in names else None for quarter in df.index
    ]
    return df.reset_index(drop=True)
