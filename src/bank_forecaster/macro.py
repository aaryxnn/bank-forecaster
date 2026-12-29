"""Download economic data and aggregate it to quarters.

Sources (FRED is not used because its terms prohibit machine learning use):
- Federal Reserve Board H.15: fed funds rate, 10-year and 2-year Treasury yields.
- Federal Reserve Board: Gilchrist-Zakrajsek (GZ) corporate credit spread.
- Philadelphia Fed Real-Time Data Set: GDP, unemployment, CPI. Each column is a
  "vintage": the whole series exactly as it was published at that time.
"""

from io import BytesIO

import pandas as pd

from bank_forecaster.download import download
from bank_forecaster.fdic import available_on

H15_URL = (
    "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15"
    "&series=d7e27b7b09a3a7feae95b9c61781fcd8&lastobs=&from=&to="
    "&filetype=csv&label=include&layout=seriescolumn&type=package"
)
GZ_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
PHILLY_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data"
    "/real-time-data/data-files/xlsx/{}.xlsx"
)
FIRST_QUARTER = "1984Q1"  # matches the first FDIC quarter


def monthly_to_quarterly(monthly: pd.DataFrame, min_months: int) -> pd.DataFrame:
    """Average months into quarters; missing if fewer than min_months are present."""
    groups = monthly.groupby(monthly.index.asfreq("Q"))
    return groups.mean().where(groups.count() >= min_months)


def market_rates() -> pd.DataFrame:
    """Market series, one row per quarter. Only complete quarters are kept."""
    h15 = pd.read_csv(BytesIO(download(H15_URL)), skiprows=5, index_col=0, na_values="ND")
    h15.index = pd.PeriodIndex(h15.index, freq="M")
    gz = pd.read_csv(BytesIO(download(GZ_URL)), index_col="date")
    gz.index = pd.PeriodIndex(gz.index, freq="M")
    monthly = pd.DataFrame(
        {
            "fed_funds": h15["RIFSPFF_N.M"],
            "spread_10y_2y": h15["RIFLGFCY10_N.M"] - h15["RIFLGFCY02_N.M"],
            "credit_spread_gz": gz["gz_spread"],
        }
    )
    quarterly = monthly_to_quarterly(monthly, min_months=3)
    quarterly.index.name = "quarter"
    long = quarterly.reset_index().melt("quarter", var_name="series").dropna()
    long["available_on"] = available_on(pd.PeriodIndex(long["quarter"]))
    return long


def read_vintages(file_name: str) -> pd.DataFrame:
    """Read a Philadelphia Fed file: rows are dates, columns are vintage quarters."""
    content = BytesIO(download(PHILLY_URL.format(file_name)))
    df = pd.read_excel(content, index_col="DATE", na_values="#N/A")
    is_quarterly = "Q" in df.index[0]  # "1947:Q1" or "1947:01"
    dates = df.index.str.replace(":", "" if is_quarterly else "-")
    df.index = pd.PeriodIndex(dates, freq="Q" if is_quarterly else "M")
    df.columns = pd.PeriodIndex([vintage_quarter(name) for name in df.columns], freq="Q")
    return df


def vintage_quarter(column: str) -> str:
    """'CPI94Q3' -> '1994Q3'. The first vintages are from 1965."""
    year, quarter = int(column[-4:-2]), column[-2:]
    return f"{1900 + year if year >= 65 else 2000 + year}{quarter}"


def vintages_to_long(quarterly: pd.DataFrame, series: str) -> pd.DataFrame:
    """One row per (quarter, vintage). Vintages are dated at mid-quarter, so we
    treat each one as public from the end of the middle month of its quarter."""
    quarterly = quarterly.rename_axis(index="quarter", columns="vintage")
    long = quarterly.copy().reset_index().melt("quarter", var_name="vintage").dropna()
    long = long[long["quarter"] < long["vintage"]]  # finished quarters only
    long["series"] = series
    long["available_on"] = available_on(pd.PeriodIndex(long["vintage"], freq="Q") - 1)
    return long.drop(columns="vintage")


def gdp_growth(gdp: pd.DataFrame) -> pd.DataFrame:
    """Annualised quarter-on-quarter growth, in percent."""
    return ((gdp / gdp.shift(1)) ** 4 - 1) * 100


def cpi_inflation(cpi: pd.DataFrame) -> pd.DataFrame:
    """Change in the quarterly average from the same quarter last year, in percent."""
    # Two months are enough because October 2025 was never published.
    quarterly = monthly_to_quarterly(cpi, min_months=2)
    return (quarterly / quarterly.shift(4) - 1) * 100


def as_of(macro: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """The economic data exactly as it looked on a date: quarters by series.

    For each quarter this keeps the newest value published on or before the date. If a
    figure was late (GDP for 2025 Q3 and Q4), the last published quarter stands in for it.
    """
    known = macro[macro["available_on"] <= date].sort_values("available_on")
    latest = known.drop_duplicates(["series", "quarter_end"], keep="last")
    table = latest.pivot(index="quarter_end", columns="series", values="value")
    table.index = pd.PeriodIndex(table.index, freq="Q")
    return table.ffill()


def build_macro() -> pd.DataFrame:
    unemployment = monthly_to_quarterly(read_vintages("rucQvMd"), min_months=2)
    df = pd.concat(
        [
            market_rates(),
            vintages_to_long(gdp_growth(read_vintages("ROUTPUTQvQd")), "gdp_growth"),
            vintages_to_long(cpi_inflation(read_vintages("cpiQvMd")), "cpi_inflation"),
            vintages_to_long(unemployment, "unemployment"),
        ]
    )
    df = df[df["quarter"] >= pd.Period(FIRST_QUARTER)]
    df["quarter_end"] = pd.PeriodIndex(df["quarter"]).to_timestamp(how="end").normalize()
    return df[["series", "quarter_end", "available_on", "value"]]
