"""Actual against forecast, one small chart per bank."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a screen
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#666666"


def plot_forecasts(data: pd.DataFrame, path: Path) -> None:
    """data holds one model, target and horizon for all banks, with a range if it has one."""
    figure, axes = plt.subplots(5, 2, figsize=(12, 14), sharex=True)
    for axis, (bank, rows) in zip(axes.flat, data.groupby("bank"), strict=True):
        dates = pd.PeriodIndex(rows["quarter"]).to_timestamp()
        for start, end in [("2008-01-01", "2010-01-01"), ("2020-01-01", "2021-01-01")]:
            axis.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#efefef", linewidth=0)
        if "lower" in rows:
            band = (rows["lower"] / 1000, rows["upper"] / 1000)
            axis.fill_between(dates, *band, color=ORANGE, alpha=0.25, linewidth=0, label="Range")
        axis.plot(dates, rows["actual"] / 1000, color=BLUE, linewidth=2, label="Actual")
        axis.plot(dates, rows["forecast"] / 1000, color=ORANGE, linewidth=1.5, label="Forecast")
        axis.set_title(bank, loc="left", fontsize=11, color=INK)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=GRAY, length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)

    first = data.iloc[0]
    quarters = "1 quarter" if first["horizon"] == 1 else f"{first['horizon']} quarters"
    figure.suptitle(
        f"Quarterly {first['target']}: actual and {first['model'].replace('_', ' ')} forecast, "
        f"{quarters} ahead\n$ billions. Each bank has its own scale. Gray: 2008-09 and 2020.",
        x=0.01,
        ha="left",
        color=INK,
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_shap(importance: pd.DataFrame, path: Path) -> None:
    """Average absolute SHAP value of each feature, for each target and horizon."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for axis, (target, horizon) in zip(axes.flat, importance.columns, strict=True):
        values = importance[target, horizon].sort_values()
        axis.barh(values.index.str.replace("_", " "), values, color=BLUE, height=0.6)
        ahead = "1 quarter" if horizon == 1 else f"{horizon} quarters"
        axis.set_title(f"{target.capitalize()}, {ahead} ahead", loc="left", fontsize=11, color=INK)
        axis.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=GRAY, length=0)
        axis.spines[["top", "right", "bottom"]].set_visible(False)
    figure.suptitle(
        "What moves the gradient boosting forecast\n"
        "Average absolute SHAP value in the latest model. 0.01 is about 1% of a bank's base level.",
        x=0.01,
        ha="left",
        color=INK,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(path, dpi=110)
    plt.close(figure)
