"""One smog episode: what was forecast the evening before, and what was measured."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from smogcast.data import DataError
from smogcast.evaluate import TEST_START, fit_forecaster, split
from smogcast.models import ALERT_LEVEL, BoostedModel

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
FORECAST, RANGE = "#257de0", "#cce3fd"


def draw(table: pd.DataFrame, city: str, first: str, last: str, out: Path) -> Path:
    before, calibration, test = split(table)
    rows = test[test["city"] == city].loc[first:last]
    if rows.empty:
        raise DataError(
            f"no measured days for {city} from {first} to {last}; "
            f"the test period starts on {TEST_START}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    made = fit_forecaster(BoostedModel, before, calibration).forecast(rows)
    days = pd.to_datetime(made["day"])

    figure, axes = plt.subplots(figsize=(9, 4.4), dpi=160)
    axes.fill_between(days, made["low"], made["high"], color=RANGE, lw=0, label="80% range")
    axes.plot(days, made["pm25"], color=FORECAST, lw=2, label="Forecast at 6 pm the day before")
    axes.plot(days, rows["actual"], color=INK, lw=2, marker="o", ms=4, label="Measured")
    axes.axhline(ALERT_LEVEL, color=MUTED, lw=1, ls=(0, (4, 3)))
    axes.annotate(
        "very unhealthy above this line",
        (days.iloc[-1], ALERT_LEVEL),
        xytext=(0, -14),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    axes.set_ylim(0)
    axes.margins(x=0.01)
    axes.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes.set_ylabel("PM2.5, daily mean (µg/m³)", color=MUTED)
    axes.set_title(
        f"{city.title()}, {pd.Timestamp(first):%B %Y}", loc="left", color=INK, fontsize=13, pad=34
    )
    axes.legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False, labelcolor=MUTED
    )
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#c2c2c2")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return out
