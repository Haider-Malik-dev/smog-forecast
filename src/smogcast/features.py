"""One row per evening: what was known at 6 pm, and how the next day turned out."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smogcast.data import ISSUE_HOUR, DataError

# A daily mean from fewer hours than this can miss the night, when smog is at its worst.
MIN_HOURS = 18

PM_FEATURES = ["pm_3h", "pm_24h", "pm_before", "pm_72h", "pm_week", "pm_high", "pm_low"]
WEATHER_FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "pressure_change",
    "wind",
    "wind_east",
    "wind_north",
    "rain",
    "mixing_day",
    "mixing_night",
]
CALENDAR_FEATURES = ["season_sin", "season_cos", "sunday"]
FEATURES = PM_FEATURES + WEATHER_FEATURES + CALENDAR_FEATURES


def daily_means(pm: pd.Series) -> pd.Series:
    """Calendar-day means in local time, empty where too few hours were measured."""
    days = pm.resample("D")
    return days.mean().where(days.count() >= MIN_HOURS)


def _trailing(series: pd.Series, hours: int, how: str, skip: int = 0) -> pd.Series:
    """Statistic over the `hours` before each time stamp, which is itself left out.

    A reading stamped 18:00 may cover the hour that starts then, so a forecast issued at 18:00
    must not see it.
    """
    window = series.shift(1 + skip).rolling(hours, min_periods=max(1, hours // 2))
    return getattr(window, how)()


def hours_measured(pm: pd.Series, day: pd.Timestamp) -> int:
    """How many of the 24 hours before the forecast for `day` have a reading."""
    evening = day - pd.Timedelta(hours=24 - ISSUE_HOUR)
    return int(pm[(pm.index >= evening - pd.Timedelta(days=1)) & (pm.index < evening)].count())


def _pm_features(pm: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pm_3h": _trailing(pm, 3, "mean"),
            "pm_24h": _trailing(pm, 24, "mean"),
            "pm_before": _trailing(pm, 24, "mean", skip=24),
            "pm_72h": _trailing(pm, 72, "mean"),
            "pm_week": _trailing(pm, 168, "mean"),
            "pm_high": _trailing(pm, 24, "max"),
            "pm_low": _trailing(pm, 24, "min"),
        }
    )


def _weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    # Wind direction is where the wind comes from, in degrees, so it cannot be averaged directly.
    angle = np.deg2rad(weather["wind_direction_10m"])
    hours = weather.index.hour
    mixing = weather["boundary_layer_height"]
    pressure = _trailing(weather["surface_pressure"], 24, "mean")
    return pd.DataFrame(
        {
            "temperature": _trailing(weather["temperature_2m"], 24, "mean"),
            "humidity": _trailing(weather["relative_humidity_2m"], 24, "mean"),
            "pressure": pressure,
            "pressure_change": pressure - pressure.shift(24),
            "wind": _trailing(weather["wind_speed_10m"], 24, "mean"),
            "wind_east": _trailing(weather["wind_speed_10m"] * np.sin(angle), 24, "mean"),
            "wind_north": _trailing(weather["wind_speed_10m"] * np.cos(angle), 24, "mean"),
            "rain": _trailing(weather["precipitation"], 24, "sum"),
            "mixing_day": mixing.where((hours >= 11) & (hours < 17))
            .shift(1)
            .rolling(24, min_periods=1)
            .mean(),
            "mixing_night": mixing.where(hours < 6).shift(1).rolling(24, min_periods=1).mean(),
        }
    )


def build(pm: pd.Series, weather: pd.DataFrame | None, city: str) -> pd.DataFrame:
    """Rows indexed by the day being forecast, with `actual` empty where it was not measured."""
    if pm.index.tz is None:
        raise DataError("readings need a time zone")
    table = _pm_features(pm)
    if weather is None:
        table[WEATHER_FEATURES] = np.nan
    else:
        # Files joined end to end often share a few hours. Keep the later copy of each.
        weather = weather[~weather.index.duplicated(keep="last")]
        table = table.join(_weather_features(weather.reindex(pm.index)))
    evenings = table[table.index.hour == ISSUE_HOUR]
    target = evenings.index.normalize() + pd.DateOffset(days=1)
    evenings = evenings.set_index(target).rename_axis("day")

    angle = 2 * np.pi * target.day_of_year / 365.25
    evenings = evenings.assign(
        season_sin=np.sin(angle),
        season_cos=np.cos(angle),
        sunday=(target.day_of_week == 6).astype(float),
        city=city,
        actual=daily_means(pm).reindex(target).to_numpy(),
    )
    # Without the last day there is nothing to forecast from.
    return evenings[evenings["pm_24h"].notna() & evenings["pm_3h"].notna()]


def latest(pm: pd.Series, weather: pd.DataFrame | None, city: str) -> pd.DataFrame:
    """The row for the day after the last 6 pm the readings reach.

    An old file gives an old forecast, so the caller has to check the day it is for.
    """
    measured = pm.dropna()
    if measured.empty:
        raise DataError("no usable readings in the file")
    # The 17:00 reading is the last one a 6 pm forecast may use, so extend to the next hour.
    end = measured.index.max() + pd.Timedelta(hours=1)
    pm = pm.reindex(pd.date_range(pm.index.min(), end, freq="h", name=pm.index.name))
    rows = build(pm, weather, city)
    if rows.empty:
        raise DataError(
            "not enough readings: a forecast needs at least 12 of the 24 hours before 6 pm, "
            "and one of the last three"
        )
    return rows.iloc[[-1]]
