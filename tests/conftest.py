"""Invented readings and weather, so the tests need no download."""

import numpy as np
import pandas as pd
import pytest

from smogcast import features
from smogcast.data import TIMEZONE, WEATHER_COLUMNS

CITIES = ("lahore", "karachi")


def make_weather(index: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.uniform(1, 10, size=(len(index), len(WEATHER_COLUMNS)))
    frame = pd.DataFrame(values, index=index, columns=WEATHER_COLUMNS)
    frame["wind_direction_10m"] = rng.uniform(0, 360, len(index))
    return frame


def make_readings(start: str, end: str, level: float = 60.0, seed: int = 0) -> pd.Series:
    """Smoggy winters, clean summers, and an autocorrelated day-to-day wobble."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, end, freq="h", tz=TIMEZONE)
    days = (index.normalize() - index[0].normalize()).days.to_numpy()
    wobble = np.zeros(days.max() + 1)
    for i in range(1, len(wobble)):
        wobble[i] = 0.7 * wobble[i - 1] + rng.normal(0, 0.25)
    season = 0.7 * np.cos(2 * np.pi * index.day_of_year / 365.25)
    noise = rng.normal(0, 0.1, len(index))
    return pd.Series(level * np.exp(season + wobble[days] + noise), index=index, name="pm25")


@pytest.fixture(scope="session")
def table() -> pd.DataFrame:
    parts = []
    for seed, city in enumerate(CITIES):
        pm = make_readings("2022-01-01", "2024-04-30 23:00", level=60 + 30 * seed, seed=seed)
        parts.append(features.build(pm, make_weather(pm.index, seed), city))
    return pd.concat(parts)
