"""Forecasters, and the spread of their past errors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from smogcast.data import DataError
from smogcast.features import CALENDAR_FEATURES, FEATURES, PM_FEATURES, WEATHER_FEATURES

# US EPA, 24-hour PM2.5, table in force since May 2024. Values are the top of each band.
BANDS = [
    (9.0, "good"),
    (35.4, "moderate"),
    (55.4, "unhealthy for sensitive groups"),
    (125.4, "unhealthy"),
    (225.4, "very unhealthy"),
    (float("inf"), "hazardous"),
]
ALERT_LEVEL = 125.4


def band(value: float) -> str:
    # The table is written with one decimal, so 125.44 is still "unhealthy".
    rounded = round(value, 1)
    return next(name for top, name in BANDS if rounded <= top)


class SameAsToday:
    """Tomorrow will be like the last 24 hours. Hard to beat, and free."""

    name = "same as the last 24 hours"

    def fit(self, rows: pd.DataFrame) -> SameAsToday:
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return rows["pm_24h"].to_numpy(dtype=float)


class UsualForSeason:
    """The city's median for the time of year, from the training years."""

    name = "usual for the time of year"
    half_window = 15

    def fit(self, rows: pd.DataFrame) -> UsualForSeason:
        self.table_ = {}
        for city, part in rows.groupby("city"):
            day = part.index.day_of_year.to_numpy()
            for centre in range(1, 367):
                gap = np.abs(day - centre)
                near = np.minimum(gap, 366 - gap) <= self.half_window
                values = part["actual"].to_numpy()
                self.table_[city, centre] = float(np.median(values[near] if near.any() else values))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        keys = zip(rows["city"], rows.index.day_of_year, strict=True)
        return np.array([self.table_[key] for key in keys])


def _design(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model inputs. Pollution levels go in as logs, the older ones relative to the last day."""
    out = rows[columns].copy()
    level = np.log(rows["pm_24h"])
    for name in PM_FEATURES:
        logged = np.log(rows[name].clip(lower=1.0))
        out[name] = logged if name == "pm_24h" else logged - level
    out["city"] = pd.Categorical(rows["city"])
    return out


class _LogChange:
    """Base for models that learn log(tomorrow / last 24 hours).

    Trees cannot predict beyond the values they were trained on. Learning the change instead of
    the level lets the forecast follow a smog episode worse than any in the training years.
    """

    def __init__(self, weather: bool = True, seed: int = 0) -> None:
        self.columns = PM_FEATURES + (WEATHER_FEATURES if weather else []) + CALENDAR_FEATURES
        self.seed = seed

    def fit(self, rows: pd.DataFrame) -> _LogChange:
        self.model_ = self._make()
        self.model_.fit(_design(rows, self.columns), np.log(rows["actual"] / rows["pm_24h"]))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        change = self.model_.predict(_design(rows, self.columns))
        return rows["pm_24h"].to_numpy(dtype=float) * np.exp(change)


class LinearModel(_LogChange):
    name = "ridge regression"

    def _make(self):
        numbers = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler())
        columns = make_column_transformer(
            (numbers, self.columns), (OneHotEncoder(handle_unknown="ignore"), ["city"])
        )
        return make_pipeline(columns, Ridge(alpha=10.0))


class BoostedModel(_LogChange):
    name = "gradient boosting"

    def _make(self):
        return HistGradientBoostingRegressor(
            learning_rate=0.03,
            max_iter=300,
            max_leaf_nodes=12,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features="from_dtype",
            random_state=self.seed,
        )


@dataclass
class ErrorSpread:
    """How far past forecasts were off, per city, used for ranges and for the chance of an alert.

    Errors are kept as log(actual / forecast) from days the model had not seen.
    """

    errors: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_forecasts(cls, rows: pd.DataFrame, forecast: np.ndarray) -> ErrorSpread:
        ratio = pd.Series(np.log(rows["actual"].to_numpy() / forecast), index=rows.index)
        return cls({c: np.sort(part) for c, part in ratio.groupby(rows["city"].to_numpy())})

    def _city(self, city: str) -> np.ndarray:
        if city not in self.errors:
            raise DataError(f"no past errors for {city}; known: {', '.join(sorted(self.errors))}")
        return self.errors[city]

    def interval(self, city: str, forecast: float, coverage: float = 0.8) -> tuple[float, float]:
        errors = self._city(city)
        n = len(errors)
        tail = (1 - coverage) / 2
        # Rank with the small-sample correction from split conformal prediction.
        low = max(int(np.floor(tail * (n + 1))) - 1, 0)
        high = min(int(np.ceil((1 - tail) * (n + 1))) - 1, n - 1)
        return forecast * float(np.exp(errors[low])), forecast * float(np.exp(errors[high]))

    def chance_above(self, city: str, forecast: float, level: float = ALERT_LEVEL) -> float:
        errors = self._city(city)
        above = np.count_nonzero(forecast * np.exp(errors) > level)
        # Never claim 0% or 100% from a few hundred past days.
        return (above + 1) / (len(errors) + 2)


@dataclass
class Forecaster:
    """A fitted model with its error spread: everything `smogcast forecast` needs."""

    model: object
    spread: ErrorSpread
    trained_until: str

    def forecast(self, rows: pd.DataFrame, coverage: float = 0.8) -> pd.DataFrame:
        absent = [name for name in FEATURES if name not in rows]
        if absent:
            raise DataError(f"missing features: {', '.join(absent)}")
        out = []
        middle = self.model.predict(rows)
        for (day, row), value in zip(rows.iterrows(), middle, strict=True):
            low, high = self.spread.interval(row["city"], value, coverage)
            out.append(
                {
                    "day": day.date().isoformat(),
                    "city": row["city"],
                    "pm25": round(float(value), 1),
                    "low": round(low, 1),
                    "high": round(high, 1),
                    "band": band(value),
                    "chance_very_unhealthy": round(self.spread.chance_above(row["city"], value), 3),
                }
            )
        return pd.DataFrame(out)
