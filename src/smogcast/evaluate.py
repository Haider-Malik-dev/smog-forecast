"""Score every model on days later than anything it was trained or calibrated on."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smogcast.data import DataError
from smogcast.features import WEATHER_FEATURES
from smogcast.models import (
    ALERT_LEVEL,
    BoostedModel,
    ErrorSpread,
    Forecaster,
    LinearModel,
    SameAsToday,
    UsualForSeason,
)

# Error ranges come from 2023. Nothing in the test period reaches a model or a range.
CALIBRATION_START = "2023-01-01"
TEST_START = "2024-01-01"
SMOG_MONTHS = (10, 11, 12, 1, 2)

# Warn when the chance of a very unhealthy day reaches this. One third means that missing such a
# day is treated as twice as bad as a needless warning.
WARN_AT = {"more_likely_than_not": 0.5, "cautious": 1 / 3}


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    known = table[table["actual"].notna()].sort_index(kind="stable")
    zone = known.index.tz
    calibration, test = (pd.Timestamp(d, tz=zone) for d in (CALIBRATION_START, TEST_START))
    parts = (
        known[known.index < calibration],
        known[(known.index >= calibration) & (known.index < test)],
        known[known.index >= test],
    )
    names = ("training", "calibration", "test")
    for name, part in zip(names, parts, strict=True):
        if part.empty:
            raise DataError(f"no days in the {name} period")
    return parts


def fit_forecaster(make, before: pd.DataFrame, calibration: pd.DataFrame) -> Forecaster:
    """Measure errors on the calibration year, then refit with that year included."""
    spread = ErrorSpread.from_forecasts(calibration, make().fit(before).predict(calibration))
    everything = pd.concat([before, calibration]).sort_index(kind="stable")
    until = everything.index.max().date().isoformat()
    return Forecaster(make().fit(everything), spread, until)


def errors(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    gap = forecast - actual
    return {
        "mae": float(np.mean(np.abs(gap))),
        "rmse": float(np.sqrt(np.mean(gap**2))),
        "bias": float(np.mean(gap)),
    }


def alerts(actual: np.ndarray, warned: np.ndarray) -> dict[str, float | int]:
    bad = np.round(actual, 1) > ALERT_LEVEL
    hits = int(np.sum(bad & warned))
    return {
        "bad_days": int(bad.sum()),
        "warned": int(warned.sum()),
        "caught": hits,
        "recall": hits / max(int(bad.sum()), 1),
        "precision": hits / max(int(warned.sum()), 1),
    }


def caught_with_budget(actual: np.ndarray, chance: np.ndarray, warnings: int) -> int:
    """Bad days caught if every model may warn on the same number of days."""
    bad = np.round(actual, 1) > ALERT_LEVEL
    return int(bad[np.argsort(-chance, kind="stable")[:warnings]].sum())


def compare_mae(
    actual: np.ndarray, first: np.ndarray, second: np.ndarray, days: pd.DatetimeIndex, seed: int = 0
) -> tuple[float, float]:
    """95% interval for MAE(first) - MAE(second), resampling whole weeks.

    Smog episodes last for days and hit several cities at once, so days are not independent.
    """
    gap = np.abs(first - actual) - np.abs(second - actual)
    week = (days.tz_localize(None) - pd.Timestamp("2000-01-03")).days // 7
    totals = pd.DataFrame({"gap": gap, "n": 1}).groupby(np.asarray(week)).sum().to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(totals), size=(2000, len(totals)))
    sums = totals[picks].sum(axis=1)
    low, high = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return float(low), float(high)


CANDIDATES = {
    "same as the last 24 hours": SameAsToday,
    "usual for the time of year": UsualForSeason,
    "ridge regression": LinearModel,
    "gradient boosting, no weather": lambda: BoostedModel(weather=False),
    "gradient boosting": BoostedModel,
}
BASELINE = "same as the last 24 hours"
CHOSEN = "gradient boosting"
# The model that `smogcast train` saves, given readings and no weather, as `forecast` allows.
BLANK_WEATHER = "gradient boosting, weather file left out"


def evaluate(table: pd.DataFrame, coverage: float = 0.8) -> dict:
    before, calibration, test = split(table)
    actual = test["actual"].to_numpy()
    smog = np.isin(test.index.month, SMOG_MONTHS)
    report: dict = {
        "days": {"training": len(before), "calibration": len(calibration), "test": len(test)},
        "smog_season_days": int(smog.sum()),
        "first_test_day": test.index.min().date().isoformat(),
        "last_test_day": test.index.max().date().isoformat(),
        "models": [],
    }
    bad_days = int(np.sum(np.round(actual, 1) > ALERT_LEVEL))
    fitted = {name: fit_forecaster(make, before, calibration) for name, make in CANDIDATES.items()}
    runs = [(name, name, test) for name in CANDIDATES]
    runs.append((BLANK_WEATHER, CHOSEN, test.assign(**dict.fromkeys(WEATHER_FEATURES, np.nan))))
    forecasts = {}
    for name, candidate, rows in runs:
        make, forecaster = CANDIDATES[candidate], fitted[candidate]
        middle = forecasts[name] = forecaster.model.predict(rows)
        cities = test["city"].to_numpy()
        pairs = list(zip(cities, middle, strict=True))
        ranges = np.array([forecaster.spread.interval(c, m, coverage) for c, m in pairs])
        chance = np.array([forecaster.spread.chance_above(c, m) for c, m in pairs])
        inside = (actual >= ranges[:, 0]) & (actual <= ranges[:, 1])
        bad = np.round(actual, 1) > ALERT_LEVEL
        report["models"].append(
            {
                "model": name,
                "calibration_mae": errors(
                    calibration["actual"].to_numpy(), make().fit(before).predict(calibration)
                )["mae"],
                **errors(actual, middle),
                "smog_mae": errors(actual[smog], middle[smog])["mae"],
                "coverage": float(inside.mean()),
                "smog_coverage": float(inside[smog].mean()),
                "width": float(np.mean(ranges[:, 1] - ranges[:, 0])),
                "brier": float(np.mean((chance - bad) ** 2)),
                "alerts": {name: alerts(actual, chance >= at) for name, at in WARN_AT.items()},
                "caught_with_equal_warnings": caught_with_budget(actual, chance, bad_days),
                "city_mae": {
                    city: errors(actual[cities == city], middle[cities == city])["mae"]
                    for city in sorted(set(cities))
                },
            }
        )
    report["mae_gain_over_baseline_95pct"] = {
        name: compare_mae(actual, forecasts[BASELINE], values, test.index)
        for name, values in forecasts.items()
        if name != BASELINE
    }
    report["weather_gain_95pct"] = compare_mae(
        actual,
        forecasts["gradient boosting, no weather"],
        forecasts[CHOSEN],
        test.index,
    )
    return report
