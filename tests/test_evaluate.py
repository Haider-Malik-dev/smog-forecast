import json

import numpy as np
import pandas as pd
import pytest

from smogcast.data import DataError
from smogcast.evaluate import (
    BLANK_WEATHER,
    CHOSEN,
    alerts,
    caught_with_budget,
    compare_mae,
    evaluate,
    fit_forecaster,
    split,
)
from smogcast.features import WEATHER_FEATURES
from smogcast.models import BoostedModel, SameAsToday


@pytest.fixture(scope="module")
def report(table):
    """Every model fitted once: the slow part."""
    return evaluate(table)


def test_the_three_periods_do_not_overlap(table):
    before, calibration, test = split(table)
    assert before.index.max() < calibration.index.min()
    assert calibration.index.max() < test.index.min()
    assert set(calibration.index.year) == {2023}


def test_a_missing_period_is_reported(table):
    with pytest.raises(DataError, match="test period"):
        split(table[table.index.year < 2024])


def test_test_days_never_reach_a_fitted_model(table):
    seen = []

    class Spy(SameAsToday):
        def fit(self, rows):
            seen.append(rows.index.max())
            return self

    before, calibration, test = split(table)
    fit_forecaster(Spy, before, calibration)
    assert max(seen) < test.index.min()
    assert seen[0] < calibration.index.min()


def test_alert_counts():
    actual = np.array([200.0, 130.0, 50.0, 125.42])
    warned = np.array([True, False, True, False])
    result = alerts(actual, warned)
    assert (result["bad_days"], result["warned"], result["caught"]) == (2, 2, 1)
    assert result["recall"] == result["precision"] == 0.5


def test_no_warnings_does_not_divide_by_zero():
    assert alerts(np.array([10.0]), np.array([False]))["precision"] == 0


def test_equal_warnings_go_to_the_most_likely_days():
    actual = np.array([200.0, 50.0, 180.0, 60.0])
    assert caught_with_budget(actual, np.array([0.9, 0.8, 0.3, 0.1]), 2) == 1
    assert caught_with_budget(actual, np.array([0.9, 0.2, 0.3, 0.1]), 2) == 2


def test_interval_for_the_gain_covers_the_true_gap():
    days = pd.date_range("2024-01-01", periods=300, freq="D", tz="Asia/Karachi")
    actual = np.full(300, 100.0)
    noise = np.random.default_rng(0).normal(0, 1, 300)
    low, high = compare_mae(actual, actual + 10 + noise, actual + 4, days)
    assert low < 6 < high
    assert high - low < 1


def test_report_is_complete_and_serialisable(table, report):
    report = json.loads(json.dumps(report))
    assert len(report["models"]) == 6
    best = min(report["models"], key=lambda m: m["mae"])
    assert best["model"] != "usual for the time of year"
    assert all(0 <= m["coverage"] <= 1 for m in report["models"])
    assert report["days"]["test"] == sum(
        1 for d in table.index[table["actual"].notna()] if d.year == 2024
    )


def test_the_saved_model_is_also_scored_without_its_weather(table, report):
    scores = {row["model"]: row for row in report["models"]}
    before, calibration, test = split(table)
    model = fit_forecaster(BoostedModel, before, calibration).model
    blank = model.predict(test.assign(**dict.fromkeys(WEATHER_FEATURES, np.nan)))
    expected = np.abs(blank - test["actual"]).mean()
    assert scores[BLANK_WEATHER]["mae"] == pytest.approx(expected)
    assert scores[BLANK_WEATHER]["mae"] != scores[CHOSEN]["mae"]
