import numpy as np
import pandas as pd
import pytest

from smogcast.data import DataError
from smogcast.models import (
    BoostedModel,
    ErrorSpread,
    LinearModel,
    SameAsToday,
    UsualForSeason,
    band,
)


@pytest.mark.parametrize(
    ("value", "name"),
    [
        (9.0, "good"),
        (9.04, "good"),
        (9.1, "moderate"),
        (55.5, "unhealthy"),
        (125.44, "unhealthy"),
        (125.5, "very unhealthy"),
        (900.0, "hazardous"),
    ],
)
def test_bands_follow_the_epa_table(value, name):
    assert band(value) == name


@pytest.mark.parametrize("make", [SameAsToday, UsualForSeason, LinearModel, BoostedModel])
def test_every_model_gives_one_positive_number_per_row(table, make):
    rows = table[table["actual"].notna()]
    forecast = make().fit(rows).predict(rows)
    assert forecast.shape == (len(rows),)
    assert (forecast > 0).all()


@pytest.mark.parametrize("make", [LinearModel, BoostedModel])
def test_forecasts_can_exceed_the_worst_day_in_training(table, make):
    rows = table[table["actual"].notna()]
    model = make().fit(rows)
    episode = rows.iloc[[200]].copy()
    levels = [c for c in rows if c.startswith("pm_")]
    episode[levels] = episode[levels] * (3 * rows["actual"].max() / episode["pm_24h"].iloc[0])
    assert model.predict(episode)[0] > rows["actual"].max()


@pytest.mark.parametrize("make", [LinearModel, BoostedModel])
def test_missing_weather_is_allowed(table, make):
    rows = table[table["actual"].notna()]
    model = make().fit(rows)
    blank = rows.head(5).assign(wind=np.nan, mixing_night=np.nan)
    assert np.isfinite(model.predict(blank)).all()


def test_season_wraps_around_new_year(table):
    rows = table[table["actual"].notna()]
    model = UsualForSeason().fit(rows)
    first, last = model.table_["lahore", 1], model.table_["lahore", 365]
    assert first == pytest.approx(last, rel=0.1)


@pytest.fixture
def spread():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"city": "lahore", "actual": 100 * np.exp(rng.normal(0, 0.3, 400))})
    return ErrorSpread.from_forecasts(rows, np.full(400, 100.0))


def test_interval_holds_the_promised_share_of_new_days(spread):
    low, high = spread.interval("lahore", 200.0, 0.8)
    fresh = 200 * np.exp(np.random.default_rng(1).normal(0, 0.3, 20000))
    assert np.mean((fresh >= low) & (fresh <= high)) == pytest.approx(0.8, abs=0.04)


def test_chance_rises_with_the_forecast_and_is_never_certain(spread):
    chances = [spread.chance_above("lahore", f) for f in (1, 60, 100, 125.4, 200, 5000)]
    assert chances == sorted(chances)
    assert 0 < chances[0] < 0.01
    assert 0.99 < chances[-1] < 1
    assert chances[3] == pytest.approx(0.5, abs=0.06)


def test_a_city_without_history_is_refused(spread):
    with pytest.raises(DataError, match="multan"):
        spread.interval("multan", 100.0)
