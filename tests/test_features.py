import numpy as np
import pandas as pd
import pytest

from smogcast import features
from smogcast.data import DataError, hourly_readings
from tests.conftest import make_readings, make_weather


@pytest.fixture
def pm():
    return make_readings("2024-01-01", "2024-01-31 23:00")


def test_nothing_after_six_pm_reaches_the_features(pm):
    weather = make_weather(pm.index)
    day = pd.Timestamp("2024-01-20", tz=pm.index.tz)
    evening = day - pd.Timedelta(hours=6)
    before = features.build(pm, weather, "lahore").loc[day, features.FEATURES]

    future_pm, future_weather = pm.copy(), weather.copy()
    future_pm[pm.index >= evening] = 999.0
    future_weather.loc[pm.index >= evening] = 999.0
    changed = features.build(future_pm, future_weather, "lahore")
    pd.testing.assert_series_equal(before, changed.loc[day, features.FEATURES])
    # The same change must show up a day later, or this test would pass on constant features.
    assert changed.loc[day + pd.Timedelta(days=1), "pm_high"] == 999.0


def test_a_monitor_that_sticks_overnight_is_not_noticed_early(pm):
    evening = pd.Timestamp("2024-01-19 18:00", tz=pm.index.tz)
    stuck = pm.copy()
    stuck[(pm.index >= evening - pd.Timedelta(hours=3)) & (pm.index < evening)] = 70.0
    later = stuck.copy()
    later[(pm.index >= evening) & (pm.index < evening + pd.Timedelta(hours=9))] = 70.0

    def inputs(readings, day):
        raw = readings.rename("value").rename_axis("datetime").reset_index()
        hourly = hourly_readings(raw.assign(datetime=raw["datetime"].map(lambda t: t.isoformat())))
        return features.build(hourly, None, "lahore").loc[day, features.PM_FEATURES]

    pd.testing.assert_series_equal(inputs(later, "2024-01-20"), inputs(stuck, "2024-01-20"))
    # By the next evening the run is known, and its night hours are gone.
    night = later.mask((pm.index >= evening) & (pm.index < evening + pd.Timedelta(hours=9)))
    assert inputs(later, "2024-01-21")["pm_24h"] == pytest.approx(
        night[night.index >= evening].iloc[:24].mean()
    )


def test_the_hour_before_six_pm_does_reach_them(pm):
    day = pd.Timestamp("2024-01-20", tz=pm.index.tz)
    last = day - pd.Timedelta(hours=7)
    bumped = pm.copy()
    bumped[last] += 300
    before = features.build(pm, None, "lahore").loc[day, "pm_3h"]
    assert features.build(bumped, None, "lahore").loc[day, "pm_3h"] == pytest.approx(before + 100)


def test_the_target_is_the_calendar_day_after(pm):
    rows = features.build(pm, None, "lahore")
    day = pd.Timestamp("2024-01-20", tz=pm.index.tz)
    assert rows.loc[day, "actual"] == pytest.approx(pm.loc["2024-01-20"].mean())


def test_a_day_with_too_few_hours_has_no_target(pm):
    gap = (pm.index >= "2024-01-20 00:00+05:00") & (pm.index < "2024-01-20 07:00+05:00")
    rows = features.build(pm.mask(gap), None, "lahore")
    assert np.isnan(rows.loc[pd.Timestamp("2024-01-20", tz=pm.index.tz), "actual"])


def test_north_wind_averages_to_north_across_zero_degrees(pm):
    weather = make_weather(pm.index)
    weather["wind_speed_10m"] = 10.0
    weather["wind_direction_10m"] = np.where(np.arange(len(pm)) % 2, 350.0, 10.0)
    row = features.build(pm, weather, "lahore").iloc[-1]
    assert row["wind_north"] == pytest.approx(10 * np.cos(np.deg2rad(10)))
    assert row["wind_east"] == pytest.approx(0, abs=1e-9)


def test_weather_files_that_overlap_can_be_joined(pm):
    weather = make_weather(pm.index)
    joined = pd.concat([weather, weather.tail(48)])
    pd.testing.assert_frame_equal(
        features.build(pm, joined, "lahore"), features.build(pm, weather, "lahore")
    )


def test_latest_forecasts_the_day_after_the_last_evening(pm):
    until_five = pm[pm.index <= "2024-01-25 17:00+05:00"]
    assert features.latest(until_five, None, "lahore").index[0].date().isoformat() == "2024-01-26"
    until_four = pm[pm.index <= "2024-01-25 16:00+05:00"]
    assert features.latest(until_four, None, "lahore").index[0].date().isoformat() == "2024-01-25"


def test_latest_explains_a_file_that_is_too_short(pm):
    with pytest.raises(DataError, match="at least 12 of the 24 hours"):
        features.latest(pm.iloc[10:18], None, "lahore")
