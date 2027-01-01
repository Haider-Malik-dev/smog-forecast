import io
from http.client import IncompleteRead

import numpy as np
import pandas as pd
import pytest

from smogcast import data
from smogcast.data import DataError, hourly_readings


def raw(values, start="2024-01-01T00:00:00+05:00"):
    stamps = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"datetime": [s.isoformat() for s in stamps], "value": values})


def test_failed_and_impossible_readings_become_gaps():
    hourly = hourly_readings(raw([50.0, -999.0, 0.0, 5000.0, 61.0]))
    assert hourly.isna().tolist() == [False, True, True, True, False]


def test_a_real_smog_peak_is_kept():
    assert hourly_readings(raw([900.0, 1100.0, 1050.0])).max() == 1100.0


def test_a_stuck_monitor_is_blanked_but_a_short_plateau_is_not():
    hourly = hourly_readings(raw([40.0] * 5 + [41.0] + [77.0] * 6 + [42.0]))
    assert hourly.iloc[:6].notna().all()
    assert hourly.iloc[6:12].isna().all()
    assert hourly.iloc[12] == 42.0


def test_utc_and_local_stamps_land_on_the_same_hour():
    local = hourly_readings(raw([50.0, 60.0], "2024-01-01T05:00:00+05:00"))
    utc = hourly_readings(raw([50.0, 60.0], "2024-01-01T00:00:00+00:00"))
    pd.testing.assert_series_equal(local, utc)
    assert local.index[0].hour == 5


@pytest.mark.parametrize("stamp", ["2024-12-18T17:00:00", "2024-12-18 17:00", "2024-12-18"])
def test_a_time_without_an_offset_is_not_taken_for_utc(stamp):
    frame = raw([50.0, 60.0], "2024-12-18T16:00:00+05:00")
    frame.loc[1, "datetime"] = stamp
    with pytest.raises(DataError, match=f"needs a time and an offset.*'{stamp}'"):
        hourly_readings(frame)


@pytest.mark.parametrize("stamp", ["2024-12-18T12:00:00Z", "2024-12-18 17:00+0500"])
def test_other_ways_to_write_an_offset_are_read(stamp):
    hourly = hourly_readings(pd.DataFrame({"datetime": [stamp], "value": [50.0]}))
    assert hourly.index[0].isoformat() == "2024-12-18T17:00:00+05:00"


def test_local_time_sold_as_utc_is_noticed(monkeypatch):
    monkeypatch.setattr(data, "_now", lambda: pd.Timestamp("2024-12-18T17:30:00+05:00"))
    right = raw([50.0, 60.0], "2024-12-18T16:00:00+05:00")
    assert len(hourly_readings(right)) == 2
    wrong = right.assign(datetime=right["datetime"].str.replace("+05:00", "Z"))
    with pytest.raises(DataError, match=r"in the future: '2024-12-18T16:00:00Z'.*offset"):
        hourly_readings(wrong)


@pytest.mark.parametrize("lost", ["0001-01-01T00:00:00Z", "1970-01-01T00:00:00Z"])
def test_readings_of_a_sensor_without_a_clock_are_left_out(lost):
    good = raw([50.0, 60.0])
    messy = pd.concat([pd.DataFrame({"datetime": [lost], "value": [900.0]}), good])
    pd.testing.assert_series_equal(hourly_readings(messy), hourly_readings(good))
    with pytest.raises(DataError, match="before 2000"):
        hourly_readings(messy.head(1))


def test_other_things_a_sensor_measures_are_not_mixed_in():
    air = raw([180.0, 190.0]).assign(parameter="pm25")
    others = [
        raw([value] * 2).assign(parameter=name)
        for name, value in (("pm10", 300.0), ("temperature", 14.0), ("relativehumidity", 71.0))
    ]
    mixed = pd.concat([*others, air])
    assert hourly_readings(mixed).tolist() == [180.0, 190.0]
    with pytest.raises(DataError, match="only pm10, relativehumidity, temperature"):
        hourly_readings(pd.concat(others))


def test_duplicates_and_shuffled_rows_do_not_matter():
    frame = raw([50.0, 60.0, 70.0])
    messy = pd.concat([frame, frame.iloc[[1]]]).sample(frac=1, random_state=1)
    pd.testing.assert_series_equal(hourly_readings(frame), hourly_readings(messy))


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"time": ["2024-01-01"], "value": [1.0]}), "missing columns: datetime"),
        (pd.DataFrame({"datetime": [], "value": []}), "no readings"),
        (pd.DataFrame({"datetime": ["yesterday"], "value": [1.0]}), "offset.*'yesterday'"),
        (pd.DataFrame({"datetime": ["18/12/2024 17:00+05:00"], "value": [1.0]}), "ISO 8601"),
    ],
)
def test_bad_files_are_refused_with_a_reason(frame, message):
    with pytest.raises(DataError, match=message):
        hourly_readings(frame)


class Dropped:
    """A response whose connection breaks while the body is read."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        raise self.error


@pytest.mark.parametrize("error", [ConnectionResetError("reset"), IncompleteRead(b"half")])
def test_a_connection_that_drops_halfway_is_tried_again(monkeypatch, error):
    broken = Dropped()
    broken.error = error
    answers = iter([broken, io.BytesIO(b"whole")])
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: next(answers))
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    assert data._get("https://example.com/file") == b"whole"


def test_archive_listing_follows_every_page(monkeypatch):
    pages = iter(
        [
            b"<Key>a.csv.gz</Key><NextContinuationToken>x&amp;y=</NextContinuationToken>",
            b"<Key>b.csv.gz</Key>",
        ]
    )
    urls = []

    def fake(url, tries=4):
        urls.append(url)
        return next(pages)

    monkeypatch.setattr(data, "_get", fake)
    assert data._keys(1) == ["a.csv.gz", "b.csv.gz"]
    assert "continuation-token=x%26y%3D" in urls[1]


def weather(times, **cells):
    return pd.DataFrame({"time": times, **dict.fromkeys(data.WEATHER_COLUMNS, 1.0), **cells})


@pytest.mark.parametrize(
    "stamp", ["2024-12-18T17:00", "2024-12-18 17:00:00+05:00", "2024-12-18T12:00Z"]
)
def test_weather_times_mean_the_same_hour_with_or_without_an_offset(stamp):
    hourly = data.hourly_weather(weather([stamp]))
    assert hourly.index[0] == pd.Timestamp("2024-12-18T17:00+05:00")
    assert hourly.index[0].hour == 17


def test_words_in_the_weather_become_gaps():
    hourly = data.hourly_weather(weather(["2024-12-18T17:00"], precipitation="none"))
    assert hourly["precipitation"].isna().all()
    assert hourly["temperature_2m"].tolist() == [1.0]


@pytest.mark.parametrize(
    "times", [["yesterday"], ["2024-12-18T17:00+05:00", "2024-12-18T17:00+04:00"]]
)
def test_weather_times_that_cannot_be_read_are_refused(times):
    with pytest.raises(DataError, match="time must be ISO 8601"):
        data.hourly_weather(weather(times))


def test_weather_must_have_every_column(tmp_path):
    path = tmp_path / "w.csv"
    pd.DataFrame({"time": ["2024-01-01T00:00"], "temperature_2m": [np.nan]}).to_csv(path)
    with pytest.raises(DataError, match="boundary_layer_height"):
        data.load_weather(path)
