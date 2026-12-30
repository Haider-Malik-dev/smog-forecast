"""Download and clean PM2.5 readings and weather for four stations in Pakistan."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com/"
WEATHER = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Asia/Karachi"

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "boundary_layer_height",
]

# The monitors report -999 when a reading failed. Lahore really does pass 1,000 in November, so
# the upper limit only removes values no reference monitor can measure.
LOWEST, HIGHEST = 0.0, 1985.0

# A monitor that repeats one value for this many hours is stuck, not measuring still air.
STUCK_HOURS = 6


class DataError(ValueError):
    """The input cannot be used for a forecast, with a message that says why."""


@dataclass(frozen=True)
class Station:
    city: str
    openaq_id: int
    latitude: float
    longitude: float


STATIONS = {
    s.city: s
    for s in (
        Station("lahore", 8664, 31.560078, 74.33589),
        Station("karachi", 8156, 24.8415, 67.0091),
        Station("islamabad", 8634, 33.7235, 73.11822),
        Station("peshawar", 8088, 34.00585, 71.53775),
    )
}


def _get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _keys(openaq_id: int) -> list[str]:
    """Every daily file the OpenAQ archive holds for one monitor."""
    query = {
        "list-type": "2",
        "prefix": f"records/csv.gz/locationid={openaq_id}/",
        "max-keys": "1000",
    }
    keys: list[str] = []
    while True:
        page = _get(ARCHIVE + "?" + urllib.parse.urlencode(query)).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", page)
        token = re.search(r"<NextContinuationToken>([^<]+)<", page)
        if not token:
            return keys
        query["continuation-token"] = token[1].replace("&amp;", "&")


def download_readings(station: Station, dest: Path, workers: int = 16) -> Path:
    """Join the station's daily files into one CSV with the columns `datetime` and `value`."""
    with ThreadPoolExecutor(workers) as pool:
        files = pool.map(lambda key: gzip.decompress(_get(ARCHIVE + key)), _keys(station.openaq_id))
        rows = [
            (row["datetime"], row["value"])
            for text in files
            for row in csv.DictReader(io.StringIO(text.decode("utf-8")))
            if row["parameter"] == "pm25"
        ]
    if not rows:
        raise DataError(f"the archive has no PM2.5 readings for {station.city}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["datetime", "value"])
        writer.writerows(rows)
    return dest


def download_weather(station: Station, start: str, end: str, dest: Path) -> Path:
    query = {
        "latitude": station.latitude,
        "longitude": station.longitude,
        "hourly": ",".join(WEATHER_COLUMNS),
        "start_date": start,
        "end_date": end,
        "timezone": TIMEZONE,
    }
    body = _get(WEATHER + "?" + urllib.parse.urlencode(query))
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(json.loads(body)["hourly"]).to_csv(dest, index=False, lineterminator="\n")
    return dest


def _blank_stuck(hourly: pd.Series) -> pd.Series:
    run = (hourly != hourly.shift()).cumsum()
    length = hourly.groupby(run).transform("size")
    return hourly.where((length < STUCK_HOURS) | hourly.isna())


def hourly_readings(raw: pd.DataFrame) -> pd.Series:
    """One value per hour in local time. Failed, impossible and stuck readings become gaps."""
    missing = {"datetime", "value"} - set(raw.columns)
    if missing:
        raise DataError(f"missing columns: {', '.join(sorted(missing))}")
    if raw.empty:
        raise DataError("the file has no readings")
    # Pandas would take a local time without an offset for UTC and move the day by five hours.
    text = raw["datetime"].astype(str)
    bare = ~text.str.contains(r"[T ]\d{2}.*(?:Z|[+-]\d{2}(?::?\d{2})?)$")
    if bare.any():
        example = "2024-12-18T17:00+05:00"
        raise DataError(
            f"datetime needs a time and an offset, like {example}: {text[bare].iloc[0]!r}"
        )
    try:
        stamps = pd.to_datetime(raw["datetime"], utc=True, format="ISO8601")
    except ValueError as error:
        raise DataError(f"datetime must be ISO 8601: {error}") from error
    values = pd.to_numeric(raw["value"], errors="coerce")
    values = values.where((values > LOWEST) & (values < HIGHEST))
    series = pd.Series(values.to_numpy(), index=stamps.dt.tz_convert(TIMEZONE)).sort_index()
    return _blank_stuck(series.resample("h").mean()).rename("pm25")


def load_readings(path: Path) -> pd.Series:
    return hourly_readings(pd.read_csv(path))


def load_weather(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {"time", *WEATHER_COLUMNS} - set(frame.columns)
    if missing:
        raise DataError(f"missing columns: {', '.join(sorted(missing))}")
    index = pd.to_datetime(frame.pop("time")).dt.tz_localize(TIMEZONE)
    return frame[WEATHER_COLUMNS].set_index(index)
