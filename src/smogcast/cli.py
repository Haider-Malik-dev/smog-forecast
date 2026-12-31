"""Command line interface."""

from __future__ import annotations

import json
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer

from smogcast import data, features
from smogcast.evaluate import evaluate as run_evaluation
from smogcast.evaluate import fit_forecaster, split
from smogcast.models import BoostedModel

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[Path, typer.Option("--data", help="Folder written by `smogcast download`")]
DEFAULT_DATA = Path("data")
DEFAULT_MODEL = Path("models/smogcast.joblib")

# The monitors stopped publishing to the archive in March 2025.
FIRST_DAY, LAST_DAY = "2019-05-01", "2025-03-31"


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _warn(message: str) -> None:
    typer.echo(f"warning: {message}", err=True)


def _today() -> str:
    return pd.Timestamp.now(data.TIMEZONE).date().isoformat()


def _known(city: str) -> None:
    if city not in data.STATIONS:
        raise _fail(f"unknown city {city}; choose from {', '.join(data.STATIONS)}")


def _read(load, path: Path):
    try:
        return load(path)
    except ValueError as error:  # DataError, and what pandas raises for a file it cannot parse
        raise _fail(f"{path}: {error}") from error


def _split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        return split(table)
    except data.DataError as error:
        raise _fail(f"{error}; the files from `smogcast download` may be cut short") from error


def _look_up_weather(pm: pd.Series, city: str) -> pd.DataFrame:
    """The weather of the evening the forecast is made and the three days before it."""
    evening = features.latest(pm, None, city).index[0] - pd.Timedelta(days=1)
    first, last = ((evening - pd.Timedelta(days=n)).date().isoformat() for n in (3, 0))
    try:
        return data.hourly_weather(data.fetch_weather(data.STATIONS[city], first, last))
    except (OSError, HTTPException) as error:
        raise _fail(
            f"no weather from Open-Meteo: {error}\n"
            "Without --fetch-weather the forecast uses the readings alone."
        ) from error


def _percent(chance: float) -> str:
    """Whole percent, without ever printing 0% or 100% for something that is not certain."""
    if chance < 0.01:
        return "under 1%"
    return "over 99%" if chance > 0.99 else f"{chance:.0%}"


def _table(folder: Path) -> pd.DataFrame:
    parts = []
    for city in data.STATIONS:
        readings, weather = folder / f"pm25_{city}.csv", folder / f"weather_{city}.csv"
        for path in (readings, weather):
            if not path.exists():
                raise _fail(f"{path} not found. Run `smogcast download` first.")
        parts.append(
            features.build(
                _read(data.load_readings, readings), _read(data.load_weather, weather), city
            )
        )
    return pd.concat(parts)


@app.command()
def download(folder: DataPath = DEFAULT_DATA) -> None:
    """Fetch readings and weather for the four cities. Files that are already there are kept."""
    for city, station in data.STATIONS.items():
        readings, weather = folder / f"pm25_{city}.csv", folder / f"weather_{city}.csv"
        try:
            if not readings.exists():
                data.download_readings(station, readings)
            if not weather.exists():
                data.download_weather(station, FIRST_DAY, LAST_DAY, weather)
        except (OSError, HTTPException, data.DataError) as error:
            raise _fail(
                f"{city}: download failed: {error}\n"
                "Run `smogcast download` again to go on; finished files are kept."
            ) from error
        typer.echo(f"{city}: done")


@app.command()
def evaluate(
    folder: DataPath = DEFAULT_DATA,
    out: Annotated[Path, typer.Option(help="Where to write the scores")] = Path(
        "reports/scores.json"
    ),
) -> None:
    """Score every model on 2024 and early 2025, which none of them has seen."""
    table = _table(folder)
    _split(table)  # says what is missing before the long part starts
    report = run_evaluation(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = ["model", "mae", "smog_mae", "rmse", "coverage", "brier"]
    typer.echo(pd.DataFrame(report["models"])[shown].round(3).to_string(index=False))
    for name, (low, high) in report["mae_gain_over_baseline_95pct"].items():
        typer.echo(f"MAE saved by {name}: 95% interval {low:.2f} to {high:.2f}")
    typer.echo(f"saved {out}")


@app.command()
def figure(
    folder: DataPath = DEFAULT_DATA,
    city: str = "lahore",
    first: str = "2024-11-01",
    last: str = "2024-11-30",
    out: Annotated[
        Path | None, typer.Option(help="Default: reports/<city>_<month>_<year>.png")
    ] = None,
) -> None:
    """Draw forecasts against measurements for one episode. Needs matplotlib, see the README."""
    from smogcast.figure import draw

    _known(city)
    # Named after what it shows, so another episode does not replace the one in the README.
    out = out or Path("reports") / f"{city}_{pd.Timestamp(first):%B_%Y}.png".lower()
    try:
        typer.echo(f"saved {draw(_table(folder), city, first, last, out)}")
    except data.DataError as error:
        raise _fail(str(error)) from error


@app.command()
def train(folder: DataPath = DEFAULT_DATA, out: Path = DEFAULT_MODEL) -> None:
    """Fit the boosted model on every day available and save it.

    The error spread comes from the last 15 months, forecast by a model that had not seen them.
    """
    before, calibration, test = _split(_table(folder))
    forecaster = fit_forecaster(BoostedModel, pd.concat([before, calibration]), test)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forecaster, out)
    typer.echo(f"saved {out}, trained until {forecaster.trained_until}")


@app.command()
def forecast(
    readings: Annotated[Path, typer.Argument(help="CSV with the columns datetime and value")],
    city: Annotated[str, typer.Option(help=", ".join(data.STATIONS))],
    weather: Annotated[
        Path | None, typer.Option(help="Hourly weather in the format `download` writes")
    ] = None,
    fetch_weather: Annotated[
        bool, typer.Option("--fetch-weather", help="Look the weather up at Open-Meteo instead")
    ] = False,
    model: Path = DEFAULT_MODEL,
    coverage: Annotated[float, typer.Option(min=0.5, max=0.95, help="Share of days inside")] = 0.8,
    as_json: Annotated[bool, typer.Option("--json", help="One JSON object, for a script")] = False,
) -> None:
    """Forecast tomorrow from your own hourly readings, as of the latest 6 pm in the file."""
    _known(city)
    if weather and fetch_weather:
        raise _fail("use either --weather or --fetch-weather")
    for path in (readings, *([weather] if weather else [])):
        if not path.exists():
            raise _fail(f"{path} not found")
    if not model.exists():
        raise _fail(f"{model} not found. Run `smogcast train` first.")
    pm = _read(data.load_readings, readings)
    past_weather = _read(data.load_weather, weather) if weather else None
    try:
        if fetch_weather:
            past_weather = _look_up_weather(pm, city)
        rows = features.latest(pm, past_weather, city)
        result = joblib.load(model).forecast(rows, coverage).iloc[0]
    except data.DataError as error:
        raise _fail(str(error)) from error
    if weather and rows[features.WEATHER_FEATURES].isna().all(axis=None):
        _warn(f"{weather} has nothing for the day before this forecast, so it was not used")
    if result.day < _today():
        evening = rows.index[0] - pd.Timedelta(days=1)
        _warn(f"this day has passed; the last usable 6 pm in the file is on {evening:%Y-%m-%d}")
    if as_json:
        issued = rows.index[0] - pd.Timedelta(hours=24 - features.ISSUE_HOUR)
        typer.echo(
            json.dumps({**result.to_dict(), "coverage": coverage, "issued": issued.isoformat()})
        )
        return
    typer.echo(
        f"{result.city}, {result.day}: about {result.pm25:.0f} ug/m3 PM2.5, "
        f"{coverage:.0%} range {result.low:.0f} to {result.high:.0f} ({result.band})"
    )
    typer.echo(f"chance of a very unhealthy day or worse: {_percent(result.chance_very_unhealthy)}")


if __name__ == "__main__":
    app()
