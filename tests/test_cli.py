import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from smogcast import data
from smogcast.cli import _percent, app
from tests.conftest import make_readings, make_weather

runner = CliRunner()


def write(folder, city, pm):
    pm.dropna().rename("value").rename_axis("datetime").reset_index().assign(
        datetime=lambda f: f["datetime"].map(lambda t: t.isoformat())
    ).to_csv(folder / f"pm25_{city}.csv", index=False)
    weather = make_weather(pm.index).tz_localize(None).rename_axis("time").reset_index()
    weather.assign(time=weather["time"].dt.strftime("%Y-%m-%dT%H:%M")).to_csv(
        folder / f"weather_{city}.csv", index=False
    )


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    folder = tmp_path_factory.mktemp("smog")
    for seed, city in enumerate(data.STATIONS):
        write(folder, city, make_readings("2022-06-01", "2024-03-31 23:00", seed=seed))
    model = folder / "model.joblib"
    result = runner.invoke(app, ["train", "--data", str(folder), "--out", str(model)])
    assert result.exit_code == 0, result.output
    return folder, model


def test_forecast_names_the_day_and_the_range(workspace):
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "lahore, 2024-04-01: about" in result.output
    assert "chance of a very unhealthy day" in result.output


def test_json_carries_the_same_forecast(workspace):
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    made = json.loads(runner.invoke(app, [*args, "--json"]).stdout)
    assert made["day"] == "2024-04-01"
    assert made["issued"] == "2024-03-31T18:00:00+05:00"
    assert made["low"] < made["pm25"] < made["high"]
    assert 0 < made["chance_very_unhealthy"] < 1
    text = runner.invoke(app, args).stdout
    assert f"about {made['pm25']:.0f} ug/m3" in text
    assert f"{made['coverage']:.0%} range {made['low']:.0f} to {made['high']:.0f}" in text
    assert f"({made['band']})" in text


@pytest.mark.parametrize(("today", "warned"), [("2024-04-01", False), ("2024-04-02", True)])
def test_a_forecast_for_a_day_that_has_passed_says_so(workspace, monkeypatch, today, warned):
    folder, model = workspace
    monkeypatch.setattr("smogcast.cli._today", lambda: today)
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert ("this day has passed" in result.stderr) is warned
    assert "2024-03-31" in result.stderr or not warned


def test_a_sensor_that_is_off_at_night_gets_a_warning(workspace, tmp_path):
    model = workspace[1]
    pm = make_readings("2024-03-01", "2024-03-31 23:00")
    for name, kept in (("whole", range(24)), ("days", range(6, 20)), ("short", range(1, 24))):
        write(tmp_path, "lahore", pm.where(pm.index.hour.isin(kept)))
        path = (tmp_path / "pm25_lahore.csv").replace(tmp_path / f"{name}.csv")
        args = ["forecast", str(path), "--city", "lahore", "--model", str(model)]
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert ("only 14 of the 24 hours" in result.stderr) is (name == "days")
        assert ("of the 24 hours" in result.stderr) is (name == "days")


def test_weather_from_another_time_is_not_ignored_in_silence(workspace, tmp_path):
    folder, model = workspace
    write(tmp_path, "lahore", make_readings("2023-03-01", "2023-03-31 23:00"))
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    right = runner.invoke(app, [*args, "--weather", str(folder / "weather_lahore.csv")])
    wrong = runner.invoke(app, [*args, "--weather", str(tmp_path / "weather_lahore.csv")])
    assert "was not used" not in right.stderr
    assert "weather_lahore.csv has nothing for the day before" in wrong.stderr
    assert wrong.stdout == runner.invoke(app, args).stdout


def test_weather_can_be_looked_up_for_the_right_days(workspace, monkeypatch):
    folder, model = workspace
    asked = []

    def answer(url, tries=4):
        asked.append(parse_qs(urlsplit(url).query))
        hourly = pd.read_csv(folder / "weather_lahore.csv")
        hourly = hourly[hourly["time"].between("2024-03-28", "2024-04-01")]
        return json.dumps({"hourly": hourly.to_dict("list")}).encode()

    monkeypatch.setattr(data, "_get", answer)
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    looked_up = runner.invoke(app, [*args, "--fetch-weather"])
    assert looked_up.exit_code == 0, looked_up.output
    assert (asked[0]["start_date"], asked[0]["end_date"]) == (["2024-03-28"], ["2024-03-31"])
    assert asked[0]["latitude"] == [str(data.STATIONS["lahore"].latitude)]
    from_file = runner.invoke(app, [*args, "--weather", str(folder / "weather_lahore.csv")])
    assert looked_up.stdout == from_file.stdout != runner.invoke(app, args).stdout


def test_a_failed_weather_lookup_says_how_to_go_on(workspace, monkeypatch):
    def offline(url, tries=4):
        raise ConnectionResetError("connection lost")

    monkeypatch.setattr(data, "_get", offline)
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    result = runner.invoke(app, [*args, "--fetch-weather"])
    assert result.exit_code == 2
    assert "no weather from Open-Meteo: connection lost" in result.stderr
    assert "readings alone" in result.stderr


@pytest.mark.parametrize("answer", [b"<html>Sign in</html>", b'{"reason": "busy"}', b"{}"])
def test_an_answer_that_is_not_weather_is_no_traceback(workspace, monkeypatch, answer):
    monkeypatch.setattr(data, "_get", lambda url, tries=4: answer)
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "lahore", "--model", str(model)]
    result = runner.invoke(app, [*args, "--fetch-weather"])
    assert result.exit_code == 2
    assert result.stderr.startswith("no weather from Open-Meteo: ")
    assert "readings alone" in result.stderr


def test_a_city_can_be_written_with_a_capital(workspace):
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "Lahore", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("lahore, 2024-04-01: about")


def test_unknown_city_lists_the_known_ones(workspace):
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "multan", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "lahore, karachi" in result.output


def test_download_goes_on_where_it_stopped(tmp_path, monkeypatch):
    fetched, online = [], False

    def readings(station, dest):
        if station.city == "karachi" and not online:
            raise ConnectionResetError("connection lost")
        fetched.append(dest.name)
        return data._write(make_readings("2024-01-01", "2024-01-02").to_frame(), dest)

    monkeypatch.setattr(data, "download_readings", readings)
    monkeypatch.setattr(data, "download_weather", lambda s, first, last, dest: readings(s, dest))
    args = ["download", "--data", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "karachi: download failed: connection lost" in result.stderr
    assert fetched == ["pm25_lahore.csv", "weather_lahore.csv"]

    online = True
    assert runner.invoke(app, args).exit_code == 0
    assert len(fetched) == len(set(fetched)) == 2 * len(data.STATIONS)
    assert not list(tmp_path.glob("*.part"))


def test_evaluate_before_download_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["evaluate", "--data", str(tmp_path)])
    assert result.exit_code == 2
    assert "smogcast download" in result.output


@pytest.mark.parametrize("content", [b"", b"datetime,value\n", b"\xff\xfe\x00"])
def test_a_readings_file_that_cannot_be_used_is_named(workspace, tmp_path, content):
    path = tmp_path / "sensor.csv"
    path.write_bytes(content)
    result = runner.invoke(
        app, ["forecast", str(path), "--city", "lahore", "--model", str(workspace[1])]
    )
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path}: ")


def test_a_missing_model_says_what_to_run(workspace, tmp_path):
    readings = str(workspace[0] / "pm25_lahore.csv")
    args = ["forecast", readings, "--city", "lahore", "--model", str(tmp_path / "none.joblib")]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "smogcast train" in result.stderr


@pytest.mark.parametrize("content", ["cut short", b"", b"not a model", "something else"])
def test_a_model_file_that_cannot_be_used_is_named(workspace, tmp_path, content):
    path = tmp_path / "model.joblib"
    if content == "cut short":
        path.write_bytes(workspace[1].read_bytes()[:20_000])
    elif content == "something else":
        joblib.dump({"city": "lahore"}, path)
    else:
        path.write_bytes(content)
    readings = str(workspace[0] / "pm25_lahore.csv")
    result = runner.invoke(app, ["forecast", readings, "--city", "lahore", "--model", str(path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path} ")
    assert "smogcast train" in result.stderr


def test_training_that_is_stopped_keeps_the_old_model(workspace, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"the old model")

    def stopped(model, target):
        Path(target).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr("smogcast.cli.joblib.dump", stopped)
    monkeypatch.setattr("smogcast.cli.fit_forecaster", lambda *args: None)
    runner.invoke(app, ["train", "--data", str(workspace[0]), "--out", str(path)])
    assert path.read_bytes() == b"the old model"


def test_a_folder_given_as_readings_is_named(workspace):
    folder, model = workspace
    args = ["forecast", str(folder), "--city", "lahore", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{folder}: ")


@pytest.mark.parametrize("first", ["november", "2024-13-01"])
def test_a_mistyped_day_for_the_picture_is_named(workspace, first):
    result = runner.invoke(app, ["figure", "--data", str(workspace[0]), "--first", first])
    assert result.exit_code == 2
    assert first in result.stderr


def test_each_episode_gets_its_own_picture(workspace, tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr("smogcast.figure.draw", lambda *args: drawn.append(args[-1]))
    monkeypatch.chdir(tmp_path)
    for more in ([], ["--city", "karachi", "--first", "2024-12-01", "--last", "2024-12-31"]):
        result = runner.invoke(app, ["figure", "--data", str(workspace[0]), *more])
        assert result.exit_code == 0, result.output
    names = [path.as_posix() for path in drawn]
    assert names == ["reports/lahore_november_2024.png", "reports/karachi_december_2024.png"]


def test_a_picture_of_a_time_without_forecasts_is_refused(workspace, tmp_path):
    args = ["figure", "--data", str(workspace[0]), "--first", "2023-11-01", "--last", "2023-11-30"]
    result = runner.invoke(app, [*args, "--out", str(tmp_path / "x.png")])
    assert result.exit_code == 2
    assert "no measured days for lahore" in result.stderr


@pytest.mark.parametrize("command", ["evaluate", "train"])
def test_a_download_that_was_cut_short_is_explained(command, tmp_path):
    for city in data.STATIONS:
        write(tmp_path, city, make_readings("2022-06-01", "2022-07-15 23:00"))
    result = runner.invoke(app, [command, "--data", str(tmp_path), "--out", str(tmp_path / "x")])
    assert result.exit_code == 2
    assert "no days in the calibration period" in result.stderr


@pytest.mark.parametrize(
    ("chance", "text"), [(0.004, "under 1%"), (0.01, "1%"), (0.5, "50%"), (0.996, "over 99%")]
)
def test_chances_are_never_shown_as_certain(chance, text):
    assert _percent(chance) == text
