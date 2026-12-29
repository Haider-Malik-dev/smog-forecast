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


def test_unknown_city_lists_the_known_ones(workspace):
    folder, model = workspace
    args = ["forecast", str(folder / "pm25_lahore.csv"), "--city", "multan", "--model", str(model)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "lahore, karachi" in result.output


def test_evaluate_before_download_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["evaluate", "--data", str(tmp_path)])
    assert result.exit_code == 2
    assert "smogcast download" in result.output


@pytest.mark.parametrize(
    ("chance", "text"), [(0.004, "under 1%"), (0.01, "1%"), (0.5, "50%"), (0.996, "over 99%")]
)
def test_chances_are_never_shown_as_certain(chance, text):
    assert _percent(chance) == text
