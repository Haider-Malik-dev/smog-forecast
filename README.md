# smog-forecast

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Will tomorrow's air in Lahore be safe for a child with asthma? This repo forecasts the next day's
PM2.5 for Lahore, Karachi, Islamabad and Peshawar at 6 pm the evening before, with a range and the
chance of a very unhealthy day.

![Forecast and measured PM2.5 in Lahore, November 2024](reports/lahore_november_2024.png)

## Results

Test period: 1,265 city days from January 2024 to March 2025, later than anything the models were
fitted on. PM2.5 in µg/m³.

| Forecast | Average error | October to February |
| --- | --- | --- |
| Usual for the time of year | 29.96 | 46.76 |
| Same as the last 24 hours | 23.70 | 34.96 |
| Ridge regression | 21.63 | 32.74 |
| Gradient boosting, no weather | 21.43 | 32.08 |
| Gradient boosting | 20.68 | 31.18 |
| Gradient boosting, weather file left out | 21.38 | 31.66 |

- **The gain is real and modest.** Boosting cuts the average error of "same as today" by 13%. The
  95% interval for the difference is 1.44 to 4.57 µg/m³, resampling whole weeks because smog
  episodes last for days.
- **The weather is worth 0.7 µg/m³.** The last row is what `forecast` does without a weather file: the
  same model, with those inputs empty. That is as good as a model that never saw any weather, still
  10% below "same as today", and its range contains 79.8% of days.
- **Ridge regression does not clearly beat the simple rule.** Its interval, -0.29 to 3.93, includes
  zero.
- **The range holds.** It is meant to contain 80% of days and contains 82.3%, and 81.5% in the smog
  months.
- **It trails sudden jumps.** On 14 November 2024 Lahore measured 621 µg/m³, more than any day in
  the training data. The forecast was 343 with a range up to about 520.

## Warnings: where the simple rule is better

A family wants to be warned before a very unhealthy day (above 125.4 µg/m³). The test period has
266 of them.

| Warn when the chance is | Forecast | Warnings | Days caught | False alarms |
| --- | --- | --- | --- | --- |
| at least 50% | Same as the last 24 hours | 274 | 222 | 52 |
| at least 50% | Gradient boosting | 237 | 208 | 29 |
| at least 33% | Same as the last 24 hours | 334 | 242 | 92 |
| at least 33% | Gradient boosting | 283 | 229 | 54 |

The model is more careful, so at the same threshold it catches fewer bad days and raises a little
over half as many false alarms. I added the 33% row after seeing the first two. If every forecast
may warn exactly 266 times, boosting catches 223 days and the simple rule 217. Someone for whom a
missed day is far worse than a needless warning should warn at a low chance, whichever forecast they
use.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,plot]"

smogcast download                    # readings and weather, about 7,400 small files
smogcast evaluate                    # the tables above
smogcast train
smogcast forecast my_sensor.csv --city lahore
smogcast forecast my_sensor.csv --city lahore --fetch-weather
smogcast figure
pytest                               # invented readings, no download
```

If the connection drops, run `download` again: it goes on with the first file that is missing.

`forecast` takes any CSV with hourly `datetime` (ISO 8601 with an offset) and `value` columns, and
forecasts the day after the latest 6 pm in the file. A file from OpenAQ works as it is: it may list
PM10, temperature and humidity as well, and only the rows with the `parameter` pm25 are used.

```
lahore, 2024-12-19: about 292 ug/m3 PM2.5, 80% range 198 to 442 (hazardous)
chance of a very unhealthy day or worse: over 99%
```

`--fetch-weather` looks up the weather of the evening and the three days before at Open-Meteo. Only
the dates and the coordinates of the city are sent, never your readings. `--weather` takes a file
instead, in the format `download` writes, with times in local time or with an offset. Without either
the model falls back on the readings and the season, which the last row of the first table measures.
A warning tells you when the forecast is for a day that has already passed, as in this example, when
the weather file does not cover the day before it, and when fewer than 18 of the 24 hours before it
have a reading.

Readings from the future are refused, because then every hour is off: local time written with a `Z`
is the usual reason. Those from before 2000, when a sensor has lost its clock, are left out.

With `--json` the same forecast is one object for a script. The chance is a number there, so you can
warn at 33% or any other level from the table above:

```
{"day": "2024-12-19", "city": "lahore", "pm25": 292.2, "low": 198.5, "high": 441.7, "band": "hazardous", "chance_very_unhealthy": 0.997, "coverage": 0.8, "issued": "2024-12-18T18:00:00+05:00"}
```

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download, and turn failed, impossible and stuck readings into gaps |
| `features.py` | What was known at 6 pm, and the mean of the following calendar day |
| `models.py` | Two simple rules, two learned models, and the spread of past errors |
| `evaluate.py` | Split by time, errors, warnings, and intervals from resampled weeks |

- **Nothing after 6 pm is used.** A test overwrites every later reading and weather value and checks
  that no input changes. That includes the check for a stuck monitor: a value repeated since 4 pm
  counts as stuck only for the evenings after the sixth hour. Feeding in the weather of the day
  being forecast would be easy, but nobody has it the evening before.
- **The models learn the change, not the level.** Trees cannot predict a value higher than any they
  were
  trained on, and the test period has a day worse than any in training. Learning tomorrow relative
  to today removes that ceiling.
- **Ranges come from past mistakes.** The model forecasts 2023 without having seen it, and the size
  of those errors in each city sets the range and the chance of a very unhealthy day.

## Limits

- The four monitors stopped publishing to this archive in March 2025, so there is no live feed here.
  Bring your own readings.
- One monitor per city. Air across town can be quite different.
- A sensor that is off at night misses the worst hours. With the readings from 7 pm to 5 am taken out
  of the test period, and no weather file, forecasts were 6.2 µg/m³ too low on average instead of 1.0,
  and the average error rose from 21.7 to 22.4 on the same 1,126 city days.
- Weather is reanalysis up to 6 pm. That takes days to appear, so for this week Open-Meteo answers
  from other weather models, and I have not measured what that costs. Adding a real forecast for the next day is the first thing I
  would try, since wind and rain tomorrow decide much of the error.
- Settings were chosen once and not tuned.
- This is a study, not a health service. Follow the official advice where you live.

## Data

- PM2.5 from the monitors at the US diplomatic posts, through the
  [OpenAQ archive](https://docs.openaq.org/aws/about).
- Weather from the [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api)
  (CC BY 4.0), based on ERA5.
- Air quality bands from the
  [US EPA table of 2024](https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf).

The data is not part of this repo.

## License

MIT
