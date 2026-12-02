# timeseries-lab

[![Python](https://img.shields.io/badge/python-%3E%3D%203.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-57%20passing-brightgreen.svg)](tests/test_timeseries_lab.py)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

A small time-series analysis CLI for CSV series (`date,value`):
smoothing, classical decomposition, autocorrelation, forecasting and
anomaly detection — **pure Python standard library, zero third-party
dependencies**.

It is built for quick, offline exploration of a single series: daily
measurements, sensor logs, experiment readouts, or any dated numeric
column you want to understand before reaching for heavier tooling.

## Features

- **Input** — CSV with a date column and a numeric value column
  (`--date-col` / `--value-col`, defaults `date` / `value`, ISO dates),
  or a plain one-value-per-line file. Missing values (`""`, `NA`, `null`)
  are tracked and skipped, never silently treated as zero.
- **`smooth`** — trailing or centered moving average (`--window`,
  `--center`), and simple exponential smoothing (`--alpha`).
- **`decompose`** — classical additive decomposition for a given
  `--period`: trend via centered moving average, seasonal profile per
  phase, residual, with summary statistics.
- **`acf`** — autocorrelation function and partial autocorrelation
  (Durbin–Levinson / Yule–Walker) up to `--max-lag`.
- **`forecast`** — naive, seasonal-naive, Holt linear-trend exponential
  smoothing, and AR(1) via Yule–Walker. Forecast dates continue at the
  detected cadence (daily / weekly / monthly, overridable with `--freq`).
- **`anomalies`** — rolling z-score detection (`--window`,
  `--threshold`, default 3.0) and optional IQR (Tukey fence) detection
  (`--iqr`).
- **`stats`** — mean, stdev, min/max, first/last, count, missing count,
  OLS trend slope, and a stationarity *hint* (lag-1 autocorrelation and
  variance ratio). This is **not** an Augmented Dickey–Fuller test, and
  the output says so.
- **Every command supports `--json`** for scripting and pipelines.

## Installation

Requires Python 3.9 or newer. No third-party dependencies.

```bash
git clone https://github.com/zhengas2o3/timeseries-lab.git
cd timeseries-lab
pip install .
```

Or run it without installing, from the project root:

```bash
python3 -m timeseries_lab stats examples/series.csv
```

## Quickstart

The repository ships with `examples/series.csv`: 60 daily observations
(2026-01-01 to 2026-03-01) with an upward trend, weekly seasonality and
a little noise.

```csv
date,value
2026-01-01,99.71
2026-01-02,106.41
2026-01-03,108.58
2026-01-04,106.38
...
```

### Summarise a series

```bash
$ python3 -m timeseries_lab stats examples/series.csv
Series: examples/series.csv  (n=60, missing=0)
  mean:   115.0700
  stdev:  10.8819
  min:    91.7100
  max:    137.8100
  first:  2026-01-01  99.7100
  last:   2026-03-01  134.6400
  trend slope (per step): +0.5131
  lag-1 autocorrelation: +0.8224
  variance ratio (q=2): 1.4364
  Note: stationarity hint only (lag-1 ACF + variance ratio), not an ADF test.
```

### Smooth it

```bash
$ python3 -m timeseries_lab smooth --window 7 examples/series.csv | head -5
# moving average (trailing, window=7)
date,value,smoothed
2026-01-01,99.7100,99.7100
2026-01-02,106.4100,103.0600
2026-01-03,108.5800,104.9000
2026-01-04,106.3800,105.2700
```

Exponential smoothing instead, written to a file:

```bash
python3 -m timeseries_lab smooth --alpha 0.3 --output smoothed.csv examples/series.csv
```

### Decompose it (weekly seasonality)

```bash
$ python3 -m timeseries_lab decompose --period 7 examples/series.csv
Additive decomposition (period=7)
Seasonal profile (phase -> seasonal effect):
  phase  0: -0.1493
  phase  1: +5.8515
  phase  2: +8.2225
  phase  3: +4.2357
  phase  4: -3.3282
  phase  5: -8.1639
  phase  6: -6.6684
Trend: n=54, mean=114.7244, range=[101.2100, 129.1286]
Residual: n=54, mean=-0.0295, stdev=1.5435, range=[-3.8604, 4.2525]
```

The recovered seasonal profile closely matches the synthetic series'
true weekly pattern (amplitude ≈ 8), and the residual standard
deviation (≈ 1.54) is close to the injected noise level (σ = 2.0
before smoothing effects).

### Check autocorrelation

```bash
$ python3 -m timeseries_lab acf --max-lag 7 examples/series.csv
lag   ACF      PACF
  1  +0.8224  +0.8224  +################################
  2  +0.5357  -0.4347  +#####################
  3  +0.3069  +0.1231  +############
  4  +0.2809  +0.4325  +###########
  5  +0.4486  +0.3913  +#################
  6  +0.6363  +0.0587  +#########################
  7  +0.6879  -0.0658  +###########################
```

The ACF peaks again at lag 7 — the weekly cycle showing up directly.

### Forecast the next 5 days (Holt's linear trend)

```bash
$ python3 -m timeseries_lab forecast --method holt --horizon 5 examples/series.csv
Forecast (holt, horizon=5, freq=daily)
  2026-03-02: 134.6665
  2026-03-03: 135.5657
  2026-03-04: 136.4650
  2026-03-05: 137.3642
  2026-03-06: 138.2635
```

Other methods: `--method naive`, `--method seasonal-naive`
(`--period 7`), `--method ar1`. Add `--json` to any command for
machine-readable output, e.g.
`python3 -m timeseries_lab forecast --method holt --horizon 5 --json examples/series.csv`.

### Find anomalies

```bash
$ python3 -m timeseries_lab anomalies examples/series.csv
No anomalies found (rolling z-score, window=14, threshold=3.0).
```

The bundled example series is clean, so nothing trips the default
threshold. Lower it (or add `--iqr`) to see borderline points:

```bash
$ python3 -m timeseries_lab anomalies --threshold 2.0 examples/series.csv
Found 9 anomalies (rolling z-score, window=14, threshold=2.0):
date              value   expected    score  method
2026-01-05      98.2700   105.2700    -2.10  rolling-zscore
2026-01-06      91.7100   103.8700    -2.97  rolling-zscore
2026-01-17     116.2900   104.1571    +2.07  rolling-zscore
...
```

## Project structure

```
timeseries-lab/
├── timeseries_lab/
│   ├── __init__.py      # package version
│   ├── __main__.py      # `python3 -m timeseries_lab`
│   ├── cli.py           # argparse interface, subcommands, JSON output
│   └── core.py          # parsing, smoothing, decomposition, ACF/PACF,
│                        # forecasting, anomaly detection, statistics
├── tests/
│   └── test_timeseries_lab.py   # 57 unittest tests, stdlib only
├── examples/
│   └── series.csv       # 60-row synthetic daily series (trend + weekly
│                        # seasonality + noise, seed 42)
├── pyproject.toml
├── LICENSE
└── README.md
```

## How it works

- **Moving average**: trailing by default, centered with `--center`;
  averages are computed over the non-missing values in the window.
- **Decomposition**: classical additive (`value = trend + seasonal +
  residual`). The trend is a centered moving average of length `period`
  (2×MA for even periods, so the estimate is properly centered); the
  seasonal profile is the mean detrended value per phase, centered to
  sum to zero.
- **PACF**: Durbin–Levinson recursion on the Yule–Walker equations.
- **Holt**: level/trend exponential smoothing with `alpha` / `beta`.
- **AR(1)**: φ estimated as the lag-1 autocorrelation (Yule–Walker);
  forecasts mean-revert as `mean + φ^h · (last − mean)`.
- **Rolling z-score**: each point is compared with the mean and
  standard deviation of the previous `window` observations, excluding
  the point itself.

## Development

```bash
python3 -m unittest discover -s tests -v   # run the test suite
```

All 57 tests pass, and every expected value in the suite was computed
by hand (e.g. moving-average and exponential-smoothing values worked
out on paper, a seasonal profile recovered from a synthetic series
with a known profile), not copied from the implementation's output.

## Roadmap

- Multiplicative decomposition and STL-style robust decomposition
- Seasonal ARIMA-style forecasting (Holt–Winters)
- Change-point detection
- Plotting (`--plot` to PNG/SVG, still stdlib-only via SVG output)
- Handling of irregular timestamps and resampling
- More input formats (JSON lines, TSV)

## License

MIT — see [LICENSE](LICENSE).
