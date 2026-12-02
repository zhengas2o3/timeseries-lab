"""Core time-series analysis routines for timeseries-lab.

Pure Python standard library. All functions operate on plain lists of
``float | None`` values (``None`` marks a missing observation) together
with a parallel list of :class:`datetime.date` objects.
"""

from __future__ import annotations

import calendar
import csv
import datetime as _dt
import math
import statistics
from dataclasses import dataclass, field

__all__ = [
    "Series",
    "load_series",
    "moving_average",
    "exponential_smoothing",
    "decompose",
    "autocorrelation",
    "partial_autocorrelation",
    "forecast_naive",
    "forecast_seasonal_naive",
    "forecast_holt",
    "forecast_ar1",
    "detect_anomalies_zscore",
    "detect_anomalies_iqr",
    "compute_stats",
    "next_dates",
]


# ---------------------------------------------------------------------------
# Data container and loading
# ---------------------------------------------------------------------------

@dataclass
class Series:
    """A dated univariate series. ``values[i]`` is the observation on
    ``dates[i]``; ``None`` means the observation is missing."""

    dates: list[_dt.date]
    values: list[float | None]
    name: str = "value"

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.dates)

    @property
    def present(self) -> list[float]:
        """Values with missing observations removed, in order."""
        return [v for v in self.values if v is not None]

    @property
    def missing(self) -> int:
        return sum(1 for v in self.values if v is None)


def _parse_date(text: str) -> _dt.date:
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y"):
        try:
            return _dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unparseable date: {text!r}")


def _parse_value(text: str) -> float | None:
    text = text.strip()
    if text == "" or text.lower() in {"na", "n/a", "null", "none", "nan"}:
        return None
    return float(text)


def load_series(path: str, date_col: str = "date",
                value_col: str = "value") -> Series:
    """Load a series from ``path``.

    Accepts a CSV file with a date column and a numeric value column
    (defaults ``date``/``value``), or a plain text file with one numeric
    value per line. Plain files get synthetic consecutive daily dates
    starting 2000-01-01.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        first = fh.readline()
        fh.seek(0)
        if "," in first or "\t" in first:
            return _load_csv(fh, date_col, value_col)
        return _load_plain(fh)


def _load_csv(fh, date_col: str, value_col: str) -> Series:
    reader = csv.DictReader(fh)
    if reader.fieldnames is None:
        raise ValueError("empty CSV file")
    fields = [f.strip() for f in reader.fieldnames]
    if date_col not in fields or value_col not in fields:
        raise ValueError(
            f"columns {date_col!r} / {value_col!r} not found; "
            f"available columns: {fields}"
        )
    dates: list[_dt.date] = []
    values: list[float | None] = []
    for row in reader:
        if row.get(date_col) is None or str(row[date_col]).strip() == "":
            continue
        dates.append(_parse_date(str(row[date_col])))
        values.append(_parse_value(str(row[value_col] or "")))
    if not dates:
        raise ValueError("no data rows found")
    return Series(dates=dates, values=values, name=value_col)


def _load_plain(fh) -> Series:
    values: list[float | None] = []
    for line in fh:
        line = line.strip()
        if line == "":
            continue
        values.append(_parse_value(line))
    base = _dt.date(2000, 1, 1)
    dates = [base + _dt.timedelta(days=i) for i in range(len(values))]
    if not values:
        raise ValueError("no data rows found")
    return Series(dates=dates, values=values)


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def moving_average(values: list[float | None], window: int,
                   center: bool = False) -> list[float | None]:
    """Moving average of ``values``.

    ``center=False`` (default) gives the trailing average ending at each
    point; ``center=True`` centres the window on each point. Averages are
    computed over the non-missing values inside the window; the result is
    ``None`` where a window contains no observations.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    n = len(values)
    out: list[float | None] = []
    for i in range(n):
        if center:
            half = window // 2
            lo = max(0, i - half)
            hi = min(n, i + half + (1 if window % 2 == 1 else 0))
        else:
            lo = max(0, i - window + 1)
            hi = i + 1
        window_vals = [v for v in values[lo:hi] if v is not None]
        out.append(sum(window_vals) / len(window_vals) if window_vals else None)
    return out


def exponential_smoothing(values: list[float | None],
                          alpha: float) -> list[float | None]:
    """Simple exponential smoothing: s_t = alpha * x_t + (1 - alpha) * s_{t-1}.

    The first smoothed value is the first non-missing observation. Missing
    observations carry the previous smoothed value forward.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    out: list[float | None] = []
    level: float | None = None
    for v in values:
        if level is None:
            level = v
        elif v is not None:
            level = alpha * v + (1.0 - alpha) * level
        out.append(level)
    return out


# ---------------------------------------------------------------------------
# Decomposition (classical additive)
# ---------------------------------------------------------------------------

@dataclass
class Decomposition:
    trend: list[float | None]
    seasonal: list[float | None]  # seasonal component per observation
    residual: list[float | None]
    seasonal_profile: list[float]  # one value per phase, sums to ~0
    period: int


def _centered_ma(values: list[float | None], period: int) -> list[float | None]:
    """Centred moving average of length ``period`` (2xMA for even periods).

    For an even period the classical centred average at index ``i`` is the
    mean of the two trailing averages ending at ``i + 1`` and ``i + 2``
    (their centres, ``i - 0.5`` and ``i + 0.5``, average to ``i``). Only
    full windows are used, so the first ``period // 2`` and last
    ``period // 2`` points are ``None`` for even periods.
    """
    n = len(values)
    if period % 2 == 1:
        # Full windows only: the first/last period // 2 points are None.
        half = period // 2
        out: list[float | None] = []
        for i in range(n):
            if i - half < 0 or i + half >= n:
                out.append(None)
                continue
            window_vals = [v for v in values[i - half:i + half + 1]
                           if v is not None]
            out.append(sum(window_vals) / len(window_vals)
                       if window_vals else None)
        return out
    # Full-window trailing moving averages; None where the window is partial.
    ma: list[float | None] = [None] * n
    for j in range(period - 1, n):
        window_vals = [v for v in values[j - period + 1:j + 1] if v is not None]
        ma[j] = sum(window_vals) / len(window_vals) if window_vals else None
    out: list[float | None] = []
    for i in range(n):
        a = ma[i + 1] if i + 1 < n else None
        b = ma[i + 2] if i + 2 < n else None
        pair = [v for v in (a, b) if v is not None]
        out.append(sum(pair) / len(pair) if len(pair) == 2 else None)
    return out


def decompose(values: list[float | None], period: int) -> Decomposition:
    """Classical additive decomposition: value = trend + seasonal + residual.

    Trend comes from a centred moving average of length ``period``; the
    seasonal profile is the mean detrended value for each phase of the
    period (centred so the profile sums to zero); the residual is what is
    left over.
    """
    if period < 2:
        raise ValueError("period must be >= 2")
    if len(values) < 2 * period:
        raise ValueError("need at least 2 * period observations to decompose")
    trend = _centered_ma(values, period)

    # Seasonal profile: mean of (value - trend) per phase.
    sums = [0.0] * period
    counts = [0] * period
    for i, (v, t) in enumerate(zip(values, trend)):
        if v is not None and t is not None:
            sums[i % period] += v - t
            counts[i % period] += 1
    profile = [
        (sums[p] / counts[p]) if counts[p] else 0.0 for p in range(period)
    ]
    # Centre the profile so it sums to zero (additive convention).
    mean_profile = sum(profile) / period
    profile = [p - mean_profile for p in profile]

    seasonal: list[float | None] = []
    residual: list[float | None] = []
    for i, v in enumerate(values):
        s = profile[i % period]
        seasonal.append(s)
        if v is None or trend[i] is None:
            residual.append(None)
        else:
            residual.append(v - trend[i] - s)
    return Decomposition(trend=trend, seasonal=seasonal, residual=residual,
                         seasonal_profile=profile, period=period)


# ---------------------------------------------------------------------------
# Autocorrelation
# ---------------------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def autocorrelation(values: list[float | None],
                    max_lag: int) -> list[float]:
    """Sample autocorrelation for lags 1..``max_lag``.

    Computed on the demeaned, non-missing values in order. Returns 0.0 for
    every lag when the series has zero variance (e.g. a constant series).
    """
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    x = [v for v in values if v is not None]
    n = len(x)
    if n < 3:
        raise ValueError("need at least 3 observations for autocorrelation")
    mu = _mean(x)
    denom = sum((v - mu) ** 2 for v in x)
    if denom == 0.0:
        return [0.0] * max_lag
    out = []
    for lag in range(1, max_lag + 1):
        num = sum((x[i] - mu) * (x[i + lag] - mu) for i in range(n - lag))
        out.append(num / denom)
    return out


def partial_autocorrelation(values: list[float | None],
                            max_lag: int) -> list[float]:
    """Partial autocorrelation for lags 1..``max_lag`` via Durbin-Levinson.

    Solves the Yule-Walker equations recursively. Returns 0.0 for every
    lag when the series has zero variance.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    acf = autocorrelation(values, max_lag)
    if all(a == 0.0 for a in acf):
        return [0.0] * max_lag
    # Durbin-Levinson recursion. acf[k] is r_{k+1} (lag k+1).
    phi: list[list[float]] = []  # phi[k] = coefficients for lag k+1
    pacf: list[float] = []
    for k in range(max_lag):
        # phi_{k+1, k+1}
        if k == 0:
            phi_kk = acf[0]
        else:
            prev = phi[k - 1]
            num = acf[k] - sum(prev[j] * acf[k - 1 - j] for j in range(k))
            den = 1.0 - sum(prev[j] * acf[j] for j in range(k))
            phi_kk = num / den if den != 0.0 else 0.0
        pacf.append(phi_kk)
        if k == 0:
            phi.append([phi_kk])
        else:
            prev = phi[k - 1]
            new = [prev[j] - phi_kk * prev[k - 1 - j] for j in range(k)]
            new.append(phi_kk)
            phi.append(new)
    return pacf


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------

def forecast_naive(values: list[float | None], horizon: int) -> list[float]:
    """Naive forecast: every future value equals the last observation."""
    x = [v for v in values if v is not None]
    if not x:
        raise ValueError("no observations to forecast from")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return [x[-1]] * horizon


def forecast_seasonal_naive(values: list[float | None], horizon: int,
                            period: int = 7) -> list[float]:
    """Seasonal naive: forecast = the value from one period ago, cycling."""
    x = [v for v in values if v is not None]
    if not x:
        raise ValueError("no observations to forecast from")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if len(x) < period:
        raise ValueError(f"need at least {period} observations for "
                         f"seasonal naive with period {period}")
    return [x[len(x) - period + (h % period)] for h in range(horizon)]


def forecast_holt(values: list[float | None], horizon: int,
                  alpha: float = 0.3, beta: float = 0.1) -> list[float]:
    """Holt's linear-trend exponential smoothing.

    Level:    l_t = alpha * x_t + (1 - alpha) * (l_{t-1} + b_{t-1})
    Trend:    b_t = beta * (l_t - l_{t-1}) + (1 - beta) * b_{t-1}
    Forecast: l_T + h * b_T
    """
    x = [v for v in values if v is not None]
    if len(x) < 2:
        raise ValueError("need at least 2 observations for Holt's method")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if not 0.0 < alpha <= 1.0 or not 0.0 < beta <= 1.0:
        raise ValueError("alpha and beta must be in (0, 1]")
    level = x[0]
    trend = x[1] - x[0]
    for v in x[1:]:
        prev_level = level
        level = alpha * v + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
    return [level + (h + 1) * trend for h in range(horizon)]


def forecast_ar1(values: list[float | None], horizon: int) -> list[float]:
    """AR(1) forecast with phi estimated by Yule-Walker (lag-1 ACF).

    Forecast: mean + phi^h * (last - mean). Falls back to the series mean
    when the estimated phi is not in (-1, 1).
    """
    x = [v for v in values if v is not None]
    if len(x) < 3:
        raise ValueError("need at least 3 observations for AR(1)")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    mu = _mean(x)
    phi = autocorrelation(values, 1)[0]
    if not -1.0 < phi < 1.0:
        return [mu] * horizon
    last = x[-1]
    return [mu + (phi ** (h + 1)) * (last - mu) for h in range(horizon)]


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------

@dataclass
class Anomaly:
    date: _dt.date
    value: float
    expected: float
    score: float
    method: str


def detect_anomalies_zscore(values: list[float | None],
                            dates: list[_dt.date],
                            window: int = 14,
                            threshold: float = 3.0) -> list[Anomaly]:
    """Rolling z-score anomalies.

    Each point is compared with the mean and standard deviation of the
    previous ``window`` observations (the point itself excluded). A point
    is anomalous when |z| >= ``threshold``. Windows with fewer than 3
    prior points or zero spread are skipped.
    """
    if window < 3:
        raise ValueError("window must be >= 3")
    out: list[Anomaly] = []
    for i, v in enumerate(values):
        if v is None:
            continue
        prior = [u for u in values[max(0, i - window):i] if u is not None]
        if len(prior) < 3:
            continue
        mu = _mean(prior)
        sd = statistics.pstdev(prior)
        if sd == 0.0:
            continue
        z = (v - mu) / sd
        if abs(z) >= threshold:
            out.append(Anomaly(date=dates[i], value=v, expected=mu,
                               score=z, method="rolling-zscore"))
    return out


def detect_anomalies_iqr(values: list[float | None],
                         dates: list[_dt.date]) -> list[Anomaly]:
    """Global IQR (Tukey fence) anomalies: outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR].

    The score is the distance beyond the fence in units of the IQR.
    """
    x = [v for v in values if v is not None]
    if len(x) < 4:
        return []
    quartiles = statistics.quantiles(x, n=4, method="exclusive")
    q1, q3 = quartiles[0], quartiles[2]
    iqr = q3 - q1
    if iqr == 0.0:
        return []
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out: list[Anomaly] = []
    for d, v in zip(dates, values):
        if v is None:
            continue
        if v < lo:
            out.append(Anomaly(date=d, value=v, expected=lo,
                               score=(lo - v) / iqr, method="iqr"))
        elif v > hi:
            out.append(Anomaly(date=d, value=v, expected=hi,
                               score=(v - hi) / iqr, method="iqr"))
    return out


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

@dataclass
class Stats:
    n: int
    missing: int
    mean: float | None
    stdev: float | None
    minimum: float | None
    maximum: float | None
    first_date: _dt.date | None
    first_value: float | None
    last_date: _dt.date | None
    last_value: float | None
    slope: float | None  # OLS slope of value on time index
    lag1_acf: float | None
    variance_ratio: float | None  # VR(2) of first differences


def _ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def compute_stats(series: Series) -> Stats:
    """Descriptive statistics plus a simple trend slope and a
    stationarity hint (lag-1 autocorrelation and a variance ratio).

    This is NOT an Augmented Dickey-Fuller test: the hint only reports
    lag-1 autocorrelation and VR(2). A lag-1 ACF near 1 together with a
    variance ratio near 1 is consistent with a random-walk-like series;
    a low lag-1 ACF and VR(2) well below 1 point towards mean reversion.
    """
    x = series.present
    n = len(series.values)
    if not x:
        return Stats(n=n, missing=series.missing, mean=None, stdev=None,
                     minimum=None, maximum=None, first_date=None,
                     first_value=None, last_date=None, last_value=None,
                     slope=None, lag1_acf=None, variance_ratio=None)
    mean = _mean(x)
    stdev = statistics.stdev(x) if len(x) > 1 else 0.0
    first_idx = next(i for i, v in enumerate(series.values) if v is not None)
    last_idx = len(series.values) - 1 - next(
        i for i, v in enumerate(reversed(series.values)) if v is not None)
    present_idx = [i for i, v in enumerate(series.values) if v is not None]
    slope = _ols_slope([float(i) for i in present_idx], x)
    lag1 = autocorrelation(series.values, 1)[0] if len(x) >= 3 else None
    variance_ratio: float | None = None
    if len(x) >= 4:
        d1 = [b - a for a, b in zip(x, x[1:])]
        d2 = [b - a for a, b in zip(x, x[2:])]
        v1 = statistics.pvariance(d1)
        v2 = statistics.pvariance(d2)
        if v1 > 0:
            variance_ratio = v2 / (2.0 * v1)
    return Stats(n=n, missing=series.missing, mean=mean, stdev=stdev,
                 minimum=min(x), maximum=max(x),
                 first_date=series.dates[first_idx],
                 first_value=series.values[first_idx],
                 last_date=series.dates[last_idx],
                 last_value=series.values[last_idx],
                 slope=slope, lag1_acf=lag1, variance_ratio=variance_ratio)


# ---------------------------------------------------------------------------
# Forecast date helpers
# ---------------------------------------------------------------------------

def _add_months(date: _dt.date, months: int) -> _dt.date:
    month = date.month - 1 + months
    year = date.year + month // 12
    month = month % 12 + 1
    day = min(date.day, calendar.monthrange(year, month)[1])
    return _dt.date(year, month, day)


def next_dates(last_date: _dt.date, horizon: int,
               freq: str = "daily") -> list[_dt.date]:
    """Dates continuing after ``last_date`` at the given cadence."""
    out: list[_dt.date] = []
    for h in range(1, horizon + 1):
        if freq == "daily":
            out.append(last_date + _dt.timedelta(days=h))
        elif freq == "weekly":
            out.append(last_date + _dt.timedelta(weeks=h))
        elif freq == "monthly":
            out.append(_add_months(last_date, h))
        else:
            raise ValueError("freq must be daily, weekly or monthly")
    return out


def detect_freq(dates: list[_dt.date]) -> str:
    """Guess the cadence from the median gap between successive dates."""
    if len(dates) < 2:
        return "daily"
    gaps = sorted((b - a).days for a, b in zip(dates, dates[1:]))
    median_gap = gaps[len(gaps) // 2]
    if median_gap >= 25:
        return "monthly"
    if median_gap >= 6:
        return "weekly"
    return "daily"
