"""Tests for timeseries-lab.

All expected values below were computed by hand (or from first
principles stated in the test), never copied from the implementation's
output.
"""

import csv
import datetime
import io
import json
import math
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout

from timeseries_lab import __version__
from timeseries_lab.core import (
    Series,
    autocorrelation,
    compute_stats,
    decompose,
    detect_anomalies_iqr,
    detect_anomalies_zscore,
    exponential_smoothing,
    forecast_ar1,
    forecast_holt,
    forecast_naive,
    forecast_seasonal_naive,
    load_series,
    moving_average,
    next_dates,
    partial_autocorrelation,
)
from timeseries_lab.cli import main as cli_main

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "examples", "series.csv")


def _write_temp(content: str, suffix: str = ".csv") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "w") as fh:
        fh.write(content)
    return path


def _dates(n: int, start: str = "2026-01-01") -> list[datetime.date]:
    base = datetime.date.fromisoformat(start)
    return [base + datetime.timedelta(days=i) for i in range(n)]


class TestLoadSeries(unittest.TestCase):
    def test_csv_basic(self):
        path = _write_temp("date,value\n2026-01-01,1.5\n2026-01-02,2.5\n")
        try:
            s = load_series(path)
            self.assertEqual(s.dates[0], datetime.date(2026, 1, 1))
            self.assertEqual(s.values, [1.5, 2.5])
            self.assertEqual(len(s), 2)
            self.assertEqual(s.missing, 0)
        finally:
            os.unlink(path)

    def test_csv_missing_value(self):
        path = _write_temp(
            "date,value\n2026-01-01,1.0\n2026-01-02,\n2026-01-03,3.0\n")
        try:
            s = load_series(path)
            self.assertEqual(s.values, [1.0, None, 3.0])
            self.assertEqual(s.missing, 1)
            self.assertEqual(s.present, [1.0, 3.0])
        finally:
            os.unlink(path)

    def test_csv_missing_value_na_marker(self):
        path = _write_temp("date,value\n2026-01-01,NA\n2026-01-02,2.0\n")
        try:
            s = load_series(path)
            self.assertEqual(s.values, [None, 2.0])
        finally:
            os.unlink(path)

    def test_csv_custom_columns(self):
        path = _write_temp("day,reading\n2026-01-01,7\n2026-01-02,8\n")
        try:
            s = load_series(path, date_col="day", value_col="reading")
            self.assertEqual(s.values, [7.0, 8.0])
            self.assertEqual(s.name, "reading")
        finally:
            os.unlink(path)

    def test_csv_unknown_column_raises(self):
        path = _write_temp("date,value\n2026-01-01,1\n")
        try:
            with self.assertRaises(ValueError):
                load_series(path, value_col="nope")
        finally:
            os.unlink(path)

    def test_plain_one_value_per_line(self):
        path = _write_temp("1.0\n2.0\n3.0\n", suffix=".txt")
        try:
            s = load_series(path)
            self.assertEqual(s.values, [1.0, 2.0, 3.0])
            # Synthetic dates are consecutive days.
            self.assertEqual((s.dates[1] - s.dates[0]).days, 1)
        finally:
            os.unlink(path)

    def test_example_series_loads(self):
        s = load_series(EXAMPLES)
        self.assertEqual(len(s), 60)
        self.assertEqual(s.missing, 0)
        self.assertEqual(s.dates[0], datetime.date(2026, 1, 1))
        self.assertEqual(s.dates[-1], datetime.date(2026, 3, 1))


class TestMovingAverage(unittest.TestCase):
    def test_trailing_known_values(self):
        # [1,2,3,4,5], window 3, trailing:
        # i0: [1] -> 1; i1: [1,2] -> 1.5; i2: [1,2,3] -> 2;
        # i3: [2,3,4] -> 3; i4: [3,4,5] -> 4.
        self.assertEqual(moving_average([1, 2, 3, 4, 5], 3),
                         [1.0, 1.5, 2.0, 3.0, 4.0])

    def test_centered_known_values(self):
        # [1,2,3,4,5], window 3, centred:
        # i0: [1,2] -> 1.5; i1: [1,2,3] -> 2; i2: [2,3,4] -> 3;
        # i3: [3,4,5] -> 4; i4: [4,5] -> 4.5.
        self.assertEqual(moving_average([1, 2, 3, 4, 5], 3, center=True),
                         [1.5, 2.0, 3.0, 4.0, 4.5])

    def test_window_one_is_identity(self):
        self.assertEqual(moving_average([1, 2, 3], 1), [1.0, 2.0, 3.0])

    def test_missing_values_skipped(self):
        # [1, None, 3], window 2, trailing:
        # i0: [1] -> 1; i1: [1] -> 1 (None skipped); i2: [3] -> 3.
        self.assertEqual(moving_average([1, None, 3], 2), [1.0, 1.0, 3.0])

    def test_all_missing_window_is_none(self):
        self.assertEqual(moving_average([None, None], 2), [None, None])

    def test_invalid_window_raises(self):
        with self.assertRaises(ValueError):
            moving_average([1, 2], 0)


class TestExponentialSmoothing(unittest.TestCase):
    def test_known_values(self):
        # alpha=0.5, x=[10,20,30]: s0=10; s1=0.5*20+0.5*10=15;
        # s2=0.5*30+0.5*15=22.5.
        self.assertEqual(exponential_smoothing([10, 20, 30], 0.5),
                         [10.0, 15.0, 22.5])

    def test_alpha_one_is_input(self):
        self.assertEqual(exponential_smoothing([3, 1, 4], 1.0),
                         [3.0, 1.0, 4.0])

    def test_missing_carries_level_forward(self):
        # s0=10; missing -> 10; s2=0.5*30+0.5*10=20.
        self.assertEqual(exponential_smoothing([10, None, 30], 0.5),
                         [10.0, 10.0, 20.0])

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            exponential_smoothing([1, 2], 0.0)
        with self.assertRaises(ValueError):
            exponential_smoothing([1, 2], 1.5)


class TestDecompose(unittest.TestCase):
    def _seasonal_series(self):
        # value = 10 + t + profile[t % 4], profile = [2, -1, 0, -1].
        profile = [2, -1, 0, -1]
        return [10 + t + profile[t % 4] for t in range(16)]

    def test_recovers_seasonal_profile(self):
        result = decompose(self._seasonal_series(), period=4)
        for got, want in zip(result.seasonal_profile, [2, -1, 0, -1]):
            self.assertAlmostEqual(got, want, places=6)

    def test_recovers_linear_trend_interior(self):
        result = decompose(self._seasonal_series(), period=4)
        # Trend is undefined at the first/last period//2 points (None);
        # interior trend must equal 10 + t exactly for a noiseless series.
        for i in range(2, 14):
            self.assertAlmostEqual(result.trend[i], 10 + i, places=6)

    def test_residual_near_zero_interior(self):
        result = decompose(self._seasonal_series(), period=4)
        for i in range(2, 14):
            self.assertAlmostEqual(result.residual[i], 0.0, places=6)

    def test_additive_reconstruction(self):
        values = self._seasonal_series()
        result = decompose(values, period=4)
        for i in range(2, 14):
            total = result.trend[i] + result.seasonal[i] + result.residual[i]
            self.assertAlmostEqual(total, values[i], places=6)

    def test_odd_period(self):
        # value = 5 + profile[t % 3], profile = [1, 0, -1], flat trend.
        values = [5 + [1, 0, -1][t % 3] for t in range(12)]
        result = decompose(values, period=3)
        for got, want in zip(result.seasonal_profile, [1, 0, -1]):
            self.assertAlmostEqual(got, want, places=6)

    def test_invalid_period_raises(self):
        with self.assertRaises(ValueError):
            decompose([1, 2, 3, 4], period=1)
        with self.assertRaises(ValueError):
            decompose([1, 2, 3], period=4)


class TestAutocorrelation(unittest.TestCase):
    def test_alternating_series_lag1_near_minus_one(self):
        # 100 terms of +1,-1,...: mean 0, denom 100,
        # lag-1 numerator = 99 * (-1) -> acf1 = -0.99.
        series = [1.0 if i % 2 == 0 else -1.0 for i in range(100)]
        self.assertAlmostEqual(autocorrelation(series, 1)[0], -0.99, places=6)

    def test_constant_series_is_zero(self):
        self.assertEqual(autocorrelation([5, 5, 5, 5, 5], 3), [0.0, 0.0, 0.0])
        self.assertEqual(partial_autocorrelation([5, 5, 5, 5, 5], 3),
                         [0.0, 0.0, 0.0])

    def test_linear_series_lag1(self):
        # x = [2,4,6,8,10], demeaned [-4,-2,0,2,4], denom 40,
        # lag-1 numerator = 8 + 0 + 0 + 8 = 16 -> 0.4.
        self.assertAlmostEqual(autocorrelation([2, 4, 6, 8, 10], 1)[0],
                               0.4, places=6)

    def test_length_and_lag2(self):
        # Alternating 100 terms: lag-2 numerator = 98 * (+1) -> 0.98.
        series = [1.0 if i % 2 == 0 else -1.0 for i in range(100)]
        acf = autocorrelation(series, 2)
        self.assertEqual(len(acf), 2)
        self.assertAlmostEqual(acf[1], 0.98, places=6)

    def test_too_few_points_raises(self):
        with self.assertRaises(ValueError):
            autocorrelation([1, 2], 1)


class TestPartialAutocorrelation(unittest.TestCase):
    def test_lag1_equals_acf_lag1(self):
        series = [1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0]
        self.assertAlmostEqual(partial_autocorrelation(series, 1)[0],
                               autocorrelation(series, 1)[0], places=9)

    def test_ar1_process_lag2_near_zero(self):
        # True AR(1) with phi=0.5: PACF beyond lag 1 should be ~0.
        rng = random.Random(7)
        x = [0.0]
        for _ in range(499):
            x.append(0.5 * x[-1] + rng.gauss(0, 1))
        pacf = partial_autocorrelation(x, 3)
        self.assertAlmostEqual(pacf[0], 0.5, delta=0.15)
        self.assertAlmostEqual(pacf[1], 0.0, delta=0.15)
        self.assertAlmostEqual(pacf[2], 0.0, delta=0.15)


class TestForecast(unittest.TestCase):
    def test_naive(self):
        self.assertEqual(forecast_naive([1, 2, 3], 2), [3, 3])

    def test_seasonal_naive(self):
        # x=[1..6], period 3, horizon 4 -> [4, 5, 6, 4].
        self.assertEqual(forecast_seasonal_naive([1, 2, 3, 4, 5, 6], 4, 3),
                         [4, 5, 6, 4])

    def test_seasonal_naive_default_period(self):
        values = list(range(1, 15))  # 1..14
        # last 7 are 8..14; horizon 3 -> [8, 9, 10].
        self.assertEqual(forecast_seasonal_naive(values, 3), [8, 9, 10])

    def test_holt_on_linear_data(self):
        # Perfect line slope 2; alpha=beta=1 tracks it exactly,
        # so forecasts continue 20, 22.
        self.assertEqual(forecast_holt([10, 12, 14, 16, 18], 2,
                                       alpha=1.0, beta=1.0), [20.0, 22.0])

    def test_holt_flat_series(self):
        # Flat series: level 5, trend 0 -> forecasts stay 5.
        self.assertEqual(forecast_holt([5, 5, 5, 5], 3), [5.0, 5.0, 5.0])

    def test_ar1_alternating_series(self):
        # Long alternating series: mean 0.5, phi ~ -0.99, last value 1
        # (even count ends on +1... build 100 terms ending with -1).
        series = [1.0 if i % 2 == 0 else -1.0 for i in range(100)]
        fc = forecast_ar1(series, 2)
        # mean 0, phi=-0.99, last=-1: h1 = 0.99, h2 = -0.9801.
        self.assertAlmostEqual(fc[0], 0.99, places=2)
        self.assertAlmostEqual(fc[1], -0.9801, places=2)

    def test_forecast_needs_data(self):
        with self.assertRaises(ValueError):
            forecast_naive([None, None], 1)
        with self.assertRaises(ValueError):
            forecast_holt([1], 1)


class TestAnomalies(unittest.TestCase):
    def _baseline(self, n: int = 30) -> list[float]:
        # Alternating 10/11 baseline: mean 10.5, population stdev 0.5.
        return [10.0 if i % 2 == 0 else 11.0 for i in range(n)]

    def test_zscore_finds_injected_spike(self):
        values = self._baseline()
        values[20] = 50.0  # z = (50 - 10.5) / 0.5 = 79
        found = detect_anomalies_zscore(values, _dates(30), window=14,
                                        threshold=3.0)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].date, _dates(30)[20])
        self.assertEqual(found[0].value, 50.0)
        self.assertAlmostEqual(found[0].score, 79.0, places=6)

    def test_zscore_high_threshold_finds_nothing(self):
        values = self._baseline()
        values[20] = 50.0
        found = detect_anomalies_zscore(values, _dates(30), window=14,
                                        threshold=100.0)
        self.assertEqual(found, [])

    def test_zscore_clean_series_no_anomalies(self):
        found = detect_anomalies_zscore(self._baseline(), _dates(30),
                                        window=14, threshold=3.0)
        self.assertEqual(found, [])

    def test_iqr_finds_outlier(self):
        # Q1=2.75, Q3=8.25, IQR=5.5 (exclusive quartiles, n=10);
        # upper fence 16.5, so 100 is an outlier and nothing else is.
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
        found = detect_anomalies_iqr(values, _dates(10))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].value, 100)
        self.assertEqual(found[0].method, "iqr")

    def test_iqr_clean_series_no_anomalies(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8]
        self.assertEqual(detect_anomalies_iqr(values, _dates(8)), [])


class TestStats(unittest.TestCase):
    def test_known_statistics(self):
        s = Series(dates=_dates(5), values=[2, 4, 6, 8, 10])
        st = compute_stats(s)
        self.assertEqual(st.n, 5)
        self.assertEqual(st.missing, 0)
        self.assertAlmostEqual(st.mean, 6.0)
        # Sample stdev: sqrt((16+4+0+4+16)/4) = sqrt(10).
        self.assertAlmostEqual(st.stdev, math.sqrt(10), places=6)
        self.assertEqual(st.minimum, 2)
        self.assertEqual(st.maximum, 10)
        self.assertAlmostEqual(st.slope, 2.0, places=9)
        self.assertAlmostEqual(st.lag1_acf, 0.4, places=6)

    def test_missing_counted(self):
        s = Series(dates=_dates(4), values=[1, None, 3, None])
        st = compute_stats(s)
        self.assertEqual(st.n, 4)
        self.assertEqual(st.missing, 2)
        self.assertAlmostEqual(st.mean, 2.0)

    def test_first_last_dates(self):
        s = Series(dates=_dates(4), values=[None, 5, 6, None])
        st = compute_stats(s)
        self.assertEqual(st.first_date, _dates(4)[1])
        self.assertEqual(st.first_value, 5)
        self.assertEqual(st.last_date, _dates(4)[2])
        self.assertEqual(st.last_value, 6)


class TestNextDates(unittest.TestCase):
    def test_daily(self):
        base = datetime.date(2026, 1, 31)
        self.assertEqual(next_dates(base, 2, "daily"),
                         [datetime.date(2026, 2, 1),
                          datetime.date(2026, 2, 2)])

    def test_weekly(self):
        base = datetime.date(2026, 1, 1)
        self.assertEqual(next_dates(base, 2, "weekly"),
                         [datetime.date(2026, 1, 8),
                          datetime.date(2026, 1, 15)])

    def test_monthly_handles_short_month(self):
        base = datetime.date(2026, 1, 31)
        self.assertEqual(next_dates(base, 2, "monthly"),
                         [datetime.date(2026, 2, 28),
                          datetime.date(2026, 3, 31)])


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_version(self):
        self.assertEqual(__version__, "0.1.0")

    def test_stats_command(self):
        code, out = self._run(["stats", EXAMPLES])
        self.assertEqual(code, 0)
        self.assertIn("mean:", out)
        self.assertIn("n=60", out)

    def test_stats_json(self):
        code, out = self._run(["stats", "--json", EXAMPLES])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["n"], 60)
        self.assertEqual(data["missing"], 0)
        self.assertAlmostEqual(data["mean"], 114.5, delta=5.0)
        self.assertGreater(data["slope_per_step"], 0)  # upward trend

    def test_smooth_json(self):
        code, out = self._run(["smooth", "--window", "7", "--json", EXAMPLES])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(len(data["rows"]), 60)
        self.assertIn("smoothed", data["rows"][0])

    def test_decompose_command(self):
        code, out = self._run(["decompose", "--period", "7", EXAMPLES])
        self.assertEqual(code, 0)
        self.assertIn("Seasonal profile", out)
        self.assertIn("Residual:", out)

    def test_acf_command(self):
        code, out = self._run(["acf", "--max-lag", "5", EXAMPLES])
        self.assertEqual(code, 0)
        self.assertIn("ACF", out)

    def test_forecast_json(self):
        code, out = self._run(
            ["forecast", "--method", "holt", "--horizon", "5", "--json",
             EXAMPLES])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(len(data["forecast"]), 5)
        self.assertEqual(data["forecast"][0]["date"], "2026-03-02")

    def test_anomalies_command_runs(self):
        code, out = self._run(["anomalies", EXAMPLES])
        self.assertEqual(code, 0)
        self.assertTrue("anomal" in out.lower())

    def test_missing_file_returns_error(self):
        code, _ = self._run(["stats", "/nonexistent/file.csv"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
