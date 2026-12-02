"""Command-line interface for timeseries-lab.

Usage examples::

    timeseries-lab stats examples/series.csv
    timeseries-lab smooth --window 7 examples/series.csv
    timeseries-lab decompose --period 7 examples/series.csv
    timeseries-lab acf --max-lag 10 examples/series.csv
    timeseries-lab forecast --method holt --horizon 5 examples/series.csv
    timeseries-lab anomalies examples/series.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys

from . import __version__
from .core import (
    Series,
    autocorrelation,
    compute_stats,
    decompose,
    detect_anomalies_iqr,
    detect_anomalies_zscore,
    detect_freq,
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


def _emit(data, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(data)


def _fmt(value) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def cmd_smooth(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    if args.alpha is not None:
        smoothed = exponential_smoothing(series.values, args.alpha)
        method = f"exponential smoothing (alpha={args.alpha})"
    else:
        smoothed = moving_average(series.values, args.window, args.center)
        kind = "centered" if args.center else "trailing"
        method = f"moving average ({kind}, window={args.window})"
    rows = [
        {"date": d.isoformat(), "value": _fmt(v), "smoothed": _fmt(s)}
        for d, v, s in zip(series.dates, series.values, smoothed)
    ]
    if args.json:
        print(json.dumps(
            {"method": method, "rows": rows}, indent=2))
        return 0
    if args.output:
        with open(args.output, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["date", "value", "smoothed"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.output} ({method})")
        return 0
    print(f"# {method}")
    print("date,value,smoothed")
    for row in rows:
        print(f"{row['date']},{row['value']},{row['smoothed']}")
    return 0


def cmd_decompose(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    result = decompose(series.values, args.period)
    resid = [r for r in result.residual if r is not None]
    trend_vals = [t for t in result.trend if t is not None]
    if args.json:
        print(json.dumps({
            "period": args.period,
            "seasonal_profile": [round(p, 4) for p in result.seasonal_profile],
            "trend": {"n": len(trend_vals),
                      "mean": round(statistics.fmean(trend_vals), 4)
                      if trend_vals else None,
                      "min": round(min(trend_vals), 4) if trend_vals else None,
                      "max": round(max(trend_vals), 4) if trend_vals else None},
            "residual": {"n": len(resid),
                         "mean": round(statistics.fmean(resid), 4) if resid else None,
                         "stdev": round(statistics.pstdev(resid), 4)
                         if len(resid) > 1 else None,
                         "min": round(min(resid), 4) if resid else None,
                         "max": round(max(resid), 4) if resid else None},
            "rows": [
                {"date": d.isoformat(), "value": _fmt(v),
                 "trend": _fmt(t), "seasonal": _fmt(s), "residual": _fmt(r)}
                for d, v, t, s, r in zip(series.dates, series.values,
                                         result.trend, result.seasonal,
                                         result.residual)
            ],
        }, indent=2))
        return 0
    print(f"Additive decomposition (period={args.period})")
    print("Seasonal profile (phase -> seasonal effect):")
    for phase, effect in enumerate(result.seasonal_profile):
        print(f"  phase {phase:>2}: {effect:+.4f}")
    print("Trend: "
          f"n={len(trend_vals)}, "
          f"mean={statistics.fmean(trend_vals):.4f}, "
          f"range=[{min(trend_vals):.4f}, {max(trend_vals):.4f}]"
          if trend_vals else "Trend: n=0")
    if resid:
        print(f"Residual: n={len(resid)}, mean={statistics.fmean(resid):.4f}, "
              f"stdev={statistics.pstdev(resid):.4f}, "
              f"range=[{min(resid):.4f}, {max(resid):.4f}]")
    if args.output:
        with open(args.output, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["date", "value", "trend", "seasonal", "residual"])
            writer.writeheader()
            for d, v, t, s, r in zip(series.dates, series.values,
                                     result.trend, result.seasonal,
                                     result.residual):
                writer.writerow({"date": d.isoformat(), "value": _fmt(v),
                                 "trend": _fmt(t), "seasonal": _fmt(s),
                                 "residual": _fmt(r)})
        print(f"Wrote decomposition to {args.output}")
    return 0


def cmd_acf(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    acf = autocorrelation(series.values, args.max_lag)
    pacf = partial_autocorrelation(series.values, args.max_lag)
    if args.json:
        print(json.dumps({
            "max_lag": args.max_lag,
            "acf": [round(v, 4) for v in acf],
            "pacf": [round(v, 4) for v in pacf],
        }, indent=2))
        return 0
    print(f"lag   ACF      PACF")
    for lag, (a, p) in enumerate(zip(acf, pacf), start=1):
        bar = "#" * int(abs(a) * 40)
        sign = "+" if a >= 0 else "-"
        print(f"{lag:>3}  {a:+.4f}  {p:+.4f}  {sign}{bar}")
    return 0


def cmd_forecast(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    freq = args.freq or detect_freq(series.dates)
    if args.method == "naive":
        values = forecast_naive(series.values, args.horizon)
    elif args.method == "seasonal-naive":
        values = forecast_seasonal_naive(series.values, args.horizon,
                                         args.period)
    elif args.method == "holt":
        values = forecast_holt(series.values, args.horizon,
                               args.alpha, args.beta)
    elif args.method == "ar1":
        values = forecast_ar1(series.values, args.horizon)
    else:  # pragma: no cover - argparse restricts choices
        raise ValueError(f"unknown method {args.method!r}")
    dates = next_dates(series.dates[-1], args.horizon, freq)
    rows = [{"date": d.isoformat(), "forecast": round(v, 4)}
            for d, v in zip(dates, values)]
    if args.json:
        print(json.dumps({"method": args.method, "freq": freq,
                          "forecast": rows}, indent=2))
        return 0
    print(f"Forecast ({args.method}, horizon={args.horizon}, freq={freq})")
    for row in rows:
        print(f"  {row['date']}: {row['forecast']:.4f}")
    return 0


def cmd_anomalies(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    found = detect_anomalies_zscore(series.values, series.dates,
                                    args.window, args.threshold)
    if args.iqr:
        found = found + detect_anomalies_iqr(series.values, series.dates)
        found.sort(key=lambda a: a.date)
    if args.json:
        print(json.dumps({
            "method": "rolling-zscore" + (" + iqr" if args.iqr else ""),
            "window": args.window, "threshold": args.threshold,
            "anomalies": [
                {"date": a.date.isoformat(), "value": round(a.value, 4),
                 "expected": round(a.expected, 4),
                 "score": round(a.score, 4), "method": a.method}
                for a in found
            ],
        }, indent=2))
        return 0
    if not found:
        print(f"No anomalies found "
              f"(rolling z-score, window={args.window}, "
              f"threshold={args.threshold}"
              + (" + IQR" if args.iqr else "") + ").")
        return 0
    print(f"Found {len(found)} anomal"
          f"{'y' if len(found) == 1 else 'ies'} "
          f"(rolling z-score, window={args.window}, "
          f"threshold={args.threshold}"
          + (" + IQR" if args.iqr else "") + "):")
    print(f"{'date':<12} {'value':>10} {'expected':>10} {'score':>8}  method")
    for a in found:
        print(f"{a.date.isoformat():<12} {a.value:>10.4f} "
              f"{a.expected:>10.4f} {a.score:>+8.2f}  {a.method}")
    return 0


def cmd_stats(args) -> int:
    series = load_series(args.file, args.date_col, args.value_col)
    stats = compute_stats(series)
    if args.json:
        print(json.dumps({
            "n": stats.n, "missing": stats.missing,
            "mean": stats.mean, "stdev": stats.stdev,
            "min": stats.minimum, "max": stats.maximum,
            "first": {"date": str(stats.first_date),
                      "value": stats.first_value},
            "last": {"date": str(stats.last_date),
                     "value": stats.last_value},
            "slope_per_step": stats.slope,
            "lag1_acf": stats.lag1_acf,
            "variance_ratio_2": stats.variance_ratio,
            "note": ("Stationarity hint only: lag-1 ACF and variance ratio, "
                     "not an Augmented Dickey-Fuller test."),
        }, indent=2, default=str))
        return 0
    print(f"Series: {args.file}  (n={stats.n}, missing={stats.missing})")
    if stats.mean is not None:
        print(f"  mean:   {stats.mean:.4f}")
        print(f"  stdev:  {stats.stdev:.4f}")
        print(f"  min:    {stats.minimum:.4f}")
        print(f"  max:    {stats.maximum:.4f}")
        print(f"  first:  {stats.first_date}  {stats.first_value:.4f}")
        print(f"  last:   {stats.last_date}  {stats.last_value:.4f}")
        print(f"  trend slope (per step): {stats.slope:+.4f}")
    if stats.lag1_acf is not None:
        print(f"  lag-1 autocorrelation: {stats.lag1_acf:+.4f}")
    if stats.variance_ratio is not None:
        print(f"  variance ratio (q=2): {stats.variance_ratio:.4f}")
    print("  Note: stationarity hint only (lag-1 ACF + variance ratio), "
          "not an ADF test.")
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _add_common(sub, json_help: str = "Print output as JSON") -> None:
    sub.add_argument("file", help="CSV file (date,value) or plain values file")
    sub.add_argument("--date-col", default="date",
                     help="name of the date column (default: date)")
    sub.add_argument("--value-col", default="value",
                     help="name of the value column (default: value)")
    sub.add_argument("--json", action="store_true", help=json_help)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="timeseries-lab",
        description="Small time-series analysis CLI for CSV series: "
                    "smoothing, decomposition, autocorrelation, forecasting "
                    "and anomaly detection. Pure standard library.")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("smooth", help="moving average / exponential smoothing")
    _add_common(p)
    p.add_argument("--window", type=int, default=7,
                   help="moving-average window (default: 7)")
    p.add_argument("--center", action="store_true",
                   help="centre the moving-average window")
    p.add_argument("--alpha", type=float, default=None,
                   help="use exponential smoothing with this alpha (0, 1]")
    p.add_argument("--output", default=None,
                   help="write smoothed series to this CSV file")
    p.set_defaults(func=cmd_smooth)

    p = sub.add_parser("decompose",
                       help="classical additive decomposition")
    _add_common(p)
    p.add_argument("--period", type=int, default=7,
                   help="seasonal period (default: 7)")
    p.add_argument("--output", default=None,
                   help="write trend/seasonal/residual to this CSV file")
    p.set_defaults(func=cmd_decompose)

    p = sub.add_parser("acf", help="autocorrelation and partial autocorrelation")
    _add_common(p)
    p.add_argument("--max-lag", type=int, default=20,
                   help="maximum lag (default: 20)")
    p.set_defaults(func=cmd_acf)

    p = sub.add_parser("forecast", help="forecast future values")
    _add_common(p)
    p.add_argument("--method", choices=["naive", "seasonal-naive", "holt", "ar1"],
                   default="holt", help="forecast method (default: holt)")
    p.add_argument("--horizon", type=int, default=5,
                   help="number of steps to forecast (default: 5)")
    p.add_argument("--period", type=int, default=7,
                   help="seasonal period for seasonal-naive (default: 7)")
    p.add_argument("--alpha", type=float, default=0.3,
                   help="Holt level smoothing (default: 0.3)")
    p.add_argument("--beta", type=float, default=0.1,
                   help="Holt trend smoothing (default: 0.1)")
    p.add_argument("--freq", choices=["daily", "weekly", "monthly"],
                   default=None,
                   help="forecast date cadence (default: auto-detected)")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("anomalies", help="detect anomalous observations")
    _add_common(p)
    p.add_argument("--window", type=int, default=14,
                   help="rolling window for z-score (default: 14)")
    p.add_argument("--threshold", type=float, default=3.0,
                   help="z-score threshold (default: 3.0)")
    p.add_argument("--iqr", action="store_true",
                   help="also run IQR (Tukey fence) detection")
    p.set_defaults(func=cmd_anomalies)

    p = sub.add_parser("stats", help="descriptive statistics and trend")
    _add_common(p)
    p.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"timeseries-lab: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
