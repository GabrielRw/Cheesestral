"""Forecasting, psychrometrics, anomaly detection, and backtesting package."""

from cheesestral.forecasting.backtest import run_rolling_backtest
from cheesestral.forecasting.detectors import (
    detect_compressor_current_anomaly,
    detect_compressor_drift,
    detect_condensation_risk,
    detect_cooling_humidifier_conflict,
    detect_hygrometer_drift,
    detect_threshold_excursions,
    run_all_detectors,
)
from cheesestral.forecasting.psychrometrics import (
    absolute_humidity_gm3,
    causal_ema_lag,
    dew_point_c,
    estimate_wall_temp_c,
    vapor_pressure_deficit_kpa,
)
from cheesestral.forecasting.timestral_engine import (
    StatisticalBaselineForecaster,
    TimestralEngine,
    aggregate_cave_telemetry,
    conformal_calibrate_quantiles,
    forecast_cave,
    get_shared_engine,
    is_timestral_available,
)

__all__ = [
    "StatisticalBaselineForecaster",
    "TimestralEngine",
    "absolute_humidity_gm3",
    "aggregate_cave_telemetry",
    "causal_ema_lag",
    "conformal_calibrate_quantiles",
    "detect_compressor_current_anomaly",
    "detect_compressor_drift",
    "detect_condensation_risk",
    "detect_cooling_humidifier_conflict",
    "detect_hygrometer_drift",
    "detect_threshold_excursions",
    "dew_point_c",
    "estimate_wall_temp_c",
    "forecast_cave",
    "get_shared_engine",
    "is_timestral_available",
    "run_all_detectors",
    "run_rolling_backtest",
    "vapor_pressure_deficit_kpa",
]
