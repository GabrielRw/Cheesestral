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
from cheesestral.forecasting.icl import (
    bootstrap_site_event_labels,
    classify_event_window,
    get_timestral_icl_version,
    is_timestral_icl_available,
    reconstruct_outage_gaps,
)
from cheesestral.forecasting.psychrometrics import (
    absolute_humidity_gm3,
    causal_ema_lag,
    dew_point_c,
    estimate_wall_temp_c,
    vapor_pressure_deficit_kpa,
)
from cheesestral.forecasting.timestral_engine import (
    LocalRidgeResidualCorrector,
    StatisticalBaselineForecaster,
    TimestralEngine,
    aggregate_cave_telemetry,
    build_ridge_features,
    conformal_calibrate_quantiles,
    detect_causal_equipment_cycle,
    forecast_cave,
    get_shared_engine,
    horizon_conformal_calibrate_quantiles,
    is_timestral_available,
)

__all__ = [
    "LocalRidgeResidualCorrector",
    "StatisticalBaselineForecaster",
    "TimestralEngine",
    "absolute_humidity_gm3",
    "aggregate_cave_telemetry",
    "bootstrap_site_event_labels",
    "build_ridge_features",
    "causal_ema_lag",
    "classify_event_window",
    "conformal_calibrate_quantiles",
    "detect_causal_equipment_cycle",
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
    "get_timestral_icl_version",
    "horizon_conformal_calibrate_quantiles",
    "is_timestral_available",
    "is_timestral_icl_available",
    "reconstruct_outage_gaps",
    "run_all_detectors",
    "run_rolling_backtest",
    "vapor_pressure_deficit_kpa",
]
