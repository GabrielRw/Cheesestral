"""Round 4 tests for Timestral 28M, calendar covariates, conformal bands, CUSUM, and ablations."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cheesestral.config import DEFAULT_TIMESTRAL_MODEL_ID, get_cave_config
from cheesestral.forecasting import (
    LocalRidgeResidualCorrector,
    StatisticalBaselineForecaster,
    absolute_humidity_gm3,
    aggregate_cave_telemetry,
    build_ridge_features,
    causal_ema_lag,
    conformal_calibrate_quantiles,
    detect_causal_equipment_cycle,
    detect_compressor_current_anomaly,
    detect_compressor_drift,
    detect_condensation_risk,
    detect_cooling_humidifier_conflict,
    detect_hygrometer_drift,
    dew_point_c,
    estimate_wall_temp_c,
    forecast_cave,
    horizon_conformal_calibrate_quantiles,
    is_timestral_available,
    run_all_detectors,
    run_rolling_backtest,
    vapor_pressure_deficit_kpa,
)
from cheesestral.ingestion.datasets import (
    inject_compressor_drift,
    inject_condensation_event,
    inject_cooling_humidifier_conflict,
    inject_dead_compressor_fault,
    inject_hygrometer_drift,
    inject_incipient_ct_compressor_fault,
    load_cave_telemetry,
)
from cheesestral.ingestion.weather import load_cached_weather
from cheesestral.schemas import (
    BacktestReport,
    ForecastResult,
    TelemetryPoint,
    WeatherCovariatePoint,
)

# Match prose hyphenated words while ignoring standalone negative numbers
_PROSE_HYPHEN_RE = re.compile(r"[A-Za-z]-[A-Za-z]")


def _assert_no_prose_dashes(text: str) -> None:
    assert "\u2014" not in text, f"Found em dash in: {text}"
    assert "\u2013" not in text, f"Found en dash in: {text}"
    assert " - " not in text, f"Found spaced hyphen in: {text}"
    assert not _PROSE_HYPHEN_RE.search(text), f"Found hyphenated word in: {text}"


def _build_mild_weather(
    start: datetime,
    hours: int = 260,
    temp_c: float = 13.0,
) -> list[WeatherCovariatePoint]:
    return [
        WeatherCovariatePoint(
            timestamp=start + timedelta(hours=h),
            temperature_2m=temp_c + 1.5 * float(np.sin(2.0 * np.pi * h / 24.0)),
            relative_humidity_2m=72.0,
            shortwave_radiation=max(0.0, 220.0 * float(np.sin(np.pi * (h % 24) / 12.0))),
            source="historical_forecast",
        )
        for h in range(hours)
    ]


def _build_clean_telemetry(
    cave_id: str,
    sensor_ids: list[str],
    target_temp: float,
    target_rh: float,
    steps: int = 240,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    start = datetime(2024, 9, 2, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)
    points: list[TelemetryPoint] = []
    for i in range(steps):
        ts = start + timedelta(minutes=step_minutes * i)
        diurnal = 0.08 * float(np.sin(2.0 * np.pi * i / 96.0))
        for s_idx, sid in enumerate(sensor_ids):
            t_val = target_temp + diurnal + (s_idx - 1.5) * 0.03 + float(rng.normal(0.0, 0.02))
            rh_val = target_rh - diurnal * 0.5 + (s_idx - 1.5) * 0.15 + float(rng.normal(0.0, 0.1))
            dp_val = float(dew_point_c(t_val, rh_val))
            points.append(
                TelemetryPoint(
                    timestamp=ts,
                    cave_id=cave_id,
                    sensor_id=sid,
                    temperature_c=round(t_val, 3),
                    humidity_rh=round(rh_val, 3),
                    compressor_on=None,
                    humidifier_on=None,
                    dew_point_c=round(dp_val, 3),
                )
            )
    return points


def test_psychrometrics_wall_lag_and_conformal_calibration() -> None:
    assert dew_point_c(20.0, 50.0) == pytest.approx(9.27, abs=0.1)
    assert dew_point_c(12.0, 100.0) == pytest.approx(12.0, abs=0.05)
    assert absolute_humidity_gm3(20.0, 100.0) == pytest.approx(17.28, abs=0.15)
    assert vapor_pressure_deficit_kpa(20.0, 50.0) == pytest.approx(1.169, abs=0.03)
    assert vapor_pressure_deficit_kpa(12.0, 100.0) == pytest.approx(0.0, abs=1e-6)

    wall_scalar = estimate_wall_temp_c(12.0, 0.0, thermal_factor=0.06)
    wall_alias = estimate_wall_temp_c(12.0, 0.0, wall_u_factor=0.06)
    assert wall_scalar == pytest.approx(wall_alias, abs=1e-9)
    assert wall_scalar == pytest.approx(11.28, abs=1e-6)

    indoor = np.full(16, 10.0)
    outdoor = np.array([15.0] * 4 + [0.0] * 12)
    lagged = causal_ema_lag(outdoor, lag_hours=12.0, step_minutes=15)
    assert lagged[4] > 10.0 and lagged[-1] < lagged[4]

    # Split conformal widens under covering intervals and preserves order and bounds
    p10 = np.array([80.0, 95.0, 10.0])
    p50 = np.array([85.0, 97.0, 12.0])
    p90 = np.array([90.0, 99.0, 14.0])
    scores = np.array([0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    c10, c50, c90 = conformal_calibrate_quantiles(p10, p50, p90, scores, alpha=0.20, clip_min=0.0, clip_max=100.0)
    assert np.all(c10 <= c50) and np.all(c50 <= c90)
    assert np.all(c10 >= 0.0) and np.all(c90 <= 100.0)
    assert c90[0] > p90[0]


def test_default_28m_calendar_and_aux_covariates() -> None:
    assert DEFAULT_TIMESTRAL_MODEL_ID == "mistralai/Timestral-28M"
    assert is_timestral_available("mistralai/Timestral-28M", local_files_only=True)
    assert is_timestral_available("mistralai/Timestral-5M", local_files_only=True)

    cave = get_cave_config("hohenheim-cold-room")
    pts = load_cave_telemetry("hohenheim-cold-room", max_steps=320)
    weather = load_cached_weather("hohenheim-cold-room")

    # Verify real door zone auxiliary temperature aggregates without fabrication
    agg, _ = aggregate_cave_telemetry(pts)
    assert "aux_temp_c" in agg.columns and agg["aux_temp_c"].notna().any()
    assert agg["aux_power"].isna().all()

    fc = forecast_cave(
        cave=cave,
        telemetry=pts,
        weather=weather,
        horizon_hours=16,
        backend="timestral",
        use_weather_covariates=True,
        use_calendar_covariates=True,
    )
    assert isinstance(fc, ForecastResult)
    assert fc.model_used == "mistralai/Timestral-28M"
    assert fc.used_covariates is True
    assert fc.used_calendar_covariates is True
    assert fc.conformal_calibrated is False
    for q in ("p10", "p50", "p90"):
        assert np.all(np.asarray(getattr(fc.dew_point_forecast, q)) <= np.asarray(getattr(fc.temp_forecast, q)) + 1e-6)

    fc_no_cal = forecast_cave(
        cave=cave,
        telemetry=pts,
        weather=weather,
        horizon_hours=16,
        backend="timestral",
        model_id="mistralai/Timestral-5M",
        use_weather_covariates=False,
        use_calendar_covariates=False,
    )
    assert fc_no_cal.used_covariates is False
    assert fc_no_cal.used_calendar_covariates is False


def test_ahu03_honest_no_weather_and_baseline() -> None:
    cave = get_cave_config("hospital-ahu03")
    pts = load_cave_telemetry("hospital-ahu03", max_steps=240)
    agg, _ = aggregate_cave_telemetry(pts)
    assert agg["aux_power"].notna().any()

    fc = forecast_cave(cave=cave, telemetry=pts, weather=None, horizon_hours=16, backend="auto")
    assert fc.used_covariates is False
    assert fc.used_calendar_covariates is True
    assert fc.model_used == "mistralai/Timestral-28M"

    fc_base = forecast_cave(cave=cave, telemetry=pts, weather=None, horizon_hours=16, backend="statistical")
    assert fc_base.model_used == StatisticalBaselineForecaster.model_name
    assert fc_base.used_covariates is False
    assert fc_base.used_calendar_covariates is False


def test_detectors_cusum_clean_silence_and_faults() -> None:
    cave = get_cave_config("hohenheim-cold-room")
    clean_pts = _build_clean_telemetry(
        cave.cave_id, cave.sensor_ids, cave.target_temp_c, cave.target_rh_pct
    )
    mild_weather = _build_mild_weather(clean_pts[0].timestamp, hours=240, temp_c=13.0)
    fc_clean = forecast_cave(cave, clean_pts, weather=mild_weather, horizon_hours=24, backend="auto")
    assert run_all_detectors(cave, fc_clean, clean_pts, simulated=False) == []

    comp_pts = inject_compressor_drift(clean_pts, drift_total_c=2.8, window_fraction=0.40)
    fc_comp = forecast_cave(cave, comp_pts, weather=mild_weather, horizon_hours=24, backend="auto")
    comp_alerts = detect_compressor_drift(cave, fc_comp, comp_pts, simulated=True)
    assert len(comp_alerts) == 1 and comp_alerts[0].simulated is True

    conf_pts = inject_cooling_humidifier_conflict(clean_pts)
    fc_conf = forecast_cave(cave, conf_pts, weather=mild_weather, horizon_hours=24, backend="auto")
    conf_alerts = detect_cooling_humidifier_conflict(cave, fc_conf, conf_pts, simulated=True)
    assert len(conf_alerts) == 1 and conf_alerts[0].simulated is True

    cond_pts = inject_condensation_event(clean_pts)
    cold_weather = _build_mild_weather(clean_pts[0].timestamp, hours=240, temp_c=-10.0)
    fc_cond = forecast_cave(cave, cond_pts, weather=cold_weather, horizon_hours=48, backend="auto")
    cond_alerts = detect_condensation_risk(cave, fc_cond, simulated=True)
    assert len(cond_alerts) == 1 and cond_alerts[0].simulated is True

    hyg_pts = inject_hygrometer_drift(clean_pts)
    fc_hyg = forecast_cave(cave, hyg_pts, weather=mild_weather, horizon_hours=24, backend="auto")
    hyg_alerts = detect_hygrometer_drift(cave, fc_hyg, hyg_pts, simulated=True)
    assert len(hyg_alerts) == 1 and hyg_alerts[0].sensor_id == "dht22_8" and hyg_alerts[0].simulated is True

    for alert in comp_alerts + conf_alerts + cond_alerts + hyg_alerts:
        _assert_no_prose_dashes(alert.title)
        _assert_no_prose_dashes(alert.detail)
        if alert.corrective_action:
            _assert_no_prose_dashes(alert.corrective_action)


def test_round4_backtest_conformal_and_real_sites() -> None:
    rep_cf = run_rolling_backtest(cave="cheese-factory-wip", windows=4, horizon_steps=64, backend="auto")
    assert isinstance(rep_cf, BacktestReport)
    assert rep_cf.model_used == "mistralai/Timestral-28M"
    assert rep_cf.context_steps == 672
    assert rep_cf.clean_false_positive_rates == {
        "compressor_drift": 0.0,
        "compressor_current_anomaly": 0.0,
    }
    ab_names_cf = [a["name"] for a in rep_cf.ablations]
    assert "Timestral 28M + Conformal" in ab_names_cf
    assert rep_cf.real_event_evaluation is not None
    assert rep_cf.real_event_evaluation["recall_pct"] == 100.0
    assert len(rep_cf.window_traces[0]["ablation_28m_temp_p50"]) == 64
    assert len(rep_cf.window_traces[0]["ablation_5m_temp_p50"]) == 64

    rep_h = run_rolling_backtest(cave="hohenheim-cold-room", windows=8, horizon_steps=64, backend="auto")
    assert rep_h.clean_false_positive_rates["compressor_drift"] == 0.0
    assert rep_h.clean_false_positive_rates["cooling_humidifier_conflict"] == 0.0
    assert rep_h.clean_false_positive_rates["hygrometer_drift"] == 0.0
    assert rep_h.clean_false_positive_rates["condensation_risk"] <= 15.0
    assert rep_h.real_event_evaluation is not None
    assert rep_h.real_event_evaluation["recall_pct"] == 100.0

    rep_a = run_rolling_backtest(cave="hospital-ahu03", windows=8, horizon_steps=64, backend="auto")
    assert rep_a.real_event_evaluation is not None
    assert rep_a.real_event_evaluation["detected_events"] == 2
    assert rep_a.real_event_evaluation["recall_pct"] == 100.0
    assert len(rep_a.window_traces) == 8


def test_round5_ct_clamp_compressor_current_diagnostics() -> None:
    cave = get_cave_config("cheese-factory-wip")
    pts = load_cave_telemetry("cheese-factory-wip", max_steps=320)
    weather = load_cached_weather("cheese-factory-wip")

    # Clean real cheese factory trace triggers zero CT current false alarms
    fc_clean = forecast_cave(cave, pts, weather=weather, horizon_hours=16, backend="auto")
    assert detect_compressor_current_anomaly(cave, fc_clean, pts, simulated=False) == []

    # Verify compressor_amps enters aggregated dataframe
    agg, _ = aggregate_cave_telemetry(pts)
    assert "compressor_amps" in agg.columns and agg["compressor_amps"].notna().any()

    # Mode A: dead compressor / tripped breaker
    dead_pts = inject_dead_compressor_fault(pts, onset_idx=len(pts) - 24)
    fc_dead = forecast_cave(cave, dead_pts, weather=weather, horizon_hours=16, backend="auto")
    a_dead = detect_compressor_current_anomaly(cave, fc_dead, dead_pts, simulated=True)
    assert len(a_dead) == 1 and a_dead[0].severity == "critical" and a_dead[0].simulated is True

    # Mode B: sustained overcurrent / locked rotor (> 16.0 * 1.25 = 20.0 A)
    oc_pts = [p.model_copy(deep=True) for p in pts]
    for p in oc_pts[-6:]:
        p.compressor_amps = 23.5
    fc_oc = forecast_cave(cave, oc_pts, weather=weather, horizon_hours=16, backend="auto")
    a_oc = detect_compressor_current_anomaly(cave, fc_oc, oc_pts, simulated=True)
    assert len(a_oc) == 1 and a_oc[0].severity == "critical" and a_oc[0].simulated is True

    # Mode C: incipient amperage creep before box temperature breach
    creep_pts = inject_incipient_ct_compressor_fault(
        pts,
        onset_idx=len(pts) - 32,
        amps_creep_per_hour=0.85,
        temp_lag_hours=8.0,
        temp_slope_c_per_hour=0.22,
    )
    fc_creep = forecast_cave(cave, creep_pts, weather=weather, horizon_hours=16, backend="auto")
    a_creep = detect_compressor_current_anomaly(cave, fc_creep, creep_pts, simulated=True)
    assert len(a_creep) == 1 and a_creep[0].category == "compressor_current_anomaly"
    assert a_creep[0].simulated is True

    for alert in a_dead + a_oc + a_creep:
        _assert_no_prose_dashes(alert.title)
        _assert_no_prose_dashes(alert.detail)
        if alert.corrective_action:
            _assert_no_prose_dashes(alert.corrective_action)

    # Full 8 window backtest verifies 0.0% clean FPR and > +2.0 h pre breach lead time
    rep = run_rolling_backtest(
        cave="cheese-factory-wip",
        windows=8,
        horizon_steps=64,
        backend="auto",
        evaluate_ablations=False,
    )
    assert rep.clean_false_positive_rates["compressor_current_anomaly"] == 0.0
    assert rep.clean_false_positive_rates["compressor_drift"] == 0.0
    ct_scenario = next(s for s in rep.fault_scenarios if s["scenario"] == "compressor_current_anomaly")
    assert ct_scenario["detected"] is True
    assert ct_scenario["pre_breach_lead_time_hours"] is not None
    assert ct_scenario["pre_breach_lead_time_hours"] > 2.0


def test_round6_cycle_detection_123m_horizon_conformal_and_ridge() -> None:
    assert is_timestral_available("mistralai/Timestral-123M", local_files_only=True)

    # 1. Causal mechanical cycle detection recovers 5.0 h (20 step) defrost timer
    cave_cf = get_cave_config("cheese-factory-wip")
    pts_cf = load_cave_telemetry("cheese-factory-wip", max_steps=672)
    agg_cf, step_cf = aggregate_cave_telemetry(pts_cf)
    period, last_peak = detect_causal_equipment_cycle(agg_cf["temp_mean"].to_numpy(), step_minutes=step_cf)
    assert period is not None and last_peak is not None
    assert period == pytest.approx(20.0, abs=1.0)

    # Non periodic sites cleanly return (None, None)
    pts_h = load_cave_telemetry("hohenheim-cold-room", max_steps=672)
    agg_h, step_h = aggregate_cave_telemetry(pts_h)
    period_h, _ = detect_causal_equipment_cycle(agg_h["temp_mean"].to_numpy(), step_minutes=step_h)
    assert period_h is None

    # 2. Horizon stratified split conformal calibration
    p10 = np.full(32, 10.0)
    p50 = np.full(32, 12.0)
    p90 = np.full(32, 14.0)
    buckets = {
        "near": np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
        "mid": np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0]),
        "far": np.array([2.5, 2.7, 2.9, 3.1, 3.3, 3.5]),
    }
    h10, h50, h90 = horizon_conformal_calibrate_quantiles(p10, p50, p90, buckets, alpha=0.20)
    assert np.all(h10 <= h50) and np.all(h50 <= h90)
    assert h90[28] > h90[12] > h90[2]

    # 3. Closed form Local Ridge residual corrector
    ts = [datetime(2024, 9, 2, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=15 * i) for i in range(48)]
    feats = build_ridge_features(ts, np.full(48, 4.0), center_value=4.0, cycle_period=20.0)
    residuals = np.full(48, 0.5)
    ridge = LocalRidgeResidualCorrector(alpha=30.0, max_correction=1.5)
    assert ridge.fit(feats, residuals) is True
    preds = ridge.predict(feats)
    assert np.allclose(preds, 0.5, atol=0.1)

    # 4. Real offline Timestral 123M inference + full ensemble/horizon/ridge ablation report
    w_cf = load_cached_weather("cheese-factory-wip")
    fc_123 = forecast_cave(
        cave=cave_cf,
        telemetry=pts_cf,
        weather=w_cf,
        horizon_hours=16,
        backend="timestral",
        model_id="mistralai/Timestral-123M",
    )
    assert fc_123.model_used == "mistralai/Timestral-123M"
    assert fc_123.used_covariates is True
    assert np.all(np.isfinite(fc_123.temp_forecast.p50))

    rep = run_rolling_backtest(
        cave="cheese-factory-wip",
        windows=4,
        horizon_steps=64,
        backend="auto",
        evaluate_faults=False,
        evaluate_real_events=False,
    )
    names = [a["name"] for a in rep.ablations]
    assert "Timestral 123M + Weather" in names
    assert "Timestral Ensemble (123M + 28M + 5M)" in names
    assert "Timestral + Horizon Conformal" in names
    assert "Timestral + Local Ridge" in names
    assert len(rep.window_traces[0]["ablation_123m_temp_p50"]) == 64
