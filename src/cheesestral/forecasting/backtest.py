"""Round 4 rolling origin backtest, conformal calibration, ablations, and real events."""

from __future__ import annotations

from datetime import timedelta
from typing import Literal, Sequence

import numpy as np

from cheesestral.config import (
    DEFAULT_TIMESTRAL_MODEL_ID,
    LIGHTWEIGHT_TIMESTRAL_MODEL_ID,
    get_cave_config,
)
from cheesestral.forecasting.detectors import run_all_detectors
from cheesestral.forecasting.psychrometrics import causal_ema_lag, estimate_wall_temp_c
from cheesestral.forecasting.timestral_engine import (
    StatisticalBaselineForecaster,
    aggregate_cave_telemetry,
    conformal_calibrate_quantiles,
    get_shared_engine,
    is_timestral_available,
)
from cheesestral.ingestion.datasets import (
    inject_incipient_compressor_drift,
    inject_incipient_condensation,
    inject_incipient_conflict,
    inject_incipient_ct_compressor_fault,
    inject_incipient_hygrometer_drift,
    load_cave_telemetry,
    load_real_event_windows,
)
from cheesestral.ingestion.weather import load_cached_weather
from cheesestral.schemas import (
    BacktestReport,
    CaveConfig,
    TelemetryPoint,
    WeatherCovariatePoint,
)


def _round_list(values: Sequence[float] | np.ndarray, decimals: int = 4) -> list[float]:
    return [round(float(x), decimals) for x in values]


def _round_opt_list(values: Sequence[float] | np.ndarray, decimals: int = 4) -> list[float | None]:
    return [round(float(x), decimals) if np.isfinite(x) else None for x in values]


def _pinball_loss(
    actual: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> float:
    def _ql(y: np.ndarray, qhat: np.ndarray, q: float) -> np.ndarray:
        diff = y - qhat
        return np.maximum(q * diff, (q - 1.0) * diff)

    losses = [
        float(np.mean(_ql(actual, p10, 0.1))),
        float(np.mean(_ql(actual, p50, 0.5))),
        float(np.mean(_ql(actual, p90, 0.9))),
    ]
    return float(np.mean(losses))


def _compute_metrics(
    actuals: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> dict[str, float]:
    mask = np.isfinite(actuals) & np.isfinite(p10) & np.isfinite(p50) & np.isfinite(p90)
    if not np.any(mask):
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "pinball": 0.0,
            "coverage_80": 0.0,
            "width_80": 0.0,
            "oob_count": 0,
        }
    a = actuals[mask]
    lo = p10[mask]
    mid = p50[mask]
    hi = p90[mask]
    err = a - mid
    oob = int(np.sum((a < lo) | (a > hi)))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "pinball": _pinball_loss(a, lo, mid, hi),
        "coverage_80": float(np.mean((a >= lo) & (a <= hi)) * 100.0),
        "width_80": float(np.mean(hi - lo)),
        "oob_count": oob,
    }


def _nonconformity_scores(
    actual: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
) -> np.ndarray:
    mask = np.isfinite(actual) & np.isfinite(p10) & np.isfinite(p90)
    if not np.any(mask):
        return np.array([], dtype=float)
    a = actual[mask]
    lo = p10[mask]
    hi = p90[mask]
    return np.maximum(lo - a, a - hi)


def _evaluate_ablation_variant(
    name: str,
    model_id: str | None,
    backend: Literal["auto", "timestral", "statistical"],
    use_weather: bool,
    cave: CaveConfig,
    sorted_pts: Sequence[TelemetryPoint],
    weather_sorted: Sequence[WeatherCovariatePoint],
    agg,
    origins: Sequence[int],
    eff_context: int,
    eff_horizon: int,
    horizon_hours: int,
    resolved_step: int,
    use_calendar: bool = True,
) -> tuple[dict, dict[str, float], list[dict], dict | None]:
    """Evaluate one model variant across identical rolling origins.

    Returns (summary_dict, clean_fpr, window_traces, conformal_summary_or_None).
    Conformal calibration is computed strictly causally: window w >= 2 uses
    only residuals from windows 1..w-1 with zero future leakage.
    """
    engine = get_shared_engine(model_id=model_id) if backend != "statistical" else get_shared_engine()
    baseline = StatisticalBaselineForecaster()
    use_humidity = bool(cave.has_humidity and agg["rh_mean"].notna().any())

    t_act, t_p10, t_p50, t_p90 = [], [], [], []
    r_act, r_p10, r_p50, r_p90 = [], [], [], []
    d_act, d_p10, d_p50, d_p90 = [], [], [], []

    # Causal conformal arrays and score buffers
    ct_p10, ct_p90 = [], []
    cr_p10, cr_p90 = [], []
    cd_p10, cd_p90 = [], []
    t_scores_buf: list[np.ndarray] = []
    r_scores_buf: list[np.ndarray] = []
    d_scores_buf: list[np.ndarray] = []

    latencies: list[float] = []
    traces: list[dict] = []

    has_ct_amps = bool("compressor_amps" in agg.columns and agg["compressor_amps"].notna().any())
    base_cats = (
        ("compressor_drift", "cooling_humidifier_conflict", "condensation_risk", "hygrometer_drift")
        if use_humidity
        else ("compressor_drift",)
    )
    categories = base_cats + (("compressor_current_anomaly",) if has_ct_amps else ())
    fp_counts = {cat: 0 for cat in categories}
    model_used_label = baseline.model_name
    actually_used_weather = False

    for w_idx, origin in enumerate(origins, start=1):
        cutoff_ts = agg.index[origin - 1].to_pydatetime()
        horizon_end_ts = agg.index[origin + eff_horizon - 1].to_pydatetime()
        ctx_points = [p for p in sorted_pts if p.timestamp <= cutoff_ts]
        known_weather = (
            [w for w in weather_sorted if w.timestamp <= horizon_end_ts]
            if (use_weather and cave.has_matched_weather and weather_sorted)
            else []
        )

        fc = engine.forecast(
            cave=cave,
            telemetry=ctx_points,
            weather=known_weather,
            horizon_hours=horizon_hours,
            step_minutes=resolved_step,
            backend=backend,
            max_context_steps=eff_context,
            use_weather_covariates=use_weather,
            use_calendar_covariates=use_calendar,
        )
        model_used_label = fc.model_used
        actually_used_weather = actually_used_weather or fc.used_covariates
        latencies.append(fc.inference_ms)

        future_slice = agg.iloc[origin : origin + eff_horizon]
        a_t = future_slice["temp_mean"].to_numpy(dtype=float)
        pred_len = min(len(a_t), len(fc.temp_forecast.p50))
        if pred_len == 0:
            continue

        tp10 = np.asarray(fc.temp_forecast.p10[:pred_len], dtype=float)
        tp50 = np.asarray(fc.temp_forecast.p50[:pred_len], dtype=float)
        tp90 = np.asarray(fc.temp_forecast.p90[:pred_len], dtype=float)
        t_act.append(a_t[:pred_len])
        t_p10.append(tp10)
        t_p50.append(tp50)
        t_p90.append(tp90)

        # Causal split conformal calibration using strictly past windows only
        if t_scores_buf:
            c_lo, _, c_hi = conformal_calibrate_quantiles(
                tp10, tp50, tp90, np.concatenate(t_scores_buf), alpha=0.20
            )
        else:
            c_lo, c_hi = tp10, tp90
        ct_p10.append(c_lo)
        ct_p90.append(c_hi)
        t_scores_buf.append(_nonconformity_scores(a_t[:pred_len], tp10, tp90))

        wtm = _compute_metrics(a_t[:pred_len], tp10, tp50, tp90)

        ctx_tail_n = min(64, len(fc.history_timestamps))
        trace: dict = {
            "window_index": w_idx,
            "origin_timestamp": cutoff_ts.isoformat(),
            "context_timestamps": [ts.isoformat() for ts in fc.history_timestamps[-ctx_tail_n:]],
            "context_temp_c": _round_list(fc.history_temp_c[-ctx_tail_n:]),
            "context_rh_pct": _round_list(fc.history_rh_pct[-ctx_tail_n:]) if (use_humidity and fc.history_rh_pct) else [],
            "context_dew_point_c": _round_list(fc.history_dew_point_c[-ctx_tail_n:]) if (use_humidity and fc.history_dew_point_c) else [],
            "horizon_timestamps": [ts.to_pydatetime().isoformat() for ts in future_slice.index[:pred_len]],
            "actual_temp_c": _round_opt_list(a_t[:pred_len]),
            "actual_rh_pct": [],
            "actual_dew_point_c": [],
            "timestral_temp_p10": _round_list(tp10),
            "timestral_temp_p50": _round_list(tp50),
            "timestral_temp_p90": _round_list(tp90),
            "timestral_rh_p10": [],
            "timestral_rh_p50": [],
            "timestral_rh_p90": [],
            "timestral_dp_p10": [],
            "timestral_dp_p50": [],
            "timestral_dp_p90": [],
            "baseline_temp_p50": [],
            "baseline_rh_p50": [],
            "baseline_dp_p50": [],
            "ablation_28m_temp_p50": [],
            "ablation_28m_rh_p50": [],
            "ablation_28m_dp_p50": [],
            "ablation_5m_temp_p50": [],
            "ablation_5m_rh_p50": [],
            "ablation_5m_dp_p50": [],
            "temp_mae_c": round(wtm["mae"], 4),
            "baseline_temp_mae_c": 0.0,
            "temp_coverage_80_pct": round(wtm["coverage_80"], 2),
            "temp_pinball_loss": round(wtm["pinball"], 4),
            "temp_out_of_band_count": wtm["oob_count"],
            "rh_mae_pct": None,
            "baseline_rh_mae_pct": None,
            "rh_coverage_80_pct": None,
            "rh_out_of_band_count": 0,
            "dp_mae_c": None,
            "baseline_dp_mae_c": None,
            "dp_coverage_80_pct": None,
            "dp_out_of_band_count": 0,
        }

        if use_humidity and fc.rh_forecast.p50 and fc.dew_point_forecast.p50:
            a_r = future_slice["rh_mean"].to_numpy(dtype=float)[:pred_len]
            a_d = future_slice["dew_point_c"].to_numpy(dtype=float)[:pred_len]
            rp10 = np.asarray(fc.rh_forecast.p10[:pred_len], dtype=float)
            rp50 = np.asarray(fc.rh_forecast.p50[:pred_len], dtype=float)
            rp90 = np.asarray(fc.rh_forecast.p90[:pred_len], dtype=float)
            dp10 = np.asarray(fc.dew_point_forecast.p10[:pred_len], dtype=float)
            dp50 = np.asarray(fc.dew_point_forecast.p50[:pred_len], dtype=float)
            dp90 = np.asarray(fc.dew_point_forecast.p90[:pred_len], dtype=float)

            r_act.append(a_r)
            r_p10.append(rp10)
            r_p50.append(rp50)
            r_p90.append(rp90)
            d_act.append(a_d)
            d_p10.append(dp10)
            d_p50.append(dp50)
            d_p90.append(dp90)

            if r_scores_buf:
                cr_lo, _, cr_hi = conformal_calibrate_quantiles(
                    rp10, rp50, rp90, np.concatenate(r_scores_buf), alpha=0.20, clip_min=0.0, clip_max=100.0
                )
            else:
                cr_lo, cr_hi = rp10, rp90
            cr_p10.append(cr_lo)
            cr_p90.append(cr_hi)
            r_scores_buf.append(_nonconformity_scores(a_r, rp10, rp90))

            if d_scores_buf:
                cd_lo, _, cd_hi = conformal_calibrate_quantiles(
                    dp10, dp50, dp90, np.concatenate(d_scores_buf), alpha=0.20
                )
                cd_lo = np.minimum(cd_lo, c_lo)
                cd_hi = np.minimum(cd_hi, c_hi)
            else:
                cd_lo, cd_hi = dp10, dp90
            cd_p10.append(cd_lo)
            cd_p90.append(cd_hi)
            d_scores_buf.append(_nonconformity_scores(a_d, dp10, dp90))

            wrm = _compute_metrics(a_r, rp10, rp50, rp90)
            wdm = _compute_metrics(a_d, dp10, dp50, dp90)

            trace["actual_rh_pct"] = _round_opt_list(a_r)
            trace["actual_dew_point_c"] = _round_opt_list(a_d)
            trace["timestral_rh_p10"] = _round_list(rp10)
            trace["timestral_rh_p50"] = _round_list(rp50)
            trace["timestral_rh_p90"] = _round_list(rp90)
            trace["timestral_dp_p10"] = _round_list(dp10)
            trace["timestral_dp_p50"] = _round_list(dp50)
            trace["timestral_dp_p90"] = _round_list(dp90)
            trace["rh_mae_pct"] = round(wrm["mae"], 4)
            trace["rh_coverage_80_pct"] = round(wrm["coverage_80"], 2)
            trace["rh_out_of_band_count"] = wrm["oob_count"]
            trace["dp_mae_c"] = round(wdm["mae"], 4)
            trace["dp_coverage_80_pct"] = round(wdm["coverage_80"], 2)
            trace["dp_out_of_band_count"] = wdm["oob_count"]

        traces.append(trace)

        alerts = run_all_detectors(cave, fc, ctx_points, simulated=False)
        fired = {a.category for a in alerts}
        for cat in categories:
            if cat in fired:
                fp_counts[cat] += 1

    n_win = max(1, len(t_act))
    avg_ms = round(float(np.mean(latencies)) if latencies else 0.0, 2)
    tm = _compute_metrics(
        np.concatenate(t_act), np.concatenate(t_p10), np.concatenate(t_p50), np.concatenate(t_p90)
    )
    if use_humidity and r_act and d_act:
        rm = _compute_metrics(
            np.concatenate(r_act), np.concatenate(r_p10), np.concatenate(r_p50), np.concatenate(r_p90)
        )
        dm = _compute_metrics(
            np.concatenate(d_act), np.concatenate(d_p10), np.concatenate(d_p50), np.concatenate(d_p90)
        )
    else:
        rm = {"mae": 0.0, "rmse": 0.0, "pinball": 0.0, "coverage_80": 0.0, "width_80": 0.0}
        dm = {"mae": 0.0, "rmse": 0.0, "pinball": 0.0, "coverage_80": 0.0, "width_80": 0.0}

    summary = {
        "name": name,
        "model_id": model_used_label,
        "used_weather": bool(actually_used_weather),
        "inference_ms_avg": avg_ms,
        "temp_mae_c": round(tm["mae"], 4),
        "temp_rmse_c": round(tm["rmse"], 4),
        "temp_pinball_loss": round(tm["pinball"], 4),
        "temp_coverage_80_pct": round(tm["coverage_80"], 2),
        "temp_interval_width_c": round(tm["width_80"], 4),
        "rh_mae_pct": round(rm["mae"], 4),
        "rh_rmse_pct": round(rm["rmse"], 4),
        "rh_pinball_loss": round(rm["pinball"], 4),
        "rh_coverage_80_pct": round(rm["coverage_80"], 2),
        "rh_interval_width_pct": round(rm["width_80"], 4),
        "dp_mae_c": round(dm["mae"], 4),
        "dp_rmse_c": round(dm["rmse"], 4),
        "dp_pinball_loss": round(dm["pinball"], 4),
        "dp_coverage_80_pct": round(dm["coverage_80"], 2),
        "dp_interval_width_c": round(dm["width_80"], 4),
    }

    # Build causal conformal calibrated summary on windows >= 2 (or all windows if len == 1)
    conformal_summary: dict | None = None
    if len(t_act) >= 2:
        ctm = _compute_metrics(
            np.concatenate(t_act[1:]),
            np.concatenate(ct_p10[1:]),
            np.concatenate(t_p50[1:]),
            np.concatenate(ct_p90[1:]),
        )
        if use_humidity and r_act and d_act:
            crm = _compute_metrics(
                np.concatenate(r_act[1:]),
                np.concatenate(cr_p10[1:]),
                np.concatenate(r_p50[1:]),
                np.concatenate(cr_p90[1:]),
            )
            cdm = _compute_metrics(
                np.concatenate(d_act[1:]),
                np.concatenate(cd_p10[1:]),
                np.concatenate(d_p50[1:]),
                np.concatenate(cd_p90[1:]),
            )
        else:
            crm = {"mae": 0.0, "rmse": 0.0, "pinball": 0.0, "coverage_80": 0.0, "width_80": 0.0}
            cdm = {"mae": 0.0, "rmse": 0.0, "pinball": 0.0, "coverage_80": 0.0, "width_80": 0.0}
        conformal_summary = {
            "name": "Timestral 28M + Conformal",
            "model_id": model_used_label,
            "used_weather": bool(actually_used_weather),
            "conformal_calibrated": True,
            "inference_ms_avg": avg_ms,
            "temp_mae_c": round(ctm["mae"], 4),
            "temp_rmse_c": round(ctm["rmse"], 4),
            "temp_pinball_loss": round(ctm["pinball"], 4),
            "temp_coverage_80_pct": round(ctm["coverage_80"], 2),
            "temp_interval_width_c": round(ctm["width_80"], 4),
            "rh_mae_pct": round(crm["mae"], 4),
            "rh_rmse_pct": round(crm["rmse"], 4),
            "rh_pinball_loss": round(crm["pinball"], 4),
            "rh_coverage_80_pct": round(crm["coverage_80"], 2),
            "rh_interval_width_pct": round(crm["width_80"], 4),
            "dp_mae_c": round(cdm["mae"], 4),
            "dp_rmse_c": round(cdm["rmse"], 4),
            "dp_pinball_loss": round(cdm["pinball"], 4),
            "dp_coverage_80_pct": round(cdm["coverage_80"], 2),
            "dp_interval_width_c": round(cdm["width_80"], 4),
        }

    fpr = {cat: round((cnt / n_win) * 100.0, 2) for cat, cnt in fp_counts.items()}
    return summary, fpr, traces, conformal_summary


def _replay_incipient_fault_scenarios(
    cave: CaveConfig,
    sorted_pts: Sequence[TelemetryPoint],
    weather_sorted: Sequence[WeatherCovariatePoint],
    engine,
    horizon_hours: int,
    resolved_step: int,
    backend: Literal["auto", "timestral", "statistical"],
    context_steps: int,
) -> list[dict]:
    """Replay incipient faults step by step to measure true pre breach lead time."""
    unique_ts = sorted({p.timestamp for p in sorted_pts})
    if len(unique_ts) < 120:
        return []

    onset_idx = min(max(96, len(unique_ts) - 180), len(unique_ts) - 100)
    replay_end_idx = min(len(unique_ts) - 1, onset_idx + 144)
    cutoff_start = unique_ts[max(0, onset_idx - context_steps)]
    base_slice = [p for p in sorted_pts if cutoff_start <= p.timestamp <= unique_ts[replay_end_idx]]
    slice_ts = sorted({p.timestamp for p in base_slice})
    local_onset = slice_ts.index(unique_ts[onset_idx]) if unique_ts[onset_idx] in slice_ts else len(slice_ts) // 2
    dt_h = resolved_step / 60.0

    def _actual_margin_series(faulty_pts: Sequence[TelemetryPoint]) -> tuple[np.ndarray, list]:
        f_agg, _ = aggregate_cave_telemetry(faulty_pts, step_minutes=resolved_step)
        t_vals = f_agg["temp_mean"].to_numpy(dtype=float)
        dp_vals = f_agg["dew_point_c"].to_numpy(dtype=float)
        if cave.has_matched_weather and weather_sorted:
            epochs_w = np.array([w.timestamp.timestamp() for w in weather_sorted], dtype=float)
            temps_w = np.array([w.temperature_2m for w in weather_sorted], dtype=float)
            epochs_f = np.array([ts.to_pydatetime().timestamp() for ts in f_agg.index], dtype=float)
            out_t = np.interp(epochs_f, epochs_w, temps_w)
            out_eff = causal_ema_lag(out_t, lag_hours=cave.wall_thermal_lag_hours, step_minutes=resolved_step)
            wall_t = estimate_wall_temp_c(t_vals, out_eff, thermal_factor=cave.wall_thermal_factor, lag_hours=0.0)
        else:
            wall_t = t_vals
        return wall_t - dp_vals, list(f_agg.index)

    has_ct_amps = any(getattr(p, "compressor_amps", None) is not None for p in base_slice)
    specs: list[tuple[str, str, object]] = []
    if has_ct_amps:
        specs.append(
            (
                "compressor_current_anomaly",
                "compressor_current_anomaly",
                lambda pts: inject_incipient_ct_compressor_fault(
                    pts,
                    onset_idx=local_onset,
                    amps_creep_per_hour=0.85,
                    temp_lag_hours=8.0,
                    temp_slope_c_per_hour=0.22,
                    step_minutes=resolved_step,
                ),
            )
        )
    specs.extend(
        [
            (
                "compressor_drift",
                "compressor_drift",
                lambda pts: inject_incipient_compressor_drift(
                    pts, onset_idx=local_onset, slope_c_per_hour=0.14, step_minutes=resolved_step
                ),
            ),
            (
                "cooling_humidifier_conflict",
                "cooling_humidifier_conflict",
                lambda pts: inject_incipient_conflict(
                    pts,
                    onset_idx=local_onset,
                    temp_amp_max_c=1.2,
                    rh_amp_max_pct=11.0,
                    ramp_hours=12.0,
                    step_minutes=resolved_step,
                ),
            ),
            (
                "condensation_risk",
                "condensation_risk",
                lambda pts: inject_incipient_condensation(
                    pts,
                    onset_idx=local_onset,
                    rh_slope_pct_per_hour=1.4,
                    temp_slope_c_per_hour=0.06,
                    step_minutes=resolved_step,
                ),
            ),
            (
                "hygrometer_drift",
                "hygrometer_drift",
                lambda pts: inject_incipient_hygrometer_drift(
                    pts,
                    onset_idx=local_onset,
                    rh_slope_pct_per_hour=-1.2,
                    step_minutes=resolved_step,
                ),
            ),
        ]
    )

    results: list[dict] = []
    upper_temp_limit = cave.target_temp_c + cave.temp_tolerance_c

    for scenario_name, expected_cat, injector in specs:
        if not cave.has_humidity and expected_cat in (
            "cooling_humidifier_conflict",
            "condensation_risk",
            "hygrometer_drift",
        ):
            results.append(
                {
                    "scenario": scenario_name,
                    "category": expected_cat,
                    "detected": False,
                    "hit_rate_pct": 0.0,
                    "lead_time_hours": None,
                    "pre_breach_lead_time_hours": None,
                    "severity": None,
                    "alerts_count": 0,
                    "note": "Site has no humidity instrumentation",
                }
            )
            continue

        faulty = injector(base_slice)
        n_sensors = len({p.sensor_id for p in faulty})
        if expected_cat == "hygrometer_drift" and n_sensors < 3:
            results.append(
                {
                    "scenario": scenario_name,
                    "category": expected_cat,
                    "detected": False,
                    "hit_rate_pct": 0.0,
                    "lead_time_hours": None,
                    "pre_breach_lead_time_hours": None,
                    "severity": None,
                    "alerts_count": 0,
                    "note": "Requires at least 3 probes for consensus divergence",
                }
            )
            continue

        t_breach = None
        if expected_cat == "compressor_drift":
            f_agg, _ = aggregate_cave_telemetry(faulty, step_minutes=resolved_step)
            post = f_agg.iloc[local_onset:]
            breached = post[post["temp_mean"] > upper_temp_limit]
            if len(breached):
                t_breach = breached.index[0].to_pydatetime()
        elif expected_cat == "compressor_current_anomaly":
            # Require two consecutive steps above ceiling to exclude single defrost blips
            f_agg, _ = aggregate_cave_telemetry(faulty, step_minutes=resolved_step)
            post = f_agg.iloc[local_onset:]
            above = (post["temp_mean"] > upper_temp_limit).to_numpy(dtype=bool)
            for k in range(len(above) - 1):
                if above[k] and above[k + 1]:
                    t_breach = post.index[k].to_pydatetime()
                    break
        elif expected_cat == "condensation_risk":
            margins, idx_list = _actual_margin_series(faulty)
            for k in range(local_onset, len(margins)):
                if np.isfinite(margins[k]) and margins[k] < 0.5:
                    t_breach = idx_list[k].to_pydatetime()
                    break
        elif expected_cat == "hygrometer_drift":
            by_ts: dict = {}
            for p in faulty:
                if p.humidity_rh is not None:
                    by_ts.setdefault(p.timestamp, []).append((p.sensor_id, p.humidity_rh))
            # Breach measured as incremental shift >= 7.0% RH past commissioning offset
            cal_n = max(24, int(len(slice_ts) * 0.35))
            early_offsets: list[float] = []
            target_sid = sorted({p.sensor_id for p in faulty})[-1]
            for ts in slice_ts[:cal_n]:
                vals = dict(by_ts.get(ts, []))
                if len(vals) >= 3 and target_sid in vals:
                    sib = float(np.median([v for k, v in vals.items() if k != target_sid]))
                    early_offsets.append(vals[target_sid] - sib)
            base_off = float(np.median(early_offsets)) if early_offsets else 0.0
            for ts in slice_ts[local_onset:]:
                vals = dict(by_ts.get(ts, []))
                if len(vals) >= 3 and target_sid in vals:
                    sib = float(np.median([v for k, v in vals.items() if k != target_sid]))
                    if abs((vals[target_sid] - sib) - base_off) >= 7.0:
                        t_breach = ts
                        break
        elif expected_cat == "cooling_humidifier_conflict":
            f_agg, _ = aggregate_cave_telemetry(faulty, step_minutes=resolved_step)
            post_rh = f_agg["rh_mean"].to_numpy(dtype=float)
            for k in range(local_onset + 8, len(post_rh)):
                if np.all(np.isfinite(post_rh[k - 8 : k + 1])) and float(np.std(post_rh[k - 8 : k + 1])) >= 5.0:
                    t_breach = f_agg.index[k].to_pydatetime()
                    break

        t_first_alert = None
        first_severity = None
        reported_lead_time = None
        alerts_count = 0
        replay_indices = list(range(local_onset + 4, len(slice_ts), 4))
        if replay_indices and replay_indices[-1] != len(slice_ts) - 1:
            replay_indices.append(len(slice_ts) - 1)

        for r_idx in replay_indices:
            cutoff_ts = slice_ts[r_idx]
            prefix = [p for p in faulty if p.timestamp <= cutoff_ts]
            future_limit = cutoff_ts + timedelta(hours=horizon_hours)
            w_win = (
                [w for w in weather_sorted if w.timestamp <= future_limit]
                if (cave.has_matched_weather and weather_sorted)
                else []
            )
            fc = engine.forecast(
                cave=cave,
                telemetry=prefix,
                weather=w_win,
                horizon_hours=horizon_hours,
                step_minutes=resolved_step,
                backend=backend,
                max_context_steps=context_steps,
            )
            alerts = run_all_detectors(cave, fc, prefix, simulated=True)
            matching = [a for a in alerts if a.category == expected_cat]
            if matching:
                t_first_alert = cutoff_ts
                first_severity = matching[0].severity
                reported_lead_time = matching[0].lead_time_hours
                alerts_count = len(matching)
                break

        pre_breach_lead: float | None = None
        if t_first_alert is not None and t_breach is not None:
            pre_breach_lead = round((t_breach - t_first_alert).total_seconds() / 3600.0, 2)

        results.append(
            {
                "scenario": scenario_name,
                "category": expected_cat,
                "detected": t_first_alert is not None,
                "hit_rate_pct": 100.0 if t_first_alert is not None else 0.0,
                "lead_time_hours": reported_lead_time,
                "pre_breach_lead_time_hours": pre_breach_lead,
                "severity": first_severity,
                "alerts_count": alerts_count,
                "step_hours": round(dt_h, 2),
            }
        )
    return results


def _evaluate_real_events(
    cave: CaveConfig,
    sorted_pts: Sequence[TelemetryPoint],
    weather_sorted: Sequence[WeatherCovariatePoint],
    agg,
    engine,
    resolved_step: int,
    backend: Literal["auto", "timestral", "statistical"],
    context_steps: int,
) -> dict:
    """Evaluate forecast residuals and real valve gain mismatch against real events."""
    events = load_real_event_windows(cave.cave_id, step_minutes=resolved_step)
    if not events:
        return {
            "source": cave.dataset_source,
            "total_events": 0,
            "events_evaluated": 0,
            "detected_events": 0,
            "recall_pct": 0.0,
            "events": [],
        }

    use_humidity = bool(cave.has_humidity and agg["rh_mean"].notna().any())
    temp_diffs = np.abs(np.diff(agg["temp_mean"].to_numpy(dtype=float)))
    temp_diffs = temp_diffs[np.isfinite(temp_diffs)]
    base_t_mad = float(np.median(temp_diffs)) if len(temp_diffs) else 0.2
    t_thresh = max(0.8, base_t_mad * 3.0)

    if use_humidity:
        rh_diffs = np.abs(np.diff(agg["rh_mean"].to_numpy(dtype=float)))
        rh_diffs = rh_diffs[np.isfinite(rh_diffs)]
        base_r_mad = float(np.median(rh_diffs)) if len(rh_diffs) else 1.0
        r_thresh = max(3.0, base_r_mad * 3.0)
    else:
        r_thresh = None

    has_dual_valves = bool(
        "compressor_on" in agg.columns
        and "aux_power" in agg.columns
        and agg["compressor_on"].notna().any()
        and agg["aux_power"].notna().any()
    )
    if has_dual_valves:
        cold_all = agg["compressor_on"].to_numpy(dtype=float)
        hot_all = agg["aux_power"].to_numpy(dtype=float)
        temp_all = agg["temp_mean"].to_numpy(dtype=float)
        # Baseline valve demand during normal operation
        finite_cold = cold_all[np.isfinite(cold_all)]
        base_cold_p75 = float(np.percentile(finite_cold, 75)) if len(finite_cold) else 0.5
        base_cold_med = float(np.median(finite_cold)) if len(finite_cold) else 0.2
    else:
        base_cold_p75 = 0.5
        base_cold_med = 0.2

    target_events = [
        ev
        for ev in events
        if ev.event_type in ("door_opened_sustained", "damper_fault", "valve_fault", "defrost_or_thermal_spike")
    ]
    if not target_events:
        target_events = events
    eval_slice = target_events[:10]

    evaluated: list[dict] = []
    detected_count = 0
    for ev in eval_slice:
        ev_rows = agg[
            (agg.index >= ev.start_ts - timedelta(minutes=resolved_step))
            & (agg.index <= ev.end_ts + timedelta(minutes=resolved_step * 2))
        ]
        if len(ev_rows) == 0:
            continue

        start_pos = agg.index.get_indexer([ev_rows.index[0]])[0]
        if start_pos < 24:
            continue

        cutoff_ts = agg.index[start_pos - 1].to_pydatetime()
        ctx_points = [p for p in sorted_pts if p.timestamp <= cutoff_ts]
        horizon_steps = max(4, min(16, len(ev_rows)))
        horizon_h = max(1, int(round((horizon_steps * resolved_step) / 60.0)))
        future_limit = cutoff_ts + timedelta(hours=horizon_h)
        w_win = (
            [w for w in weather_sorted if w.timestamp <= future_limit]
            if (cave.has_matched_weather and weather_sorted)
            else []
        )
        fc = engine.forecast(
            cave=cave,
            telemetry=ctx_points,
            weather=w_win,
            horizon_hours=horizon_h,
            step_minutes=resolved_step,
            backend=backend,
            max_context_steps=min(context_steps, start_pos),
        )
        pred_len = min(len(ev_rows), len(fc.temp_forecast.p50))
        actual_t = ev_rows["temp_mean"].to_numpy(dtype=float)[:pred_len]
        pred_t = np.asarray(fc.temp_forecast.p50[:pred_len], dtype=float)
        max_t_resid = float(np.nanmax(np.abs(actual_t - pred_t))) if pred_len else 0.0

        max_r_resid: float | None = None
        rh_flagged = False
        if use_humidity and r_thresh is not None and fc.rh_forecast.p50:
            actual_r = ev_rows["rh_mean"].to_numpy(dtype=float)[:pred_len]
            pred_r = np.asarray(fc.rh_forecast.p50[:pred_len], dtype=float)
            max_r_resid = float(np.nanmax(np.abs(actual_r - pred_r))) if pred_len else 0.0
            rh_flagged = max_r_resid >= r_thresh

        # Real dual valve actuator cooling gain mismatch check (e.g. AHU03 valve_fault)
        actuator_mismatch = False
        if has_dual_valves and len(ev_rows) >= 4:
            ev_cold = ev_rows["compressor_on"].to_numpy(dtype=float)
            ev_hot = ev_rows["aux_power"].to_numpy(dtype=float)
            ev_temp = ev_rows["temp_mean"].to_numpy(dtype=float)
            both_active = float(np.nanmean((ev_cold > 0.15) & (ev_hot > 0.15)))
            cold_mean = float(np.nanmean(ev_cold))
            temp_change = float(np.nanmean(ev_temp[-3:]) - np.nanmean(ev_temp[:3])) if len(ev_temp) >= 6 else 0.0
            # High cooling valve demand relative to baseline without cooling response, or simultaneous fighting
            actuator_mismatch = bool(
                both_active >= 0.25
                or (cold_mean > max(0.30, base_cold_p75, base_cold_med * 1.5) and temp_change >= -0.3)
            )

        flagged = (max_t_resid >= t_thresh) or rh_flagged or actuator_mismatch
        if flagged:
            detected_count += 1

        evaluated.append(
            {
                "event_type": ev.event_type,
                "start_ts": ev.start_ts.isoformat(),
                "duration_minutes": ev.duration_minutes,
                "max_temp_residual_c": round(max_t_resid, 3),
                "max_rh_residual_pct": round(max_r_resid, 3) if max_r_resid is not None else None,
                "actuator_mismatch_detected": actuator_mismatch,
                "residual_spike_detected": flagged,
            }
        )

    n_eval = len(evaluated)
    return {
        "source": eval_slice[0].source if eval_slice else cave.dataset_source,
        "total_events": len(target_events),
        "events_evaluated": n_eval,
        "detected_events": detected_count,
        "recall_pct": round((detected_count / n_eval) * 100.0, 2) if n_eval else 0.0,
        "temp_residual_threshold_c": round(t_thresh, 3),
        "rh_residual_threshold_pct": round(r_thresh, 3) if r_thresh is not None else None,
        "events": evaluated,
    }


def run_rolling_backtest(
    cave: CaveConfig | str = "hohenheim-cold-room",
    telemetry: Sequence[TelemetryPoint] | None = None,
    weather: Sequence[WeatherCovariatePoint] | None = None,
    context_steps: int = 672,
    horizon_steps: int = 64,
    windows: int = 8,
    backend: Literal["auto", "timestral", "statistical"] = "auto",
    step_minutes: int = 15,
    model_id: str | None = None,
    evaluate_faults: bool = True,
    evaluate_ablations: bool = True,
    evaluate_real_events: bool = True,
) -> BacktestReport:
    """Run leak free rolling origin backtest with 28M default, conformal, and traces."""
    cave_cfg = get_cave_config(cave) if isinstance(cave, str) else cave
    points = (
        list(telemetry)
        if telemetry is not None
        else load_cave_telemetry(cave_cfg.cave_id, resample_minutes=step_minutes)
    )
    if weather is not None:
        weather_pts = list(weather) if cave_cfg.has_matched_weather else []
    else:
        weather_pts = load_cached_weather(cave_cfg.cave_id) if cave_cfg.has_matched_weather else []

    if not points:
        raise ValueError(f"No telemetry available for site {cave_cfg.cave_id}.")

    agg, resolved_step = aggregate_cave_telemetry(points, step_minutes=step_minutes)
    total_steps = len(agg)
    if total_steps < 16:
        raise ValueError("Insufficient telemetry steps for rolling origin backtest.")

    eff_horizon = min(horizon_steps, max(4, total_steps // 6))
    # Adapt context safely on shorter series so all requested windows fit
    eff_context = min(context_steps, max(192, total_steps - eff_horizon * 2))
    eff_context = min(eff_context, max(8, total_steps - eff_horizon - 1))
    max_origin = total_steps - eff_horizon
    min_origin = eff_context

    if max_origin <= min_origin:
        origins = [max_origin]
    else:
        n_win = max(1, int(windows))
        raw_origins = np.linspace(min_origin, max_origin, num=n_win)
        origins = sorted({int(round(x)) for x in raw_origins})

    horizon_hours = max(1, int(round((eff_horizon * resolved_step) / 60.0)))
    sorted_pts = sorted(points, key=lambda p: p.timestamp)
    weather_sorted = sorted(weather_pts, key=lambda w: w.timestamp)

    primary_model_id = model_id or DEFAULT_TIMESTRAL_MODEL_ID
    primary_use_weather = bool(cave_cfg.has_matched_weather and weather_sorted)
    short_label = primary_model_id.split("/")[-1].replace("-", " ")
    primary_name = (
        f"{short_label} + Weather"
        if (backend != "statistical" and primary_use_weather)
        else f"{short_label} (No Weather)"
        if backend != "statistical"
        else "Statistical Baseline"
    )

    primary_summary, primary_fpr, primary_traces, primary_conformal = _evaluate_ablation_variant(
        name=primary_name,
        model_id=primary_model_id,
        backend=backend,
        use_weather=primary_use_weather,
        cave=cave_cfg,
        sorted_pts=sorted_pts,
        weather_sorted=weather_sorted,
        agg=agg,
        origins=origins,
        eff_context=eff_context,
        eff_horizon=eff_horizon,
        horizon_hours=horizon_hours,
        resolved_step=resolved_step,
        use_calendar=True,
    )

    baseline_summary, _, baseline_traces, _ = _evaluate_ablation_variant(
        name="Statistical Baseline",
        model_id=None,
        backend="statistical",
        use_weather=False,
        cave=cave_cfg,
        sorted_pts=sorted_pts,
        weather_sorted=weather_sorted,
        agg=agg,
        origins=origins,
        eff_context=eff_context,
        eff_horizon=eff_horizon,
        horizon_hours=horizon_hours,
        resolved_step=resolved_step,
        use_calendar=False,
    )

    # Merge baseline trajectories and errors into primary window traces
    for pt, bt in zip(primary_traces, baseline_traces):
        pt["baseline_temp_p50"] = bt["timestral_temp_p50"]
        pt["baseline_rh_p50"] = bt["timestral_rh_p50"]
        pt["baseline_dp_p50"] = bt["timestral_dp_p50"]
        pt["baseline_temp_mae_c"] = bt["temp_mae_c"]
        pt["baseline_rh_mae_pct"] = bt["rh_mae_pct"]
        pt["baseline_dp_mae_c"] = bt["dp_mae_c"]
        if primary_model_id == DEFAULT_TIMESTRAL_MODEL_ID and backend != "statistical":
            pt["ablation_28m_temp_p50"] = pt["timestral_temp_p50"]
            pt["ablation_28m_rh_p50"] = pt["timestral_rh_p50"]
            pt["ablation_28m_dp_p50"] = pt["timestral_dp_p50"]

    ablations: list[dict] = []
    if evaluate_ablations:
        # 1. Timestral 28M (Weather when available)
        if is_timestral_available(DEFAULT_TIMESTRAL_MODEL_ID, local_files_only=True):
            if primary_model_id == DEFAULT_TIMESTRAL_MODEL_ID and backend != "statistical":
                ablations.append(primary_summary)
                if primary_conformal is not None:
                    ablations.append(primary_conformal)
            else:
                label_28m = "Timestral 28M + Weather" if primary_use_weather else "Timestral 28M (No Weather)"
                sum_28m, _, traces_28m, conf_28m = _evaluate_ablation_variant(
                    name=label_28m,
                    model_id=DEFAULT_TIMESTRAL_MODEL_ID,
                    backend="timestral",
                    use_weather=primary_use_weather,
                    cave=cave_cfg,
                    sorted_pts=sorted_pts,
                    weather_sorted=weather_sorted,
                    agg=agg,
                    origins=origins,
                    eff_context=eff_context,
                    eff_horizon=eff_horizon,
                    horizon_hours=horizon_hours,
                    resolved_step=resolved_step,
                    use_calendar=True,
                )
                ablations.append(sum_28m)
                if conf_28m is not None:
                    ablations.append(conf_28m)
                for pt, t28 in zip(primary_traces, traces_28m):
                    pt["ablation_28m_temp_p50"] = t28["timestral_temp_p50"]
                    pt["ablation_28m_rh_p50"] = t28["timestral_rh_p50"]
                    pt["ablation_28m_dp_p50"] = t28["timestral_dp_p50"]

        # 2. Timestral 5M + Weather (when matched weather exists)
        if primary_use_weather and is_timestral_available(LIGHTWEIGHT_TIMESTRAL_MODEL_ID, local_files_only=True):
            sum_5m_w, _, traces_5m_w, _ = _evaluate_ablation_variant(
                name="Timestral 5M + Weather",
                model_id=LIGHTWEIGHT_TIMESTRAL_MODEL_ID,
                backend="timestral",
                use_weather=True,
                cave=cave_cfg,
                sorted_pts=sorted_pts,
                weather_sorted=weather_sorted,
                agg=agg,
                origins=origins,
                eff_context=eff_context,
                eff_horizon=eff_horizon,
                horizon_hours=horizon_hours,
                resolved_step=resolved_step,
                use_calendar=True,
            )
            ablations.append(sum_5m_w)
            for pt, t5 in zip(primary_traces, traces_5m_w):
                pt["ablation_5m_temp_p50"] = t5["timestral_temp_p50"]
                pt["ablation_5m_rh_p50"] = t5["timestral_rh_p50"]
                pt["ablation_5m_dp_p50"] = t5["timestral_dp_p50"]

        # 3. Timestral 5M (No Weather)
        if is_timestral_available(LIGHTWEIGHT_TIMESTRAL_MODEL_ID, local_files_only=True):
            sum_5m_nw, _, traces_5m_nw, _ = _evaluate_ablation_variant(
                name="Timestral 5M (No Weather)",
                model_id=LIGHTWEIGHT_TIMESTRAL_MODEL_ID,
                backend="timestral",
                use_weather=False,
                cave=cave_cfg,
                sorted_pts=sorted_pts,
                weather_sorted=weather_sorted,
                agg=agg,
                origins=origins,
                eff_context=eff_context,
                eff_horizon=eff_horizon,
                horizon_hours=horizon_hours,
                resolved_step=resolved_step,
                use_calendar=True,
            )
            ablations.append(sum_5m_nw)
            if not primary_use_weather:
                for pt, t5 in zip(primary_traces, traces_5m_nw):
                    pt["ablation_5m_temp_p50"] = t5["timestral_temp_p50"]
                    pt["ablation_5m_rh_p50"] = t5["timestral_rh_p50"]
                    pt["ablation_5m_dp_p50"] = t5["timestral_dp_p50"]

        # 4. Statistical Baseline
        ablations.append(baseline_summary)

    engine = get_shared_engine(model_id=primary_model_id)
    fault_results = (
        _replay_incipient_fault_scenarios(
            cave=cave_cfg,
            sorted_pts=sorted_pts,
            weather_sorted=weather_sorted,
            engine=engine,
            horizon_hours=max(24, horizon_hours),
            resolved_step=resolved_step,
            backend=backend,
            context_steps=eff_context,
        )
        if evaluate_faults
        else []
    )

    real_eval = (
        _evaluate_real_events(
            cave=cave_cfg,
            sorted_pts=sorted_pts,
            weather_sorted=weather_sorted,
            agg=agg,
            engine=engine,
            resolved_step=resolved_step,
            backend=backend,
            context_steps=eff_context,
        )
        if evaluate_real_events
        else None
    )

    weather_source = weather_sorted[0].source if (cave_cfg.has_matched_weather and weather_sorted) else "none"

    return BacktestReport(
        cave_id=cave_cfg.cave_id,
        dataset_source=cave_cfg.dataset_source,
        weather_source=weather_source,
        model_used=primary_summary["model_id"],
        baseline_model=StatisticalBaselineForecaster.model_name,
        context_steps=eff_context,
        horizon_steps=eff_horizon,
        windows_evaluated=len(origins),
        temp_mae_c=primary_summary["temp_mae_c"],
        temp_rmse_c=primary_summary["temp_rmse_c"],
        rh_mae_pct=primary_summary["rh_mae_pct"],
        rh_rmse_pct=primary_summary["rh_rmse_pct"],
        temp_coverage_80_pct=primary_summary["temp_coverage_80_pct"],
        rh_coverage_80_pct=primary_summary["rh_coverage_80_pct"],
        baseline_temp_mae_c=baseline_summary["temp_mae_c"],
        baseline_rh_mae_pct=baseline_summary["rh_mae_pct"],
        dp_mae_c=primary_summary["dp_mae_c"],
        dp_rmse_c=primary_summary["dp_rmse_c"],
        dp_coverage_80_pct=primary_summary["dp_coverage_80_pct"],
        temp_pinball_loss=primary_summary["temp_pinball_loss"],
        rh_pinball_loss=primary_summary["rh_pinball_loss"],
        dp_pinball_loss=primary_summary["dp_pinball_loss"],
        temp_interval_width_c=primary_summary["temp_interval_width_c"],
        rh_interval_width_pct=primary_summary["rh_interval_width_pct"],
        dp_interval_width_c=primary_summary["dp_interval_width_c"],
        fault_scenarios=fault_results,
        ablations=ablations,
        clean_false_positive_rates=primary_fpr,
        real_event_evaluation=real_eval,
        window_traces=primary_traces,
    )
