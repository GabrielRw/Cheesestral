"""CUSUM and Timestral powered early warning detectors and excursion checks."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from cheesestral.schemas import AlertEvent, CaveConfig, ForecastResult, TelemetryPoint


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _alert_id(
    cave_id: str,
    category: str,
    timestamp: datetime,
    sensor_id: str | None = None,
    simulated: bool = False,
) -> str:
    prefix = "sim" if simulated else "alt"
    raw = f"{prefix}:{cave_id}:{category}:{_to_utc(timestamp).isoformat()}:{sensor_id or 'cave'}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _step_hours(forecast: ForecastResult) -> float:
    return max(forecast.step_minutes / 60.0, 1.0 / 60.0)


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    w = max(1, min(window, n))
    out = np.empty(n, dtype=float)
    for i in range(n):
        seg = arr[max(0, i - w + 1) : i + 1]
        finite = seg[np.isfinite(seg)]
        out[i] = float(np.median(finite)) if len(finite) else np.nan
    return out


def _robust_slope_per_hour(values: np.ndarray, step_hours: float) -> float:
    """Estimate trend slope resistant to brief door opening spikes via block medians."""
    y = np.asarray(values, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 8:
        return 0.0

    block_size = max(2, min(n // 4, int(round(3.0 / step_hours))))
    n_blocks = n // block_size
    if n_blocks < 3:
        x = np.arange(n, dtype=float) * step_hours
        slope, _ = np.polyfit(x, y, 1)
        return float(slope)

    block_x: list[float] = []
    block_y: list[float] = []
    for i in range(n_blocks):
        seg = y[i * block_size : (i + 1) * block_size]
        block_x.append((i + 0.5) * block_size * step_hours)
        block_y.append(float(np.median(seg)))

    slopes: list[float] = []
    for i in range(len(block_x)):
        for j in range(i + 1, len(block_x)):
            dx = block_x[j] - block_x[i]
            if dx > 0:
                slopes.append((block_y[j] - block_y[i]) / dx)
    return float(np.median(slopes)) if slopes else 0.0


def _positive_cusum(residuals: np.ndarray, allowance: float) -> float:
    s = 0.0
    for r in residuals:
        if np.isfinite(r):
            s = max(0.0, s + (float(r) - allowance))
    return float(s)


def _two_sided_cusum(residuals: np.ndarray, allowance: float) -> tuple[float, float]:
    s_pos = 0.0
    s_neg = 0.0
    for r in residuals:
        if np.isfinite(r):
            val = float(r)
            s_pos = max(0.0, s_pos + (val - allowance))
            s_neg = max(0.0, s_neg + (-val - allowance))
    return float(s_pos), float(s_neg)


def _mean_duty_cycle(points: Sequence[TelemetryPoint]) -> tuple[float | None, float | None, float | None]:
    """Compare early and late compressor duty when genuine actuator readings exist."""
    comp_rows = sorted(
        [(_to_utc(p.timestamp), float(p.compressor_on)) for p in points if p.compressor_on is not None],
        key=lambda item: item[0],
    )
    if len(comp_rows) < 12:
        return None, None, None

    grouped: dict[datetime, list[float]] = {}
    for ts, val in comp_rows:
        grouped.setdefault(ts, []).append(val)
    ordered_ts = sorted(grouped.keys())
    series = np.array([float(np.mean(grouped[ts])) for ts in ordered_ts], dtype=float)
    if len(series) < 12:
        return None, None, None

    mid = len(series) // 2
    early = series[:mid]
    late = series[mid:]

    def _avg_on_run(arr: np.ndarray) -> float:
        runs: list[int] = []
        current = 0
        for v in arr:
            if v >= 0.5:
                current += 1
            elif current > 0:
                runs.append(current)
                current = 0
        if current > 0:
            runs.append(current)
        return float(np.mean(runs)) if runs else 0.0

    early_duty = float(np.mean(early))
    late_duty = float(np.mean(late))
    early_run = _avg_on_run(early)
    late_run = _avg_on_run(late)
    ratio = (late_run / early_run) if early_run > 0 else (2.0 if late_run > 0 else 1.0)
    return early_duty, late_duty, float(ratio)


def detect_compressor_drift(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint] | None = None,
    simulated: bool = False,
) -> list[AlertEvent]:
    """Detect incipient refrigeration drift via diurnal CUSUM and local slope.

    Combines a 2 hour rolling median smoother, causal 24 hour lagged residuals,
    one sided positive CUSUM, an 18 hour robust local slope, a 96 hour multi day
    slope, and Timestral P90 upper limit projection to warn prior to breach.
    """
    hist_t = np.asarray(forecast.history_temp_c, dtype=float)
    if len(hist_t) < 16:
        return []

    dt_h = _step_hours(forecast)
    steps_2h = max(2, int(round(2.0 / dt_h)))
    steps_18h = min(len(hist_t), max(12, int(round(18.0 / dt_h))))
    steps_24h = max(8, int(round(24.0 / dt_h)))
    steps_96h = min(len(hist_t), max(16, int(round(96.0 / dt_h))))

    smooth_t = _rolling_median(hist_t, steps_2h)
    recent_96 = hist_t[-steps_96h:]
    recent_18 = smooth_t[-steps_18h:]

    slope_96 = _robust_slope_per_hour(recent_96, dt_h)
    slope_18 = _robust_slope_per_hour(recent_18, dt_h)
    effective_slope = max(slope_96, slope_18)

    # Causal 24 hour lagged diurnal residuals over trailing 24h
    tail_len = min(len(smooth_t), steps_24h)
    if len(smooth_t) > steps_24h + 4:
        diurnal_residuals = smooth_t[-tail_len:] - smooth_t[-tail_len - steps_24h : -steps_24h]
    else:
        baseline_head = smooth_t[: max(4, len(smooth_t) // 3)]
        diurnal_residuals = smooth_t[-tail_len:] - float(np.median(baseline_head))

    # Normalize CUSUM allowance and threshold by site tolerance
    cusum_k = max(0.25, 0.12 * cave.temp_tolerance_c)
    cusum_thresh = max(6.5, 3.8 * cave.temp_tolerance_c)
    cusum_score = _positive_cusum(diurnal_residuals, allowance=cusum_k)

    upper_limit = cave.target_temp_c + cave.temp_tolerance_c
    p50 = np.asarray(forecast.temp_forecast.p50, dtype=float)
    p90 = np.asarray(forecast.temp_forecast.p90, dtype=float)

    p90_exceed_mask = p90 > upper_limit
    p50_exceed_mask = p50 > upper_limit
    p90_exceed_frac = float(np.mean(p90_exceed_mask)) if len(p90) else 0.0
    p50_exceed_frac = float(np.mean(p50_exceed_mask)) if len(p50) else 0.0
    p50_max = float(np.max(p50)) if len(p50) else float(smooth_t[-1])
    p90_max = float(np.max(p90)) if len(p90) else float(smooth_t[-1])

    tail_steps = max(4, min(len(recent_96) // 3, int(round(6.0 / dt_h))))
    recent_med = float(np.median(recent_96[-tail_steps:]))
    baseline_slice = recent_96[:-tail_steps]
    baseline_med = float(np.median(baseline_slice)) if len(baseline_slice) >= 4 else cave.target_temp_c
    residual_rise_c = recent_med - baseline_med
    current_smoothed = float(smooth_t[-1])
    below_limit_now = current_smoothed < upper_limit

    early_duty, late_duty, run_ratio = _mean_duty_cycle(telemetry) if telemetry else (None, None, None)
    cycle_lengthening = bool(
        early_duty is not None
        and late_duty is not None
        and run_ratio is not None
        and ((late_duty - early_duty) >= 0.10 or run_ratio >= 1.30)
    )

    min_rise_c = max(0.55, 0.30 * cave.temp_tolerance_c)
    min_slope_96 = 0.026 if cave.temp_tolerance_c <= 2.5 else 0.055
    min_slope_18 = 0.045 if cave.temp_tolerance_c <= 2.5 else 0.095
    p50_rising = bool(
        len(p50) >= 6
        and float(np.median(p50[len(p50) // 2 :])) >= recent_med - 0.50
        and float(np.median(p50[-max(2, len(p50) // 3) :])) >= baseline_med + min_rise_c
    )

    # Path A: Multi day drift (catches sustained slow degradation)
    sustained_drift = (
        slope_96 >= min_slope_96
        and residual_rise_c >= min_rise_c
        and (p90_exceed_frac >= 0.35 or p50_exceed_frac >= 0.15)
        and p50_rising
    )

    # Path B: Early incipient CUSUM plus 18h local slope plus P90 crossing forecast
    recent_18_rise = float(np.median(recent_18[-max(3, steps_2h) :])) - float(np.median(recent_18[: max(4, steps_2h * 2)]))
    incipient_cusum = (
        cusum_score >= cusum_thresh
        and slope_18 >= min_slope_18
        and slope_96 >= 0.005
        and recent_18_rise >= max(0.75, 0.35 * cave.temp_tolerance_c)
        and (p90_exceed_frac >= 0.18 or p90_max > upper_limit)
    )

    # Path C: Optional compressor duty corroboration when genuinely present
    duty_corroborated = (
        cycle_lengthening
        and effective_slope >= min_slope_96 * 0.9
        and residual_rise_c >= min_rise_c * 0.8
        and (p90_exceed_frac >= 0.20 or p90_max > upper_limit)
    )

    if not (sustained_drift or incipient_cusum or duty_corroborated):
        return []

    lead_time_hours: float | None = None
    p50_cross = np.where(p50_exceed_mask)[0]
    p90_cross = np.where(p90_exceed_mask)[0]
    if below_limit_now and len(p50_cross) > 0:
        lead_time_hours = round(float((int(p50_cross[0]) + 1) * dt_h), 1)
    elif below_limit_now and len(p90_cross) > 0:
        lead_time_hours = round(float((int(p90_cross[0]) + 1) * dt_h), 1)
    elif below_limit_now and effective_slope > 0.005:
        gap = max(0.0, upper_limit - current_smoothed)
        lead_time_hours = round(min(168.0, max(dt_h, gap / effective_slope)), 1)
    elif len(p50_cross) > 0:
        lead_time_hours = round(float((int(p50_cross[0]) + 1) * dt_h), 1)
    elif len(p90_cross) > 0:
        lead_time_hours = round(float((int(p90_cross[0]) + 1) * dt_h), 1)

    severity = (
        "critical"
        if (p50_max >= upper_limit + 0.8 or p90_exceed_frac >= 0.75)
        else "warning"
    )
    cycle_note = ""
    if cycle_lengthening and early_duty is not None and late_duty is not None:
        cycle_note = (
            f" Cooling valve or compressor duty rose from {early_duty * 100:.0f}% to {late_duty * 100:.0f}% "
            f"(run length ratio {run_ratio:.2f})."
        )
    lead_note = (
        f" Estimated lead time to {upper_limit:.1f} C limit is {lead_time_hours:.1f} hours."
        if lead_time_hours is not None
        else ""
    )
    stage_note = "Incipient" if below_limit_now else "Active"
    detail = (
        f"{stage_note} upward temperature drift of {residual_rise_c:+.2f} C "
        f"(96h slope {slope_96:+.3f} C/h, 18h slope {slope_18:+.3f} C/h, "
        f"diurnal CUSUM {cusum_score:.1f}). "
        f"Timestral P90 exceeds {upper_limit:.1f} C on {p90_exceed_frac * 100:.0f}% of the forecast horizon "
        f"(peak P90 {p90_max:.2f} C, peak P50 {p50_max:.2f} C)."
        f"{cycle_note}{lead_note}"
    )

    return [
        AlertEvent(
            id=_alert_id(cave.cave_id, "compressor_drift", forecast.generated_at, simulated=simulated),
            cave_id=cave.cave_id,
            created_at=forecast.generated_at,
            category="compressor_drift",
            severity=severity,
            title="Compressor cooling drift detected",
            detail=detail,
            lead_time_hours=lead_time_hours,
            metric_value=round(effective_slope * 24.0, 3),
            corrective_action=(
                "Inspect condenser coils, evaporator defrost cycle, door gaskets, "
                "and refrigerant charge."
            ),
            simulated=simulated,
            last_seen_at=forecast.generated_at,
        )
    ]


def detect_cooling_humidifier_conflict(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint] | None = None,
    simulated: bool = False,
) -> list[AlertEvent]:
    """Detect rapid anti phase hunting between cooling and humidification controls.

    Uses both a fast 4 to 6 hour high frequency oscillation test (catching early
    hunting within 2 to 3 cycles) and a 24 hour sustained test while ignoring
    smooth diurnal psychrometric inverse correlation.
    """
    if not cave.has_humidity or not forecast.rh_forecast.p50 or not forecast.history_rh_pct:
        return []

    hist_t = np.asarray(forecast.history_temp_c, dtype=float)
    hist_rh = np.asarray(forecast.history_rh_pct, dtype=float)
    if len(hist_t) < 12 or len(hist_rh) < 12:
        return []

    dt_h = _step_hours(forecast)

    def _window_stats(win_steps: int) -> tuple[float, float, float, float, float]:
        w = min(len(hist_t), max(8, win_steps))
        tw = hist_t[-w:]
        rw = hist_rh[-w:]
        dt = np.diff(tw)
        drh = np.diff(rw)
        if len(dt) < 6 or np.std(dt) < 1e-4 or np.std(drh) < 1e-4:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        corr = float(np.corrcoef(dt, drh)[0, 1])
        corr = corr if np.isfinite(corr) else 0.0
        ac1 = (
            float(np.corrcoef(drh[:-1], drh[1:])[0, 1])
            if np.std(drh[:-1]) > 1e-4 and np.std(drh[1:]) > 1e-4
            else 0.0
        )
        ac1 = ac1 if np.isfinite(ac1) else 0.0
        rh_signs = np.sign(drh[np.abs(drh) > 0.2])
        flips = float(np.mean(rh_signs[1:] != rh_signs[:-1])) if len(rh_signs) >= 4 else 0.0
        mean_abs_drh = float(np.mean(np.abs(drh)))
        rh_std = float(np.std(rw))
        return corr, ac1, flips, mean_abs_drh, rh_std

    # Fast 5 hour window catches early incipient hunting before 24h RH variance spikes
    corr_fast, ac1_fast, flips_fast, mag_fast, std_fast = _window_stats(int(round(5.0 / dt_h)))
    fast_hunting = (
        corr_fast <= -0.55
        and flips_fast >= 0.55
        and mag_fast >= 1.6
        and std_fast >= 2.2
        and ac1_fast <= 0.15
    )

    # Full 24 hour sustained hunting window
    corr_24, ac1_24, flips_24, _, std_24 = _window_stats(int(round(24.0 / dt_h)))
    sustained_hunting = (
        corr_24 <= -0.45
        and flips_24 >= 0.45
        and ac1_24 <= 0.05
        and std_24 >= 2.8
    )

    # Genuine actuator overlap only when BOTH channels are non null in telemetry
    actuator_overlap = 0.0
    if telemetry:
        win_24 = min(len(hist_t), max(16, int(round(24.0 / dt_h))))
        pairs = [
            (float(p.compressor_on), float(p.humidifier_on))
            for p in telemetry[-max(16, win_24 * 2) :]
            if p.compressor_on is not None and p.humidifier_on is not None
        ]
        if len(pairs) >= 8:
            actuator_overlap = float(
                np.mean([1.0 if (c >= 0.5 and h >= 0.5) else 0.0 for c, h in pairs])
            )
    overlap_conflict = actuator_overlap >= 0.25 and std_24 >= 2.5

    if not (fast_hunting or sustained_hunting or overlap_conflict):
        return []

    use_fast = fast_hunting and not sustained_hunting
    rep_corr = corr_fast if use_fast else corr_24
    rep_ac1 = ac1_fast if use_fast else ac1_24
    rep_flips = flips_fast if use_fast else flips_24
    rep_std = std_fast if use_fast else std_24

    rh_p10 = np.asarray(forecast.rh_forecast.p10, dtype=float)
    rh_p90 = np.asarray(forecast.rh_forecast.p90, dtype=float)
    band_widths = rh_p90 - rh_p10
    mean_band = float(np.mean(band_widths)) if len(band_widths) else 0.0
    max_band = float(np.max(band_widths)) if len(band_widths) else 0.0

    severity = (
        "critical"
        if (rep_corr <= -0.70 and rep_flips >= 0.65 and rep_std >= 4.0) or actuator_overlap >= 0.40
        else "warning"
    )
    overlap_note = (
        f" Simultaneous cooling and humidifier activity reached {actuator_overlap * 100:.0f}%."
        if actuator_overlap >= 0.15
        else ""
    )
    window_note = "fast 5 hour window" if use_fast else "24 hour window"
    detail = (
        f"Rapid anti phase oscillation detected over {window_note} "
        f"(dT versus dRH correlation {rep_corr:.2f}, dRH lag one autocorrelation {rep_ac1:.2f}, "
        f"RH sign reversal rate {rep_flips * 100:.0f}%). "
        f"Recent RH standard deviation is {rep_std:.2f}% "
        f"and Timestral P90 minus P10 RH band averages {mean_band:.1f}% "
        f"(peak {max_band:.1f}%)."
        f"{overlap_note}"
    )

    return [
        AlertEvent(
            id=_alert_id(
                cave.cave_id,
                "cooling_humidifier_conflict",
                forecast.generated_at,
                simulated=simulated,
            ),
            cave_id=cave.cave_id,
            created_at=forecast.generated_at,
            category="cooling_humidifier_conflict",
            severity=severity,
            title="Cooling and humidifier control conflict",
            detail=detail,
            lead_time_hours=round(dt_h, 1),
            metric_value=round(abs(rep_corr), 3),
            corrective_action=(
                "Widen deadband separation between cooling and humidifier controllers "
                "and add lockout interlock delay."
            ),
            simulated=simulated,
            last_seen_at=forecast.generated_at,
        )
    ]


def detect_condensation_risk(
    cave: CaveConfig,
    forecast: ForecastResult,
    simulated: bool = False,
) -> list[AlertEvent]:
    """Detect persistent wall or ceiling condensation risk from P90 dew point margin."""
    if not cave.has_humidity or not forecast.condensation_margin_p90_c:
        return []
    margins = np.asarray(forecast.condensation_margin_p90_c, dtype=float)
    if len(margins) == 0:
        return []

    dt_h = _step_hours(forecast)
    max_steps = min(len(margins), max(1, int(round(48.0 / dt_h))))
    window_margins = margins[:max_steps]
    dp_p90 = np.asarray(forecast.dew_point_forecast.p90[:max_steps], dtype=float)

    critical_mask = window_margins < 0.5
    warning_mask = window_margins < 1.5
    critical_frac = float(np.mean(critical_mask))
    warning_frac = float(np.mean(warning_mask))
    median_margin = float(np.median(window_margins))

    is_critical = median_margin < 0.5 or critical_frac >= 0.55
    is_warning = (median_margin < 1.2 and warning_frac >= 0.60) or warning_frac >= 0.75

    if not (is_critical or is_warning):
        return []

    if is_critical:
        cross_idx = np.where(critical_mask)[0]
        severity = "critical"
        threshold = 0.5
        exposure_pct = critical_frac * 100.0
        title = "Critical condensation risk ahead"
    else:
        cross_idx = np.where(warning_mask)[0]
        severity = "warning"
        threshold = 1.5
        exposure_pct = warning_frac * 100.0
        title = "Condensation margin narrowing"

    first_idx = int(cross_idx[0]) if len(cross_idx) else 0
    lead_time_hours = round(float((first_idx + 1) * dt_h), 1)
    min_idx = int(np.argmin(window_margins))
    min_margin = float(window_margins[min_idx])
    min_dp = float(dp_p90[min_idx]) if len(dp_p90) > min_idx else 0.0
    hours_to_min = round(float((min_idx + 1) * dt_h), 1)

    detail = (
        f"Forecast P90 dew point stays within {threshold:.1f} C of interior wall temperature on "
        f"{exposure_pct:.0f}% of the upcoming horizon, first crossing in {lead_time_hours:.1f} hours. "
        f"Minimum margin is {min_margin:.2f} C at {hours_to_min:.1f} hours ahead "
        f"(projected P90 dew point {min_dp:.2f} C)."
    )

    return [
        AlertEvent(
            id=_alert_id(cave.cave_id, "condensation_risk", forecast.generated_at, simulated=simulated),
            cave_id=cave.cave_id,
            created_at=forecast.generated_at,
            category="condensation_risk",
            severity=severity,
            title=title,
            detail=detail,
            lead_time_hours=lead_time_hours,
            metric_value=round(min_margin, 3),
            corrective_action=(
                "Check cave air circulation, ceiling drip trays, vapor barrier seals, "
                "and temporarily reduce humidifier setpoint before cold outdoor swing."
            ),
            simulated=simulated,
            last_seen_at=forecast.generated_at,
        )
    ]


def detect_hygrometer_drift(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint],
    simulated: bool = False,
) -> list[AlertEvent]:
    """Detect incremental probe humidity drift relative to commissioning offset.

    Learns each probe's static spatial bias against sibling probes over the
    earliest 35% of available history (minimum 24 steps), then monitors the
    residual incremental drift via a two sided CUSUM and recent median shift.
    """
    if not cave.has_humidity or not forecast.rh_forecast.p50 or not telemetry:
        return []

    by_ts_sensor: dict[datetime, dict[str, float]] = {}
    sensor_ids_set: set[str] = set()
    for pt in telemetry:
        if pt.humidity_rh is None or not np.isfinite(pt.humidity_rh):
            continue
        ts = _to_utc(pt.timestamp)
        by_ts_sensor.setdefault(ts, {})[pt.sensor_id] = float(pt.humidity_rh)
        sensor_ids_set.add(pt.sensor_id)

    sensor_ids = sorted(sensor_ids_set)
    if len(sensor_ids) < 3:
        return []

    ordered_ts = sorted(by_ts_sensor.keys())
    if len(ordered_ts) < 32:
        return []

    # Build aligned matrix of probe RH values (n_ts, n_sensors)
    mat = np.full((len(ordered_ts), len(sensor_ids)), np.nan, dtype=float)
    sid_to_col = {sid: idx for idx, sid in enumerate(sensor_ids)}
    for r_idx, ts in enumerate(ordered_ts):
        for sid, val in by_ts_sensor[ts].items():
            mat[r_idx, sid_to_col[sid]] = val

    cal_n = max(24, int(len(ordered_ts) * 0.35))
    cal_n = min(cal_n, max(24, len(ordered_ts) - 8))

    alerts: list[AlertEvent] = []
    for col, sid in enumerate(sensor_ids):
        probe = mat[:, col]
        sib_mat = np.delete(mat, col, axis=1)
        sib_median = np.nanmedian(sib_mat, axis=1)
        offset_series = probe - sib_median

        cal_slice = offset_series[:cal_n]
        cal_finite = cal_slice[np.isfinite(cal_slice)]
        if len(cal_finite) < 8:
            continue

        # Static commissioning spatial offset learned over early history
        commissioning_offset = float(np.median(cal_finite))
        drift_series = offset_series - commissioning_offset
        post_drift = drift_series[cal_n:]
        post_finite = post_drift[np.isfinite(post_drift)]
        if len(post_finite) < 6:
            continue

        recent_tail = post_finite[-min(len(post_finite), 8) :]
        recent_shift = float(np.median(recent_tail))
        abs_shift = abs(recent_shift)

        s_pos, s_neg = _two_sided_cusum(post_finite[-min(len(post_finite), 24) :], allowance=0.8)
        cusum_max = max(s_pos, s_neg)

        # Flag genuine incremental drift relative to commissioning baseline
        if abs_shift >= 4.0 and cusum_max >= 10.0:
            severity = "critical" if abs_shift >= 5.5 else "warning"
            direction = "upward" if recent_shift > 0 else "downward"
            latest_val = float(probe[np.isfinite(probe)][-1])
            latest_sib = float(sib_median[np.isfinite(sib_median)][-1])
            detail = (
                f"Probe {sid} drifted {direction} by {abs_shift:.1f}% RH relative to its "
                f"commissioning offset of {commissioning_offset:+.1f}% RH "
                f"(two sided CUSUM {cusum_max:.1f}). "
                f"Latest reading is {latest_val:.1f}% RH versus sibling median {latest_sib:.1f}% RH."
            )
            alerts.append(
                AlertEvent(
                    id=_alert_id(
                        cave.cave_id,
                        "hygrometer_drift",
                        forecast.generated_at,
                        sensor_id=sid,
                        simulated=simulated,
                    ),
                    cave_id=cave.cave_id,
                    created_at=forecast.generated_at,
                    category="hygrometer_drift",
                    severity=severity,
                    title=f"Hygrometer drift on probe {sid}",
                    detail=detail,
                    sensor_id=sid,
                    metric_value=round(recent_shift, 2),
                    corrective_action=(
                        f"Verify probe {sid} with a saturated salt calibration check "
                        "and inspect the sensor filter cap for brine or mold fouling."
                    ),
                    simulated=simulated,
                    last_seen_at=forecast.generated_at,
                )
            )

    return alerts


def detect_threshold_excursions(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint] | None = None,
    simulated: bool = False,
) -> list[AlertEvent]:
    """Check latest cave mean temperature and RH against configured tolerances."""
    alerts: list[AlertEvent] = []
    if forecast.history_temp_c:
        cur_temp = float(forecast.history_temp_c[-1])
        temp_diff = cur_temp - cave.target_temp_c
        if abs(temp_diff) > cave.temp_tolerance_c:
            severity = "critical" if abs(temp_diff) > cave.temp_tolerance_c * 1.5 else "warning"
            direction = "above" if temp_diff > 0 else "below"
            alerts.append(
                AlertEvent(
                    id=_alert_id(
                        cave.cave_id,
                        "threshold_excursion",
                        forecast.generated_at,
                        sensor_id="temp",
                        simulated=simulated,
                    ),
                    cave_id=cave.cave_id,
                    created_at=forecast.generated_at,
                    category="threshold_excursion",
                    severity=severity,
                    title="Temperature outside site target range",
                    detail=(
                        f"Current mean temperature is {cur_temp:.2f} C, which is "
                        f"{abs(temp_diff):.2f} C {direction} the target of {cave.target_temp_c:.1f} C "
                        f"(tolerance plus or minus {cave.temp_tolerance_c:.1f} C)."
                    ),
                    sensor_id="temp",
                    metric_value=round(temp_diff, 3),
                    corrective_action=(
                        "Confirm refrigeration setpoint, verify door closure, and record core temperature checks "
                        "if excursion persists."
                    ),
                    simulated=simulated,
                    last_seen_at=forecast.generated_at,
                )
            )

    if cave.has_humidity and forecast.history_rh_pct:
        cur_rh = float(forecast.history_rh_pct[-1])
        rh_diff = cur_rh - cave.target_rh_pct
        if abs(rh_diff) > cave.rh_tolerance_pct:
            severity = "critical" if abs(rh_diff) > cave.rh_tolerance_pct * 1.5 else "warning"
            direction = "above" if rh_diff > 0 else "below"
            alerts.append(
                AlertEvent(
                    id=_alert_id(
                        cave.cave_id,
                        "threshold_excursion",
                        forecast.generated_at,
                        sensor_id="rh",
                        simulated=simulated,
                    ),
                    cave_id=cave.cave_id,
                    created_at=forecast.generated_at,
                    category="threshold_excursion",
                    severity=severity,
                    title="Relative humidity outside site target range",
                    detail=(
                        f"Current mean relative humidity is {cur_rh:.1f}%, which is "
                        f"{abs(rh_diff):.1f}% {direction} the target of {cave.target_rh_pct:.1f}% "
                        f"(tolerance plus or minus {cave.rh_tolerance_pct:.1f}%)."
                    ),
                    sensor_id="rh",
                    metric_value=round(rh_diff, 2),
                    corrective_action=(
                        "Inspect ultrasonic humidifier water supply, nozzle mist distribution, "
                        "and fresh air damper position."
                    ),
                    simulated=simulated,
                    last_seen_at=forecast.generated_at,
                )
            )

    return alerts


def detect_compressor_current_anomaly(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint],
    simulated: bool = False,
) -> list[AlertEvent]:
    """Detect upstream CT clamp compressor faults before room temperature breaches.

    Supports three modes when at least 12 real compressor_amps readings exist:
    Mode A (dead compressor or tripped breaker), Mode B (overcurrent or locked
    rotor), and Mode C (sustained amperage creep relative to baseline).
    """
    if not telemetry:
        return []

    rows = sorted(
        [
            (
                _to_utc(p.timestamp),
                float(p.compressor_amps),
                float(p.temperature_c),
            )
            for p in telemetry
            if getattr(p, "compressor_amps", None) is not None and np.isfinite(p.compressor_amps)
        ],
        key=lambda item: item[0],
    )
    if len(rows) < 12:
        return []

    # Collapse multi probe timestamps into one mean reading per timestamp
    grouped_a: dict[datetime, list[float]] = {}
    grouped_t: dict[datetime, list[float]] = {}
    for ts, amp, temp in rows:
        grouped_a.setdefault(ts, []).append(amp)
        grouped_t.setdefault(ts, []).append(temp)

    ordered_ts = sorted(grouped_a.keys())
    if len(ordered_ts) < 12:
        return []

    amps = np.array([float(np.mean(grouped_a[ts])) for ts in ordered_ts], dtype=float)
    temps = np.array([float(np.mean(grouped_t[ts])) for ts in ordered_ts], dtype=float)
    dt_h = _step_hours(forecast)

    steps_30m = max(2, min(len(amps), int(round(0.5 / dt_h))))
    steps_45m = max(3, min(len(amps), int(round(0.75 / dt_h))))
    steps_2h = max(4, min(len(temps), int(round(2.0 / dt_h))))
    steps_5h = max(6, min(len(amps), int(round(5.0 / dt_h))))

    recent_30m_med_a = float(np.median(amps[-steps_30m:]))
    recent_45m_med_a = float(np.median(amps[-steps_45m:]))
    recent_temp = float(np.median(temps[-steps_30m:]))
    upper_limit = cave.target_temp_c + cave.temp_tolerance_c

    # Local 2 hour temperature slope for dead compressor mode
    t_tail = temps[-steps_2h:]
    x_h = np.arange(len(t_tail), dtype=float) * dt_h
    temp_slope_2h = float(np.polyfit(x_h, t_tail, 1)[0]) if len(t_tail) >= 3 and np.ptp(x_h) > 0 else 0.0

    # Baseline commissioning statistics from earliest 40% of history
    cal_n = max(12, int(len(amps) * 0.40))
    cal_n = min(cal_n, max(12, len(amps) - steps_5h))
    base_amps = amps[:cal_n]
    base_temps = temps[:cal_n]
    base_mean_a = float(np.mean(base_amps))
    base_p95_a = float(np.percentile(base_amps, 95))
    base_med_t = float(np.median(base_temps))

    # Mode A: Tripped breaker or dead compressor
    if recent_30m_med_a < 0.5 and recent_temp > cave.target_temp_c + 0.6 and temp_slope_2h > 0.15:
        gap = max(0.0, upper_limit - recent_temp)
        lead_h = round(max(dt_h, min(48.0, gap / temp_slope_2h)), 1) if gap > 0 else round(dt_h, 1)
        return [
            AlertEvent(
                id=_alert_id(
                    cave.cave_id,
                    "compressor_current_anomaly",
                    forecast.generated_at,
                    sensor_id="ct_dead",
                    simulated=simulated,
                ),
                cave_id=cave.cave_id,
                created_at=forecast.generated_at,
                category="compressor_current_anomaly",
                severity="critical",
                title="Compressor power loss detected",
                detail=(
                    f"Compressor current dropped to {recent_30m_med_a:.2f} A while room temperature "
                    f"rose to {recent_temp:.2f} C (slope {temp_slope_2h:+.2f} C per hour). "
                    f"Estimated lead time to {upper_limit:.1f} C limit is {lead_h:.1f} hours."
                ),
                sensor_id="compressor_ct",
                lead_time_hours=lead_h,
                metric_value=round(recent_30m_med_a, 2),
                corrective_action=(
                    "Check breaker panel, contactor relay, thermal overload switch, "
                    "and emergency power transfer immediately."
                ),
                simulated=simulated,
                last_seen_at=forecast.generated_at,
            )
        ]

    # Mode B: Overcurrent or locked rotor condition
    rated = cave.rated_compressor_amps
    overcurrent_limit = (rated * 1.25) if rated is not None else max(2.0, base_p95_a * 2.2)
    if recent_45m_med_a > overcurrent_limit:
        limit_note = (
            f"rated limit {rated:.1f} A (125% threshold {overcurrent_limit:.1f} A)"
            if rated is not None
            else f"baseline threshold {overcurrent_limit:.1f} A"
        )
        return [
            AlertEvent(
                id=_alert_id(
                    cave.cave_id,
                    "compressor_current_anomaly",
                    forecast.generated_at,
                    sensor_id="ct_overcurrent",
                    simulated=simulated,
                ),
                cave_id=cave.cave_id,
                created_at=forecast.generated_at,
                category="compressor_current_anomaly",
                severity="critical",
                title="Compressor overcurrent detected",
                detail=(
                    f"Sustained compressor current reached {recent_45m_med_a:.2f} A, "
                    f"exceeding {limit_note}. Risk of locked rotor, seized bearing, or "
                    f"severe high head pressure."
                ),
                sensor_id="compressor_ct",
                lead_time_hours=round(dt_h, 1),
                metric_value=round(recent_45m_med_a, 2),
                corrective_action=(
                    "Disconnect power if motor humming or hot, clear condenser airflow, "
                    "and dispatch refrigeration technician."
                ),
                simulated=simulated,
                last_seen_at=forecast.generated_at,
            )
        ]

    # Mode C: Sustained 4 hour upstream amperage creep prior to box temperature breach
    steps_4h_a = max(6, min(len(amps), int(round(4.0 / dt_h))))
    tail_mean_a = float(np.mean(amps[-steps_4h_a:]))
    cusum_a = _positive_cusum(amps[-steps_4h_a:] - base_mean_a, allowance=0.8)

    abs_rise_a = tail_mean_a - base_mean_a
    rel_rise_pct = ((tail_mean_a / max(base_mean_a, 0.5)) - 1.0) * 100.0

    temp_not_falling = recent_temp >= (base_med_t - 0.2)
    if rel_rise_pct >= 35.0 and abs_rise_a >= 2.0 and cusum_a >= 4.0 and temp_not_falling:
        severity = "critical" if (rel_rise_pct >= 60.0 or recent_temp >= upper_limit) else "warning"
        p50 = np.asarray(forecast.temp_forecast.p50, dtype=float)
        p90 = np.asarray(forecast.temp_forecast.p90, dtype=float)
        lead_h: float | None = None
        if recent_temp < upper_limit:
            cross_50 = np.where(p50 > upper_limit)[0]
            cross_90 = np.where(p90 > upper_limit)[0]
            if len(cross_50) > 0:
                lead_h = round(float((int(cross_50[0]) + 1) * dt_h), 1)
            elif len(cross_90) > 0:
                lead_h = round(float((int(cross_90[0]) + 1) * dt_h), 1)
            else:
                lead_h = round(float(forecast.horizon_hours), 1)
        lead_note = (
            f" Early warning ahead of {upper_limit:.1f} C room limit (projected horizon {lead_h:.1f} hours)."
            if lead_h is not None
            else ""
        )
        return [
            AlertEvent(
                id=_alert_id(
                    cave.cave_id,
                    "compressor_current_anomaly",
                    forecast.generated_at,
                    sensor_id="ct_creep",
                    simulated=simulated,
                ),
                cave_id=cave.cave_id,
                created_at=forecast.generated_at,
                category="compressor_current_anomaly",
                severity=severity,
                title="Compressor current creep detected",
                detail=(
                    f"Trailing 4 hour average compressor draw rose to {tail_mean_a:.2f} A "
                    f"(+{abs_rise_a:.2f} A, +{rel_rise_pct:.1f}% above baseline {base_mean_a:.2f} A, "
                    f"CUSUM {cusum_a:.1f} A) while room air reads {recent_temp:.2f} C.{lead_note}"
                ),
                sensor_id="compressor_ct",
                lead_time_hours=lead_h,
                metric_value=round(rel_rise_pct, 1),
                corrective_action=(
                    "Inspect condenser fins for fouling, verify evaporator fan operation, "
                    "and check refrigerant charge before room temperature breaches."
                ),
                simulated=simulated,
                last_seen_at=forecast.generated_at,
            )
        ]

    return []


def run_all_detectors(
    cave: CaveConfig,
    forecast: ForecastResult,
    telemetry: Sequence[TelemetryPoint],
    simulated: bool = False,
) -> list[AlertEvent]:
    """Run every Timestral powered detector and tolerance check for a site."""
    alerts: list[AlertEvent] = []
    alerts.extend(detect_compressor_current_anomaly(cave, forecast, telemetry=telemetry, simulated=simulated))
    alerts.extend(detect_compressor_drift(cave, forecast, telemetry=telemetry, simulated=simulated))
    alerts.extend(
        detect_cooling_humidifier_conflict(cave, forecast, telemetry=telemetry, simulated=simulated)
    )
    alerts.extend(detect_condensation_risk(cave, forecast, simulated=simulated))
    alerts.extend(detect_hygrometer_drift(cave, forecast, telemetry=telemetry, simulated=simulated))
    alerts.extend(detect_threshold_excursions(cave, forecast, telemetry=telemetry, simulated=simulated))
    return alerts
