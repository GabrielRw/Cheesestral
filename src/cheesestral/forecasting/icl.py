"""Optional timestral-ops integration for outage imputation and event tagging.

All imputation outputs are strictly diagnostic and never mutate raw SQLite
telemetry rows or HACCP PDF compliance exports. Classification operates as an
advisory secondary tagger alongside deterministic CUSUM detectors.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
import pandas as pd

from cheesestral.forecasting.timestral_engine import (
    _align_weather_covariates,
    _build_calendar_covariates,
    _to_utc,
    aggregate_cave_telemetry,
    get_shared_engine,
)
from cheesestral.ingestion.datasets import load_real_event_windows
from cheesestral.schemas import (
    CaveConfig,
    EventClassificationResult,
    LabeledEventWindow,
    OutageGapSpan,
    OutageImputationReport,
    TelemetryPoint,
    WeatherCovariatePoint,
)

HACCP_IMPUTATION_NOTICE = (
    "Diagnostic reconstruction only. Raw SQLite telemetry and legal HACCP PDF "
    "exports retain actual sensor gaps and sensor_offline alerts untouched."
)

CLASSIFIER_ADVISORY_NOTE = (
    "Advisory tag from frozen Timestral embeddings and exact LOO Ridge. "
    "Deterministic CUSUM and threshold alarms remain the primary safety path."
)


def _load_timestral_ops_module():
    """Import timestral_ops (or legacy timestral_icl fallback) lazily."""
    try:
        import timestral_ops

        return timestral_ops
    except ImportError:
        try:
            import timestral_icl

            return timestral_icl
        except ImportError:
            return None


def is_timestral_icl_available() -> bool:
    """Return True when the optional timestral-ops package is importable."""
    return _load_timestral_ops_module() is not None


def get_timestral_icl_version() -> str | None:
    """Return the installed timestral-ops version string, or None when absent."""
    mod = _load_timestral_ops_module()
    if mod is None:
        return None
    return str(getattr(mod, "__version__", "unknown"))


def _require_timestral_icl():
    mod = _load_timestral_ops_module()
    if mod is None:
        raise RuntimeError(
            "Optional package timestral-ops is not installed. "
            "Install it with: pip install 'cheesestral[ops]'"
        )
    return mod


def _find_contiguous_gaps(missing_mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    n = len(missing_mask)
    i = 0
    while i < n:
        if missing_mask[i]:
            start = i
            while i < n and missing_mask[i]:
                i += 1
            if (i - start) >= min_len:
                gaps.append((start, i))
        else:
            i += 1
    return gaps


def _linear_interp_segment(series: np.ndarray, start: int, end: int) -> np.ndarray:
    n = len(series)
    idx = np.arange(n, dtype=np.float64)
    obs = np.isfinite(series)
    if not np.any(obs):
        return np.zeros(end - start, dtype=np.float64)
    return np.interp(idx[start:end], idx[obs], series[obs]).astype(np.float64)


def _nearest_quantile_index(levels: Sequence[float], target: float) -> int:
    return int(np.argmin([abs(float(lv) - target) for lv in levels]))


def _round_opt(values: np.ndarray, decimals: int = 3) -> list[float | None]:
    return [round(float(x), decimals) if np.isfinite(x) else None for x in values]


def _build_known_cov_for_context(
    cave: CaveConfig,
    timestamps: Sequence[datetime],
    weather: Sequence[WeatherCovariatePoint] | None,
) -> np.ndarray | None:
    parts: list[np.ndarray] = []
    if cave.has_matched_weather and weather:
        w_cov, _ = _align_weather_covariates(weather, timestamps)
        if w_cov is not None:
            parts.append(w_cov)
    cal = _build_calendar_covariates(timestamps, include_weekday=bool(cave.has_matched_weather))
    if cal is not None:
        parts.append(cal)
    return np.vstack(parts).astype(np.float32) if parts else None


def reconstruct_outage_gaps(
    cave: CaveConfig,
    telemetry: Sequence[TelemetryPoint],
    weather: Sequence[WeatherCovariatePoint] | None = None,
    model_id: str | None = None,
    step_minutes: int | None = None,
    max_context_steps: int = 512,
    min_gap_steps: int = 2,
    simulate_gap_steps: int | None = None,
) -> OutageImputationReport:
    """Reconstruct missing telemetry spans probabilistically without mutating raw logs.

    When simulate_gap_steps is set, masks a centered interior window on a copy of
    the aggregated array while preserving the true observations as ground_truth
    so bidirectional TimestralImputer MAE can be compared directly against
    linear interpolation.
    """
    icl = _require_timestral_icl()
    if not telemetry:
        raise ValueError("Cannot reconstruct outage gaps from empty telemetry.")

    agg, resolved_step = aggregate_cave_telemetry(telemetry, step_minutes=step_minutes)
    if len(agg) > max_context_steps:
        agg = agg.iloc[-max_context_steps:]

    timestamps = [ts.to_pydatetime() for ts in agg.index]
    temp_obs = agg["temp_mean"].to_numpy(dtype=np.float64).copy()
    use_humidity = bool(cave.has_humidity and agg["rh_mean"].notna().any())
    rh_obs = agg["rh_mean"].to_numpy(dtype=np.float64).copy() if use_humidity else np.full_like(temp_obs, np.nan)

    simulated_gap = False
    sim_bounds: tuple[int, int] | None = None
    temp_truth_full: np.ndarray | None = None
    rh_truth_full: np.ndarray | None = None

    if simulate_gap_steps is not None and simulate_gap_steps > 0:
        n = len(temp_obs)
        margin = 48
        if n < simulate_gap_steps + 2 * margin:
            margin = max(16, (n - simulate_gap_steps) // 4)
        if n >= simulate_gap_steps + 2 * margin:
            mid = n // 2
            start = max(margin, mid - simulate_gap_steps // 2)
            end = min(n - margin, start + simulate_gap_steps)
            if end - start >= 4:
                temp_truth_full = temp_obs.copy()
                rh_truth_full = rh_obs.copy() if use_humidity else None
                temp_obs[start:end] = np.nan
                if use_humidity:
                    rh_obs[start:end] = np.nan
                sim_bounds = (start, end)
                simulated_gap = True

    temp_gaps = _find_contiguous_gaps(~np.isfinite(temp_obs), min_gap_steps)
    rh_gaps = _find_contiguous_gaps(~np.isfinite(rh_obs), min_gap_steps) if use_humidity else []

    engine = get_shared_engine(model_id=model_id)
    if not temp_gaps and not rh_gaps:
        return OutageImputationReport(
            cave_id=cave.cave_id,
            model_used=engine.model_id,
            direction="bidirectional",
            step_minutes=resolved_step,
            inference_ms=0.0,
            simulated_gap=simulated_gap,
            haccp_notice=HACCP_IMPUTATION_NOTICE,
            timestamps=timestamps,
            observed_temp_c=_round_opt(temp_obs),
            observed_rh_pct=_round_opt(rh_obs) if use_humidity else [],
            gaps=[],
        )

    forecaster = engine.get_forecaster()
    imputer = icl.TimestralImputer(forecaster=forecaster)
    known_cov = _build_known_cov_for_context(cave, timestamps, weather)

    if use_humidity:
        series_arr = np.vstack([temp_obs, rh_obs])[None, :, :].astype(np.float32)
    else:
        series_arr = temp_obs[None, None, :].astype(np.float32)

    t0 = time.perf_counter()
    imp_res = imputer.impute(
        series_arr,
        known_covariates=known_cov,
        min_context_steps=8,
        symmetric_averaging=True,
        clip_nonnegative=False,
        direction="bidirectional",
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    i10 = _nearest_quantile_index(imp_res.quantile_levels, 0.1)
    i50 = _nearest_quantile_index(imp_res.quantile_levels, 0.5)
    i90 = _nearest_quantile_index(imp_res.quantile_levels, 0.9)

    block_map: dict[tuple[int, int, int], str] = {
        (b.variate_idx, b.start, b.end): b.strategy for b in imp_res.blocks
    }

    gap_spans: list[OutageGapSpan] = []
    metric_specs: list[tuple[int, str, np.ndarray, np.ndarray | None, float, float, float | None, float | None]] = [
        (
            0,
            "temperature_c",
            temp_obs,
            temp_truth_full,
            cave.target_temp_c - cave.temp_tolerance_c,
            cave.target_temp_c + cave.temp_tolerance_c,
            None,
            None,
        )
    ]
    if use_humidity:
        metric_specs.append(
            (
                1,
                "humidity_rh",
                rh_obs,
                rh_truth_full,
                max(0.0, cave.target_rh_pct - cave.rh_tolerance_pct),
                min(100.0, cave.target_rh_pct + cave.rh_tolerance_pct),
                0.0,
                100.0,
            )
        )

    for v_idx, metric_name, obs_arr, truth_arr, spec_lo, spec_hi, clip_lo, clip_hi in metric_specs:
        target_gaps = temp_gaps if v_idx == 0 else rh_gaps
        for start, end in target_gaps:
            q_seg = imp_res.quantiles[0, v_idx, start:end, :]
            p10 = np.asarray(q_seg[:, i10], dtype=np.float64)
            p50 = np.asarray(q_seg[:, i50], dtype=np.float64)
            p90 = np.asarray(q_seg[:, i90], dtype=np.float64)
            if clip_lo is not None or clip_hi is not None:
                p10 = np.clip(p10, clip_lo, clip_hi)
                p50 = np.clip(p50, clip_lo, clip_hi)
                p90 = np.clip(p90, clip_lo, clip_hi)
            stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
            p10, p50, p90 = stacked[0], stacked[1], stacked[2]
            lin = _linear_interp_segment(obs_arr, start, end)

            strategy = block_map.get((v_idx, start, end), "bidirectional")
            excursion = bool(np.any((p90 > spec_hi) | (p10 < spec_lo)))

            gt_list: list[float] | None = None
            bidir_mae: float | None = None
            lin_mae: float | None = None
            if simulated_gap and sim_bounds == (start, end) and truth_arr is not None:
                gt_seg = truth_arr[start:end]
                valid = np.isfinite(gt_seg)
                if np.any(valid):
                    gt_list = [round(float(x), 3) if np.isfinite(x) else 0.0 for x in gt_seg]
                    bidir_mae = round(float(np.mean(np.abs(p50[valid] - gt_seg[valid]))), 4)
                    lin_mae = round(float(np.mean(np.abs(lin[valid] - gt_seg[valid]))), 4)

            gap_spans.append(
                OutageGapSpan(
                    metric=metric_name,  # type: ignore[arg-type]
                    start_ts=timestamps[start],
                    end_ts=timestamps[end - 1],
                    duration_minutes=round(float((end - start) * resolved_step), 1),
                    missing_steps=int(end - start),
                    strategy=strategy,  # type: ignore[arg-type]
                    timestamps=timestamps[start:end],
                    p10=[round(float(x), 3) for x in p10],
                    p50=[round(float(x), 3) for x in p50],
                    p90=[round(float(x), 3) for x in p90],
                    linear_p50=[round(float(x), 3) for x in lin],
                    excursion_risk_p90=excursion,
                    min_p10_value=round(float(np.min(p10)), 3),
                    max_p90_value=round(float(np.max(p90)), 3),
                    ground_truth=gt_list,
                    bidirectional_mae=bidir_mae,
                    linear_mae=lin_mae,
                )
            )

    return OutageImputationReport(
        cave_id=cave.cave_id,
        model_used=engine.model_id,
        direction="bidirectional",
        step_minutes=resolved_step,
        inference_ms=inference_ms,
        simulated_gap=simulated_gap,
        haccp_notice=HACCP_IMPUTATION_NOTICE,
        timestamps=timestamps,
        observed_temp_c=_round_opt(temp_obs),
        observed_rh_pct=_round_opt(rh_obs) if use_humidity else [],
        gaps=gap_spans,
    )


def _select_feature_columns(agg: pd.DataFrame, use_humidity: bool) -> list[str]:
    cols = ["temp_mean"]
    if use_humidity and "rh_mean" in agg.columns and agg["rh_mean"].notna().any():
        cols.append("rh_mean")
    if "temp_spread" in agg.columns and agg["temp_spread"].notna().any():
        cols.append("temp_spread")
    for cand in ("compressor_amps", "compressor_on", "aux_temp_c"):
        if cand in agg.columns and agg[cand].notna().any():
            cols.append(cand)
    return cols


def extract_event_window_tensor(
    agg: pd.DataFrame,
    start_ts: datetime,
    end_ts: datetime,
    window_steps: int = 32,
    use_humidity: bool = True,
    columns: Sequence[str] | None = None,
) -> np.ndarray:
    """Extract a (V, window_steps) multivariate slice preserving genuine NaNs."""
    cols = list(columns) if columns is not None else _select_feature_columns(agg, use_humidity)
    idx_epochs = np.array([ts.timestamp() for ts in agg.index], dtype=np.float64)
    s_ep = _to_utc(start_ts).timestamp()
    e_ep = _to_utc(end_ts).timestamp()
    center_ep = 0.5 * (s_ep + e_ep)
    center_idx = int(np.argmin(np.abs(idx_epochs - center_ep)))

    half = window_steps // 2
    lo = center_idx - half
    hi = lo + window_steps

    out = np.full((len(cols), window_steps), np.nan, dtype=np.float32)
    src_lo = max(0, lo)
    src_hi = min(len(agg), hi)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    if src_hi > src_lo:
        for ci, col in enumerate(cols):
            if col in agg.columns:
                out[ci, dst_lo:dst_hi] = agg[col].iloc[src_lo:src_hi].to_numpy(dtype=np.float32)
    return out


def _deterministic_boot_id(cave_id: str, label: str, start_ts: datetime) -> str:
    raw = f"boot:{cave_id}:{label}:{_to_utc(start_ts).isoformat()}"
    return f"boot_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


def bootstrap_site_event_labels(
    cave: CaveConfig,
    telemetry: Sequence[TelemetryPoint],
    max_per_class: int = 14,
) -> list[LabeledEventWindow]:
    """Build deterministic labeled event windows from real site action logs."""
    if not telemetry:
        return []

    agg, step_min = aggregate_cave_telemetry(telemetry)
    t_min = agg.index.min().to_pydatetime()
    t_max = agg.index.max().to_pydatetime()
    now_utc = datetime.now(timezone.utc)

    raw_events = load_real_event_windows(cave.cave_id, step_minutes=step_min)
    pos_events: list[tuple[str, datetime, datetime, str]] = []
    excluded_intervals: list[tuple[datetime, datetime]] = []

    for ev in raw_events:
        s_ts = _to_utc(ev.start_ts)
        e_ts = _to_utc(ev.end_ts)
        excluded_intervals.append((s_ts - timedelta(minutes=30), e_ts + timedelta(minutes=30)))
        if s_ts < _to_utc(t_min) or e_ts > _to_utc(t_max):
            continue
        if ev.event_type == "door_opened_sustained":
            pos_events.append(("door_open", s_ts, e_ts, ev.detail or "Real door opening log"))
        elif ev.event_type == "defrost_or_thermal_spike":
            pos_events.append(("normal_defrost", s_ts, e_ts, ev.detail or "Real defrost or thermal spike"))
        elif ev.event_type in ("damper_fault", "valve_fault"):
            # Split long real fault spans into discrete non overlapping windows for LOO training
            span_start = s_ts
            win_dur = timedelta(minutes=max(step_min * 4, 60))
            while span_start + win_dur <= e_ts + timedelta(minutes=step_min):
                pos_events.append(
                    ("equipment_fault", span_start, span_start + win_dur, ev.detail or ev.event_type)
                )
                span_start += win_dur

    # Deduplicate nearby positives so samples are reasonably distinct
    dedup_pos: list[tuple[str, datetime, datetime, str]] = []
    min_sep = timedelta(minutes=max(step_min, 15))
    for item in sorted(pos_events, key=lambda x: x[1]):
        if not dedup_pos or (item[1] - dedup_pos[-1][1]) >= min_sep:
            dedup_pos.append(item)
    dedup_pos = dedup_pos[:max_per_class]

    # Sample quiet steady normal windows strictly outside excluded event buffers
    n_neg_target = max(4, min(max_per_class, max(len(dedup_pos), 6)))
    quiet_candidates: list[datetime] = []
    stride = max(4, len(agg) // max(n_neg_target * 4, 8))
    win_half = timedelta(minutes=step_min * 2)
    for i in range(16, max(17, len(agg) - 16), stride):
        cand_ts = _to_utc(agg.index[i].to_pydatetime())
        val = agg["temp_mean"].iloc[i]
        if not np.isfinite(val):
            continue
        overlaps = any(lo <= cand_ts <= hi for lo, hi in excluded_intervals)
        if not overlaps:
            quiet_candidates.append(cand_ts)

    neg_windows: list[tuple[str, datetime, datetime, str]] = []
    if quiet_candidates:
        pick_idx = np.linspace(0, len(quiet_candidates) - 1, num=min(n_neg_target, len(quiet_candidates)))
        seen_idx: set[int] = set()
        for raw_i in pick_idx:
            idx = int(round(raw_i))
            if idx in seen_idx:
                continue
            seen_idx.add(idx)
            ts = quiet_candidates[idx]
            neg_windows.append(
                ("steady_normal", ts - win_half, ts + win_half, "Quiet baseline window away from logged events")
            )

    records: list[LabeledEventWindow] = []
    for label, s_ts, e_ts, note in dedup_pos + neg_windows:
        records.append(
            LabeledEventWindow(
                id=_deterministic_boot_id(cave.cave_id, label, s_ts),
                cave_id=cave.cave_id,
                label=label,
                start_ts=s_ts,
                end_ts=e_ts,
                notes=note,
                source="dataset_bootstrap",
                created_at=now_utc,
            )
        )
    return records


def classify_event_window(
    cave: CaveConfig,
    telemetry: Sequence[TelemetryPoint],
    labeled_windows: Sequence[LabeledEventWindow],
    target_start_ts: datetime | None = None,
    target_end_ts: datetime | None = None,
    model_id: str | None = None,
    window_steps: int = 32,
) -> EventClassificationResult:
    """Classify a telemetry window using frozen Timestral embeddings and exact LOO Ridge."""
    icl = _require_timestral_icl()
    if not telemetry:
        raise ValueError("Cannot classify events from empty telemetry.")

    counts: dict[str, int] = {}
    for w in labeled_windows:
        lbl = w.label.strip()
        if lbl:
            counts[lbl] = counts.get(lbl, 0) + 1
    valid_classes = sorted(lbl for lbl, c in counts.items() if c >= 2)
    if len(valid_classes) < 2:
        raise ValueError(
            "Event classification requires at least 2 distinct labels with at least 2 windows each."
        )

    usable = [w for w in labeled_windows if w.label.strip() in valid_classes]
    if len(usable) < 4:
        raise ValueError("Event classification requires at least 4 labeled windows.")

    agg, step_min = aggregate_cave_telemetry(telemetry)
    use_humidity = bool(cave.has_humidity and agg["rh_mean"].notna().any())
    cols = _select_feature_columns(agg, use_humidity)

    x_list: list[np.ndarray] = []
    y_list: list[str] = []
    for w in usable:
        arr = extract_event_window_tensor(
            agg,
            start_ts=w.start_ts,
            end_ts=w.end_ts,
            window_steps=window_steps,
            use_humidity=use_humidity,
            columns=cols,
        )
        if np.any(np.isfinite(arr[0])):
            x_list.append(arr)
            y_list.append(w.label.strip())

    # Re-verify class counts after dropping all-NaN out-of-range windows
    post_counts: dict[str, int] = {}
    for lbl in y_list:
        post_counts[lbl] = post_counts.get(lbl, 0) + 1
    if sum(1 for c in post_counts.values() if c >= 2) < 2 or len(y_list) < 4:
        raise ValueError(
            "Insufficient in range labeled windows after filtering missing telemetry."
        )

    if target_start_ts is None or target_end_ts is None:
        end_dt = _to_utc(agg.index[-1].to_pydatetime())
        start_dt = end_dt - timedelta(minutes=step_min * (window_steps - 1))
    else:
        start_dt = _to_utc(target_start_ts)
        end_dt = _to_utc(target_end_ts)

    x_target = extract_event_window_tensor(
        agg,
        start_ts=start_dt,
        end_ts=end_dt,
        window_steps=window_steps,
        use_humidity=use_humidity,
        columns=cols,
    )[None, :, :]
    x_train = np.stack(x_list, axis=0)
    y_train = np.asarray(y_list)

    engine = get_shared_engine(model_id=model_id)
    forecaster = engine.get_forecaster()
    encoder = icl.TimestralEncoder(model=forecaster.model, device=engine.device)
    import inspect

    clf_params = inspect.signature(icl.TimestralClassifier.__init__).parameters
    if "encoding_mode" in clf_params:
        clf = icl.TimestralClassifier(
            encoder=encoder,
            representation_mode="auto",
            encoding_mode="dual_causal",
            shifts=(0, 8, 16, 24),
            min_series_len=128,
            feature_preset="pure",
            head="auto",
            global_norm=True,
        )
    else:
        clf = icl.TimestralClassifier(
            encoder=encoder,
            representation_mode="auto",
            bidirectional=True,
            use_random_conv=True,
            global_norm=True,
        )

    t0 = time.perf_counter()
    res = clf.classify(x_train, y_train, x_target)
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    classes = [str(c) for c in res.classes]
    probs_row = np.asarray(res.probabilities[0], dtype=np.float64)
    prob_map = {cls_name: round(float(p), 4) for cls_name, p in zip(classes, probs_row)}
    pred_label = str(res.predictions[0])
    confidence = round(float(prob_map.get(pred_label, float(np.max(probs_row)))), 4)
    sel_mode = str(res.selected_mode)
    loo_acc = round(float(res.loo_scores.get(sel_mode, {}).get("loo_accuracy", 0.0)), 4)

    return EventClassificationResult(
        cave_id=cave.cave_id,
        window_start=start_dt,
        window_end=end_dt,
        predicted_label=pred_label,
        confidence=confidence,
        probabilities=prob_map,
        selected_mode=sel_mode,
        loo_accuracy=loo_acc,
        n_training_windows=len(y_list),
        classes=classes,
        model_used=engine.model_id,
        inference_ms=inference_ms,
        advisory_note=CLASSIFIER_ADVISORY_NOTE,
    )
