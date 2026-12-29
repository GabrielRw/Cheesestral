"""Direct multivariate Timestral forecasting engine with calendar and conformal tools."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from cheesestral.config import DEFAULT_TIMESTRAL_MODEL_ID, get_settings
from cheesestral.forecasting.psychrometrics import (
    causal_ema_lag,
    dew_point_c,
    estimate_wall_temp_c,
)
from cheesestral.schemas import (
    CaveConfig,
    ForecastResult,
    QuantileSeries,
    TelemetryPoint,
    WeatherCovariatePoint,
)

logger = logging.getLogger(__name__)

_Z_80 = 1.2815515655446004
_ENGINE_CACHE: dict[tuple[str, str, bool], "TimestralEngine"] = {}
_ENGINE_LOCK = Lock()


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _infer_step_minutes(timestamps: Sequence[datetime], fallback: int = 60) -> int:
    unique_ts = sorted({_to_utc(ts) for ts in timestamps})
    if len(unique_ts) < 2:
        return fallback
    deltas = [
        (unique_ts[i] - unique_ts[i - 1]).total_seconds() / 60.0
        for i in range(1, len(unique_ts))
    ]
    positive = [d for d in deltas if d > 0]
    if not positive:
        return fallback
    median_min = float(np.median(positive))
    if median_min < 1.0:
        return 1
    return max(1, int(round(median_min)))


def _fill_array(values: np.ndarray, fallback: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full_like(arr, fallback, dtype=float)
    if np.all(finite):
        return arr
    idx = np.arange(len(arr), dtype=float)
    arr[~finite] = np.interp(idx[~finite], idx[finite], arr[finite])
    return arr


def _enforce_quantile_order(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.vstack([p10, p50, p90])
    stacked = np.sort(stacked, axis=0)
    low, mid, high = stacked[0], stacked[1], stacked[2]
    if clip_min is not None or clip_max is not None:
        low = np.clip(low, clip_min, clip_max)
        mid = np.clip(mid, clip_min, clip_max)
        high = np.clip(high, clip_min, clip_max)
    return low, mid, high


def _enforce_dew_point_consistency(
    dp_p10: np.ndarray,
    dp_p50: np.ndarray,
    dp_p90: np.ndarray,
    t_p10: np.ndarray,
    t_p50: np.ndarray,
    t_p90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure dew point quantiles stay ordered and physically bounded by temperature."""
    lo, mid, hi = _enforce_quantile_order(dp_p10, dp_p50, dp_p90)
    lo = np.minimum(lo, t_p10)
    mid = np.minimum(mid, t_p50)
    hi = np.minimum(hi, t_p90)
    return _enforce_quantile_order(lo, mid, hi)


def _empty_quantile_series() -> QuantileSeries:
    return QuantileSeries(timestamps=[], p10=[], p50=[], p90=[])


def _build_calendar_covariates(
    timestamps: Sequence[datetime],
    include_weekday: bool = True,
) -> np.ndarray:
    """Build deterministic cyclical calendar covariates for known future horizons.

    Always emits hour of day sine and cosine channels. When include_weekday is
    True (sites with genuine wall clock dates), also emits day of week sine,
    day of week cosine, and a binary workday indicator.
    """
    hour_sin: list[float] = []
    hour_cos: list[float] = []
    dow_sin: list[float] = []
    dow_cos: list[float] = []
    workday: list[float] = []

    for ts in timestamps:
        utc = _to_utc(ts)
        hour_frac = utc.hour + utc.minute / 60.0 + utc.second / 3600.0
        angle_h = 2.0 * math.pi * hour_frac / 24.0
        hour_sin.append(math.sin(angle_h))
        hour_cos.append(math.cos(angle_h))
        if include_weekday:
            dow = utc.weekday()
            angle_d = 2.0 * math.pi * dow / 7.0
            dow_sin.append(math.sin(angle_d))
            dow_cos.append(math.cos(angle_d))
            workday.append(1.0 if dow < 5 else 0.0)

    channels: list[list[float]] = [hour_sin, hour_cos]
    if include_weekday:
        channels.extend([dow_sin, dow_cos, workday])
    return np.asarray(channels, dtype=np.float32)


def detect_causal_equipment_cycle(
    history_temp: np.ndarray,
    step_minutes: int = 15,
) -> tuple[float | None, int | None]:
    """Detect a tight periodic mechanical cycle strictly from past temperatures.

    Uses local peaks exceeding median + max(1.0, 2.0 * MAD) separated by at
    least 2 hours. Accepts a cycle only when at least 4 intervals exist, the
    median period lies in [2.5, 12.0] hours, and relative IQR <= 0.15.
    """
    arr = _fill_array(np.asarray(history_temp, dtype=float), 0.0)
    if len(arr) < 40:
        return None, None

    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    thresh = med + max(1.0, 2.0 * mad)
    min_sep = max(2, int(round(120.0 / max(1, step_minutes))))

    peaks: list[int] = []
    for i in range(1, len(arr) - 1):
        if arr[i] > thresh and arr[i] >= arr[i - 1] and arr[i] >= arr[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_sep:
                peaks.append(i)
            elif arr[i] > arr[peaks[-1]]:
                peaks[-1] = i

    if len(peaks) < 5:
        return None, None

    diffs = np.diff(peaks).astype(float)
    period_steps = float(np.median(diffs))
    period_hours = (period_steps * step_minutes) / 60.0
    if not (2.5 <= period_hours <= 12.0):
        return None, None

    iqr = float(np.percentile(diffs, 75) - np.percentile(diffs, 25))
    rel_iqr = iqr / max(period_steps, 1e-6)
    if rel_iqr > 0.15:
        return None, None

    return period_steps, int(peaks[-1])


def _build_cycle_covariates(
    total_length: int,
    period_steps: float,
    last_peak_idx: int,
) -> np.ndarray:
    t = np.arange(total_length, dtype=float)
    phase = (2.0 * math.pi * (t - float(last_peak_idx))) / float(period_steps)
    return np.vstack([np.sin(phase), np.cos(phase)]).astype(np.float32)


def horizon_conformal_calibrate_quantiles(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    bucket_scores: dict[str, Sequence[float] | np.ndarray],
    alpha: float = 0.20,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply horizon stratified causal split conformal adjustment to quantiles.

    Calibrates three horizon buckets independently: near (0..8), mid (8..24),
    and far (24..), using strictly past out of sample nonconformity scores.
    """
    lo = np.asarray(p10, dtype=float).copy()
    mid = np.asarray(p50, dtype=float).copy()
    hi = np.asarray(p90, dtype=float).copy()
    n = len(mid)
    if n == 0:
        return lo, mid, hi

    slices = [
        ("near", 0, min(8, n)),
        ("mid", min(8, n), min(24, n)),
        ("far", min(24, n), n),
    ]
    for key, start, end in slices:
        if start >= end:
            continue
        raw_scores = bucket_scores.get(key)
        if raw_scores is None:
            continue
        scores = np.asarray(raw_scores, dtype=float)
        scores = scores[np.isfinite(scores)]
        if len(scores) < 5:
            continue
        s_len = len(scores)
        q_level = min(1.0, max(0.0, math.ceil((s_len + 1) * (1.0 - alpha)) / s_len))
        shift = float(np.quantile(scores, q_level))
        lo[start:end] = np.minimum(mid[start:end], lo[start:end] - shift)
        hi[start:end] = np.maximum(mid[start:end], hi[start:end] + shift)

    return _enforce_quantile_order(lo, mid, hi, clip_min=clip_min, clip_max=clip_max)


def build_ridge_features(
    timestamps: Sequence[datetime],
    pred_p50: Sequence[float] | np.ndarray,
    center_value: float,
    cycle_period: float | None = None,
    cycle_phase_offset: float = 0.0,
) -> np.ndarray:
    """Build strictly causal Ridge features known at forecast issuance time."""
    preds = np.asarray(pred_p50, dtype=float)
    n = len(preds)
    feats = np.zeros((n, 7), dtype=float)
    for i in range(n):
        utc = _to_utc(timestamps[i])
        hour_frac = utc.hour + utc.minute / 60.0 + utc.second / 3600.0
        angle_h = 2.0 * math.pi * hour_frac / 24.0
        if cycle_period is not None and cycle_period > 0:
            angle_c = 2.0 * math.pi * (i + cycle_phase_offset) / cycle_period
            sin_c, cos_c = math.sin(angle_c), math.cos(angle_c)
        else:
            sin_c, cos_c = 0.0, 0.0
        h_frac = (i + 1) / max(1, n)
        feats[i, 0] = 1.0
        feats[i, 1] = math.sin(angle_h)
        feats[i, 2] = math.cos(angle_h)
        feats[i, 3] = sin_c
        feats[i, 4] = cos_c
        feats[i, 5] = h_frac
        feats[i, 6] = preds[i] - center_value
    return feats


class LocalRidgeResidualCorrector:
    """Closed form causal Ridge residual bias corrector with unpenalized intercept."""

    def __init__(self, alpha: float = 30.0, max_correction: float = 1.5) -> None:
        self.alpha = float(alpha)
        self.max_correction = float(max_correction)
        self.coef_: np.ndarray | None = None

    def fit(self, features: np.ndarray, residuals: np.ndarray) -> bool:
        x = np.asarray(features, dtype=float)
        r = np.asarray(residuals, dtype=float)
        mask = np.isfinite(r) & np.all(np.isfinite(x), axis=1)
        x_m = x[mask]
        r_m = r[mask]
        if len(r_m) < 16:
            self.coef_ = None
            return False

        d = x_m.shape[1]
        reg = np.eye(d, dtype=float) * self.alpha
        reg[0, 0] = 0.0  # Leave intercept unpenalized
        lhs = x_m.T @ x_m + reg
        rhs = x_m.T @ r_m
        try:
            self.coef_ = np.linalg.solve(lhs, rhs)
            return True
        except np.linalg.LinAlgError:
            self.coef_ = None
            return False

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if self.coef_ is None or len(x) == 0:
            return np.zeros(len(x), dtype=float)
        raw = x @ self.coef_
        return np.clip(raw, -self.max_correction, self.max_correction)


def conformal_calibrate_quantiles(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    nonconformity_scores: Sequence[float] | np.ndarray,
    alpha: float = 0.20,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply finite sample split conformal adjustment to P10 and P90 intervals.

    nonconformity_scores should contain signed interval residuals computed from
    prior calibration windows as max(q10 - y, y - q90). Positive finite sample
    quantile shift widens under covering bands; negative shift tightens over
    covering bands while preserving quantile monotonicity.
    """
    lo = np.asarray(p10, dtype=float)
    mid = np.asarray(p50, dtype=float)
    hi = np.asarray(p90, dtype=float)
    scores = np.asarray(nonconformity_scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) < 5:
        return _enforce_quantile_order(lo, mid, hi, clip_min=clip_min, clip_max=clip_max)

    n = len(scores)
    q_level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / n))
    shift = float(np.quantile(scores, q_level))

    # Shift symmetrically and never let bounds collapse past the median
    adj_lo = np.minimum(mid, lo - shift)
    adj_hi = np.maximum(mid, hi + shift)
    return _enforce_quantile_order(adj_lo, mid, adj_hi, clip_min=clip_min, clip_max=clip_max)


def aggregate_cave_telemetry(
    points: Sequence[TelemetryPoint],
    step_minutes: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Aggregate multi probe site telemetry onto a regular UTC time grid.

    Preserves genuinely observed auxiliary channels (aux_temp_c, aux_power) and
    leaves missing humidity, dew point, or actuator channels honestly as NaN.
    """
    if not points:
        raise ValueError("Cannot aggregate empty telemetry sequence.")

    rows = [
        {
            "timestamp": _to_utc(p.timestamp),
            "sensor_id": p.sensor_id,
            "temperature_c": float(p.temperature_c),
            "humidity_rh": float(p.humidity_rh) if p.humidity_rh is not None else np.nan,
            "compressor_on": float(p.compressor_on) if p.compressor_on is not None else np.nan,
            "compressor_amps": float(p.compressor_amps) if getattr(p, "compressor_amps", None) is not None else np.nan,
            "humidifier_on": float(p.humidifier_on) if p.humidifier_on is not None else np.nan,
            "aux_temp_c": float(p.aux_temp_c) if getattr(p, "aux_temp_c", None) is not None else np.nan,
            "aux_power": float(p.aux_power) if getattr(p, "aux_power", None) is not None else np.nan,
        }
        for p in points
    ]
    df = pd.DataFrame(rows)
    resolved_step = step_minutes or _infer_step_minutes(df["timestamp"].tolist())
    freq = f"{resolved_step}min"

    df["bin_ts"] = df["timestamp"].dt.round(freq)
    grouped = df.groupby("bin_ts", sort=True)

    agg = pd.DataFrame(
        {
            "temp_mean": grouped["temperature_c"].mean(),
            "temp_spread": grouped["temperature_c"].max() - grouped["temperature_c"].min(),
            "rh_mean": grouped["humidity_rh"].mean(),
            "rh_spread": grouped["humidity_rh"].max() - grouped["humidity_rh"].min(),
            "compressor_on": grouped["compressor_on"].mean(),
            "compressor_amps": grouped["compressor_amps"].mean(),
            "humidifier_on": grouped["humidifier_on"].mean(),
            "aux_temp_c": grouped["aux_temp_c"].mean(),
            "aux_power": grouped["aux_power"].mean(),
            "sensor_count": grouped["sensor_id"].nunique(),
        }
    )

    full_index = pd.date_range(
        start=agg.index.min(),
        end=agg.index.max(),
        freq=freq,
        tz="UTC",
    )
    agg = agg.reindex(full_index)
    agg.index.name = "timestamp"

    agg["temp_spread"] = agg["temp_spread"].where(agg["temp_mean"].isna(), agg["temp_spread"].fillna(0.0))
    if agg["rh_mean"].notna().any():
        agg["rh_spread"] = agg["rh_spread"].where(agg["rh_mean"].isna(), agg["rh_spread"].fillna(0.0))
        agg["dew_point_c"] = dew_point_c(agg["temp_mean"].to_numpy(), agg["rh_mean"].to_numpy())
    else:
        agg["rh_spread"] = np.nan
        agg["dew_point_c"] = np.nan
    return agg, resolved_step


def _align_weather_covariates(
    weather: Sequence[WeatherCovariatePoint] | None,
    target_timestamps: Sequence[datetime],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Interpolate available weather covariates onto exact UTC target timestamps.

    Only includes channels that contain genuine finite measurements so sites
    with ambient temperature only never fabricate missing humidity or solar data.
    """
    if not weather or not target_timestamps:
        return None, None

    ordered = sorted(weather, key=lambda w: _to_utc(w.timestamp))
    w_epochs = np.array([_to_utc(w.timestamp).timestamp() for w in ordered], dtype=float)
    unique_epochs, unique_idx = np.unique(w_epochs, return_index=True)
    t_epochs = np.array([_to_utc(ts).timestamp() for ts in target_timestamps], dtype=float)

    channels: list[np.ndarray] = []
    outdoor_temp: np.ndarray | None = None

    raw_temp = np.array([w.temperature_2m for w in ordered], dtype=float)[unique_idx]
    if np.any(np.isfinite(raw_temp)):
        temp_filled = _fill_array(raw_temp, 10.0)
        outdoor_temp = np.interp(t_epochs, unique_epochs, temp_filled)
        channels.append(outdoor_temp)

    raw_rh = np.array(
        [float(w.relative_humidity_2m) if w.relative_humidity_2m is not None else np.nan for w in ordered],
        dtype=float,
    )[unique_idx]
    if np.any(np.isfinite(raw_rh)):
        rh_filled = _fill_array(raw_rh, 70.0)
        channels.append(np.clip(np.interp(t_epochs, unique_epochs, rh_filled), 0.0, 100.0))

    raw_rad = np.array(
        [float(w.shortwave_radiation) if w.shortwave_radiation is not None else np.nan for w in ordered],
        dtype=float,
    )[unique_idx]
    if np.any(np.isfinite(raw_rad)):
        rad_filled = _fill_array(raw_rad, 0.0)
        channels.append(np.maximum(0.0, np.interp(t_epochs, unique_epochs, rad_filled)))

    if not channels:
        return None, None

    known = np.vstack(channels).astype(np.float32)
    return known, outdoor_temp


class StatisticalBaselineForecaster:
    """Seasonal naive blended with EWMA drift and empirical residual quantiles."""

    model_name = "statistical_baseline_ewma_seasonal"

    def __init__(self, alpha: float = 0.25, drift_damping: float = 0.90) -> None:
        self.alpha = float(alpha)
        self.drift_damping = float(drift_damping)

    def _forecast_univariate(
        self,
        series: np.ndarray,
        prediction_length: int,
        seasonal_period_steps: int,
        fallback: float,
        clip_min: float | None = None,
        clip_max: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = _fill_array(series, fallback)
        n = len(y)

        ewma = y[0]
        for val in y[1:]:
            ewma = self.alpha * val + (1.0 - self.alpha) * ewma

        if n >= 3:
            diffs = np.diff(y[-min(n, max(12, seasonal_period_steps)) :])
            raw_drift = float(np.median(diffs))
        else:
            raw_drift = 0.0

        if n >= seasonal_period_steps and seasonal_period_steps > 0:
            season_slice = y[-seasonal_period_steps:]
            reps = int(np.ceil(prediction_length / seasonal_period_steps))
            seasonal = np.tile(season_slice, reps)[:prediction_length]
            residuals = y[seasonal_period_steps:] - y[:-seasonal_period_steps]
        else:
            seasonal = np.full(prediction_length, y[-1], dtype=float)
            residuals = np.diff(y) if n >= 2 else np.array([0.05])

        horizons = np.arange(1, prediction_length + 1, dtype=float)
        damped_offset = raw_drift * np.cumsum(self.drift_damping**horizons)
        ewma_traj = ewma + damped_offset
        p50 = 0.60 * seasonal + 0.40 * ewma_traj

        if len(residuals) >= 4:
            mad = float(np.median(np.abs(residuals - np.median(residuals))))
            sigma = max(1.4826 * mad, float(np.std(residuals)) * 0.5, 0.05)
        else:
            sigma = max(float(np.std(y)) if n >= 2 else 0.1, 0.05)

        scale = np.sqrt(1.0 + 0.12 * horizons)
        half_width = _Z_80 * sigma * scale
        p10 = p50 - half_width
        p90 = p50 + half_width
        return _enforce_quantile_order(p10, p50, p90, clip_min=clip_min, clip_max=clip_max)

    def forecast_arrays(
        self,
        temp_history: np.ndarray,
        rh_history: np.ndarray | None,
        prediction_length: int,
        step_minutes: int,
        dp_history: np.ndarray | None = None,
        temp_fallback: float = 8.5,
        rh_fallback: float = 78.0,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ]:
        """Generate direct P10, P50, P90 arrays for temperature and optional RH/DP."""
        seasonal_period = max(1, int(round(24 * 60 / step_minutes)))
        t_q = self._forecast_univariate(
            temp_history,
            prediction_length=prediction_length,
            seasonal_period_steps=seasonal_period,
            fallback=temp_fallback,
        )

        if rh_history is None or not np.any(np.isfinite(rh_history)):
            return t_q, None, None

        r_q = self._forecast_univariate(
            rh_history,
            prediction_length=prediction_length,
            seasonal_period_steps=seasonal_period,
            fallback=rh_fallback,
            clip_min=0.0,
            clip_max=100.0,
        )
        dp_fallback = float(dew_point_c(temp_fallback, rh_fallback))
        if dp_history is None or not np.any(np.isfinite(dp_history)):
            dp_hist = np.asarray(
                dew_point_c(
                    _fill_array(temp_history, temp_fallback),
                    np.clip(_fill_array(rh_history, rh_fallback), 0.0, 100.0),
                ),
                dtype=float,
            )
        else:
            dp_hist = dp_history

        dp_raw = self._forecast_univariate(
            dp_hist,
            prediction_length=prediction_length,
            seasonal_period_steps=seasonal_period,
            fallback=dp_fallback,
        )
        dp_q = _enforce_dew_point_consistency(
            dp_raw[0], dp_raw[1], dp_raw[2], t_q[0], t_q[1], t_q[2]
        )
        return t_q, r_q, dp_q


def is_timestral_available(model_id: str | None = None, local_files_only: bool = True) -> bool:
    """Return True when the timestral package is importable and weights are reachable."""
    try:
        import timestral  # noqa: F401
    except ImportError:
        return False

    if not local_files_only:
        return True

    target_model = model_id or get_settings().timestral_model_id
    try:
        from huggingface_hub import try_to_load_from_cache

        config_path = try_to_load_from_cache(repo_id=target_model, filename="config.json")
        return isinstance(config_path, str)
    except Exception:
        return False


class TimestralEngine:
    """Multivariate forecaster backed by mistralai Timestral (default 28M)."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.model_id: str = model_id or settings.timestral_model_id or DEFAULT_TIMESTRAL_MODEL_ID
        self.device: str = device or settings.timestral_device or "cpu"
        self.local_files_only: bool = (
            settings.offline_only if local_files_only is None else local_files_only
        )
        self._forecaster = None
        self._load_error: str | None = None
        self._baseline = StatisticalBaselineForecaster()
        self._load_lock = Lock()

    def load(self) -> bool:
        """Load TimestralForecaster weights into memory, preferring local cache."""
        with self._load_lock:
            if self._forecaster is not None:
                return True
            try:
                from timestral import TimestralForecaster

                try:
                    self._forecaster = TimestralForecaster.from_pretrained(
                        self.model_id,
                        device=self.device,
                        local_files_only=True,
                    )
                except Exception as cache_err:
                    if self.local_files_only:
                        raise cache_err
                    self._forecaster = TimestralForecaster.from_pretrained(
                        self.model_id,
                        device=self.device,
                        local_files_only=False,
                    )
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("Failed to load Timestral model %s: %s", self.model_id, exc)
                return False

    @property
    def loaded(self) -> bool:
        return self._forecaster is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def forecaster(self):
        return self._forecaster

    def get_forecaster(self):
        """Return the loaded TimestralForecaster instance, loading offline weights if needed."""
        if not self.load():
            raise RuntimeError(f"Timestral model unavailable: {self._load_error}")
        return self._forecaster

    def _build_past_covariates(
        self,
        agg: pd.DataFrame,
        use_humidity: bool,
        temp_fallback: float,
        preserve_nans: bool = True,
    ) -> np.ndarray:
        """Build past covariates strictly from real observed channels and spreads.

        When preserve_nans is True, genuine missing interior bins remain NaN so
        Timestral constructs accurate observation masks rather than treating
        linearly interpolated values as real measurements.
        """
        def _prep(series: pd.Series, fallback: float) -> np.ndarray:
            arr = series.to_numpy(dtype=float)
            return arr.copy() if preserve_nans else _fill_array(arr, fallback)

        channels: list[np.ndarray] = [
            _prep(agg["temp_spread"], 0.0),
        ]
        if use_humidity and agg["rh_spread"].notna().any():
            channels.append(_prep(agg["rh_spread"], 0.0))
        if agg["compressor_on"].notna().any():
            channels.append(_prep(agg["compressor_on"], 0.0))
        if "compressor_amps" in agg.columns and agg["compressor_amps"].notna().any():
            channels.append(_prep(agg["compressor_amps"], 0.0))
        if agg["humidifier_on"].notna().any():
            channels.append(_prep(agg["humidifier_on"], 0.0))
        if "aux_temp_c" in agg.columns and agg["aux_temp_c"].notna().any():
            aux_t = _prep(agg["aux_temp_c"], temp_fallback)
            base_t = _prep(agg["temp_mean"], temp_fallback)
            finite_aux = np.isfinite(aux_t)
            if np.any(finite_aux):
                q02, q98 = np.nanpercentile(aux_t, [2.0, 98.0])
                aux_clean = aux_t.copy()
                aux_clean[finite_aux] = np.clip(aux_t[finite_aux], q02, q98)
            else:
                aux_clean = aux_t.copy()
            channels.append(aux_clean)
            # Include delta only when aux measures comparable room air (skip coil frost probes)
            raw_delta = aux_clean - base_t
            finite_delta = np.isfinite(raw_delta)
            if np.any(finite_delta) and abs(float(np.nanmedian(raw_delta))) <= 15.0:
                delta_clean = raw_delta.copy()
                delta_clean[finite_delta] = np.clip(raw_delta[finite_delta], -5.0, 10.0)
                channels.append(delta_clean)
        if "aux_power" in agg.columns and agg["aux_power"].notna().any():
            channels.append(_prep(agg["aux_power"], 0.0))
        return np.vstack(channels).astype(np.float32)

    def forecast(
        self,
        cave: CaveConfig,
        telemetry: Sequence[TelemetryPoint],
        weather: Sequence[WeatherCovariatePoint] | None = None,
        horizon_hours: int = 24,
        step_minutes: int | None = None,
        backend: Literal["auto", "timestral", "statistical"] = "auto",
        max_context_steps: int = 1024,
        use_weather_covariates: bool = True,
        use_calendar_covariates: bool = True,
    ) -> ForecastResult:
        """Generate probabilistic forecasts with optional weather and calendar covariates."""
        if horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive.")

        agg, resolved_step = aggregate_cave_telemetry(telemetry, step_minutes=step_minutes)
        if len(agg) > max_context_steps:
            agg = agg.iloc[-max_context_steps:]

        prediction_length = max(1, int(round((horizon_hours * 60) / resolved_step)))
        history_ts = [ts.to_pydatetime() for ts in agg.index]
        last_ts = history_ts[-1]
        future_ts = [
            last_ts + timedelta(minutes=resolved_step * (i + 1))
            for i in range(prediction_length)
        ]
        all_ts = history_ts + future_ts

        raw_temp = agg["temp_mean"].to_numpy(dtype=float)
        raw_rh = agg["rh_mean"].to_numpy(dtype=float)
        raw_dp = agg["dew_point_c"].to_numpy(dtype=float)
        use_humidity = bool(cave.has_humidity and np.any(np.isfinite(raw_rh)))

        ctx_temp = raw_temp.copy()
        if not np.any(np.isfinite(ctx_temp)):
            ctx_temp = np.full_like(ctx_temp, cave.target_temp_c)
        hist_temp = _fill_array(raw_temp, cave.target_temp_c)

        if use_humidity:
            dp_fallback = float(dew_point_c(cave.target_temp_c, cave.target_rh_pct))
            ctx_rh = raw_rh.copy()
            ctx_dp = raw_dp.copy()
            if not np.any(np.isfinite(ctx_dp)):
                ctx_dp = np.full_like(ctx_dp, dp_fallback)
            hist_rh = np.clip(_fill_array(raw_rh, cave.target_rh_pct), 0.0, 100.0)
            hist_dp = np.asarray(dew_point_c(hist_temp, hist_rh), dtype=float)
        else:
            ctx_rh = None
            ctx_dp = None
            hist_rh = None
            hist_dp = None

        if cave.has_matched_weather and weather:
            known_cov_phys, outdoor_temp_all = _align_weather_covariates(weather, all_ts)
        else:
            known_cov_phys, outdoor_temp_all = None, None

        known_cov_weather = known_cov_phys if use_weather_covariates else None
        include_weekday = bool(cave.has_matched_weather)
        calendar_cov = (
            _build_calendar_covariates(all_ts, include_weekday=include_weekday)
            if use_calendar_covariates
            else None
        )

        known_parts: list[np.ndarray] = []
        if known_cov_weather is not None:
            known_parts.append(known_cov_weather)
        if calendar_cov is not None:
            known_parts.append(calendar_cov)
        if use_calendar_covariates:
            cycle_period, last_peak_idx = detect_causal_equipment_cycle(
                hist_temp, step_minutes=resolved_step
            )
            if cycle_period is not None and last_peak_idx is not None:
                known_parts.append(
                    _build_cycle_covariates(
                        total_length=len(all_ts),
                        period_steps=cycle_period,
                        last_peak_idx=last_peak_idx,
                    )
                )
        known_cov_combined = (
            np.vstack(known_parts).astype(np.float32) if known_parts else None
        )

        use_timestral = False
        model_used = self._baseline.model_name
        used_weather_flag = False
        used_calendar_flag = False

        if backend == "timestral":
            if not self.load():
                raise RuntimeError(f"Timestral model unavailable: {self._load_error}")
            use_timestral = True
        elif backend == "auto":
            if self.load():
                use_timestral = True
            else:
                model_used = f"{self._baseline.model_name} (fallback)"

        t0 = time.perf_counter()

        r_q: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        dp_q: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        if use_timestral:
            import torch

            if use_humidity and ctx_rh is not None and ctx_dp is not None:
                context_arr = np.vstack([ctx_temp, ctx_rh, ctx_dp])[None, :, :]
            else:
                context_arr = ctx_temp[None, None, :]

            context = torch.tensor(context_arr, dtype=torch.float32)
            past_arr = self._build_past_covariates(
                agg, use_humidity=use_humidity, temp_fallback=cave.target_temp_c
            )
            past_cov = torch.tensor(past_arr[None, :, :], dtype=torch.float32)
            known_tensor = (
                torch.tensor(known_cov_combined[None, :, :], dtype=torch.float32)
                if known_cov_combined is not None
                else None
            )

            forecast_kwargs: dict = {
                "prediction_length": prediction_length,
                "past_covariates": past_cov,
                "symmetric_averaging": True,
                "clip_nonnegative": False,
            }
            if known_tensor is not None:
                forecast_kwargs["known_covariates"] = known_tensor

            out = self._forecaster.forecast(context, **forecast_kwargs)
            p10 = out.quantile(0.1)[0].detach().cpu().numpy().astype(float)
            p50 = out.quantile(0.5)[0].detach().cpu().numpy().astype(float)
            p90 = out.quantile(0.9)[0].detach().cpu().numpy().astype(float)

            t_p10, t_p50, t_p90 = _enforce_quantile_order(p10[0], p50[0], p90[0])
            if use_humidity and p10.shape[0] >= 3:
                r_q = _enforce_quantile_order(
                    p10[1], p50[1], p90[1], clip_min=0.0, clip_max=100.0
                )
                dp_q = _enforce_dew_point_consistency(
                    p10[2], p50[2], p90[2], t_p10, t_p50, t_p90
                )
            model_used = self.model_id
            used_weather_flag = known_cov_weather is not None
            used_calendar_flag = calendar_cov is not None
        else:
            (t_p10, t_p50, t_p90), r_q, dp_q = self._baseline.forecast_arrays(
                temp_history=hist_temp,
                rh_history=hist_rh,
                dp_history=hist_dp,
                prediction_length=prediction_length,
                step_minutes=resolved_step,
                temp_fallback=cave.target_temp_c,
                rh_fallback=cave.target_rh_pct,
            )

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if use_humidity and r_q is not None and dp_q is not None and hist_rh is not None and hist_dp is not None:
            dp_p90 = dp_q[2]
            if cave.has_matched_weather and outdoor_temp_all is not None:
                t_out_lagged = causal_ema_lag(
                    outdoor_temp_all,
                    lag_hours=cave.wall_thermal_lag_hours,
                    step_minutes=resolved_step,
                )
                outdoor_eff_future = t_out_lagged[-prediction_length:]
                wall_temp = np.asarray(
                    estimate_wall_temp_c(
                        t_p50,
                        outdoor_eff_future,
                        thermal_factor=cave.wall_thermal_factor,
                        lag_hours=0.0,
                        step_minutes=resolved_step,
                    ),
                    dtype=float,
                )
            else:
                wall_temp = t_p50
            margin_list = [round(float(x), 4) for x in (wall_temp - dp_p90)]
            hist_rh_list = [round(float(x), 4) for x in hist_rh]
            hist_dp_list = [round(float(x), 4) for x in hist_dp]
            rh_series = QuantileSeries(
                timestamps=future_ts,
                p10=[round(float(x), 4) for x in r_q[0]],
                p50=[round(float(x), 4) for x in r_q[1]],
                p90=[round(float(x), 4) for x in r_q[2]],
            )
            dp_series = QuantileSeries(
                timestamps=future_ts,
                p10=[round(float(x), 4) for x in dp_q[0]],
                p50=[round(float(x), 4) for x in dp_q[1]],
                p90=[round(float(x), 4) for x in dp_q[2]],
            )
        else:
            margin_list = []
            hist_rh_list = []
            hist_dp_list = []
            rh_series = _empty_quantile_series()
            dp_series = _empty_quantile_series()

        return ForecastResult(
            cave_id=cave.cave_id,
            generated_at=last_ts,
            horizon_hours=horizon_hours,
            step_minutes=resolved_step,
            model_used=model_used,
            used_covariates=used_weather_flag,
            used_calendar_covariates=used_calendar_flag,
            conformal_calibrated=False,
            inference_ms=inference_ms,
            history_timestamps=history_ts,
            history_temp_c=[round(float(x), 4) for x in hist_temp],
            history_rh_pct=hist_rh_list,
            history_dew_point_c=hist_dp_list,
            temp_forecast=QuantileSeries(
                timestamps=future_ts,
                p10=[round(float(x), 4) for x in t_p10],
                p50=[round(float(x), 4) for x in t_p50],
                p90=[round(float(x), 4) for x in t_p90],
            ),
            rh_forecast=rh_series,
            dew_point_forecast=dp_series,
            condensation_margin_p90_c=margin_list,
        )


def get_shared_engine(
    model_id: str | None = None,
    device: str | None = None,
    local_files_only: bool | None = None,
) -> TimestralEngine:
    """Return a cached TimestralEngine instance keyed by model and device."""
    settings = get_settings()
    resolved_model = model_id or settings.timestral_model_id
    resolved_device = device or settings.timestral_device
    resolved_offline = settings.offline_only if local_files_only is None else local_files_only
    key = (resolved_model, resolved_device, resolved_offline)
    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.get(key)
        if engine is None:
            engine = TimestralEngine(
                model_id=resolved_model,
                device=resolved_device,
                local_files_only=resolved_offline,
            )
            _ENGINE_CACHE[key] = engine
        return engine


def forecast_cave(
    cave: CaveConfig,
    telemetry: Sequence[TelemetryPoint],
    weather: Sequence[WeatherCovariatePoint] | None = None,
    horizon_hours: int = 24,
    step_minutes: int | None = None,
    backend: Literal["auto", "timestral", "statistical"] = "auto",
    model_id: str | None = None,
    use_weather_covariates: bool = True,
    use_calendar_covariates: bool = True,
    max_context_steps: int = 1024,
) -> ForecastResult:
    """Convenience helper that forecasts a site using the shared Timestral engine."""
    engine = get_shared_engine(model_id=model_id)
    return engine.forecast(
        cave=cave,
        telemetry=telemetry,
        weather=weather,
        horizon_hours=horizon_hours,
        step_minutes=step_minutes,
        backend=backend,
        max_context_steps=max_context_steps,
        use_weather_covariates=use_weather_covariates,
        use_calendar_covariates=use_calendar_covariates,
    )
