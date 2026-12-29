"""Canonical Pydantic v2 schemas shared across ingestion, forecasting, compliance, and API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CaveConfig(BaseModel):
    """Target microclimate specification and provenance metadata for one monitored site."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    name: str
    cheese_style: str
    target_temp_c: float
    temp_tolerance_c: float
    target_rh_pct: float
    rh_tolerance_pct: float
    latitude: float | None = None
    longitude: float | None = None
    wall_u_factor: float = 0.06
    wall_thermal_factor: float = 0.06
    wall_thermal_lag_hours: float = 12.0
    dataset_source: str = "zenodo_15130001_cold_storage"
    has_matched_weather: bool = True
    has_humidity: bool = True
    rated_compressor_amps: float | None = None
    stale_sensor_minutes: int = 15
    sensor_ids: list[str]

    @model_validator(mode="before")
    @classmethod
    def _sync_wall_factors(cls, data: Any) -> Any:
        if isinstance(data, dict):
            has_thermal = "wall_thermal_factor" in data and data["wall_thermal_factor"] is not None
            has_u = "wall_u_factor" in data and data["wall_u_factor"] is not None
            if has_thermal and not has_u:
                data = {**data, "wall_u_factor": data["wall_thermal_factor"]}
            elif has_u and not has_thermal:
                data = {**data, "wall_thermal_factor": data["wall_u_factor"]}
        return data


class TelemetryPoint(BaseModel):
    """One probe reading from an environmental sensor without fabricated actuator values."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    cave_id: str
    sensor_id: str
    temperature_c: float
    humidity_rh: float | None = None
    co2_ppm: float | None = None
    compressor_on: float | None = None
    compressor_amps: float | None = None
    humidifier_on: float | None = None
    dew_point_c: float | None = None
    aux_temp_c: float | None = None
    aux_power: float | None = None


class RealEventWindow(BaseModel):
    """Documented ground truth event or labeled fault window from a real dataset."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    start_ts: datetime
    end_ts: datetime
    duration_minutes: float
    source: str = "zenodo_15130001_experiment_actions"
    detail: str | None = None


class WeatherCovariatePoint(BaseModel):
    """Outdoor meteorological covariate aligned to site telemetry timestamps."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    temperature_2m: float
    relative_humidity_2m: float | None = None
    shortwave_radiation: float | None = None
    source: Literal["historical_forecast", "archive", "live_forecast", "cached"]


class QuantileSeries(BaseModel):
    """Probabilistic forecast trajectory containing P10, P50, and P90 bands."""

    model_config = ConfigDict(extra="forbid")

    timestamps: list[datetime]
    p10: list[float]
    p50: list[float]
    p90: list[float]


class ForecastResult(BaseModel):
    """Complete multivariate site forecast result with psychrometric condensation margin."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    generated_at: datetime
    horizon_hours: int
    step_minutes: int
    model_used: str
    used_covariates: bool
    used_calendar_covariates: bool = False
    conformal_calibrated: bool = False
    inference_ms: float
    history_timestamps: list[datetime]
    history_temp_c: list[float]
    history_rh_pct: list[float]
    history_dew_point_c: list[float]
    temp_forecast: QuantileSeries
    rh_forecast: QuantileSeries
    dew_point_forecast: QuantileSeries
    condensation_margin_p90_c: list[float]


class AlertEvent(BaseModel):
    """Detected equipment anomaly, psychrometric risk, sensor drift, or tolerance excursion."""

    model_config = ConfigDict(extra="forbid")

    id: str
    cave_id: str
    created_at: datetime
    category: Literal[
        "compressor_drift",
        "cooling_humidifier_conflict",
        "condensation_risk",
        "hygrometer_drift",
        "threshold_excursion",
        "sensor_offline",
        "gateway_offline",
        "compressor_current_anomaly",
    ]
    severity: Literal["info", "warning", "critical"]
    title: str
    detail: str
    sensor_id: str | None = None
    lead_time_hours: float | None = None
    metric_value: float | None = None
    acknowledged: bool = False
    corrective_action: str | None = None
    resolved_at: datetime | None = None
    simulated: bool = False
    occurrence_count: int = 1
    last_seen_at: datetime | None = None


class BacktestReport(BaseModel):
    """Rolling origin accuracy, calibration, ablation, and fault detection benchmark report."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    dataset_source: str
    weather_source: str
    model_used: str
    baseline_model: str
    context_steps: int
    horizon_steps: int
    windows_evaluated: int
    temp_mae_c: float
    temp_rmse_c: float
    rh_mae_pct: float
    rh_rmse_pct: float
    temp_coverage_80_pct: float
    rh_coverage_80_pct: float
    baseline_temp_mae_c: float
    baseline_rh_mae_pct: float
    dp_mae_c: float = 0.0
    dp_rmse_c: float = 0.0
    dp_coverage_80_pct: float = 0.0
    temp_pinball_loss: float = 0.0
    rh_pinball_loss: float = 0.0
    dp_pinball_loss: float = 0.0
    temp_interval_width_c: float = 0.0
    rh_interval_width_pct: float = 0.0
    dp_interval_width_c: float = 0.0
    fault_scenarios: list[dict] = Field(default_factory=list)
    ablations: list[dict] = Field(default_factory=list)
    clean_false_positive_rates: dict[str, float] = Field(default_factory=dict)
    real_event_evaluation: dict | None = None
    window_traces: list[dict] = Field(default_factory=list)


class RindAuditRecord(BaseModel):
    """Comparative visual rind aging log record produced by Pixtral or local computer vision."""

    model_config = ConfigDict(extra="forbid")

    id: str
    batch_id: str
    cave_id: str
    created_at: datetime
    camera_mode: Literal["sentinel_camera", "phone_flip", "robot_arm"]
    provider_used: Literal["local_openai", "mistral_api", "offline_cv"]
    day_start: int
    day_current: int
    image_before_path: str | None = None
    image_after_path: str
    summary: str
    surface_change_score: float
    findings: list[str]
    disclaimer: str
    metrics: dict = Field(default_factory=dict)


class ComplianceSummary(BaseModel):
    """Period level HACCP and FSMA compliance digest for one monitored site."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    cave_name: str
    period_start: datetime
    period_end: datetime
    total_readings: int
    in_spec_temp_pct: float
    in_spec_rh_pct: float
    min_temp_c: float
    max_temp_c: float
    min_rh_pct: float
    max_rh_pct: float
    alerts: list[AlertEvent] = Field(default_factory=list)
    rind_audits: list[RindAuditRecord] = Field(default_factory=list)


class SensorPushReading(BaseModel):
    """Inbound live telemetry payload pushed by an edge gateway or smart probe."""

    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    temperature_c: float
    humidity_rh: float | None = None
    compressor_amps: float | None = None
    compressor_on: float | None = None
    humidifier_on: float | None = None
    aux_temp_c: float | None = None
    aux_power: float | None = None
    timestamp: datetime | None = None


class NotificationDeliveryRecord(BaseModel):
    """Audit record for one alert dispatch attempt over relay, GSM, SMTP, or webhook."""

    model_config = ConfigDict(extra="forbid")

    id: str
    alert_id: str
    cave_id: str
    channel: Literal["local_relay", "gsm_sms", "smtp", "webhook"]
    recipient: str
    status: Literal[
        "sent",
        "dry_run",
        "suppressed_cooldown",
        "suppressed_quiet_hours",
        "blocked_simulated",
        "failed",
    ]
    escalated: bool = False
    detail: str
    created_at: datetime


class ProbeHeartbeat(BaseModel):
    """Live freshness snapshot for one environmental probe inside a monitored site."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    sensor_id: str
    last_seen_at: datetime | None = None
    age_minutes: float | None = None
    status: Literal["online", "stale", "offline"]


class OutageGapSpan(BaseModel):
    """Probabilistic reconstruction of one contiguous missing telemetry span."""

    model_config = ConfigDict(extra="forbid")

    metric: Literal["temperature_c", "humidity_rh"]
    start_ts: datetime
    end_ts: datetime
    duration_minutes: float
    missing_steps: int
    strategy: Literal["bidirectional", "forward", "backward", "fallback"]
    timestamps: list[datetime]
    p10: list[float]
    p50: list[float]
    p90: list[float]
    linear_p50: list[float]
    excursion_risk_p90: bool
    min_p10_value: float
    max_p90_value: float
    ground_truth: list[float] | None = None
    bidirectional_mae: float | None = None
    linear_mae: float | None = None


class OutageImputationReport(BaseModel):
    """Read only diagnostic imputation report kept separate from legal HACCP logs."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    model_used: str
    direction: Literal["bidirectional", "forward", "backward"] = "bidirectional"
    step_minutes: int
    inference_ms: float
    simulated_gap: bool = False
    haccp_notice: str
    timestamps: list[datetime]
    observed_temp_c: list[float | None]
    observed_rh_pct: list[float | None]
    gaps: list[OutageGapSpan] = Field(default_factory=list)


class LabeledEventWindow(BaseModel):
    """Operator or dataset bootstrapped labeled time window for event tagging."""

    model_config = ConfigDict(extra="forbid")

    id: str
    cave_id: str
    label: str
    start_ts: datetime
    end_ts: datetime
    notes: str | None = None
    source: Literal["operator", "dataset_bootstrap"] = "operator"
    created_at: datetime


class EventClassificationResult(BaseModel):
    """Closed form few shot classification output using frozen Timestral embeddings."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    window_start: datetime
    window_end: datetime
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    selected_mode: str
    loo_accuracy: float
    n_training_windows: int
    classes: list[str]
    model_used: str
    inference_ms: float
    advisory_note: str
