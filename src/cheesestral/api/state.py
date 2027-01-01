"""Shared application state, database seeding, and forecaster caching for Cheesestral API."""

from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

from cheesestral.compliance import haccp
from cheesestral.edge.collector import EdgeCollectorDaemon, WatchedFolderCollector
from cheesestral.edge.notifier import AlertDispatcher
from cheesestral.config import (
    CHEESE_FACTORY_DIR,
    DEFAULT_CAVES,
    DEFAULT_TIMESTRAL_MODEL_ID,
    FALLBACK_TIMESTRAL_MODEL_ID,
    LARGE_TIMESTRAL_MODEL_ID,
    SAMPLE_RIND_PHOTOS_DIR,
    UPLOADS_DIR,
    ZENODO_DIR,
    ZENODO_HVAC_DIR,
    ensure_directories,
    get_settings,
)
from cheesestral.forecasting.psychrometrics import dew_point_c
from cheesestral.forecasting.timestral_engine import (
    TimestralEngine,
    aggregate_cave_telemetry,
    get_shared_engine,
    is_timestral_available,
)
from cheesestral.ingestion.datasets import (
    AHU03_EXTRACTED_CSV,
    inject_compressor_drift,
    inject_condensation_event,
    inject_cooling_humidifier_conflict,
    inject_hygrometer_drift,
    inject_incipient_compressor_drift,
    inject_incipient_condensation,
    inject_incipient_conflict,
    inject_incipient_hygrometer_drift,
    load_cave_telemetry,
)
from cheesestral.ingestion.weather import load_cached_weather
from cheesestral.schemas import (
    CaveConfig,
    ForecastResult,
    RindAuditRecord,
    TelemetryPoint,
    WeatherCovariatePoint,
)

SUPPORTED_SCENARIOS: tuple[str, ...] = (
    "none",
    "compressor_drift",
    "conflict",
    "condensation",
    "hygrometer_drift",
    "incipient_compressor_drift",
    "incipient_conflict",
    "incipient_condensation",
    "incipient_hygrometer_drift",
)


def get_rind_uploads_dir() -> Path:
    """Return the local directory storing uploaded rind inspection images."""
    uploads = UPLOADS_DIR / "rind_photos"
    uploads.mkdir(parents=True, exist_ok=True)
    return uploads


class AppState:
    """Thread safe container managing SQLite initialization, seeding, and cached models."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._explicit_db_path = Path(db_path) if db_path is not None else None
        self._lock = threading.RLock()
        self._last_forecasts: dict[str, ForecastResult] = {}
        self._last_forecast_at: dict[str, datetime] = {}
        self._backtest_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._latest_backtest: dict[str, dict[str, Any]] = {}
        self._engines: dict[str, TimestralEngine] = {}
        self._dispatcher: AlertDispatcher | None = None
        self._collector: EdgeCollectorDaemon | None = None
        self._auto_forecast_stop = threading.Event()
        self._auto_forecast_thread: threading.Thread | None = None

    @property
    def db_path(self) -> Path:
        """Resolve the active SQLite database path from explicit state or environment."""
        if self._explicit_db_path is not None:
            return self._explicit_db_path
        return Path(get_settings().db_path)

    def ensure_initialized(self, seed_if_empty: bool = True) -> Path:
        """Create schema and seed default validation sites, telemetry, and matched weather."""
        target_db = self.db_path
        with self._lock:
            ensure_directories()
            get_rind_uploads_dir()
            haccp.init_db(target_db)
            existing_caves = haccp.list_caves(target_db)
            existing_ids = {cave.cave_id for cave in existing_caves}
            missing = [cave for cave in DEFAULT_CAVES if cave.cave_id not in existing_ids]
            if missing:
                haccp.upsert_caves(missing, target_db)
                existing_caves = haccp.list_caves(target_db)

            if seed_if_empty:
                for cave in existing_caves:
                    self._seed_cave_telemetry_if_empty(cave, target_db)
                    self._seed_cave_weather_if_empty(cave, target_db)
        return target_db

    def _seed_cave_telemetry_if_empty(self, cave: CaveConfig, target_db: Path) -> None:
        """Populate a site with real unscaled dataset readings when empty or missing CT amps."""
        stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=target_db)
        needs_reseed = stats["total_rows"] == 0
        if not needs_reseed and cave.cave_id == "cheese-factory-wip":
            latest = haccp.get_latest_telemetry_per_sensor(cave.cave_id, db_path=target_db)
            if latest and all(p.compressor_amps is None for p in latest):
                needs_reseed = True
        if not needs_reseed and cave.cave_id == "hospital-ahu03":
            latest = haccp.get_latest_telemetry_per_sensor(cave.cave_id, db_path=target_db)
            if latest and all(p.aux_temp_c is None for p in latest):
                needs_reseed = True
        if not needs_reseed:
            return
        try:
            points = load_cave_telemetry(
                cave.cave_id,
                zenodo_dir=ZENODO_DIR,
                hvac_dir=ZENODO_HVAC_DIR,
            )
        except (KeyError, FileNotFoundError):
            return
        if points:
            haccp.insert_telemetry(points, db_path=target_db)

    def _weather_coord_key(self, cave: CaveConfig) -> tuple[float, float] | None:
        """Return isolated SQLite coordinate key for matched weather without cross site mixing."""
        if not cave.has_matched_weather:
            return None
        if cave.latitude is not None and cave.longitude is not None:
            return (cave.latitude, cave.longitude)
        # Site measured ambient series without published geographic coordinates (e.g., Ext_temp)
        return (0.0, 0.0)

    def _seed_cave_weather_if_empty(self, cave: CaveConfig, target_db: Path) -> None:
        """Populate SQLite weather covariates only for sites with matched outdoor observations."""
        coord_key = self._weather_coord_key(cave)
        if coord_key is None:
            return
        lat_key, lon_key = coord_key
        existing_weather = haccp.get_weather(
            latitude=lat_key,
            longitude=lon_key,
            db_path=target_db,
        )
        if existing_weather:
            return
        cache_dir = Path(get_settings().weather_cache_dir)
        cached = load_cached_weather(cave.cave_id, cache_dir=cache_dir)
        if cached:
            try:
                haccp.upsert_weather(
                    cached,
                    db_path=target_db,
                    latitude=lat_key,
                    longitude=lon_key,
                )
            except Exception:
                # If a legacy DB still holds NOT NULL weather columns, read directly from cache.
                return

    def get_engine(self, model_id: str | None = None) -> TimestralEngine:
        """Return a cached thread safe TimestralEngine instance for the requested model."""
        settings = get_settings()
        resolved_model = model_id or settings.timestral_model_id or DEFAULT_TIMESTRAL_MODEL_ID
        with self._lock:
            engine = self._engines.get(resolved_model)
            if engine is None:
                engine = get_shared_engine(
                    model_id=resolved_model,
                    device=settings.timestral_device,
                    local_files_only=settings.offline_only,
                )
                self._engines[resolved_model] = engine
            return engine

    def get_health_info(self) -> dict[str, Any]:
        """Return runtime status covering Timestral availability and offline readiness."""
        settings = get_settings()
        model_id = settings.timestral_model_id or DEFAULT_TIMESTRAL_MODEL_ID
        available_default = is_timestral_available(model_id=model_id, local_files_only=True)
        available_fallback = is_timestral_available(
            model_id=FALLBACK_TIMESTRAL_MODEL_ID,
            local_files_only=True,
        )
        available_large = is_timestral_available(
            model_id=LARGE_TIMESTRAL_MODEL_ID,
            local_files_only=True,
        )
        available_models: list[str] = []
        if available_default:
            available_models.append(model_id)
        if available_large and LARGE_TIMESTRAL_MODEL_ID not in available_models:
            available_models.append(LARGE_TIMESTRAL_MODEL_ID)
        if available_fallback and FALLBACK_TIMESTRAL_MODEL_ID not in available_models:
            available_models.append(FALLBACK_TIMESTRAL_MODEL_ID)

        has_hohenheim = ZENODO_DIR.exists() and any(ZENODO_DIR.glob("SENSOR*_preprocessed.csv"))
        has_ahu03 = (ZENODO_HVAC_DIR / AHU03_EXTRACTED_CSV).exists()
        has_cheese_factory = CHEESE_FACTORY_DIR.exists() and any(CHEESE_FACTORY_DIR.glob("*.csv"))
        weather_cache = Path(settings.weather_cache_dir)
        has_weather = weather_cache.exists() and any(weather_cache.glob("*.json"))
        rind_dir = Path(settings.rind_photos_dir)
        has_rind_samples = (rind_dir / "day1_cream_wheel.png").exists() and (
            rind_dir / "day21_aged_wheel.png"
        ).exists()
        has_cridb_samples = (rind_dir / "cridb_day18_wheel.jpg").exists() and (
            rind_dir / "cridb_day30_wheel.jpg"
        ).exists()
        offline_ready = bool(
            available_default
            and has_hohenheim
            and has_ahu03
            and has_cheese_factory
            and has_weather
            and has_rind_samples
        )
        return {
            "status": "ok",
            "timestral_available": bool(available_default),
            "default_model": model_id,
            "available_models": available_models,
            "offline_ready": offline_ready,
            "cridb_available": has_cridb_samples,
            "auto_forecast_interval_seconds": int(settings.auto_forecast_interval_seconds),
        }

    def get_cave_or_raise(self, cave_id: str) -> CaveConfig:
        """Look up a site in SQLite or raise KeyError when missing."""
        target_db = self.ensure_initialized()
        cave = haccp.get_cave(cave_id, db_path=target_db)
        if cave is None:
            raise KeyError(f"Unknown cave identifier: {cave_id}")
        return cave

    def get_cave_weather(self, cave: CaveConfig) -> list[WeatherCovariatePoint]:
        """Fetch matched outdoor weather covariates or return empty when unavailable."""
        coord_key = self._weather_coord_key(cave)
        if coord_key is None:
            return []
        lat_key, lon_key = coord_key
        target_db = self.ensure_initialized()
        weather = haccp.get_weather(
            latitude=lat_key,
            longitude=lon_key,
            db_path=target_db,
        )
        if weather:
            return weather
        cache_dir = Path(get_settings().weather_cache_dir)
        cached = load_cached_weather(cave.cave_id, cache_dir=cache_dir)
        if cached:
            try:
                haccp.upsert_weather(
                    cached,
                    db_path=target_db,
                    latitude=lat_key,
                    longitude=lon_key,
                )
            except Exception:
                pass
            return cached
        return []

    def cache_forecast(self, cave_id: str, result: ForecastResult) -> None:
        """Store the latest real (non simulated) forecast per site for PDF enrichment."""
        with self._lock:
            self._last_forecasts[cave_id] = result
            self._last_forecast_at[cave_id] = datetime.now(timezone.utc)

    def get_cached_forecast(self, cave_id: str) -> ForecastResult | None:
        """Retrieve the most recent real forecast generated for a site if available."""
        with self._lock:
            return self._last_forecasts.get(cave_id)

    def get_cached_forecast_meta(self, cave_id: str) -> tuple[ForecastResult | None, datetime | None]:
        """Retrieve the most recent real forecast and its UTC generation timestamp."""
        with self._lock:
            return self._last_forecasts.get(cave_id), self._last_forecast_at.get(cave_id)

    def start_auto_forecast_scheduler(
        self,
        runner: Callable[[], None],
        interval_seconds: int,
    ) -> None:
        """Run automatic background forecasting immediately on start and every interval_seconds."""
        interval = max(1, int(interval_seconds))
        with self._lock:
            if self._auto_forecast_thread is not None and self._auto_forecast_thread.is_alive():
                return
            self._auto_forecast_stop.clear()

            def _loop() -> None:
                while not self._auto_forecast_stop.is_set():
                    try:
                        runner()
                    except Exception:
                        logger.exception("Automatic forecast cycle failed")
                    if self._auto_forecast_stop.wait(interval):
                        break

            thread = threading.Thread(
                target=_loop,
                name="cheesestral-auto-forecast",
                daemon=True,
            )
            self._auto_forecast_thread = thread
            thread.start()

    def stop_auto_forecast_scheduler(self) -> None:
        """Signal the background auto forecast thread to stop cleanly."""
        with self._lock:
            self._auto_forecast_stop.set()
            self._auto_forecast_thread = None

    def reset_cached_forecasts(self) -> None:
        """Clear cached forecasts and backtests when new telemetry is ingested or in tests."""
        with self._lock:
            self._last_forecasts.clear()
            self._last_forecast_at.clear()
            self._backtest_cache.clear()
            self._latest_backtest.clear()

    def invalidate_cave_cache(self, cave_id: str) -> None:
        """Clear cached forecasts and backtests for one site after fresh live push readings."""
        with self._lock:
            self._last_forecasts.pop(cave_id, None)
            self._last_forecast_at.pop(cave_id, None)
            self._latest_backtest.pop(cave_id, None)
            keys = [k for k in self._backtest_cache if k[0] == cave_id]
            for key in keys:
                self._backtest_cache.pop(key, None)

    def get_dispatcher(self) -> AlertDispatcher:
        """Return a cached thread safe AlertDispatcher instance."""
        with self._lock:
            if self._dispatcher is None:
                self._dispatcher = AlertDispatcher(settings=get_settings())
            return self._dispatcher

    def get_collector(self) -> EdgeCollectorDaemon:
        """Return a cached EdgeCollectorDaemon configured against the active SQLite path."""
        target_db = self.ensure_initialized()
        with self._lock:
            if self._collector is None:
                settings = get_settings()
                caves = haccp.list_caves(db_path=target_db)
                self._collector = EdgeCollectorDaemon(
                    caves=caves,
                    watch_collector=WatchedFolderCollector(settings.watch_dir),
                    dispatcher=self.get_dispatcher(),
                    interval_seconds=settings.collector_interval_seconds,
                    db_path=target_db,
                )
            return self._collector

    def cache_backtest(self, cave_id: str, windows: int, report_dict: dict[str, Any]) -> None:
        """Cache a serialized BacktestReport per site and window count for instant UI reloads."""
        with self._lock:
            self._backtest_cache[(cave_id, int(windows))] = report_dict
            self._latest_backtest[cave_id] = report_dict

    def get_cached_backtest(self, cave_id: str, windows: int | None = None) -> dict[str, Any] | None:
        """Retrieve a cached BacktestReport by site and optional window count."""
        with self._lock:
            if windows is not None:
                return self._backtest_cache.get((cave_id, int(windows)))
            return self._latest_backtest.get(cave_id)

    def list_cave_snapshots(self) -> list[dict[str, Any]]:
        """Return every configured site merged with indexed SQL latest KPI snapshots."""
        target_db = self.ensure_initialized()
        caves = haccp.list_caves(db_path=target_db)
        snapshots: list[dict[str, Any]] = []
        for cave in caves:
            stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=target_db)
            latest_ts = stats["latest_ts"]
            avg_dew = stats["avg_dew_point_c"] if cave.has_humidity else None
            avg_rh = stats["avg_rh_pct"] if cave.has_humidity else None
            if cave.has_humidity and avg_dew is None and stats["avg_temp_c"] is not None and avg_rh is not None:
                avg_dew = round(float(dew_point_c(stats["avg_temp_c"], avg_rh)), 2)

            active_alerts = haccp.list_alerts(
                cave_id=cave.cave_id,
                include_acknowledged=False,
                db_path=target_db,
            )
            real_active_alerts = [a for a in active_alerts if not getattr(a, "simulated", False)]

            payload = cave.model_dump(mode="json")
            payload.update(
                {
                    "current_temp_c": stats["avg_temp_c"],
                    "current_rh_pct": avg_rh,
                    "current_dew_point_c": avg_dew,
                    "active_alerts_count": len(real_active_alerts),
                    "total_rows": stats["total_rows"],
                    "sensor_count": stats["sensor_count"],
                    "dataset_source": cave.dataset_source,
                    "has_matched_weather": cave.has_matched_weather,
                    "has_humidity": cave.has_humidity,
                    "wall_thermal_factor": cave.wall_thermal_factor,
                    "wall_thermal_lag_hours": cave.wall_thermal_lag_hours,
                    "rated_compressor_amps": cave.rated_compressor_amps,
                    "stale_sensor_minutes": cave.stale_sensor_minutes,
                    "last_reading_at": latest_ts.astimezone(timezone.utc).isoformat() if latest_ts else None,
                }
            )
            snapshots.append(payload)
        return snapshots

    def get_telemetry_bundle(self, cave_id: str, hours: int = 168) -> dict[str, Any]:
        """Return aggregated site telemetry, latest per sensor readings, and matched weather."""
        cave = self.get_cave_or_raise(cave_id)
        target_db = self.ensure_initialized()
        stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=target_db)
        latest_ts = stats["latest_ts"]
        if latest_ts is None or stats["total_rows"] == 0:
            return {
                "cave_id": cave.cave_id,
                "hours": hours,
                "dataset_source": cave.dataset_source,
                "has_matched_weather": cave.has_matched_weather,
                "has_humidity": cave.has_humidity,
                "telemetry": [],
                "sensors": [],
                "weather_covariates": [],
            }

        clamped_hours = max(1, min(int(hours), 24 * 90))
        window_start = latest_ts - timedelta(hours=clamped_hours)
        window_points = haccp.get_telemetry(
            cave.cave_id,
            start=window_start,
            end=latest_ts,
            db_path=target_db,
        )

        agg_df, step_minutes = aggregate_cave_telemetry(window_points)
        telemetry_series: list[dict[str, Any]] = []
        for ts, row in agg_df.iterrows():
            raw_temp = float(row["temp_mean"])
            if not math.isfinite(raw_temp):
                continue
            py_ts = ts.to_pydatetime()
            if py_ts.tzinfo is None:
                py_ts = py_ts.replace(tzinfo=timezone.utc)
            temp_val = round(raw_temp, 3)

            rh_val: float | None = None
            dp_val: float | None = None
            if cave.has_humidity and "rh_mean" in row:
                raw_rh = float(row["rh_mean"])
                if math.isfinite(raw_rh):
                    rh_val = round(raw_rh, 3)
                    raw_dp = float(row["dew_point_c"]) if "dew_point_c" in row else float("nan")
                    dp_val = (
                        round(raw_dp, 3)
                        if math.isfinite(raw_dp)
                        else round(float(dew_point_c(temp_val, rh_val)), 3)
                    )

            raw_comp = float(row["compressor_on"]) if "compressor_on" in row else float("nan")
            raw_hum = float(row["humidifier_on"]) if "humidifier_on" in row else float("nan")
            comp_val = round(raw_comp, 3) if math.isfinite(raw_comp) else None
            hum_val = round(raw_hum, 3) if math.isfinite(raw_hum) else None
            telemetry_series.append(
                {
                    "timestamp": py_ts.astimezone(timezone.utc).isoformat(),
                    "temperature_c": temp_val,
                    "humidity_rh": rh_val,
                    "dew_point_c": dp_val,
                    "compressor_on": comp_val,
                    "humidifier_on": hum_val,
                }
            )

        latest_sensors = haccp.get_latest_telemetry_per_sensor(cave.cave_id, db_path=target_db)
        sensor_latest: list[dict[str, Any]] = []
        for p in latest_sensors:
            rh_sensor: float | None = None
            dp_sensor: float | None = None
            if cave.has_humidity and p.humidity_rh is not None:
                rh_sensor = round(float(p.humidity_rh), 3)
                dp_sensor = (
                    round(float(p.dew_point_c), 3)
                    if p.dew_point_c is not None
                    else round(float(dew_point_c(p.temperature_c, p.humidity_rh)), 3)
                )
            sensor_latest.append(
                {
                    "sensor_id": p.sensor_id,
                    "timestamp": p.timestamp.astimezone(timezone.utc).isoformat(),
                    "temperature_c": round(float(p.temperature_c), 3),
                    "humidity_rh": rh_sensor,
                    "dew_point_c": dp_sensor,
                    "co2_ppm": p.co2_ppm,
                    "compressor_on": p.compressor_on,
                    "compressor_amps": p.compressor_amps,
                    "humidifier_on": p.humidifier_on,
                    "aux_temp_c": p.aux_temp_c,
                    "aux_power": p.aux_power,
                }
            )

        weather_window: list[dict[str, Any]] = []
        if cave.has_matched_weather:
            weather_all = self.get_cave_weather(cave)
            weather_end = latest_ts + timedelta(hours=48)
            weather_window = [
                wp.model_dump(mode="json")
                for wp in weather_all
                if window_start <= wp.timestamp <= weather_end
            ]

        return {
            "cave_id": cave.cave_id,
            "hours": clamped_hours,
            "step_minutes": step_minutes,
            "dataset_source": cave.dataset_source,
            "has_matched_weather": cave.has_matched_weather,
            "has_humidity": cave.has_humidity,
            "telemetry": telemetry_series,
            "sensors": sensor_latest,
            "weather_covariates": weather_window,
        }


def apply_fault_scenario(
    points: list[TelemetryPoint],
    scenario: str,
) -> list[TelemetryPoint]:
    """Return a copy of telemetry with an optional synthetic fault overlay applied."""
    normalized = (scenario or "none").strip().lower()
    if normalized == "none":
        return [p.model_copy(deep=True) for p in points]
    if normalized == "compressor_drift":
        return inject_compressor_drift(points)
    if normalized == "conflict":
        return inject_cooling_humidifier_conflict(points)
    if normalized == "condensation":
        return inject_condensation_event(points)
    if normalized == "hygrometer_drift":
        return inject_hygrometer_drift(points)

    unique_ts = sorted({p.timestamp for p in points})
    onset_idx = max(0, int(len(unique_ts) * 0.65))
    if normalized == "incipient_compressor_drift":
        return inject_incipient_compressor_drift(points, onset_idx=onset_idx)
    if normalized == "incipient_conflict":
        return inject_incipient_conflict(points, onset_idx=onset_idx)
    if normalized == "incipient_condensation":
        return inject_incipient_condensation(points, onset_idx=onset_idx)
    if normalized == "incipient_hygrometer_drift":
        return inject_incipient_hygrometer_drift(points, onset_idx=onset_idx)

    allowed = ", ".join(SUPPORTED_SCENARIOS)
    raise ValueError(f"Unsupported scenario: {scenario}. Choose one of: {allowed}")


def rind_image_url(path_value: str | None) -> str | None:
    """Convert a stored local rind image path into a safe API URL."""
    if not path_value:
        return None
    filename = Path(path_value).name
    if not filename:
        return None
    return f"/api/rind-images/{filename}"


def serialize_rind_audit(record: RindAuditRecord) -> dict[str, Any]:
    """Serialize a RindAuditRecord with browser accessible thumbnail URLs."""
    payload = record.model_dump(mode="json")
    payload["image_before_url"] = rind_image_url(record.image_before_path)
    payload["image_after_url"] = rind_image_url(record.image_after_path)
    return payload


def resolve_rind_image_path(filename: str) -> Path:
    """Resolve an image filename from allowed sample or upload directories safely."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise FileNotFoundError("Invalid image filename")
    safe_name = Path(filename).name
    candidate_dirs = [
        get_rind_uploads_dir().resolve(),
        Path(get_settings().rind_photos_dir).resolve(),
        SAMPLE_RIND_PHOTOS_DIR.resolve(),
    ]
    for directory in candidate_dirs:
        candidate = (directory / safe_name).resolve()
        if not candidate.is_relative_to(directory):
            continue
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image not found: {safe_name}")


_DEFAULT_STATE = AppState()


def get_app_state() -> AppState:
    """Return the singleton API AppState instance."""
    return _DEFAULT_STATE
