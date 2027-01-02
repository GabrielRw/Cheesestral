"""FastAPI REST API and offline dashboard server for Cheesestral."""

from __future__ import annotations

import hmac
import io
import mimetypes
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from cheesestral.api.state import (
    AppState,
    apply_fault_scenario,
    get_app_state,
    get_rind_uploads_dir,
    resolve_rind_image_path,
    serialize_rind_audit,
)
from cheesestral.compliance import haccp
from cheesestral.compliance.pdf_export import export_haccp_pdf
from cheesestral.config import REPO_ROOT, get_settings
from cheesestral.edge.collector import ingest_push_readings
from cheesestral.edge.watchdog import evaluate_site_heartbeats
from cheesestral.forecasting.backtest import run_rolling_backtest
from cheesestral.forecasting.detectors import run_all_detectors
from cheesestral.forecasting.icl import (
    bootstrap_site_event_labels,
    classify_event_window,
    get_timestral_icl_version,
    is_timestral_icl_available,
    reconstruct_outage_gaps,
)
from cheesestral.ingestion.sensors import SensorExportFormat, parse_sensor_export
from cheesestral.schemas import LabeledEventWindow, SensorPushReading
from cheesestral.vision.pixtral_addon import get_sample_rind_paths, inspect_rind

HUMIDITY_ONLY_SCENARIOS: set[str] = {
    "conflict",
    "condensation",
    "hygrometer_drift",
    "incipient_conflict",
    "incipient_condensation",
    "incipient_hygrometer_drift",
}


def _resolve_sample_pair(sample_set: str) -> tuple[Path, Path]:
    """Resolve either procedural Day 1 and 21 or real CR IDB Day 18 and 30 wheel photos."""
    normalized = (sample_set or "procedural").strip().lower()
    if normalized == "cridb":
        try:
            from cheesestral.vision.pixtral_addon import get_real_cridb_rind_paths

            pair = get_real_cridb_rind_paths()
        except (ImportError, AttributeError):
            pair = None
        if pair is None:
            from cheesestral.config import SAMPLE_RIND_PHOTOS_DIR

            d18 = SAMPLE_RIND_PHOTOS_DIR / "cridb_day18_wheel.jpg"
            d30 = SAMPLE_RIND_PHOTOS_DIR / "cridb_day30_wheel.jpg"
            if d18.exists() and d30.exists():
                pair = (d18, d30)
        if pair is None:
            raise HTTPException(
                status_code=404,
                detail="Real CR IDB sample wheel photos are not available locally.",
            )
        return pair
    if normalized == "procedural":
        return get_sample_rind_paths()
    raise HTTPException(
        status_code=400,
        detail="Unsupported sample set. Choose procedural or cridb.",
    )

WEB_DIR: Path = REPO_ROOT / "web"
ASSETS_DIR: Path = REPO_ROOT / "assets"

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ALLOWED_CAMERA_MODES: set[str] = {"sentinel_camera", "phone_flip", "robot_arm"}
ALLOWED_PROVIDERS: set[str] = {"auto", "local_openai", "mistral_api", "offline_cv"}
ALLOWED_CSV_FORMATS: set[str] = {"auto", "govee", "inkbird", "zenodo", "generic", "json", "xlsx"}


class ForecastRequest(BaseModel):
    """Request body for running a probabilistic forecast and early warning detection."""

    model_config = ConfigDict(extra="forbid")

    horizon_hours: int = Field(default=24, ge=1, le=168)
    backend: Literal["auto", "timestral", "statistical"] = "auto"
    scenario: Literal[
        "none",
        "compressor_drift",
        "conflict",
        "condensation",
        "hygrometer_drift",
        "incipient_compressor_drift",
        "incipient_conflict",
        "incipient_condensation",
        "incipient_hygrometer_drift",
    ] = "none"
    model_id: str | None = None
    use_weather_covariates: bool = True


class BacktestRequest(BaseModel):
    """Request body for executing a rolling origin accuracy, ablation, and fault backtest."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["auto", "timestral", "statistical"] = "auto"
    windows: int = Field(default=8, ge=1, le=12)


class AcknowledgeAlertRequest(BaseModel):
    """Request body recording operator corrective action for a real alert."""

    model_config = ConfigDict(extra="forbid")

    corrective_action: str = Field(min_length=1, max_length=2000)


class WatchdogCheckRequest(BaseModel):
    """Request body for running stale probe and gateway heartbeat checks."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str | None = None
    stale_minutes: int | None = Field(default=None, ge=1, le=10080)
    dispatch: bool = False
    use_latest_anchor: bool = False
    reference_time: str | None = None


class NotifyTestRequest(BaseModel):
    """Request body for sending a dry run or live outbound test notification."""

    model_config = ConfigDict(extra="forbid")

    cave_id: str
    channels: list[str] | None = None
    dry_run: bool = True


class ImputeGapsRequest(BaseModel):
    """Request body for read only diagnostic outage gap imputation."""

    model_config = ConfigDict(extra="forbid")

    model_id: str | None = None
    min_gap_steps: int = Field(default=2, ge=1, le=96)
    simulate_gap_steps: int | None = Field(default=None, ge=4, le=96)


class EventLabelCreateRequest(BaseModel):
    """Request body creating one operator event label window."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=64)
    start_ts: datetime
    end_ts: datetime
    notes: str | None = Field(default=None, max_length=500)


class ClassifyWindowRequest(BaseModel):
    """Request body classifying a telemetry window with frozen Timestral embeddings."""

    model_config = ConfigDict(extra="forbid")

    start_ts: datetime | None = None
    end_ts: datetime | None = None
    model_id: str | None = None
    window_steps: int = Field(default=32, ge=8, le=128)


async def _read_upload_limited(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file in chunks and reject payloads larger than max_bytes with HTTP 413."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds the 10 MB maximum size limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_bytes(raw_bytes: bytes, field_name: str) -> None:
    """Verify uploaded image bytes decode safely with Pillow before writing to disk."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded {field_name} is not a valid readable image file.",
        ) from exc


def _save_upload_file(upload: UploadFile, dest_dir: Path, raw_bytes: bytes) -> Path:
    """Persist a validated uploaded rind image with a safe UUID filename."""
    original_suffix = Path(upload.filename or "image.png").suffix.lower()
    suffix = original_suffix if original_suffix in ALLOWED_IMAGE_SUFFIXES else ".png"
    target = dest_dir / f"rind_{uuid.uuid4().hex[:12]}{suffix}"
    target.write_bytes(raw_bytes)
    return target


def _invoke_engine_forecast(
    engine: Any,
    cave: Any,
    telemetry: list[Any],
    weather: list[Any] | None,
    horizon_hours: int,
    backend: str,
    use_weather_covariates: bool,
) -> Any:
    """Call TimestralEngine.forecast passing use_weather_covariates when supported."""
    kwargs: dict[str, Any] = {
        "cave": cave,
        "telemetry": telemetry,
        "weather": weather if (weather and use_weather_covariates) else None,
        "horizon_hours": horizon_hours,
        "backend": backend,
    }
    try:
        return engine.forecast(**kwargs, use_weather_covariates=use_weather_covariates)
    except TypeError:
        return engine.forecast(**kwargs)


def _invoke_detectors(cave: Any, forecast: Any, telemetry: list[Any], simulated: bool) -> list[Any]:
    """Call run_all_detectors propagating the simulated isolation flag."""
    try:
        return run_all_detectors(
            cave=cave,
            forecast=forecast,
            telemetry=telemetry,
            simulated=simulated,
        )
    except TypeError:
        alerts = run_all_detectors(cave=cave, forecast=forecast, telemetry=telemetry)
        if simulated:
            return [a.model_copy(update={"simulated": True}) for a in alerts]
        return alerts


def _compute_and_cache_real_forecast(
    app_state: AppState,
    cave: Any,
    horizon_hours: int = 24,
    backend: str = "auto",
    model_id: str | None = None,
    use_weather_covariates: bool = True,
) -> tuple[Any, list[Any]]:
    """Run a real non simulated forecast, persist alerts, and cache the result with timestamp."""
    target_db = app_state.ensure_initialized()
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
    if not telemetry:
        raise ValueError("No telemetry readings exist for this site yet.")
    use_weather = bool(use_weather_covariates and cave.has_matched_weather)
    weather = app_state.get_cave_weather(cave) if use_weather else []
    engine = app_state.get_engine(model_id=model_id)
    forecast = _invoke_engine_forecast(
        engine=engine,
        cave=cave,
        telemetry=telemetry,
        weather=weather if weather else None,
        horizon_hours=horizon_hours,
        backend=backend,
        use_weather_covariates=use_weather,
    )
    alerts = _invoke_detectors(
        cave=cave,
        forecast=forecast,
        telemetry=telemetry,
        simulated=False,
    )
    if alerts:
        haccp.save_alerts(alerts, db_path=target_db)
    app_state.cache_forecast(cave.cave_id, forecast)
    return forecast, alerts


def create_app(state: AppState | None = None, enable_auto_forecast: bool = True) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app_state = state or get_app_state()

    def run_auto_forecast_cycle() -> int:
        target_db = app_state.ensure_initialized(seed_if_empty=True)
        caves = haccp.list_caves(db_path=target_db)
        completed = 0
        for cave in caves:
            telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
            if not telemetry:
                continue
            _compute_and_cache_real_forecast(
                app_state=app_state,
                cave=cave,
                horizon_hours=24,
                backend="auto",
                use_weather_covariates=True,
            )
            completed += 1
        return completed

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        app_state.ensure_initialized(seed_if_empty=True)
        interval = int(get_settings().auto_forecast_interval_seconds)
        if enable_auto_forecast and interval > 0 and not os.environ.get("PYTEST_CURRENT_TEST"):
            app_state.start_auto_forecast_scheduler(run_auto_forecast_cycle, interval)
        try:
            yield
        finally:
            app_state.stop_auto_forecast_scheduler()

    application = FastAPI(
        title="Cheesestral API",
        version="0.2.0",
        description="Local first predictive climate intelligence for artisan cheese aging caves.",
        lifespan=lifespan,
    )
    application.state.cheesestral = app_state
    application.state.run_auto_forecast_cycle = run_auto_forecast_cycle

    settings = get_settings()
    cors_origins = [
        origin.strip()
        for origin in settings.cors_allow_origins.split(",")
        if origin.strip()
    ] or ["http://127.0.0.1:8420", "http://localhost:8420"]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )

    @application.middleware("http")
    async def enforce_optional_api_key(request: Request, call_next: Any) -> Response:
        if request.url.path.startswith("/api/") and request.method.upper() in {
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }:
            expected_key = (get_settings().api_key or "").strip()
            if expected_key:
                candidate = request.headers.get("X-API-Key", "").strip()
                if not candidate:
                    auth_header = request.headers.get("Authorization", "").strip()
                    if auth_header.lower().startswith("bearer "):
                        candidate = auth_header[7:].strip()
                if not candidate or not hmac.compare_digest(candidate, expected_key):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Valid API key required for mutating endpoints."},
                    )
        return await call_next(request)

    if WEB_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    if ASSETS_DIR.exists():
        application.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

    @application.get("/", include_in_schema=False)
    def serve_index() -> Response:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Dashboard interface file is not available.",
            )
        return FileResponse(index_path, media_type="text/html")

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        app_state.ensure_initialized(seed_if_empty=True)
        return app_state.get_health_info()

    @application.get("/api/caves")
    def list_caves() -> list[dict[str, Any]]:
        return app_state.list_cave_snapshots()

    @application.get("/api/caves/{cave_id}/telemetry")
    def get_cave_telemetry(
        cave_id: str,
        hours: int = Query(default=168, ge=1, le=2160),
    ) -> dict[str, Any]:
        try:
            return app_state.get_telemetry_bundle(cave_id, hours=hours)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/caves/{cave_id}/forecast")
    def run_forecast(cave_id: str, payload: ForecastRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
        if not telemetry:
            raise HTTPException(
                status_code=400,
                detail="No telemetry readings exist for this site yet.",
            )

        is_simulated = payload.scenario != "none"
        if not cave.has_humidity and payload.scenario in HUMIDITY_ONLY_SCENARIOS:
            raise HTTPException(
                status_code=400,
                detail="Selected scenario requires humidity instrumentation, which is absent on this site.",
            )
        try:
            scenario_points = apply_fault_scenario(telemetry, payload.scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        use_weather = bool(payload.use_weather_covariates and cave.has_matched_weather)
        weather = app_state.get_cave_weather(cave) if use_weather else []
        engine = app_state.get_engine(model_id=payload.model_id)
        try:
            forecast = _invoke_engine_forecast(
                engine=engine,
                cave=cave,
                telemetry=scenario_points,
                weather=weather if weather else None,
                horizon_hours=payload.horizon_hours,
                backend=payload.backend,
                use_weather_covariates=use_weather,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Forecast computation failed: {exc}",
            ) from exc

        alerts = _invoke_detectors(
            cave=cave,
            forecast=forecast,
            telemetry=scenario_points,
            simulated=is_simulated,
        )
        # Never persist simulated fault scenarios into the legal HACCP SQLite tables.
        if not is_simulated:
            if alerts:
                haccp.save_alerts(alerts, db_path=target_db)
            app_state.cache_forecast(cave.cave_id, forecast)

        return {
            "forecast": forecast.model_dump(mode="json"),
            "alerts": [alert.model_dump(mode="json") for alert in alerts],
            "simulated": is_simulated,
        }

    @application.get("/api/caves/{cave_id}/forecast/latest")
    def get_latest_forecast(cave_id: str) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        interval = int(get_settings().auto_forecast_interval_seconds)
        cached_fc, generated_at = app_state.get_cached_forecast_meta(cave.cave_id)
        now = datetime.now(timezone.utc)
        is_fresh = (
            cached_fc is not None
            and generated_at is not None
            and (interval <= 0 or (now - generated_at).total_seconds() < interval)
        )
        if is_fresh:
            forecast = cached_fc
            cached = True
        else:
            try:
                forecast, _ = _compute_and_cache_real_forecast(
                    app_state=app_state,
                    cave=cave,
                    horizon_hours=24,
                    backend="auto",
                    use_weather_covariates=True,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Automatic forecast computation failed: {exc}",
                ) from exc
            _, generated_at = app_state.get_cached_forecast_meta(cave.cave_id)
            cached = False

        persisted_alerts = haccp.list_alerts(
            cave_id=cave.cave_id,
            include_acknowledged=True,
            db_path=target_db,
        )
        real_alerts = [a for a in persisted_alerts if not getattr(a, "simulated", False)]
        next_refresh = (
            (generated_at + timedelta(seconds=interval)).isoformat()
            if generated_at is not None and interval > 0
            else None
        )
        return {
            "forecast": forecast.model_dump(mode="json"),
            "alerts": [alert.model_dump(mode="json") for alert in real_alerts],
            "simulated": False,
            "cached": cached,
            "generated_at": generated_at.isoformat() if generated_at is not None else None,
            "next_refresh_at": next_refresh,
            "auto_forecast_interval_seconds": interval,
        }

    @application.post("/api/caves/{cave_id}/ingest-csv")
    async def ingest_csv(
        cave_id: str,
        file: UploadFile = File(...),
        format: str = Form("auto"),
    ) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        fmt_clean = (format or "auto").strip().lower()
        if fmt_clean not in ALLOWED_CSV_FORMATS:
            allowed = ", ".join(sorted(ALLOWED_CSV_FORMATS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported upload format. Choose one of: {allowed}.",
            )

        raw_bytes = await _read_upload_limited(file, max_bytes=MAX_UPLOAD_BYTES)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        sensor_hint = Path(file.filename or "uploaded_probe").stem or "uploaded_probe"
        fmt_typed: SensorExportFormat = fmt_clean  # type: ignore[assignment]
        try:
            points = parse_sensor_export(
                raw_bytes,
                cave_id=cave.cave_id,
                fmt=fmt_typed,
                sensor_id=sensor_hint,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not points:
            raise HTTPException(
                status_code=400,
                detail="No valid temperature rows were found in the uploaded file.",
            )

        target_db = app_state.ensure_initialized()
        ingested = haccp.insert_telemetry(points, db_path=target_db)
        app_state.reset_cached_forecasts()
        sensor_ids = sorted({p.sensor_id for p in points})
        return {
            "ingested_rows": ingested,
            "sensor_ids": sensor_ids,
        }

    @application.post("/api/caves/{cave_id}/backtest")
    def run_backtest(cave_id: str, payload: BacktestRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
        if not telemetry:
            raise HTTPException(
                status_code=400,
                detail="No telemetry readings exist for this site yet.",
            )

        weather = app_state.get_cave_weather(cave) if cave.has_matched_weather else []
        try:
            report = run_rolling_backtest(
                cave=cave,
                telemetry=telemetry,
                weather=weather if weather else None,
                windows=payload.windows,
                backend=payload.backend,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Backtest execution failed: {exc}",
            ) from exc

        report_dict = report.model_dump(mode="json")
        app_state.cache_backtest(cave.cave_id, payload.windows, report_dict)
        return report_dict

    @application.get("/api/caves/{cave_id}/backtest/latest")
    def get_latest_backtest(
        cave_id: str,
        windows: int | None = Query(default=None, ge=1, le=12),
    ) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        cached = app_state.get_cached_backtest(cave.cave_id, windows=windows)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail="No cached backtest report is available for this site yet.",
            )
        return cached

    @application.get("/api/caves/{cave_id}/alerts")
    def get_cave_alerts(cave_id: str) -> list[dict[str, Any]]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        alerts = haccp.list_alerts(
            cave_id=cave.cave_id,
            include_acknowledged=True,
            db_path=target_db,
        )
        return [
            alert.model_dump(mode="json")
            for alert in alerts
            if not getattr(alert, "simulated", False)
        ]

    @application.post("/api/alerts/{alert_id}/acknowledge")
    def acknowledge_alert_endpoint(
        alert_id: str,
        payload: AcknowledgeAlertRequest,
    ) -> dict[str, Any]:
        target_db = app_state.ensure_initialized()
        note = payload.corrective_action.strip()
        if not note:
            raise HTTPException(
                status_code=400,
                detail="Corrective action description must not be blank.",
            )
        try:
            updated = haccp.acknowledge_alert(
                alert_id=alert_id,
                corrective_action=note,
                db_path=target_db,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Alert not found: {alert_id}.",
            ) from exc
        return updated.model_dump(mode="json")

    @application.get("/api/caves/{cave_id}/compliance/pdf")
    def export_compliance_pdf(
        cave_id: str,
        days: int = Query(default=7, ge=1, le=365),
    ) -> StreamingResponse:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        summary = haccp.build_compliance_summary(
            cave_id=cave.cave_id,
            days=days,
            db_path=target_db,
        )
        forecast = app_state.get_cached_forecast(cave.cave_id)
        if forecast is None:
            telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
            if telemetry:
                try:
                    use_weather = cave.has_matched_weather
                    weather = app_state.get_cave_weather(cave) if use_weather else []
                    forecast = _invoke_engine_forecast(
                        engine=app_state.get_engine(),
                        cave=cave,
                        telemetry=telemetry,
                        weather=weather if weather else None,
                        horizon_hours=24,
                        backend="auto",
                        use_weather_covariates=use_weather,
                    )
                    app_state.cache_forecast(cave.cave_id, forecast)
                except Exception:
                    forecast = None

        pdf_bytes = export_haccp_pdf(
            summary=summary,
            cave=cave,
            forecast=forecast,
            facility_name="Cheesestral Aging Facility",
        )
        headers = {
            "Content-Disposition": f'attachment; filename="cheesestral-haccp-{cave.cave_id}.pdf"'
        }
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers=headers,
        )

    @application.get("/api/caves/{cave_id}/rind-audits")
    def list_cave_rind_audits(cave_id: str) -> list[dict[str, Any]]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        records = haccp.list_rind_audits(cave_id=cave.cave_id, db_path=target_db)
        return [serialize_rind_audit(record) for record in records]

    @application.post("/api/caves/{cave_id}/rind-audits")
    async def create_rind_audit(cave_id: str, request: Request) -> JSONResponse:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        content_type = (request.headers.get("content-type") or "").lower()
        target_db = app_state.ensure_initialized()
        uploads_dir = get_rind_uploads_dir()

        if "multipart/form-data" in content_type:
            form = await request.form()
            batch_id = str(form.get("batch_id") or "BATCH_001").strip() or "BATCH_001"
            camera_mode = str(form.get("camera_mode") or "phone_flip").strip()
            provider = str(form.get("provider") or "auto").strip()
            try:
                day_start = int(form.get("day_start") or 1)
                day_current = int(form.get("day_current") or 21)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Day numbers must be valid integers.",
                ) from exc

            if camera_mode not in ALLOWED_CAMERA_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported camera mode requested.",
                )
            if provider not in ALLOWED_PROVIDERS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported vision provider requested.",
                )

            after_field = form.get("image_after")
            before_field = form.get("image_before")
            if after_field is None or not hasattr(after_field, "read"):
                raise HTTPException(
                    status_code=400,
                    detail="Field image_after is required for multipart rind uploads.",
                )
            after_bytes = await _read_upload_limited(after_field, max_bytes=MAX_UPLOAD_BYTES)
            if not after_bytes:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded image_after file is empty.",
                )
            _validate_image_bytes(after_bytes, "image_after")

            before_bytes = b""
            if before_field is not None and hasattr(before_field, "read"):
                before_bytes = await _read_upload_limited(before_field, max_bytes=MAX_UPLOAD_BYTES)
                if before_bytes:
                    _validate_image_bytes(before_bytes, "image_before")

            after_path = _save_upload_file(after_field, uploads_dir, after_bytes)
            before_path: Path | None = (
                _save_upload_file(before_field, uploads_dir, before_bytes)
                if before_bytes and before_field is not None
                else None
            )
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Request body must be valid JSON or multipart form data.",
                ) from exc
            if not isinstance(body, dict):
                raise HTTPException(
                    status_code=400,
                    detail="JSON request body must be an object.",
                )

            batch_id = str(body.get("batch_id") or "BATCH_001").strip() or "BATCH_001"
            camera_mode = str(body.get("camera_mode") or "phone_flip").strip()
            provider = str(body.get("provider") or "auto").strip()
            use_sample = bool(body.get("use_sample", False))
            sample_set = str(body.get("sample_set") or "procedural").strip()
            try:
                day_start = int(body.get("day_start", 18 if sample_set.lower() == "cridb" else 1))
                day_current = int(body.get("day_current", 30 if sample_set.lower() == "cridb" else 21))
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Day numbers must be valid integers.",
                ) from exc

            if camera_mode not in ALLOWED_CAMERA_MODES:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported camera mode requested.",
                )
            if provider not in ALLOWED_PROVIDERS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported vision provider requested.",
                )

            if use_sample:
                before_path, after_path = _resolve_sample_pair(sample_set)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Set use_sample to true or upload image_after using multipart form data.",
                )

        if day_current < day_start:
            raise HTTPException(
                status_code=400,
                detail="Current aging day must be greater than or equal to start day.",
            )

        try:
            record = inspect_rind(
                cave_id=cave.cave_id,
                batch_id=batch_id,
                image_after_path=after_path,
                image_before_path=before_path,
                camera_mode=camera_mode,  # type: ignore[arg-type]
                day_start=day_start,
                day_current=day_current,
                provider=provider,  # type: ignore[arg-type]
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Rind inspection failed: {exc}",
            ) from exc

        haccp.save_rind_audit(record, db_path=target_db)
        return JSONResponse(status_code=200, content=serialize_rind_audit(record))

    @application.get("/api/rind-images/{filename}")
    def serve_rind_image(filename: str) -> FileResponse:
        try:
            resolved = resolve_rind_image_path(filename)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Rind image not found.") from exc
        media_type, _ = mimetypes.guess_type(str(resolved))
        return FileResponse(resolved, media_type=media_type or "image/png")

    @application.post("/api/caves/{cave_id}/telemetry/push")
    async def push_live_telemetry(cave_id: str, request: Request) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc

        raw_readings: list[Any]
        if isinstance(body, dict) and "readings" in body and isinstance(body["readings"], list):
            raw_readings = body["readings"]
        elif isinstance(body, dict):
            raw_readings = [body]
        else:
            raise HTTPException(
                status_code=400,
                detail="Payload must be a sensor reading object or contain a readings list.",
            )

        if not raw_readings:
            raise HTTPException(status_code=400, detail="At least one sensor reading is required.")

        try:
            parsed = [SensorPushReading.model_validate(item) for item in raw_readings]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid sensor reading payload: {exc}") from exc

        target_db = app_state.ensure_initialized()
        result = ingest_push_readings(cave.cave_id, parsed, db_path=target_db)
        app_state.invalidate_cave_cache(cave.cave_id)
        return result

    @application.get("/api/edge/status")
    def get_edge_status() -> dict[str, Any]:
        target_db = app_state.ensure_initialized()
        settings = get_settings()
        dispatcher = app_state.get_dispatcher()
        channel_info = dispatcher.get_channel_status()
        collector = app_state.get_collector()
        collector_status = collector.get_status()

        caves = haccp.list_caves(db_path=target_db)
        heartbeats: list[dict[str, Any]] = []
        for cave in caves:
            stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=target_db)
            ref_ts = stats["latest_ts"] or datetime.now(timezone.utc)
            site_hbs, _ = evaluate_site_heartbeats(
                cave,
                reference_time=ref_ts,
                stale_minutes=cave.stale_sensor_minutes,
                gateway_offline_minutes=settings.gateway_offline_minutes,
                db_path=target_db,
            )
            heartbeats.extend(hb.model_dump(mode="json") for hb in site_hbs)

        deliveries = haccp.list_notification_deliveries(limit=50, db_path=target_db)
        return {
            "collector": {
                "running": bool(collector_status.get("running", False)),
                "watch_dir": str(settings.watch_dir),
                "modbus_host": settings.modbus_host,
                "modbus_port": settings.modbus_port,
                "collector_interval_seconds": settings.collector_interval_seconds,
                "stale_sensor_minutes": settings.stale_sensor_minutes,
                "gateway_offline_minutes": settings.gateway_offline_minutes,
                "cycle_count": int(collector_status.get("cycle_count", 0)),
                "last_cycle_at": collector_status.get("last_cycle_at"),
            },
            "channels": channel_info.get("channels", {}),
            "policy": {
                "cooldown_minutes": channel_info.get("cooldown_minutes", settings.notify_cooldown_minutes),
                "escalation_minutes": channel_info.get("escalation_minutes", settings.notify_escalation_minutes),
                "quiet_start_hour": channel_info.get("quiet_start_hour", settings.notify_quiet_start_hour),
                "quiet_end_hour": channel_info.get("quiet_end_hour", settings.notify_quiet_end_hour),
                "simulated_alerts_blocked": True,
            },
            "heartbeats": heartbeats,
            "recent_delivery_count": len(deliveries),
        }

    @application.post("/api/edge/watchdog/check")
    def run_watchdog_check(payload: WatchdogCheckRequest) -> dict[str, Any]:
        target_db = app_state.ensure_initialized()
        settings = get_settings()

        if payload.cave_id:
            try:
                target_caves = [app_state.get_cave_or_raise(payload.cave_id)]
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            target_caves = haccp.list_caves(db_path=target_db)

        explicit_ref: datetime | None = None
        if payload.reference_time:
            try:
                normalized = payload.reference_time.replace("Z", "+00:00")
                explicit_ref = datetime.fromisoformat(normalized)
                if explicit_ref.tzinfo is None:
                    explicit_ref = explicit_ref.replace(tzinfo=timezone.utc)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid reference_time timestamp.") from exc

        all_hbs: list[dict[str, Any]] = []
        all_alerts: list[Any] = []
        for cave in target_caves:
            if explicit_ref is not None:
                ref_ts = explicit_ref
            elif payload.use_latest_anchor:
                stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=target_db)
                ref_ts = stats["latest_ts"] or datetime.now(timezone.utc)
            else:
                ref_ts = datetime.now(timezone.utc)

            hbs, alerts = evaluate_site_heartbeats(
                cave,
                reference_time=ref_ts,
                stale_minutes=payload.stale_minutes,
                gateway_offline_minutes=settings.gateway_offline_minutes,
                db_path=target_db,
            )
            all_hbs.extend(hb.model_dump(mode="json") for hb in hbs)
            if alerts:
                real_alerts = [a for a in alerts if not getattr(a, "simulated", False)]
                if real_alerts:
                    haccp.save_alerts(real_alerts, db_path=target_db)
                    all_alerts.extend(real_alerts)

        deliveries: list[dict[str, Any]] = []
        if payload.dispatch and all_alerts:
            dispatcher = app_state.get_dispatcher()
            sent = dispatcher.dispatch(all_alerts, db_path=target_db)
            deliveries = [rec.model_dump(mode="json") for rec in sent]

        return {
            "heartbeats": all_hbs,
            "alerts": [alert.model_dump(mode="json") for alert in all_alerts],
            "deliveries": deliveries,
        }

    @application.post("/api/edge/notify/test")
    def send_edge_test_notification(payload: NotifyTestRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(payload.cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        target_db = app_state.ensure_initialized()
        dispatcher = app_state.get_dispatcher()
        records = dispatcher.send_test_notification(
            cave_id=cave.cave_id,
            channels=payload.channels,
            dry_run=payload.dry_run,
            db_path=target_db,
        )
        return {"deliveries": [rec.model_dump(mode="json") for rec in records]}

    @application.get("/api/edge/deliveries")
    def list_edge_deliveries(
        cave_id: str | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        target_db = app_state.ensure_initialized()
        records = haccp.list_notification_deliveries(
            cave_id=cave_id,
            limit=limit,
            db_path=target_db,
        )
        return [rec.model_dump(mode="json") for rec in records]

    @application.get("/api/icl/status")
    def get_icl_status() -> dict[str, Any]:
        return {
            "available": is_timestral_icl_available(),
            "version": get_timestral_icl_version(),
            "lora_enabled": False,
            "haccp_guardrail": "Diagnostic imputation never mutates raw SQLite telemetry or HACCP PDF exports.",
        }

    @application.post("/api/caves/{cave_id}/impute-gaps")
    def impute_site_gaps(cave_id: str, payload: ImputeGapsRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not is_timestral_icl_available():
            raise HTTPException(
                status_code=503,
                detail="Optional timestral-ops package is not installed.",
            )

        target_db = app_state.ensure_initialized()
        telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
        if not telemetry:
            raise HTTPException(status_code=404, detail="No telemetry stored for this site.")
        weather = app_state.get_cave_weather(cave) if cave.has_matched_weather else None
        try:
            report = reconstruct_outage_gaps(
                cave=cave,
                telemetry=telemetry,
                weather=weather,
                model_id=payload.model_id,
                min_gap_steps=payload.min_gap_steps,
                simulate_gap_steps=payload.simulate_gap_steps,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return report.model_dump(mode="json")

    @application.get("/api/caves/{cave_id}/event-labels")
    def list_site_event_labels(cave_id: str) -> list[dict[str, Any]]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target_db = app_state.ensure_initialized()
        return [r.model_dump(mode="json") for r in haccp.list_event_labels(cave.cave_id, db_path=target_db)]

    @application.post("/api/caves/{cave_id}/event-labels")
    def create_site_event_label(cave_id: str, payload: EventLabelCreateRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        start_utc = payload.start_ts if payload.start_ts.tzinfo else payload.start_ts.replace(tzinfo=timezone.utc)
        end_utc = payload.end_ts if payload.end_ts.tzinfo else payload.end_ts.replace(tzinfo=timezone.utc)
        if end_utc < start_utc:
            raise HTTPException(status_code=400, detail="Event end timestamp must be on or after start timestamp.")
        target_db = app_state.ensure_initialized()
        rec = LabeledEventWindow(
            id=f"lbl_{uuid.uuid4().hex[:12]}",
            cave_id=cave.cave_id,
            label=payload.label.strip().lower().replace(" ", "_"),
            start_ts=start_utc.astimezone(timezone.utc),
            end_ts=end_utc.astimezone(timezone.utc),
            notes=payload.notes.strip() if payload.notes else None,
            source="operator",
            created_at=datetime.now(timezone.utc),
        )
        haccp.save_event_label(rec, db_path=target_db)
        return rec.model_dump(mode="json")

    @application.delete("/api/caves/{cave_id}/event-labels/{label_id}")
    def delete_site_event_label(cave_id: str, label_id: str) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target_db = app_state.ensure_initialized()
        deleted = haccp.delete_event_label(label_id, cave_id=cave.cave_id, db_path=target_db)
        if not deleted:
            raise HTTPException(status_code=404, detail="Event label not found.")
        return {"deleted": True, "id": label_id}

    @application.post("/api/caves/{cave_id}/event-labels/bootstrap")
    def bootstrap_event_labels_endpoint(cave_id: str) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        target_db = app_state.ensure_initialized()
        telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
        if not telemetry:
            raise HTTPException(status_code=404, detail="No telemetry stored for this site.")
        records = bootstrap_site_event_labels(cave, telemetry)
        saved = haccp.save_event_labels(records, db_path=target_db)
        all_labels = haccp.list_event_labels(cave.cave_id, db_path=target_db)
        return {
            "bootstrapped": saved,
            "total": len(all_labels),
            "labels": [r.model_dump(mode="json") for r in all_labels],
        }

    @application.post("/api/caves/{cave_id}/classify-window")
    def classify_site_window(cave_id: str, payload: ClassifyWindowRequest) -> dict[str, Any]:
        try:
            cave = app_state.get_cave_or_raise(cave_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not is_timestral_icl_available():
            raise HTTPException(
                status_code=503,
                detail="Optional timestral-ops package is not installed.",
            )
        target_db = app_state.ensure_initialized()
        telemetry = haccp.get_telemetry(cave.cave_id, db_path=target_db)
        if not telemetry:
            raise HTTPException(status_code=404, detail="No telemetry stored for this site.")
        labels = haccp.list_event_labels(cave.cave_id, db_path=target_db)
        try:
            result = classify_event_window(
                cave=cave,
                telemetry=telemetry,
                labeled_windows=labels,
                target_start_ts=payload.start_ts,
                target_end_ts=payload.end_ts,
                model_id=payload.model_id,
                window_steps=payload.window_steps,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result.model_dump(mode="json")

    return application


app = create_app()
