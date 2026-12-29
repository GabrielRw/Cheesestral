"""FastAPI REST API and offline dashboard server for Cheesestral."""

from __future__ import annotations

import io
import mimetypes
import uuid
from contextlib import asynccontextmanager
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
from cheesestral.config import REPO_ROOT
from cheesestral.forecasting.backtest import run_rolling_backtest
from cheesestral.forecasting.detectors import run_all_detectors
from cheesestral.ingestion.sensors import SensorExportFormat, parse_sensor_export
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
ALLOWED_CSV_FORMATS: set[str] = {"auto", "govee", "inkbird", "zenodo", "generic", "json"}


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


def create_app(state: AppState | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    app_state = state or get_app_state()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        app_state.ensure_initialized(seed_if_empty=True)
        yield

    application = FastAPI(
        title="Cheesestral API",
        version="0.2.0",
        description="Local first predictive climate intelligence for artisan cheese aging caves.",
        lifespan=lifespan,
    )
    application.state.cheesestral = app_state

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
                detail="No valid temperature and humidity rows were found in the uploaded file.",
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

    return application


app = create_app()
