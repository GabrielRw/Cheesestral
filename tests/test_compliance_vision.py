"""Tests for HACCP SQLite store, PDF exporter, and Pixtral visual rind addon."""

from __future__ import annotations

import base64
import json
import re
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from cheesestral.compliance import haccp as haccp_mod
from cheesestral.compliance.haccp import (
    acknowledge_alert,
    build_compliance_summary,
    get_cave,
    get_latest_telemetry_per_sensor,
    get_telemetry,
    get_telemetry_summary_stats,
    get_weather,
    init_db,
    insert_telemetry,
    list_alerts,
    list_caves,
    list_rind_audits,
    save_alerts,
    save_rind_audit,
    upsert_caves,
    upsert_weather,
)
from cheesestral.compliance.pdf_export import export_haccp_pdf, render_pixel_logo_png
from cheesestral.schemas import (
    AlertEvent,
    CaveConfig,
    ForecastResult,
    QuantileSeries,
    TelemetryPoint,
    WeatherCovariatePoint,
)
from cheesestral.vision.pixtral_addon import (
    RIND_DISCLAIMER,
    generate_sample_rind_photos,
    get_sample_rind_paths,
    inspect_rind,
    resolve_provider,
)


def _sample_cave() -> CaveConfig:
    kwargs: dict[str, object] = {
        "cave_id": "hohenheim-cold-room",
        "name": "Hohenheim Cold Storage Room",
        "cheese_style": "Cold room produce and dairy aging",
        "target_temp_c": 8.5,
        "temp_tolerance_c": 2.5,
        "target_rh_pct": 78.0,
        "rh_tolerance_pct": 10.0,
        "latitude": 48.7124,
        "longitude": 9.2116,
        "wall_u_factor": 0.06,
        "sensor_ids": ["probe_a", "probe_b"],
    }
    fields = CaveConfig.model_fields
    if "wall_thermal_factor" in fields:
        kwargs["wall_thermal_factor"] = 0.06
    if "wall_thermal_lag_hours" in fields:
        kwargs["wall_thermal_lag_hours"] = 12.0
    if "dataset_source" in fields:
        kwargs["dataset_source"] = "zenodo_15130001_cold_storage"
    if "has_matched_weather" in fields:
        kwargs["has_matched_weather"] = True
    return CaveConfig(**kwargs)  # type: ignore[arg-type]


def _sample_forecast(base_time: datetime) -> ForecastResult:
    hist_ts = [base_time - timedelta(minutes=30 * (3 - i)) for i in range(4)]
    fc_ts = [base_time + timedelta(minutes=30 * (i + 1)) for i in range(6)]
    return ForecastResult(
        cave_id="alpine-cave",
        generated_at=base_time,
        horizon_hours=3,
        step_minutes=30,
        model_used="mistralai/Timestral-5M",
        used_covariates=True,
        inference_ms=42.5,
        history_timestamps=hist_ts,
        history_temp_c=[11.4, 11.5, 11.6, 11.5],
        history_rh_pct=[87.5, 88.0, 88.2, 87.9],
        history_dew_point_c=[9.4, 9.5, 9.6, 9.5],
        temp_forecast=QuantileSeries(
            timestamps=fc_ts,
            p10=[11.2, 11.2, 11.3, 11.3, 11.4, 11.4],
            p50=[11.5, 11.6, 11.6, 11.7, 11.7, 11.8],
            p90=[11.9, 12.0, 12.1, 12.2, 12.2, 12.3],
        ),
        rh_forecast=QuantileSeries(
            timestamps=fc_ts,
            p10=[86.0, 86.2, 86.5, 86.6, 86.8, 87.0],
            p50=[88.0, 88.2, 88.4, 88.5, 88.6, 88.8],
            p90=[90.0, 90.4, 90.8, 91.0, 91.2, 91.5],
        ),
        dew_point_forecast=QuantileSeries(
            timestamps=fc_ts,
            p10=[9.1, 9.2, 9.2, 9.3, 9.3, 9.4],
            p50=[9.5, 9.6, 9.7, 9.8, 9.8, 9.9],
            p90=[10.1, 10.2, 10.3, 10.4, 10.5, 10.6],
        ),
        condensation_margin_p90_c=[1.9, 1.8, 1.7, 1.6, 1.5, 1.4],
    )


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decompress ASCII85 and FlateDecode streams in a ReportLab PDF and extract string tokens."""
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1).strip()
        decoded_bytes: bytes | None = None
        if raw.endswith(b"~>"):
            try:
                decoded_bytes = zlib.decompress(base64.a85decode(raw, adobe=True))
            except Exception:
                decoded_bytes = None
        if decoded_bytes is None:
            try:
                decoded_bytes = zlib.decompress(raw)
            except zlib.error:
                continue
        text = decoded_bytes.decode("latin-1", errors="ignore")
        for paren in re.findall(r"\(([^()]*)\)", text):
            chunks.append(paren)
    return " ".join(chunks)


def test_sqlite_crud_and_compliance_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "test_cheesestral.db"
    init_db(db_path)

    cave = _sample_cave()
    assert upsert_caves([cave], db_path=db_path) == 1
    assert get_cave(cave.cave_id, db_path=db_path) == cave
    assert len(list_caves(db_path=db_path)) == 1

    base = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    telemetry = [
        TelemetryPoint(
            timestamp=base + timedelta(minutes=30 * i),
            cave_id=cave.cave_id,
            sensor_id="probe_a",
            temperature_c=8.5 if i < 4 else 11.8,
            humidity_rh=78.0 if i < 5 else 92.0,
            dew_point_c=5.0,
        )
        for i in range(6)
    ]
    assert insert_telemetry(telemetry, db_path=db_path) == 6
    loaded = get_telemetry(cave.cave_id, db_path=db_path)
    assert len(loaded) == 6
    assert loaded[0].timestamp == base
    assert len(get_telemetry(cave.cave_id, limit=2, db_path=db_path)) == 2

    weather = [
        WeatherCovariatePoint(
            timestamp=base + timedelta(hours=i),
            temperature_2m=8.0 + i,
            relative_humidity_2m=72.0,
            shortwave_radiation=120.0,
            source="historical_forecast",
        )
        for i in range(3)
    ]
    assert upsert_weather(weather, db_path=db_path, latitude=cave.latitude, longitude=cave.longitude) == 3
    loaded_w = get_weather(latitude=cave.latitude, longitude=cave.longitude, db_path=db_path)
    assert len(loaded_w) == 3

    alert = AlertEvent(
        id="alert_001",
        cave_id=cave.cave_id,
        created_at=base + timedelta(hours=2),
        category="condensation_risk",
        severity="warning",
        title="Condensation margin narrowing",
        detail="Ceiling temperature approaches dew point P90 in 18 hours.",
        lead_time_hours=18.0,
        metric_value=1.1,
    )
    assert save_alerts([alert], db_path=db_path) == 1
    assert len(list_alerts(cave.cave_id, include_acknowledged=False, db_path=db_path)) == 1

    updated = acknowledge_alert(
        "alert_001",
        "Increased evaporator airflow and verified drain line clearance.",
        db_path=db_path,
    )
    assert updated.acknowledged is True
    assert "evaporator airflow" in (updated.corrective_action or "")
    assert list_alerts(cave.cave_id, include_acknowledged=False, db_path=db_path) == []

    # Re saving the same alert must preserve acknowledged state
    save_alerts([alert], db_path=db_path)
    persisted = list_alerts(cave.cave_id, db_path=db_path)[0]
    assert persisted.acknowledged is True

    with pytest.raises(ValueError):
        acknowledge_alert("alert_001", "   ", db_path=db_path)
    with pytest.raises(KeyError):
        acknowledge_alert("missing_alert", "Checked probe.", db_path=db_path)

    day1, day21 = get_sample_rind_paths()
    audit = inspect_rind(
        cave_id=cave.cave_id,
        batch_id="BATCH_2026_01",
        image_after_path=day21,
        image_before_path=day1,
        camera_mode="sentinel_camera",
        provider="offline_cv",
    )
    save_rind_audit(audit, db_path=db_path)
    audits = list_rind_audits(cave.cave_id, db_path=db_path)
    assert len(audits) == 1
    assert audits[0].batch_id == "BATCH_2026_01"

    summary = build_compliance_summary(cave.cave_id, days=7, db_path=db_path)
    assert summary.total_readings == 6
    assert summary.in_spec_temp_pct == pytest.approx(66.67, abs=0.02)
    assert summary.in_spec_rh_pct == pytest.approx(83.33, abs=0.02)
    assert summary.min_temp_c == 8.5
    assert summary.max_temp_c == 11.8
    assert len(summary.alerts) == 1
    assert len(summary.rind_audits) == 1


def test_pdf_export_multi_section_and_no_prose_dashes(tmp_path: Path) -> None:
    db_path = tmp_path / "pdf_test.db"
    cave = _sample_cave()
    upsert_caves([cave], db_path=db_path)

    # Also verify a site with unknown coordinates (like hospital-ahu03) persists cleanly
    ahu_cave = CaveConfig(
        cave_id="hospital-ahu03",
        name="Hospital AHU03 Validation Unit",
        cheese_style="HVAC validation dataset",
        target_temp_c=26.4,
        temp_tolerance_c=3.0,
        target_rh_pct=29.5,
        rh_tolerance_pct=8.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="zenodo_23401404_ahu03",
        has_matched_weather=False,
        sensor_ids=["ahu03_fresh", "ahu03_supply"],
    )
    upsert_caves([ahu_cave], db_path=db_path)
    loaded_ahu = get_cave("hospital-ahu03", db_path=db_path)
    assert loaded_ahu is not None
    assert loaded_ahu.latitude is None and loaded_ahu.longitude is None
    assert loaded_ahu.has_matched_weather is False
    ahu_summary = build_compliance_summary("hospital-ahu03", days=7, db_path=db_path)
    ahu_pdf = export_haccp_pdf(ahu_summary, cave=loaded_ahu)
    assert "Not specified" in _extract_pdf_text(ahu_pdf)
    base = datetime(2026, 3, 2, 10, 0, tzinfo=timezone.utc)
    insert_telemetry(
        [
            TelemetryPoint(
                timestamp=base + timedelta(minutes=30 * i),
                cave_id=cave.cave_id,
                sensor_id="probe_a",
                temperature_c=11.4 + i * 0.1,
                humidity_rh=87.8 + i * 0.2,
                dew_point_c=9.4,
            )
            for i in range(5)
        ],
        db_path=db_path,
    )
    save_alerts(
        [
            AlertEvent(
                id="alert_pdf_1",
                cave_id=cave.cave_id,
                created_at=base + timedelta(hours=1),
                category="compressor_drift",
                severity="critical",
                title="Cooling drift detected",
                detail="Evaporator return temperature climbed across three cycles.",
                lead_time_hours=12.5,
                metric_value=1.8,
            )
        ],
        db_path=db_path,
    )
    acknowledge_alert(
        "alert_pdf_1",
        "Defrost valve cleared and setpoint checked by supervisor.",
        db_path=db_path,
    )
    day1, day21 = get_sample_rind_paths()
    audit = inspect_rind(
        cave_id=cave.cave_id,
        batch_id="BATCH_PDF_09",
        image_after_path=day21,
        image_before_path=day1,
        camera_mode="robot_arm",
        provider="offline_cv",
    )
    save_rind_audit(audit, db_path=db_path)

    logo_png = render_pixel_logo_png(cell_size=6)
    assert logo_png.startswith(b"\x89PNG\r\n\x1a\n")

    summary = build_compliance_summary(cave.cave_id, days=7, db_path=db_path)
    forecast = _sample_forecast(base + timedelta(hours=2))
    out_pdf = tmp_path / "haccp_report.pdf"
    pdf_bytes = export_haccp_pdf(summary, output_path=out_pdf, cave=cave, forecast=forecast)

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
    assert out_pdf.read_bytes() == pdf_bytes

    extracted = _extract_pdf_text(pdf_bytes)
    assert "HACCP and FSMA Compliance Report" in extracted
    assert "Hohenheim Cold Storage Room" in extracted
    assert "Wall Thermal Factor" in extracted
    assert "Thermal Lag" in extracted
    assert "Cooling drift detected" in extracted
    assert "Defrost valve cleared" in extracted
    assert "Timestral Predictive Risk Summary" in extracted
    assert "BATCH PDF 09" in extracted
    assert "Penicillium candidum" in extracted
    assert "\u2014" not in extracted
    assert "\u2013" not in extracted
    # Ensure no prose hyphenated words appear in report text (allow model id Timestral-5M and cave code hohenheim-cold-room)
    sanitized_ids = (
        extracted.replace("Timestral-5M", "Timestral5M")
        .replace("hohenheim-cold-room", "hohenheimcoldroom")
        .replace("alpine-cave", "alpinecave")
    )
    prose_hyphens = re.findall(r"[A-Za-z]+-[A-Za-z]+", sanitized_ids)
    assert prose_hyphens == [], f"Found unexpected prose hyphens in PDF: {prose_hyphens}"


def test_sample_photos_and_offline_cv(tmp_path: Path) -> None:
    day1, day21 = generate_sample_rind_photos(tmp_path / "photos")
    assert day1.is_file() and day21.is_file()

    record = inspect_rind(
        cave_id="alpine-cave",
        batch_id="BATCH_OFFLINE_1",
        image_after_path=day21,
        image_before_path=day1,
        camera_mode="phone_flip",
        day_start=1,
        day_current=21,
        provider="offline_cv",
    )
    assert record.provider_used == "offline_cv"
    assert record.camera_mode == "phone_flip"
    assert record.surface_change_score > 10.0
    assert record.metrics["color_shift_rgb"] > 20.0
    assert record.metrics["dark_spot_coverage_pct"] > 0.5
    assert record.disclaimer == RIND_DISCLAIMER
    assert "\u2014" not in record.summary and "\u2013" not in record.summary
    assert re.findall(r"[A-Za-z]+-[A-Za-z]+", record.summary) == []
    for finding in record.findings:
        assert "\u2014" not in finding and "\u2013" not in finding
        assert re.findall(r"[A-Za-z]+-[A-Za-z]+", finding) == []


def test_pixtral_provider_selection_and_mocked_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHEESESTRAL_PIXTRAL_BASE_URL", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    assert resolve_provider("auto") == "offline_cv"

    monkeypatch.setenv("MISTRAL_API_KEY", "test_mistral_key")
    assert resolve_provider("auto") == "mistral_api"

    monkeypatch.setenv("CHEESESTRAL_PIXTRAL_BASE_URL", "http://localhost:8000/v1")
    assert resolve_provider("auto") == "local_openai"

    day1, day21 = get_sample_rind_paths()

    captured_urls: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "summary": "Natural rind warmed toward golden ochre with a localized dark spot.",
                                "surface_change_score": 48.5,
                                "findings": [
                                    "Moderate color evolution across central face.",
                                    "Small dark spot cluster in upper right quadrant warrants manual check.",
                                ],
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(mock_handler)
    with httpx.Client(transport=transport) as client:
        local_rec = inspect_rind(
            cave_id="alpine-cave",
            batch_id="BATCH_LOCAL",
            image_after_path=day21,
            image_before_path=day1,
            camera_mode="sentinel_camera",
            provider="local_openai",
            http_client=client,
        )
        assert local_rec.provider_used == "local_openai"
        assert local_rec.surface_change_score == 48.5
        assert local_rec.disclaimer == RIND_DISCLAIMER
        assert captured_urls[-1] == "http://localhost:8000/v1/chat/completions"

        mistral_rec = inspect_rind(
            cave_id="bloomy-cave",
            batch_id="BATCH_CLOUD",
            image_after_path=day21,
            image_before_path=day1,
            camera_mode="robot_arm",
            provider="mistral_api",
            http_client=client,
        )
        assert mistral_rec.provider_used == "mistral_api"
        assert mistral_rec.surface_change_score == 48.5
        assert captured_urls[-1] == "https://api.mistral.ai/v1/chat/completions"


def test_round2_simulation_exclusion_dedup_indexed_kpis_and_ddl_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "round2_haccp.db"

    # Verify DDL caching runs executescript only once per DB file
    ddl_calls = 0
    real_apply = haccp_mod._apply_column_migrations

    def counting_apply(conn, table_name, migrations):
        nonlocal ddl_calls
        ddl_calls += 1
        return real_apply(conn, table_name, migrations)

    monkeypatch.setattr(haccp_mod, "_apply_column_migrations", counting_apply)
    init_db(db_path)
    first_count = ddl_calls
    assert first_count == 3
    init_db(db_path)
    assert ddl_calls == first_count

    cave = _sample_cave()
    upsert_caves([cave], db_path=db_path)

    # Also verify a site with unknown coordinates (like hospital-ahu03) persists cleanly
    ahu_cave = CaveConfig(
        cave_id="hospital-ahu03",
        name="Hospital AHU03 Validation Unit",
        cheese_style="HVAC validation dataset",
        target_temp_c=26.4,
        temp_tolerance_c=3.0,
        target_rh_pct=29.5,
        rh_tolerance_pct=8.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="zenodo_23401404_ahu03",
        has_matched_weather=False,
        sensor_ids=["ahu03_fresh", "ahu03_supply"],
    )
    upsert_caves([ahu_cave], db_path=db_path)
    loaded_ahu = get_cave("hospital-ahu03", db_path=db_path)
    assert loaded_ahu is not None
    assert loaded_ahu.latitude is None and loaded_ahu.longitude is None
    assert loaded_ahu.has_matched_weather is False
    ahu_summary = build_compliance_summary("hospital-ahu03", days=7, db_path=db_path)
    ahu_pdf = export_haccp_pdf(ahu_summary, cave=loaded_ahu)
    assert "Not specified" in _extract_pdf_text(ahu_pdf)

    base = datetime(2026, 3, 5, 8, 0, tzinfo=timezone.utc)
    points = [
        TelemetryPoint(
            timestamp=base + timedelta(minutes=15 * i),
            cave_id=cave.cave_id,
            sensor_id="sensor_a",
            temperature_c=8.0 + i * 0.2,
            humidity_rh=76.0 + i,
            dew_point_c=4.0 + i * 0.2,
        )
        for i in range(4)
    ] + [
        TelemetryPoint(
            timestamp=base + timedelta(minutes=15 * i),
            cave_id=cave.cave_id,
            sensor_id="sensor_b",
            temperature_c=9.0 + i * 0.2,
            humidity_rh=80.0 + i,
            dew_point_c=5.0 + i * 0.2,
        )
        for i in range(3)
    ]
    insert_telemetry(points, db_path=db_path)

    # Verify indexed latest per sensor query
    latest_probes = get_latest_telemetry_per_sensor(cave.cave_id, db_path=db_path)
    assert [p.sensor_id for p in latest_probes] == ["sensor_a", "sensor_b"]
    assert latest_probes[0].timestamp == base + timedelta(minutes=45)
    assert latest_probes[1].timestamp == base + timedelta(minutes=30)

    # Verify indexed summary stats query
    stats = get_telemetry_summary_stats(cave.cave_id, db_path=db_path)
    assert stats["total_rows"] == 7
    assert stats["sensor_count"] == 2
    assert stats["latest_ts"] == base + timedelta(minutes=45)
    assert stats["avg_temp_c"] == pytest.approx((8.6 + 9.4) / 2.0, abs=0.01)
    assert stats["avg_rh_pct"] == pytest.approx((79.0 + 82.0) / 2.0, abs=0.01)
    assert stats["avg_dew_point_c"] == pytest.approx((4.6 + 5.4) / 2.0, abs=0.01)

    # Verify simulated alerts are strictly rejected from legal HACCP store
    sim_kwargs: dict[str, object] = {
        "id": "sim_alert_99",
        "cave_id": cave.cave_id,
        "created_at": base,
        "category": "compressor_drift",
        "severity": "critical",
        "title": "Simulated fault preview",
        "detail": "Synthetic scenario must never enter HACCP records.",
    }
    if "simulated" in AlertEvent.model_fields:
        sim_kwargs["simulated"] = True
        sim_alert = AlertEvent(**sim_kwargs)  # type: ignore[arg-type]
        assert save_alerts([sim_alert], db_path=db_path) == 0
        assert list_alerts(cave.cave_id, db_path=db_path) == []

    # Verify open incident deduplication increments occurrence_count
    real_a = AlertEvent(
        id="real_drift_1",
        cave_id=cave.cave_id,
        created_at=base,
        category="compressor_drift",
        severity="warning",
        title="Evaporator warming trend",
        detail="Initial drift observed.",
        sensor_id="sensor_a",
        lead_time_hours=14.0,
        metric_value=0.9,
    )
    real_b = AlertEvent(
        id="real_drift_2",
        cave_id=cave.cave_id,
        created_at=base + timedelta(minutes=30),
        category="compressor_drift",
        severity="critical",
        title="Evaporator warming trend escalating",
        detail="Drift continued across second check.",
        sensor_id="sensor_a",
        lead_time_hours=11.0,
        metric_value=1.4,
    )
    assert save_alerts([real_a], db_path=db_path) == 1
    assert save_alerts([real_b], db_path=db_path) == 1
    stored = list_alerts(cave.cave_id, db_path=db_path)
    assert len(stored) == 1
    assert stored[0].severity == "critical"
    assert stored[0].title == "Evaporator warming trend escalating"
    if "occurrence_count" in AlertEvent.model_fields:
        assert stored[0].occurrence_count == 2
        assert stored[0].last_seen_at == base + timedelta(minutes=30)

    # Verify PDF includes occurrence count for repeated incidents and omits simulated alerts
    summary = build_compliance_summary(cave.cave_id, days=7, db_path=db_path)
    pdf_bytes = export_haccp_pdf(summary, cave=cave)
    extracted = _extract_pdf_text(pdf_bytes)
    assert "Simulated fault preview" not in extracted
    assert "2 occurrences" in extracted
    assert "Wall Thermal Factor" in extracted
    assert "Thermal Lag" in extracted

    # Verify DDL cache invalidates if DB file is deleted
    db_path.unlink()
    init_db(db_path)
    assert ddl_calls == first_count + 3


def test_round3_nullable_humidity_weather_legacy_migration_and_cridb(tmp_path: Path) -> None:
    import sqlite3

    from cheesestral.vision.pixtral_addon import CRIDB_ATTRIBUTION, get_real_cridb_rind_paths

    # Build a legacy DB with NOT NULL on coords, telemetry.humidity_rh, and weather columns
    db_path = tmp_path / "legacy_round3.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE caves (
            cave_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            cheese_style TEXT NOT NULL,
            target_temp_c REAL NOT NULL,
            temp_tolerance_c REAL NOT NULL,
            target_rh_pct REAL NOT NULL,
            rh_tolerance_pct REAL NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            wall_u_factor REAL NOT NULL DEFAULT 0.25,
            sensor_ids_json TEXT NOT NULL
        );
        CREATE TABLE telemetry (
            cave_id TEXT NOT NULL,
            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_rh REAL NOT NULL,
            co2_ppm REAL,
            compressor_on REAL,
            humidifier_on REAL,
            dew_point_c REAL,
            PRIMARY KEY (cave_id, sensor_id, timestamp)
        );
        CREATE TABLE weather_covariates (
            timestamp TEXT NOT NULL,
            latitude REAL NOT NULL DEFAULT 0.0,
            longitude REAL NOT NULL DEFAULT 0.0,
            temperature_2m REAL NOT NULL,
            relative_humidity_2m REAL NOT NULL,
            shortwave_radiation REAL NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (timestamp, latitude, longitude)
        );
        CREATE TABLE alerts (
            id TEXT PRIMARY KEY,
            cave_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            category TEXT NOT NULL,
            severity TEXT NOT NULL,
            title TEXT NOT NULL,
            detail TEXT NOT NULL,
            sensor_id TEXT,
            lead_time_hours REAL,
            metric_value REAL,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            corrective_action TEXT,
            resolved_at TEXT
        );
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path)

    cf_cave = CaveConfig(
        cave_id="cheese-factory-wip",
        name="Cheese Factory WIP Cold Room",
        cheese_style="Artisan cheese WIP storage",
        target_temp_c=4.0,
        temp_tolerance_c=2.5,
        target_rh_pct=0.0,
        rh_tolerance_pct=0.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="cheese_factory_wip_2021",
        has_matched_weather=True,
        has_humidity=False,
        sensor_ids=["cf_wip"],
    )
    upsert_caves([cf_cave], db_path=db_path)
    loaded_cave = get_cave("cheese-factory-wip", db_path=db_path)
    assert loaded_cave is not None and loaded_cave.has_humidity is False

    base = datetime(2021, 5, 24, 8, 0, tzinfo=timezone.utc)
    pts = [
        TelemetryPoint(
            timestamp=base + timedelta(minutes=15 * i),
            cave_id="cheese-factory-wip",
            sensor_id="cf_wip",
            temperature_c=4.0 + i * 0.4,
            humidity_rh=None,
            compressor_on=0.35,
            humidifier_on=None,
            dew_point_c=None,
        )
        for i in range(4)
    ]
    assert insert_telemetry(pts, db_path=db_path) == 4
    loaded_pts = get_telemetry("cheese-factory-wip", db_path=db_path)
    assert len(loaded_pts) == 4
    assert all(p.humidity_rh is None and p.dew_point_c is None for p in loaded_pts)

    stats = get_telemetry_summary_stats("cheese-factory-wip", db_path=db_path)
    assert stats["total_rows"] == 4
    assert stats["avg_rh_pct"] is None
    assert stats["avg_dew_point_c"] is None

    # Persist Ext_temp only weather cleanly isolated at (0.0, 0.0)
    wx = [
        WeatherCovariatePoint(
            timestamp=base + timedelta(hours=i),
            temperature_2m=14.2 + i,
            relative_humidity_2m=None,
            shortwave_radiation=None,
            source="archive",
        )
        for i in range(2)
    ]
    assert upsert_weather(wx, db_path=db_path, latitude=0.0, longitude=0.0) == 2
    loaded_wx = get_weather(latitude=0.0, longitude=0.0, db_path=db_path)
    assert len(loaded_wx) == 2
    assert all(w.relative_humidity_2m is None and w.shortwave_radiation is None for w in loaded_wx)

    # Ensure Stuttgart weather does not mix with (0.0, 0.0)
    stuttgart = [
        WeatherCovariatePoint(
            timestamp=base,
            temperature_2m=22.0,
            relative_humidity_2m=60.0,
            shortwave_radiation=300.0,
            source="historical_forecast",
        )
    ]
    upsert_weather(stuttgart, db_path=db_path, latitude=48.7124, longitude=9.2116)
    cf_wx_again = get_weather(latitude=0.0, longitude=0.0, db_path=db_path)
    assert all(w.temperature_2m < 20.0 for w in cf_wx_again)

    # Temperature only PDF prints Not instrumented for RH fields
    summary = build_compliance_summary("cheese-factory-wip", days=7, db_path=db_path)
    assert summary.total_readings == 4
    assert summary.in_spec_rh_pct == 0.0
    pdf_bytes = export_haccp_pdf(summary, cave=loaded_cave)
    extracted = _extract_pdf_text(pdf_bytes)
    assert "Not instrumented" in extracted
    assert "\u2014" not in extracted and "\u2013" not in extracted

    # Real CR-IDB wheel photo pair audit
    cridb_pair = get_real_cridb_rind_paths()
    assert cridb_pair is not None
    day18, day30 = cridb_pair
    assert day18.is_file() and day30.is_file()
    cridb_rec = inspect_rind(
        cave_id="cheese-factory-wip",
        batch_id="CRIDB_TEST",
        image_after_path=day30,
        image_before_path=day18,
        camera_mode="sentinel_camera",
        day_start=18,
        day_current=30,
        provider="offline_cv",
    )
    assert cridb_rec.provider_used == "offline_cv"
    assert cridb_rec.metrics["source_attribution"] == CRIDB_ATTRIBUTION
    assert cridb_rec.surface_change_score >= 0.0
    assert "\u2014" not in cridb_rec.summary and "\u2013" not in cridb_rec.summary
    assert re.findall(r"[A-Za-z]+-[A-Za-z]+", cridb_rec.summary) == []


def test_round4_aux_columns_roundtrip_and_migration(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_round4.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE telemetry (
            cave_id TEXT NOT NULL,
            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_rh REAL,
            co2_ppm REAL,
            compressor_on REAL,
            humidifier_on REAL,
            dew_point_c REAL,
            PRIMARY KEY (cave_id, sensor_id, timestamp)
        );
        INSERT INTO telemetry VALUES (
            'cheese-factory-wip', 'cf_wip', '2021-05-24T08:00:00.000000Z',
            4.2, NULL, NULL, 0.35, NULL, NULL
        );
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path)

    # Ensure legacy row survived migration with NULL aux columns
    legacy_rows = get_telemetry("cheese-factory-wip", db_path=db_path)
    assert len(legacy_rows) == 1
    assert legacy_rows[0].temperature_c == 4.2
    if "aux_temp_c" in TelemetryPoint.model_fields:
        assert legacy_rows[0].aux_temp_c is None
        assert legacy_rows[0].aux_power is None

        base = datetime(2021, 5, 24, 8, 15, tzinfo=timezone.utc)
        aux_pt = TelemetryPoint(
            timestamp=base,
            cave_id="cheese-factory-wip",
            sensor_id="cf_wip",
            temperature_c=4.5,
            humidity_rh=None,
            compressor_on=0.42,
            aux_temp_c=1.8,
            aux_power=0.19,
        )
        assert insert_telemetry([aux_pt], db_path=db_path) == 1
        loaded = get_telemetry("cheese-factory-wip", start=base, db_path=db_path)
        assert len(loaded) == 1
        assert loaded[0].aux_temp_c == pytest.approx(1.8)
        assert loaded[0].aux_power == pytest.approx(0.19)
    else:
        # Check schema columns exist even before schemas.py reload
        conn = sqlite3.connect(db_path)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(telemetry)").fetchall()}
        conn.close()
        assert "aux_temp_c" in cols
        assert "aux_power" in cols


def test_round5_compressor_amps_and_notification_deliveries(tmp_path: Path) -> None:
    import sqlite3

    from cheesestral.compliance.haccp import (
        get_last_sent_delivery,
        list_notification_deliveries,
        record_notification_delivery,
        resolve_open_alerts,
    )
    from cheesestral.schemas import NotificationDeliveryRecord

    db_path = tmp_path / "legacy_round5.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE caves (
            cave_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            cheese_style TEXT NOT NULL,
            target_temp_c REAL NOT NULL,
            temp_tolerance_c REAL NOT NULL,
            target_rh_pct REAL NOT NULL,
            rh_tolerance_pct REAL NOT NULL,
            latitude REAL,
            longitude REAL,
            wall_u_factor REAL NOT NULL DEFAULT 0.06,
            sensor_ids_json TEXT NOT NULL
        );
        CREATE TABLE telemetry (
            cave_id TEXT NOT NULL,
            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_rh REAL,
            co2_ppm REAL,
            compressor_on REAL,
            humidifier_on REAL,
            dew_point_c REAL,
            PRIMARY KEY (cave_id, sensor_id, timestamp)
        );
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path)

    cave = CaveConfig(
        cave_id="cheese-factory-wip",
        name="Cheese Factory WIP Cold Room",
        cheese_style="Artisan cheese WIP storage",
        target_temp_c=4.0,
        temp_tolerance_c=2.5,
        target_rh_pct=0.0,
        rh_tolerance_pct=0.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="cheese_factory_wip_2021",
        has_matched_weather=True,
        has_humidity=False,
        rated_compressor_amps=16.0,
        stale_sensor_minutes=15,
        sensor_ids=["cf_wip"],
    )
    upsert_caves([cave], db_path=db_path)
    loaded_cave = get_cave("cheese-factory-wip", db_path=db_path)
    assert loaded_cave is not None
    assert loaded_cave.rated_compressor_amps == pytest.approx(16.0)
    assert loaded_cave.stale_sensor_minutes == 15

    now = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)
    pt = TelemetryPoint(
        timestamp=now,
        cave_id="cheese-factory-wip",
        sensor_id="cf_wip",
        temperature_c=4.1,
        humidity_rh=None,
        compressor_on=0.5,
        compressor_amps=14.2,
    )
    insert_telemetry([pt], db_path=db_path)
    loaded_pts = get_telemetry("cheese-factory-wip", db_path=db_path)
    assert len(loaded_pts) == 1
    assert loaded_pts[0].compressor_amps == pytest.approx(14.2)

    save_alerts(
        [
            AlertEvent(
                id="al_r5",
                cave_id="cheese-factory-wip",
                created_at=now,
                category="sensor_offline",
                severity="warning",
                title="Sensor cf_wip stale",
                detail="No reading received.",
                sensor_id="cf_wip",
            )
        ],
        db_path=db_path,
    )
    dlv = NotificationDeliveryRecord(
        id="dlv_r5_1",
        alert_id="al_r5",
        cave_id="cheese-factory-wip",
        channel="gsm_sms",
        recipient="+15550100",
        status="sent",
        escalated=False,
        detail="Sent via modem.",
        created_at=now,
    )
    record_notification_delivery(dlv, db_path=db_path)
    assert len(list_notification_deliveries(cave_id="cheese-factory-wip", db_path=db_path)) == 1
    last_sent = get_last_sent_delivery("al_r5", "gsm_sms", db_path=db_path)
    assert last_sent is not None and last_sent.id == "dlv_r5_1"

    resolved_n = resolve_open_alerts(
        cave_id="cheese-factory-wip",
        category="sensor_offline",
        sensor_id="cf_wip",
        resolution_note="Probe resumed reporting.",
        resolved_at=now + timedelta(minutes=5),
        db_path=db_path,
    )
    assert resolved_n == 1
    assert list_alerts("cheese-factory-wip", include_acknowledged=False, db_path=db_path) == []
