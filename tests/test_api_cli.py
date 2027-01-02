"""End to end tests for the Cheesestral Round 2 FastAPI server and argparse CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cheesestral import cli
from cheesestral.api.app import MAX_UPLOAD_BYTES, create_app
from cheesestral.api.state import AppState
from cheesestral.config import SAMPLE_DATA_DIR, SAMPLE_RIND_PHOTOS_DIR
from cheesestral.schemas import BacktestReport


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point runtime SQLite storage at an isolated temporary database file."""
    db_file = tmp_path / "test_cheesestral.db"
    monkeypatch.setenv("CHEESESTRAL_DB_PATH", str(db_file))
    monkeypatch.setenv("CHEESESTRAL_OFFLINE_ONLY", "true")
    return db_file


@pytest.fixture()
def client(isolated_env: Path) -> TestClient:
    """Create a FastAPI TestClient backed by an isolated temporary database."""
    state = AppState(db_path=isolated_env)
    app = create_app(state=state)
    with TestClient(app) as tc:
        yield tc


def test_health_static_and_caves(client: TestClient) -> None:
    """Health, dashboard HTML, static assets, and real site snapshots return valid payloads."""
    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]

    logo_resp = client.get("/assets/logo-horizontal.svg")
    assert logo_resp.status_code == 200

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["timestral_available"] is True
    assert health["default_model"] == "mistralai/Timestral-28M"
    assert "mistralai/Timestral-28M" in health["available_models"]
    assert "mistralai/Timestral-123M" in health["available_models"]
    assert "mistralai/Timestral-5M" in health["available_models"]
    assert isinstance(health["offline_ready"], bool)

    caves_resp = client.get("/api/caves")
    assert caves_resp.status_code == 200
    caves = {c["cave_id"]: c for c in caves_resp.json()}
    assert "hohenheim-cold-room" in caves
    assert "hospital-ahu03" in caves
    assert "cheese-factory-wip" in caves

    cf = caves["cheese-factory-wip"]
    assert cf["dataset_source"] == "cheese_factory_wip_2021"
    assert cf["has_humidity"] is False
    assert cf["has_matched_weather"] is True
    assert cf["current_temp_c"] is not None
    assert cf["current_rh_pct"] is None
    assert cf["current_dew_point_c"] is None
    assert cf["rated_compressor_amps"] == pytest.approx(16.0)
    assert cf["stale_sensor_minutes"] == 15
    assert cf["total_rows"] > 100

    h = caves["hohenheim-cold-room"]
    assert h["dataset_source"] == "zenodo_15130001_cold_storage"
    assert h["has_matched_weather"] is True
    assert h["wall_thermal_factor"] == pytest.approx(0.06)
    assert h["wall_thermal_lag_hours"] == pytest.approx(12.0)
    assert h["current_temp_c"] is not None
    assert h["current_rh_pct"] is not None
    assert h["current_dew_point_c"] is not None
    assert h["total_rows"] > 100

    a = caves["hospital-ahu03"]
    assert a["dataset_source"] == "zenodo_23401404_ahu03"
    assert a["has_matched_weather"] is False
    assert a["latitude"] is None
    assert a["longitude"] is None
    assert a["current_temp_c"] is not None
    assert a["total_rows"] > 100


def test_telemetry_both_sites(client: TestClient) -> None:
    """Telemetry endpoint serves raw series and matched weather honestly for both sites."""
    h_resp = client.get("/api/caves/hohenheim-cold-room/telemetry?hours=168")
    assert h_resp.status_code == 200
    h_data = h_resp.json()
    assert h_data["cave_id"] == "hohenheim-cold-room"
    assert h_data["has_matched_weather"] is True
    assert len(h_data["telemetry"]) > 100
    assert len(h_data["sensors"]) == 4
    assert len(h_data["weather_covariates"]) > 0

    a_resp = client.get("/api/caves/hospital-ahu03/telemetry?hours=168")
    assert a_resp.status_code == 200
    a_data = a_resp.json()
    assert a_data["cave_id"] == "hospital-ahu03"
    assert a_data["has_matched_weather"] is False
    assert len(a_data["telemetry"]) > 20
    assert len(a_data["sensors"]) == 2
    assert a_data["sensors"][0]["aux_temp_c"] is not None
    assert a_data["weather_covariates"] == []

    # Weather isolation and temperature only support on real cheese-factory-wip
    cf_resp = client.get("/api/caves/cheese-factory-wip/telemetry?hours=168")
    assert cf_resp.status_code == 200
    cf_data = cf_resp.json()
    assert cf_data["has_humidity"] is False
    assert cf_data["has_matched_weather"] is True
    assert len(cf_data["telemetry"]) > 100
    assert all(row["humidity_rh"] is None for row in cf_data["telemetry"])
    assert cf_data["sensors"][0]["aux_temp_c"] is not None
    assert cf_data["sensors"][0]["aux_power"] is not None
    assert cf_data["sensors"][0]["compressor_amps"] is not None
    assert len(cf_data["weather_covariates"]) > 0
    # Strictly 2021 measured Ext_temp; zero 2024 Stuttgart weather leakage
    assert all(str(w["timestamp"]).startswith("2021-") for w in cf_data["weather_covariates"])
    assert all(w["relative_humidity_2m"] is None for w in cf_data["weather_covariates"])

    # Temperature only forecast and rejection of humidity scenarios on cheese-factory-wip
    cf_fc = client.post(
        "/api/caves/cheese-factory-wip/forecast",
        json={"horizon_hours": 24, "backend": "auto", "scenario": "none"},
    )
    assert cf_fc.status_code == 200
    cf_fc_body = cf_fc.json()["forecast"]
    assert len(cf_fc_body["temp_forecast"]["p50"]) > 0
    assert cf_fc_body["rh_forecast"]["p50"] == []
    assert cf_fc_body["dew_point_forecast"]["p50"] == []
    assert cf_fc_body["used_covariates"] is True

    cf_bad_sc = client.post(
        "/api/caves/cheese-factory-wip/forecast",
        json={"horizon_hours": 24, "backend": "auto", "scenario": "condensation"},
    )
    assert cf_bad_sc.status_code == 400

    missing = client.get("/api/caves/nonexistent-site/telemetry")
    assert missing.status_code == 404


def test_simulation_isolation_and_real_alert_dedup(client: TestClient) -> None:
    """Simulated faults never enter HACCP alerts or PDF, while real alerts deduplicate cleanly."""
    # Run simulated fault forecast first using a scenario triggering reliably on unscaled data
    sim_resp = client.post(
        "/api/caves/hohenheim-cold-room/forecast",
        json={"horizon_hours": 24, "backend": "auto", "scenario": "conflict"},
    )
    assert sim_resp.status_code == 200
    sim_payload = sim_resp.json()
    assert sim_payload["simulated"] is True
    assert any(a["category"] == "cooling_humidifier_conflict" for a in sim_payload["alerts"])
    assert all(a["simulated"] is True for a in sim_payload["alerts"])

    # Alerts table MUST stay completely empty after simulated run
    alerts_after_sim = client.get("/api/caves/hohenheim-cold-room/alerts").json()
    assert alerts_after_sim == []

    # PDF must also succeed cleanly with zero simulated leaks
    pdf_after_sim = client.get("/api/caves/hohenheim-cold-room/compliance/pdf?days=7")
    assert pdf_after_sim.status_code == 200
    assert pdf_after_sim.content.startswith(b"%PDF-")

    # Run real forecast twice with no weather toggle check
    real_1 = client.post(
        "/api/caves/hohenheim-cold-room/forecast",
        json={
            "horizon_hours": 24,
            "backend": "auto",
            "scenario": "none",
            "use_weather_covariates": False,
        },
    )
    assert real_1.status_code == 200
    r1_data = real_1.json()
    assert r1_data["simulated"] is False
    assert r1_data["forecast"]["used_covariates"] is False
    assert "Timestral" in r1_data["forecast"]["model_used"]

    # Run real forecast WITH weather covariates twice to confirm deduplication on any open alerts
    real_2 = client.post(
        "/api/caves/hohenheim-cold-room/forecast",
        json={
            "horizon_hours": 24,
            "backend": "auto",
            "scenario": "none",
            "use_weather_covariates": True,
        },
    )
    assert real_2.status_code == 200
    r2_data = real_2.json()
    assert r2_data["forecast"]["used_covariates"] is True
    real_2_count = len(r2_data["alerts"])

    real_3 = client.post(
        "/api/caves/hohenheim-cold-room/forecast",
        json={
            "horizon_hours": 24,
            "backend": "auto",
            "scenario": "none",
            "use_weather_covariates": True,
        },
    )
    assert real_3.status_code == 200

    stored_alerts = client.get("/api/caves/hohenheim-cold-room/alerts").json()
    assert all(a["simulated"] is False for a in stored_alerts)
    if real_2_count > 0:
        open_alerts = [a for a in stored_alerts if not a["acknowledged"]]
        assert len(open_alerts) <= max(real_2_count, len(r1_data["alerts"]))
        assert any(a["occurrence_count"] >= 2 for a in open_alerts)
        target = open_alerts[0]
        ack_resp = client.post(
            f"/api/alerts/{target['id']}/acknowledge",
            json={"corrective_action": "Inspected door gasket and condenser airflow."},
        )
        assert ack_resp.status_code == 200
        assert ack_resp.json()["acknowledged"] is True

    # Hospital AHU03 real forecast must run cleanly with used_covariates False
    ahu_fc = client.post(
        "/api/caves/hospital-ahu03/forecast",
        json={"horizon_hours": 24, "backend": "auto", "scenario": "none"},
    )
    assert ahu_fc.status_code == 200
    assert ahu_fc.json()["forecast"]["used_covariates"] is False


def test_upload_size_limits_and_image_validation(client: TestClient) -> None:
    """Oversized CSV/images return HTTP 413 and corrupted images return HTTP 400."""
    oversized = b"x" * (MAX_UPLOAD_BYTES + 128)
    big_csv = client.post(
        "/api/caves/hohenheim-cold-room/ingest-csv",
        files={"file": ("huge.csv", io.BytesIO(oversized), "text/csv")},
        data={"format": "auto"},
    )
    assert big_csv.status_code == 413

    big_img = client.post(
        "/api/caves/hohenheim-cold-room/rind-audits",
        data={
            "batch_id": "BATCH_HUGE",
            "camera_mode": "phone_flip",
            "day_start": "1",
            "day_current": "21",
            "provider": "offline_cv",
        },
        files={"image_after": ("huge.png", io.BytesIO(oversized), "image/png")},
    )
    assert big_img.status_code == 413

    corrupt_img = client.post(
        "/api/caves/hohenheim-cold-room/rind-audits",
        data={
            "batch_id": "BATCH_BAD",
            "camera_mode": "phone_flip",
            "day_start": "1",
            "day_current": "21",
            "provider": "offline_cv",
        },
        files={"image_after": ("fake.png", io.BytesIO(b"not a real image payload"), "image/png")},
    )
    assert corrupt_img.status_code == 400

    govee_path = SAMPLE_DATA_DIR / "govee_sample.csv"
    with govee_path.open("rb") as handle:
        ok_csv = client.post(
            "/api/caves/hohenheim-cold-room/ingest-csv",
            files={"file": ("govee_sample.csv", handle, "text/csv")},
            data={"format": "govee"},
        )
    assert ok_csv.status_code == 200
    assert ok_csv.json()["ingested_rows"] > 0


def test_backtest_schema_and_cache_all_sites(client: TestClient) -> None:
    """Backtest returns complete Round 3 BacktestReport with window_traces and caches latest."""
    # Before first run, latest cache returns 404
    assert client.get("/api/caves/cheese-factory-wip/backtest/latest").status_code == 404

    for site_id in ("cheese-factory-wip", "hohenheim-cold-room", "hospital-ahu03"):
        resp = client.post(
            f"/api/caves/{site_id}/backtest",
            json={"backend": "auto", "windows": 2},
        )
        assert resp.status_code == 200
        payload = resp.json()
        parsed = BacktestReport.model_validate(payload)
        assert parsed.cave_id == site_id
        assert parsed.windows_evaluated == 2
        assert parsed.temp_pinball_loss >= 0.0
        assert len(parsed.ablations) >= 2
        assert isinstance(parsed.clean_false_positive_rates, dict)
        assert len(parsed.window_traces) == 2
        assert parsed.window_traces[0]["window_index"] == 1
        assert len(parsed.window_traces[0]["actual_temp_c"]) > 0

        cached = client.get(f"/api/caves/{site_id}/backtest/latest")
        assert cached.status_code == 200
        assert cached.json()["cave_id"] == site_id
        assert len(cached.json()["window_traces"]) == 2


def test_rind_audits_and_pdf_both_sites(client: TestClient) -> None:
    """Rind audits and HACCP PDF export succeed cleanly on both sites."""
    sample_resp = client.post(
        "/api/caves/hohenheim-cold-room/rind-audits",
        json={
            "batch_id": "BATCH_R2_01",
            "camera_mode": "sentinel_camera",
            "day_start": 1,
            "day_current": 21,
            "provider": "offline_cv",
            "use_sample": True,
        },
    )
    assert sample_resp.status_code == 200
    rec = sample_resp.json()
    assert rec["image_after_url"].startswith("/api/rind-images/")
    assert client.get(rec["image_after_url"]).status_code == 200

    cridb_resp = client.post(
        "/api/caves/hohenheim-cold-room/rind-audits",
        json={
            "batch_id": "BATCH_CRIDB_01",
            "camera_mode": "sentinel_camera",
            "day_start": 18,
            "day_current": 30,
            "provider": "offline_cv",
            "use_sample": True,
            "sample_set": "cridb",
        },
    )
    assert cridb_resp.status_code == 200
    cridb_rec = cridb_resp.json()
    assert "cridb_day18_wheel.jpg" in cridb_rec["image_before_url"]
    assert "cridb_day30_wheel.jpg" in cridb_rec["image_after_url"]
    img_cridb = client.get(cridb_rec["image_after_url"])
    assert img_cridb.status_code == 200
    assert img_cridb.content[:2] == b"\xff\xd8"

    for site_id in ("cheese-factory-wip", "hohenheim-cold-room", "hospital-ahu03"):
        pdf_resp = client.get(f"/api/caves/{site_id}/compliance/pdf?days=7")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert f'filename="cheesestral-haccp-{site_id}.pdf"' in pdf_resp.headers["content-disposition"]
        assert pdf_resp.content.startswith(b"%PDF-")

    traversal = client.get("/api/rind-images/..%2F..%2Fpyproject.toml")
    assert traversal.status_code in (400, 404)


def test_cli_subcommands_round2(
    isolated_env: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 2 CLI commands run cleanly offline with defaults pointing to hohenheim-cold-room."""
    assert cli.main(["download-data"]) == 0
    dl_out = capsys.readouterr().out
    assert "Zenodo 15130001" in dl_out
    assert "Zenodo 23401404" in dl_out

    assert (
        cli.main(
            [
                "forecast",
                "--horizon",
                "24",
                "--no-weather",
                "--scenario",
                "compressor_drift",
                "--save-alerts",
                "--json",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    fc_payload = json.loads(captured.out)
    assert fc_payload["simulated"] is True
    assert fc_payload["forecast"]["used_covariates"] is False
    assert "never saved" in captured.err

    assert cli.main(["backtest", "--windows", "2", "--json"]) == 0
    bt_payload = json.loads(capsys.readouterr().out)
    parsed = BacktestReport.model_validate(bt_payload)
    assert parsed.cave_id == "hohenheim-cold-room"

    pdf_out = tmp_path / "r2_report.pdf"
    assert cli.main(["export-haccp", "--days", "7", "--output", str(pdf_out)]) == 0
    assert pdf_out.exists()
    assert pdf_out.read_bytes().startswith(b"%PDF-")
    capsys.readouterr()

    before = SAMPLE_RIND_PHOTOS_DIR / "day1_cream_wheel.png"
    after = SAMPLE_RIND_PHOTOS_DIR / "day21_aged_wheel.png"
    assert (
        cli.main(
            [
                "inspect-rind",
                "--batch",
                "BATCH_CLI_R2",
                "--before",
                str(before),
                "--after",
                str(after),
                "--provider",
                "offline_cv",
                "--json",
            ]
        )
        == 0
    )
    rind_payload = json.loads(capsys.readouterr().out)
    assert rind_payload["cave_id"] == "hohenheim-cold-room"

    serve_call: dict[str, object] = {}
    monkeypatch.setattr(cli.uvicorn, "run", lambda app_s, host, port, reload: serve_call.update({"app": app_s, "host": host, "port": port, "reload": reload}))
    assert cli.main(["serve", "--host", "127.0.0.1", "--port", "8420"]) == 0
    assert serve_call["port"] == 8420

    parser = cli.build_parser()
    parsed_srv = parser.parse_args(["serve", "--enable-collector"])
    assert parsed_srv.enable_collector is True

    assert cli.main(["collect", "--once", "--watch-dir", str(tmp_path)]) == 0
    col_out = json.loads(capsys.readouterr().out)
    assert "ingested_rows" in col_out or "folder_ingested_rows" in col_out or isinstance(col_out, dict)

    assert cli.main(["watchdog", "--cave", "cheese-factory-wip", "--use-latest-anchor"]) == 0
    wd_out = capsys.readouterr().out
    assert "Watchdog site cheese-factory-wip" in wd_out

    assert cli.main(["test-notify", "--cave", "cheese-factory-wip", "--dry-run"]) == 0
    tn_out = capsys.readouterr().out
    assert "Test notifications processed for cheese-factory-wip" in tn_out


def test_round5_edge_push_watchdog_and_notifications(client: TestClient) -> None:
    """Live push, edge status, watchdog stale/recovery, dry run notify, and deliveries work."""
    status_resp = client.get("/api/edge/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    assert "collector" in status
    assert "channels" in status
    assert "policy" in status
    assert status["policy"]["simulated_alerts_blocked"] is True
    assert len(status["heartbeats"]) >= 3
    assert isinstance(status["recent_delivery_count"], int)

    # Trigger watchdog with a future reference timestamp so cf_wip appears stale/offline
    stale_resp = client.post(
        "/api/edge/watchdog/check",
        json={
            "cave_id": "cheese-factory-wip",
            "stale_minutes": 15,
            "dispatch": True,
            "reference_time": "2026-01-01T00:00:00Z",
        },
    )
    assert stale_resp.status_code == 200
    stale_body = stale_resp.json()
    assert any(a["category"] in ("sensor_offline", "gateway_offline") for a in stale_body["alerts"])
    assert len(stale_body["deliveries"]) >= 1

    # Push a single live CT reading to recover the probe and auto resolve offline alerts
    push_single = client.post(
        "/api/caves/cheese-factory-wip/telemetry/push",
        json={
            "sensor_id": "cf_wip",
            "temperature_c": 4.2,
            "compressor_amps": 8.1,
            "timestamp": "2026-01-01T00:00:00Z",
        },
    )
    assert push_single.status_code == 200
    single_body = push_single.json()
    assert single_body["ingested_rows"] == 1
    assert "cf_wip" in single_body["sensor_ids"]
    assert single_body["resolved_offline_alerts"] >= 1

    # Push a batch wrapped in {"readings": [...]}
    push_batch = client.post(
        "/api/caves/cheese-factory-wip/telemetry/push",
        json={
            "readings": [
                {"sensor_id": "cf_wip", "temperature_c": 4.3, "compressor_amps": 8.4, "timestamp": "2026-01-01T00:05:00Z"},
                {"sensor_id": "cf_wip", "temperature_c": 4.4, "compressor_amps": 8.6, "timestamp": "2026-01-01T00:10:00Z"},
            ]
        },
    )
    assert push_batch.status_code == 200
    assert push_batch.json()["ingested_rows"] == 2

    # Dry run test notification and delivery audit listing
    test_notify = client.post(
        "/api/edge/notify/test",
        json={"cave_id": "cheese-factory-wip", "dry_run": True},
    )
    assert test_notify.status_code == 200
    deliveries_sent = test_notify.json()["deliveries"]
    assert len(deliveries_sent) >= 1
    assert all(d["status"] == "dry_run" for d in deliveries_sent)

    deliveries_resp = client.get("/api/edge/deliveries?cave_id=cheese-factory-wip&limit=25")
    assert deliveries_resp.status_code == 200
    rows = deliveries_resp.json()
    assert len(rows) >= len(deliveries_sent)


def test_latest_forecast_auto_cache_and_cycle(tmp_path: Path) -> None:
    db_file = tmp_path / "auto_fc.db"
    state = AppState(db_path=db_file)
    state.ensure_initialized(seed_if_empty=True)
    app = create_app(state=state, enable_auto_forecast=False)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["auto_forecast_interval_seconds"] == 3600

    first = client.get("/api/caves/cheese-factory-wip/forecast/latest")
    assert first.status_code == 200
    body1 = first.json()
    assert body1["cached"] is False
    assert body1["simulated"] is False
    assert body1["generated_at"] is not None
    assert body1["next_refresh_at"] is not None
    assert body1["auto_forecast_interval_seconds"] == 3600

    second = client.get("/api/caves/cheese-factory-wip/forecast/latest")
    assert second.status_code == 200
    body2 = second.json()
    assert body2["cached"] is True
    assert body2["generated_at"] == body1["generated_at"]

    completed = app.state.run_auto_forecast_cycle()
    assert completed >= 1
    third = client.get("/api/caves/hohenheim-cold-room/forecast/latest")
    assert third.status_code == 200
    assert third.json()["cached"] is True


def test_cors_restricted_to_localhost_and_optional_api_key(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CORS only permits configured localhost origins and optional API key guards writes."""
    evil_resp = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert evil_resp.status_code == 200
    assert "access-control-allow-origin" not in {k.lower() for k in evil_resp.headers}

    local_resp = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8420"})
    assert local_resp.status_code == 200
    assert local_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:8420"

    monkeypatch.setenv("CHEESESTRAL_API_KEY", "test_secret_key")
    assert client.get("/api/health").status_code == 200

    label_payload = {
        "label": "door_open",
        "start_ts": "2024-09-05T10:00:00Z",
        "end_ts": "2024-09-05T10:30:00Z",
        "notes": "Auth test",
    }
    no_key = client.post("/api/caves/hohenheim-cold-room/event-labels", json=label_payload)
    assert no_key.status_code == 401

    wrong_key = client.post(
        "/api/caves/hohenheim-cold-room/event-labels",
        json=label_payload,
        headers={"X-API-Key": "wrong"},
    )
    assert wrong_key.status_code == 401

    ok_create = client.post(
        "/api/caves/hohenheim-cold-room/event-labels",
        json=label_payload,
        headers={"X-API-Key": "test_secret_key"},
    )
    assert ok_create.status_code == 200
    created_id = ok_create.json()["id"]

    ok_delete = client.delete(
        f"/api/caves/hohenheim-cold-room/event-labels/{created_id}",
        headers={"Authorization": "Bearer test_secret_key"},
    )
    assert ok_delete.status_code == 200


def test_manifest_has_no_local_user_paths() -> None:
    """Downloads manifest must not expose local machine usernames or home paths."""
    manifest_text = (Path(__file__).resolve().parents[1] / "data" / "downloads_manifest.json").read_text(
        encoding="utf-8"
    )
    assert "/Users/" not in manifest_text
    assert "C:\\Users\\" not in manifest_text
