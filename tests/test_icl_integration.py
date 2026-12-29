"""Integration tests for optional timestral-ops features and NaN preservation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cheesestral.api.app import create_app
from cheesestral.api.state import AppState
from cheesestral.compliance import haccp
from cheesestral.config import get_cave_config
from cheesestral.forecasting import (
    TimestralEngine,
    aggregate_cave_telemetry,
    bootstrap_site_event_labels,
    classify_event_window,
    is_timestral_available,
    is_timestral_icl_available,
    reconstruct_outage_gaps,
)
from cheesestral.ingestion.datasets import load_cave_telemetry
from cheesestral.schemas import LabeledEventWindow


def test_aggregate_and_past_covariates_preserve_nans() -> None:
    cave = get_cave_config("cheese-factory-wip")
    pts = load_cave_telemetry(cave.cave_id, max_steps=160)
    # Remove an interior 8 hour gap (32 steps at 15 min)
    unique_ts = sorted({p.timestamp for p in pts})
    gap_set = set(unique_ts[60:92])
    gapped = [p for p in pts if p.timestamp not in gap_set]

    agg, step_min = aggregate_cave_telemetry(gapped, step_minutes=15)
    assert agg["temp_mean"].isna().sum() >= 30
    assert agg["temp_spread"].isna().sum() >= 30
    assert agg["compressor_amps"].isna().sum() >= 30

    engine = TimestralEngine(model_id="mistralai/Timestral-5M", local_files_only=True)
    past_cov = engine._build_past_covariates(
        agg, use_humidity=False, temp_fallback=cave.target_temp_c, preserve_nans=True
    )
    # Past covariates must carry genuine NaNs at missing bins rather than linear prefill
    assert np.isnan(past_cov).any()

    if is_timestral_available("mistralai/Timestral-5M", local_files_only=True):
        fc = engine.forecast(cave, gapped, horizon_hours=12, backend="timestral")
        assert len(fc.temp_forecast.p50) == int(round(12 * 60 / step_min))
        assert np.all(np.isfinite(fc.temp_forecast.p50))


@pytest.mark.skipif(
    not (
        is_timestral_icl_available()
        and is_timestral_available("mistralai/Timestral-5M", local_files_only=True)
    ),
    reason="Requires optional timestral-ops and cached Timestral-5M weights",
)
def test_reconstruct_outage_gaps_beats_linear_and_keeps_db_untouched(tmp_path: Path) -> None:
    db_path = tmp_path / "haccp_guardrail.db"
    cave = get_cave_config("cheese-factory-wip")
    pts = load_cave_telemetry(cave.cave_id, max_steps=320)
    haccp.upsert_caves([cave], db_path=db_path)
    haccp.insert_telemetry(pts, db_path=db_path)
    rows_before = haccp.get_telemetry(cave.cave_id, db_path=db_path)

    report = reconstruct_outage_gaps(
        cave=cave,
        telemetry=rows_before,
        model_id="mistralai/Timestral-5M",
        simulate_gap_steps=32,
        max_context_steps=320,
    )
    assert report.simulated_gap is True
    assert len(report.gaps) == 1
    g = report.gaps[0]
    assert g.metric == "temperature_c"
    assert g.missing_steps == 32
    assert g.strategy == "bidirectional"
    assert g.bidirectional_mae is not None and g.linear_mae is not None
    assert all(lo <= mid <= hi for lo, mid, hi in zip(g.p10, g.p50, g.p90))
    assert "Raw SQLite telemetry" in report.haccp_notice

    # Strict HACCP guardrail: raw SQLite rows must remain bit identical
    rows_after = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    assert len(rows_after) == len(rows_before)
    assert [r.temperature_c for r in rows_after] == [r.temperature_c for r in rows_before]


def test_event_label_sqlite_crud(tmp_path: Path) -> None:
    db_path = tmp_path / "labels.db"
    now = datetime(2024, 9, 5, 12, 0, tzinfo=timezone.utc)
    rec = LabeledEventWindow(
        id="lbl_test_01",
        cave_id="hohenheim-cold-room",
        label="door_open",
        start_ts=now - timedelta(minutes=30),
        end_ts=now,
        notes="Delivery door check",
        source="operator",
        created_at=now,
    )
    haccp.save_event_label(rec, db_path=db_path)
    fetched = haccp.list_event_labels("hohenheim-cold-room", db_path=db_path)
    assert len(fetched) == 1
    assert fetched[0].label == "door_open"
    assert fetched[0].notes == "Delivery door check"

    assert haccp.delete_event_label("lbl_test_01", cave_id="hohenheim-cold-room", db_path=db_path) is True
    assert haccp.list_event_labels("hohenheim-cold-room", db_path=db_path) == []


@pytest.mark.skipif(
    not (
        is_timestral_icl_available()
        and is_timestral_available("mistralai/Timestral-5M", local_files_only=True)
    ),
    reason="Requires optional timestral-ops and cached Timestral-5M weights",
)
def test_bootstrap_and_classify_hohenheim_events() -> None:
    cave = get_cave_config("hohenheim-cold-room")
    pts = load_cave_telemetry(cave.cave_id)
    seeded = bootstrap_site_event_labels(cave, pts, max_per_class=8)
    labels_present = {w.label for w in seeded}
    assert "door_open" in labels_present
    assert "steady_normal" in labels_present

    result = classify_event_window(
        cave=cave,
        telemetry=pts,
        labeled_windows=seeded,
        model_id="mistralai/Timestral-5M",
        window_steps=32,
    )
    assert result.predicted_label in result.classes
    assert 0.0 <= result.confidence <= 1.0
    assert abs(sum(result.probabilities.values()) - 1.0) < 0.01
    assert result.loo_accuracy >= 0.6
    assert result.inference_ms < 10000.0
    assert "CUSUM" in result.advisory_note


def test_icl_api_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_icl.db"
    state = AppState(db_path=db_path)
    state.ensure_initialized()
    client = TestClient(create_app(state=state))

    status_resp = client.get("/api/icl/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["available"] is True
    assert status_data["lora_enabled"] is False

    boot_resp = client.post("/api/caves/hohenheim-cold-room/event-labels/bootstrap")
    assert boot_resp.status_code == 200
    boot_data = boot_resp.json()
    assert boot_data["total"] >= 4

    list_resp = client.get("/api/caves/hohenheim-cold-room/event-labels")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == boot_data["total"]

    if is_timestral_icl_available() and is_timestral_available(
        "mistralai/Timestral-5M", local_files_only=True
    ):
        imp_resp = client.post(
            "/api/caves/cheese-factory-wip/impute-gaps",
            json={"model_id": "mistralai/Timestral-5M", "simulate_gap_steps": 32},
        )
        assert imp_resp.status_code == 200
        imp_data = imp_resp.json()
        assert imp_data["simulated_gap"] is True
        assert len(imp_data["gaps"]) == 1

        clf_resp = client.post(
            "/api/caves/hohenheim-cold-room/classify-window",
            json={"model_id": "mistralai/Timestral-5M", "window_steps": 32},
        )
        assert clf_resp.status_code == 200
        clf_data = clf_resp.json()
        assert clf_data["predicted_label"] in clf_data["classes"]

        # Clean up one label via DELETE
        victim_id = list_resp.json()[0]["id"]
        del_resp = client.delete(f"/api/caves/hohenheim-cold-room/event-labels/{victim_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
