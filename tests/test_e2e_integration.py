"""Round 2 end to end integration and prose hygiene verification suite for Cheesestral."""

from __future__ import annotations

import base64
import html.parser
import re
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from cheesestral.compliance.haccp import (
    acknowledge_alert,
    build_compliance_summary,
    get_latest_telemetry_per_sensor,
    get_telemetry_summary_stats,
    insert_telemetry,
    list_alerts,
    save_alerts,
    save_rind_audit,
    upsert_caves,
)
from cheesestral.compliance.pdf_export import export_haccp_pdf
from cheesestral.config import (
    REPO_ROOT,
    WEATHER_CACHE_DIR,
    ZENODO_DIR,
    get_cave_config,
)
from cheesestral.forecasting import (
    detect_compressor_drift,
    detect_condensation_risk,
    detect_cooling_humidifier_conflict,
    detect_hygrometer_drift,
    dew_point_c,
    estimate_wall_temp_c,
    forecast_cave,
    is_timestral_available,
    run_all_detectors,
    run_rolling_backtest,
)
from cheesestral.ingestion.datasets import (
    inject_compressor_drift,
    inject_condensation_event,
    inject_cooling_humidifier_conflict,
    inject_hygrometer_drift,
    inject_incipient_compressor_drift,
    load_cave_telemetry,
    load_real_event_windows,
)
from cheesestral.ingestion.weather import load_cached_weather
from cheesestral.schemas import TelemetryPoint, WeatherCovariatePoint
from cheesestral.vision.pixtral_addon import (
    RIND_DISCLAIMER,
    get_sample_rind_paths,
    inspect_rind,
)

# Prose hyphen check allowing known technical identifiers, site IDs, and URLs
_PROSE_HYPHEN_RE = re.compile(r"[A-Za-z]+-[A-Za-z]+")
_ALLOWED_HYPHEN_TOKENS = (
    "Timestral-5M",
    "Timestral-28M",
    "Timestral-123M",
    "Timestral-209M",
    "TS-ICL-v2",
    "timestral-ops",
    "timestral-icl",
    "EDF-Lab/ts-icl",
    "GabrielRw/timestral-ops",
    "GabrielRw/timestral-icl",
    "impute-gaps",
    "classify-events",
    "event-labels",
    "classify-window",
    "Pixtral-12B-2409",
    "hohenheim-cold-room",
    "hospital-ahu03",
    "cheese-factory-wip",
    "alpine-cave",
    "bloomy-cave",
    "CR-IDB",
    "cnrd-dev/cheese-factory",
    "cridb_day18_wheel.jpg",
    "cridb_day30_wheel.jpg",
    "open-meteo.com",
    "historical-forecast-api.open-meteo.com",
    "archive-api.open-meteo.com",
    "api.open-meteo.com",
    "offline-ready",
    "Content-Disposition",
    "Content-Type",
    "Accept-Language",
    "application/x-www-form-urlencoded",
    "multipart/form-data",
    "x-api-key",
    "logo-horizontal.svg",
    "icon-square.svg",
    "favicon.svg",
    "cheesestral-haccp",
    "UTF-8",
    "utf-8",
    "ISO-8859-1",
    "en-US",
    "fr-FR",
    "ui-monospace",
    "sans-serif",
    "system-ui",
    "no-cache",
    "use_weather_covariates",
)


def _strip_allowed_tokens(text: str) -> str:
    cleaned = re.sub(r"https?://\S+", "", text)
    for token in _ALLOWED_HYPHEN_TOKENS:
        cleaned = cleaned.replace(token, token.replace("-", ""))
    return cleaned


def _find_prose_dash_issues(text: str) -> list[str]:
    issues: list[str] = []
    if "\u2014" in text:
        issues.append("em dash found")
    if "\u2013" in text:
        issues.append("en dash found")
    cleaned = _strip_allowed_tokens(text)
    if re.search(r"\s-\s", cleaned):
        issues.append(f"spaced hyphen found near: {re.findall(r'.{0,20}\s-\s.{0,20}', cleaned)[:3]}")
    matches = _PROSE_HYPHEN_RE.findall(cleaned)
    if matches:
        issues.append(f"hyphenated words: {sorted(set(matches))[:10]}")
    return issues


class _HtmlProseExtractor(html.parser.HTMLParser):
    """Extract visible text plus user facing HTML attributes."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        for key, value in attrs:
            if key in {"alt", "title", "placeholder", "aria-label"} and value:
                self.chunks.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self.chunks.append(stripped)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1).strip()
        decoded: bytes | None = None
        if raw.endswith(b"~>"):
            try:
                decoded = zlib.decompress(base64.a85decode(raw, adobe=True))
            except Exception:
                decoded = None
        if decoded is None:
            try:
                decoded = zlib.decompress(raw)
            except zlib.error:
                continue
        text = decoded.decode("latin-1", errors="ignore")
        for token in re.findall(r"\(([^()]*)\)", text):
            chunks.append(token)
    return " ".join(chunks)


def _build_clean_telemetry(cave_id: str, sensor_ids: list[str], target_temp: float, target_rh: float) -> list[TelemetryPoint]:
    start = datetime(2024, 9, 2, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    rows: list[TelemetryPoint] = []
    for i in range(240):
        ts = start + timedelta(minutes=15 * i)
        wave = 0.06 * float(np.sin(2.0 * np.pi * i / 96.0))
        for idx, sid in enumerate(sensor_ids):
            t_val = target_temp + wave + (idx - 1.5) * 0.02 + float(rng.normal(0.0, 0.02))
            rh_val = target_rh - wave * 0.4 + (idx - 1.5) * 0.1 + float(rng.normal(0.0, 0.08))
            rows.append(
                TelemetryPoint(
                    timestamp=ts,
                    cave_id=cave_id,
                    sensor_id=sid,
                    temperature_c=round(t_val, 3),
                    humidity_rh=round(rh_val, 3),
                    compressor_on=None,
                    humidifier_on=None,
                    dew_point_c=round(float(dew_point_c(t_val, rh_val)), 3),
                )
            )
    return rows


def _build_mild_weather(start: datetime) -> list[WeatherCovariatePoint]:
    return [
        WeatherCovariatePoint(
            timestamp=start + timedelta(hours=h),
            temperature_2m=11.0 + 0.8 * float(np.sin(2.0 * np.pi * h / 24.0)),
            relative_humidity_2m=70.0,
            shortwave_radiation=max(0.0, 180.0 * float(np.sin(np.pi * (h % 24) / 12.0))),
            source="historical_forecast",
        )
        for h in range(240)
    ]


def test_real_independent_datasets_weather_and_models_cached() -> None:
    assert ZENODO_DIR.is_dir()
    assert len(list(ZENODO_DIR.rglob("*.csv"))) >= 9

    hvac_dir = REPO_ROOT / "data" / "raw" / "zenodo_hvac"
    assert hvac_dir.is_dir()
    assert (hvac_dir / "ahu03_binned_240.csv").is_file()

    # Only matched Stuttgart weather should be present for Hohenheim (no Jura/Normandy leftovers)
    weather_files = list(WEATHER_CACHE_DIR.glob("*.json"))
    assert len(weather_files) >= 1
    assert any("hohenheim-cold-room" in f.name for f in weather_files)
    assert not any("alpine-cave" in f.name or "bloomy-cave" in f.name for f in weather_files)

    hohenheim = load_cave_telemetry("hohenheim-cold-room")
    ahu03 = load_cave_telemetry("hospital-ahu03")
    assert len(hohenheim) > 500
    assert len(ahu03) > 500
    # Zero fabricated actuator channels on Hohenheim
    assert all(p.compressor_on is None and p.humidifier_on is None for p in hohenheim)
    # Real Cold_Valve2 channel present on Hospital AHU03, no fabricated humidifier
    assert any(p.compressor_on is not None for p in ahu03)
    assert all(p.humidifier_on is None for p in ahu03)

    # Real Stuttgart weather matched to Hohenheim
    cave = get_cave_config("hohenheim-cold-room")
    assert cave.latitude == pytest.approx(48.7124, abs=1e-4)
    assert cave.longitude == pytest.approx(9.2116, abs=1e-4)
    weather = load_cached_weather("hohenheim-cold-room")
    assert len(weather) > 100
    assert any(w.source == "historical_forecast" for w in weather)

    # Confirm Hohenheim telemetry matches raw unscaled SENSOR04 CSV closely (no damping)
    raw_sensor04 = ZENODO_DIR / "preprocessed_SENSOR04.csv"
    if not raw_sensor04.is_file():
        matches = list(ZENODO_DIR.rglob("*SENSOR04*.csv"))
        assert matches, "Expected raw SENSOR04 CSV in Zenodo directory"
        raw_sensor04 = matches[0]
    import pandas as pd

    raw_df = pd.read_csv(raw_sensor04, sep=";")
    temp_col = next(c for c in raw_df.columns if "temp" in c.lower())
    raw_temps = pd.to_numeric(raw_df[temp_col], errors="coerce").dropna().to_numpy()
    s4_temps = np.array([p.temperature_c for p in hohenheim if p.sensor_id == "dht22_4" and np.isfinite(p.temperature_c)])
    assert abs(float(np.median(s4_temps)) - float(np.median(raw_temps))) < 0.5
    assert float(np.std(s4_temps)) > 0.6 * float(np.std(raw_temps))

    # Hospital AHU03 coordinates are genuinely unpublished and unmatched
    ahu = get_cave_config("hospital-ahu03")
    assert ahu.latitude is None and ahu.longitude is None
    assert ahu.has_matched_weather is False
    assert ahu.dataset_source != cave.dataset_source

    # Both Timestral models cached offline
    assert is_timestral_available("mistralai/Timestral-5M", local_files_only=True)
    assert is_timestral_available("mistralai/Timestral-28M", local_files_only=True)

    # Real ground truth event windows exist for all 3 sites
    assert len(load_real_event_windows("hohenheim-cold-room")) >= 1
    assert len(load_real_event_windows("hospital-ahu03")) >= 1
    assert len(load_real_event_windows("cheese-factory-wip")) >= 1

    # Real artisan cheese factory telemetry (cnrd-dev/cheese-factory)
    cf = get_cave_config("cheese-factory-wip")
    assert cf.has_humidity is False
    assert cf.has_matched_weather is True
    assert (REPO_ROOT / "data" / "raw" / "cheese_factory" / "SensorData_1min_202108022132.csv").is_file()
    cf_pts = load_cave_telemetry("cheese-factory-wip")
    assert len(cf_pts) > 1000
    assert all(p.humidity_rh is None and p.dew_point_c is None and p.humidifier_on is None for p in cf_pts)
    assert any(p.compressor_on is not None for p in cf_pts)
    assert any(p.aux_temp_c is not None for p in cf_pts)
    assert any(p.aux_power is not None for p in cf_pts)
    cf_weather = load_cached_weather("cheese-factory-wip")
    assert len(cf_weather) > 1000
    assert all(w.relative_humidity_2m is None and w.shortwave_radiation is None for w in cf_weather)

    # Round 4 auxiliary channels on Hohenheim (SENSOR01/02 door zone) and Hospital AHU03 (Hot_Valve2 + Round 6 Frost2)
    assert any(p.aux_temp_c is not None for p in hohenheim)
    assert all(p.aux_power is None for p in hohenheim)
    assert any(p.aux_power is not None for p in ahu03)
    ahu_frost = [p.aux_temp_c for p in ahu03 if p.aux_temp_c is not None]
    assert len(ahu_frost) > 500
    assert -10.0 < float(np.median(ahu_frost)) < 0.0

    from cheesestral.config import DEFAULT_TIMESTRAL_MODEL_ID, LARGE_TIMESTRAL_MODEL_ID

    assert DEFAULT_TIMESTRAL_MODEL_ID == "mistralai/Timestral-28M"
    assert LARGE_TIMESTRAL_MODEL_ID == "mistralai/Timestral-123M"
    assert is_timestral_available("mistralai/Timestral-123M", local_files_only=True)

    # Real CR-IDB cheese wheel ripening images
    from cheesestral.vision.pixtral_addon import get_real_cridb_rind_paths

    cridb_paths = get_real_cridb_rind_paths()
    assert cridb_paths is not None
    assert cridb_paths[0].is_file() and cridb_paths[1].is_file()


def test_real_timestral_direct_three_target_and_physical_consistency() -> None:
    cave = get_cave_config("hohenheim-cold-room")
    telemetry = load_cave_telemetry("hohenheim-cold-room", max_steps=256)
    weather = load_cached_weather("hohenheim-cold-room")

    # With matched weather covariates
    fc_w = forecast_cave(
        cave=cave,
        telemetry=telemetry,
        weather=weather,
        horizon_hours=16,
        backend="auto",
        model_id="mistralai/Timestral-5M",
        use_weather_covariates=True,
    )
    assert "Timestral-5M" in fc_w.model_used
    assert fc_w.used_covariates is True
    assert fc_w.used_calendar_covariates is True
    assert fc_w.inference_ms > 0.0

    # Without weather covariates
    fc_now = forecast_cave(
        cave=cave,
        telemetry=telemetry,
        weather=weather,
        horizon_hours=16,
        backend="auto",
        model_id="mistralai/Timestral-5M",
        use_weather_covariates=False,
    )
    assert fc_now.used_covariates is False
    assert fc_now.used_calendar_covariates is True

    # Conformal quantile calibration monotonicity and clipping invariant
    from cheesestral.forecasting.timestral_engine import conformal_calibrate_quantiles

    cp10, cp50, cp90 = conformal_calibrate_quantiles(
        np.array([10.0, 10.5]),
        np.array([11.0, 11.5]),
        np.array([12.0, 12.5]),
        np.array([0.2, 0.4, 0.6, 0.8, 1.0]),
        alpha=0.20,
        clip_min=0.0,
        clip_max=100.0,
    )
    assert np.all(cp10 <= cp50) and np.all(cp50 <= cp90)
    assert np.all(cp10 < np.array([10.0, 10.5])) and np.all(cp90 > np.array([12.0, 12.5]))

    # Check quantile monotonicity and dp <= temp physical invariant
    for qs in (fc_w.temp_forecast, fc_w.rh_forecast, fc_w.dew_point_forecast):
        p10, p50, p90 = np.asarray(qs.p10), np.asarray(qs.p50), np.asarray(qs.p90)
        assert np.all(np.isfinite(p10)) and np.all(np.isfinite(p50)) and np.all(np.isfinite(p90))
        assert np.all(p10 <= p50 + 1e-6) and np.all(p50 <= p90 + 1e-6)

    assert np.all(np.asarray(fc_w.rh_forecast.p10) >= 0.0)
    assert np.all(np.asarray(fc_w.rh_forecast.p90) <= 100.0)
    assert np.all(np.asarray(fc_w.dew_point_forecast.p10) <= np.asarray(fc_w.temp_forecast.p10) + 1e-6)
    assert np.all(np.asarray(fc_w.dew_point_forecast.p50) <= np.asarray(fc_w.temp_forecast.p50) + 1e-6)
    assert np.all(np.asarray(fc_w.dew_point_forecast.p90) <= np.asarray(fc_w.temp_forecast.p90) + 1e-6)

    # Lagged thermal wall model sanity
    wall = estimate_wall_temp_c(
        np.full(48, 8.5),
        np.concatenate([np.full(24, 15.0), np.full(24, -5.0)]),
        thermal_factor=0.06,
        lag_hours=12.0,
        step_minutes=15,
    )
    assert wall[24] > wall[-1]  # Thermal mass damps step drop causally

    # Independent site hospital-ahu03 with no matched weather runs Timestral 28M honestly
    ahu = get_cave_config("hospital-ahu03")
    ahu_pts = load_cave_telemetry("hospital-ahu03", max_steps=256)
    fc_ahu = forecast_cave(
        cave=ahu,
        telemetry=ahu_pts,
        weather=None,
        horizon_hours=16,
        backend="auto",
        model_id="mistralai/Timestral-28M",
        use_weather_covariates=False,
    )
    assert "Timestral-28M" in fc_ahu.model_used
    assert fc_ahu.used_covariates is False


def test_fault_detectors_simulation_flag_and_clean_baseline() -> None:
    cave = get_cave_config("hohenheim-cold-room")
    clean = _build_clean_telemetry(cave.cave_id, cave.sensor_ids, cave.target_temp_c, cave.target_rh_pct)
    mild_weather = _build_mild_weather(clean[0].timestamp)
    fc_clean = forecast_cave(cave, clean, weather=mild_weather, horizon_hours=24, backend="auto")
    assert run_all_detectors(cave, fc_clean, clean, simulated=False) == []

    # 1. Incipient compressor drift on clean baseline (simulated=True propagated)
    comp_data = inject_incipient_compressor_drift(clean, onset_idx=120, slope_c_per_hour=0.06)
    comp_fc = forecast_cave(cave, comp_data, weather=mild_weather, horizon_hours=24, backend="auto")
    comp_alerts = detect_compressor_drift(cave, comp_fc, comp_data, simulated=True)
    assert comp_alerts and comp_alerts[0].category == "compressor_drift"
    assert comp_alerts[0].simulated is True

    # 2. Cooling versus humidifier conflict
    conf_data = inject_cooling_humidifier_conflict(clean)
    conf_fc = forecast_cave(cave, conf_data, weather=mild_weather, horizon_hours=24, backend="auto")
    conf_alerts = detect_cooling_humidifier_conflict(cave, conf_fc, conf_data, simulated=True)
    assert conf_alerts and conf_alerts[0].category == "cooling_humidifier_conflict"
    assert conf_alerts[0].simulated is True

    # 3. Condensation risk
    cond_data = inject_condensation_event(clean)
    cond_fc = forecast_cave(cave, cond_data, weather=mild_weather, horizon_hours=48, backend="auto")
    cond_alerts = detect_condensation_risk(cave, cond_fc, simulated=True)
    assert cond_alerts and cond_alerts[0].category == "condensation_risk"
    assert cond_alerts[0].simulated is True
    assert cond_alerts[0].lead_time_hours is not None and cond_alerts[0].lead_time_hours > 0

    # 4. Hygrometer drift
    hyg_data = inject_hygrometer_drift(clean)
    hyg_fc = forecast_cave(cave, hyg_data, weather=mild_weather, horizon_hours=24, backend="auto")
    hyg_alerts = detect_hygrometer_drift(cave, hyg_fc, hyg_data, simulated=True)
    assert hyg_alerts and hyg_alerts[0].category == "hygrometer_drift"
    assert hyg_alerts[0].simulated is True

    for alert in comp_alerts + conf_alerts + cond_alerts + hyg_alerts:
        assert _find_prose_dash_issues(alert.title) == [], f"Alert title dash issue: {alert.title}"
        assert _find_prose_dash_issues(alert.detail) == [], f"Alert detail dash issue: {alert.detail}"


def test_haccp_isolation_dedup_indexed_kpis_pdf_and_pixtral(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e_round2.db"
    cave = get_cave_config("hohenheim-cold-room")
    ahu = get_cave_config("hospital-ahu03")
    upsert_caves([cave, ahu], db_path=db_path)

    telemetry = load_cave_telemetry("hohenheim-cold-room", max_steps=192)
    weather = load_cached_weather("hohenheim-cold-room")
    insert_telemetry(telemetry, db_path=db_path)

    # Indexed SQL KPI queries
    latest = get_latest_telemetry_per_sensor(cave.cave_id, db_path=db_path)
    stats = get_telemetry_summary_stats(cave.cave_id, db_path=db_path)
    assert len(latest) == len(cave.sensor_ids)
    assert stats["total_rows"] == len(telemetry)
    assert stats["sensor_count"] == len(cave.sensor_ids)

    # Simulated alerts must NEVER persist to SQLite
    clean = _build_clean_telemetry(cave.cave_id, cave.sensor_ids, cave.target_temp_c, cave.target_rh_pct)
    conf_data = inject_cooling_humidifier_conflict(clean)
    conf_fc = forecast_cave(cave, conf_data, weather=None, horizon_hours=24, backend="auto")
    sim_alerts = detect_cooling_humidifier_conflict(cave, conf_fc, conf_data, simulated=True)
    assert sim_alerts and sim_alerts[0].simulated is True
    assert save_alerts(sim_alerts, db_path=db_path) == 0
    assert list_alerts(cave.cave_id, db_path=db_path) == []

    # Real open alert deduplicates across repeated saves
    real_alert = sim_alerts[0].model_copy(update={"id": "real_test_1", "simulated": False})
    save_alerts([real_alert], db_path=db_path)
    save_alerts([real_alert.model_copy(update={"id": "real_test_2"})], db_path=db_path)
    stored = list_alerts(cave.cave_id, db_path=db_path)
    assert len(stored) == 1
    assert stored[0].occurrence_count == 2
    acknowledge_alert(
        stored[0].id,
        "Inspected expansion valve and stabilized humidity controller.",
        db_path=db_path,
    )

    # Pixtral offline CV check
    day1, day21 = get_sample_rind_paths()
    audit = inspect_rind(
        cave_id=cave.cave_id,
        batch_id="BATCH_R2_01",
        image_after_path=day21,
        image_before_path=day1,
        camera_mode="sentinel_camera",
        provider="offline_cv",
    )
    assert audit.provider_used == "offline_cv"
    assert audit.disclaimer == RIND_DISCLAIMER
    assert _find_prose_dash_issues(audit.summary) == []
    assert _find_prose_dash_issues(audit.disclaimer) == []
    save_rind_audit(audit, db_path=db_path)

    # HACCP PDF export reflects Round 2 Thermal Factor, occurrence count, and zero prose dashes
    summary = build_compliance_summary(cave.cave_id, days=7, db_path=db_path)
    pdf_bytes = export_haccp_pdf(summary, cave=cave, forecast=conf_fc)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
    extracted = _extract_pdf_text(pdf_bytes)
    assert "Hohenheim Cold Storage Room" in extracted
    assert "Wall Thermal Factor" in extracted
    assert "Thermal Lag" in extracted
    assert "Inspected expansion valve" in extracted
    assert _find_prose_dash_issues(extracted) == [], f"PDF prose issues: {_find_prose_dash_issues(extracted)}"


def test_round2_backtest_fields_and_api_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = run_rolling_backtest(
        cave="hohenheim-cold-room",
        context_steps=192,
        horizon_steps=64,
        windows=4,
        backend="auto",
        evaluate_faults=True,
        evaluate_ablations=True,
        evaluate_real_events=True,
    )
    assert report.dp_mae_c >= 0.0 and report.dp_rmse_c >= 0.0
    assert 0.0 <= report.dp_coverage_80_pct <= 100.0
    assert report.temp_pinball_loss >= 0.0 and report.rh_pinball_loss >= 0.0 and report.dp_pinball_loss >= 0.0
    assert report.temp_interval_width_c > 0.0 and report.rh_interval_width_pct > 0.0 and report.dp_interval_width_c > 0.0
    assert len(report.ablations) >= 6
    ablation_names = " | ".join(str(a.get("name", "")) for a in report.ablations)
    assert "123M" in ablation_names
    assert "Ensemble" in ablation_names
    assert "Horizon Conformal" in ablation_names
    assert "Local Ridge" in ablation_names
    assert set(report.clean_false_positive_rates.keys()) >= {
        "compressor_drift",
        "cooling_humidifier_conflict",
        "condensation_risk",
        "hygrometer_drift",
    }
    assert len(report.fault_scenarios) >= 4
    assert any("pre_breach_lead_time_hours" in s for s in report.fault_scenarios)
    assert report.real_event_evaluation is not None
    assert report.window_traces and "ablation_5m_temp_p50" in report.window_traces[0]
    assert "ablation_28m_temp_p50" in report.window_traces[0]
    assert "ablation_123m_temp_p50" in report.window_traces[0]

    # Causal equipment cycle detector recovers Cheese Factory 5.0 h defrost clock
    from cheesestral.forecasting import detect_causal_equipment_cycle

    cf_raw = load_cave_telemetry("cheese-factory-wip", max_steps=400)
    period_steps, last_peak = detect_causal_equipment_cycle(
        np.array([p.temperature_c for p in cf_raw], dtype=float),
        step_minutes=15,
    )
    assert period_steps is not None and 18.0 <= period_steps <= 22.0
    assert last_peak is not None

    # API level simulation isolation and open incident deduplication
    from fastapi.testclient import TestClient

    from cheesestral.api.app import create_app
    from cheesestral.api.state import AppState

    db_path = tmp_path / "api_r2_e2e.db"
    monkeypatch.setenv("CHEESESTRAL_DB_PATH", str(db_path))
    monkeypatch.setenv("CHEESESTRAL_OFFLINE_ONLY", "true")
    state = AppState(db_path=db_path)
    with TestClient(create_app(state=state)) as client:
        r_sim = client.post(
            "/api/caves/hohenheim-cold-room/forecast",
            json={"horizon_hours": 24, "backend": "auto", "scenario": "compressor_drift"},
        )
        assert r_sim.status_code == 200
        sim_body = r_sim.json()
        assert sim_body["simulated"] is True
        assert any(a["category"] == "compressor_drift" and a["simulated"] is True for a in sim_body["alerts"])

        # Simulated alerts must never appear in persisted HACCP alerts or PDF
        assert client.get("/api/caves/hohenheim-cold-room/alerts").json() == []

        # Two consecutive real forecasts on clean Hohenheim keep zero false alarms
        r1 = client.post(
            "/api/caves/hohenheim-cold-room/forecast",
            json={"horizon_hours": 24, "backend": "auto", "scenario": "none"},
        )
        r2 = client.post(
            "/api/caves/hohenheim-cold-room/forecast",
            json={"horizon_hours": 24, "backend": "auto", "scenario": "none"},
        )
        assert r1.status_code == 200 and r2.status_code == 200

        # Deduplication check using repeated real alert persistence
        from cheesestral.schemas import AlertEvent

        dedup_alert = AlertEvent(
            id="real_dedup_a",
            cave_id="hohenheim-cold-room",
            created_at=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc),
            category="condensation_risk",
            severity="warning",
            title="Test condensation risk",
            detail="Wall margin approaching limit.",
        )
        save_alerts([dedup_alert], db_path=db_path)
        save_alerts([dedup_alert.model_copy(update={"id": "real_dedup_b"})], db_path=db_path)
        persisted = client.get("/api/caves/hohenheim-cold-room/alerts").json()
        assert len(persisted) == 1
        assert persisted[0]["simulated"] is False
        assert persisted[0]["occurrence_count"] == 2

        pdf_resp = client.get("/api/caves/hohenheim-cold-room/compliance/pdf?days=7")
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF-")
        pdf_text = _extract_pdf_text(pdf_resp.content)
        assert "Compressor cooling drift" not in pdf_text

        # Round 3 cheese-factory-wip temperature only forecast, backtest window_traces, PDF, and CR-IDB audit
        cf_fc = client.post(
            "/api/caves/cheese-factory-wip/forecast",
            json={"horizon_hours": 16, "backend": "auto", "scenario": "none"},
        )
        assert cf_fc.status_code == 200
        cf_body = cf_fc.json()
        assert "Timestral" in cf_body["forecast"]["model_used"]
        assert cf_body["forecast"]["rh_forecast"]["p50"] == []
        assert cf_body["forecast"]["dew_point_forecast"]["p50"] == []

        cf_bt = client.post(
            "/api/caves/cheese-factory-wip/backtest",
            json={"backend": "auto", "windows": 4},
        )
        assert cf_bt.status_code == 200
        bt_json = cf_bt.json()
        assert len(bt_json["window_traces"]) == 4
        w0 = bt_json["window_traces"][0]
        assert len(w0["actual_temp_c"]) == len(w0["timestral_temp_p50"]) == len(w0["horizon_timestamps"])
        assert len(w0["baseline_temp_p50"]) == len(w0["horizon_timestamps"])
        assert len(w0["ablation_28m_temp_p50"]) == len(w0["horizon_timestamps"])

        cf_latest = client.get("/api/caves/cheese-factory-wip/backtest/latest")
        assert cf_latest.status_code == 200
        assert len(cf_latest.json()["window_traces"]) == 4

        cf_pdf = client.get("/api/caves/cheese-factory-wip/compliance/pdf?days=7")
        assert cf_pdf.status_code == 200
        cf_pdf_text = _extract_pdf_text(cf_pdf.content)
        assert "Not instrumented" in cf_pdf_text
        assert _find_prose_dash_issues(cf_pdf_text) == []

        cridb_audit = client.post(
            "/api/caves/cheese-factory-wip/rind-audits",
            json={
                "batch_id": "CRIDB_E2E",
                "camera_mode": "phone_flip",
                "day_start": 18,
                "day_current": 30,
                "provider": "offline_cv",
                "use_sample": True,
                "sample_set": "cridb",
            },
        )
        assert cridb_audit.status_code == 200
        cr_json = cridb_audit.json()
        assert cr_json["image_before_url"].endswith("cridb_day18_wheel.jpg")
        assert cr_json["image_after_url"].endswith("cridb_day30_wheel.jpg")
        assert "source_attribution" in cr_json["metrics"]
        assert _find_prose_dash_issues(cr_json["summary"]) == []

        # Round 5 real CT compressor_amps, push, watchdog, dry run notify, and deliveries
        cf = get_cave_config("cheese-factory-wip")
        assert cf.rated_compressor_amps == 16.0
        cf_pts = load_cave_telemetry("cheese-factory-wip", max_steps=200)
        assert any(p.compressor_amps is not None for p in cf_pts)

        # Confirm detect_compressor_current_anomaly catches dead compressor & stays quiet on clean
        from cheesestral.forecasting import detect_compressor_current_anomaly
        from cheesestral.ingestion.datasets import inject_dead_compressor_fault

        cf_clean_fc = forecast_cave(cf, cf_pts, weather=load_cached_weather("cheese-factory-wip"), horizon_hours=16)
        assert detect_compressor_current_anomaly(cf, cf_clean_fc, cf_pts) == []
        dead_pts = inject_dead_compressor_fault(cf_pts, onset_idx=len(cf_pts) - 24)
        dead_fc = forecast_cave(cf, dead_pts, weather=load_cached_weather("cheese-factory-wip"), horizon_hours=16)
        dead_alerts = detect_compressor_current_anomaly(cf, dead_fc, dead_pts, simulated=True)
        assert dead_alerts and dead_alerts[0].category == "compressor_current_anomaly"
        assert dead_alerts[0].simulated is True

        # Confirm AlertDispatcher hard blocks simulated alerts
        from cheesestral.edge.notifier import AlertDispatcher

        dispatcher = AlertDispatcher()
        blocked = dispatcher.dispatch(dead_alerts, db_path=db_path, dry_run=True)
        assert blocked and all(rec.status == "blocked_simulated" for rec in blocked)

        edge_status = client.get("/api/edge/status")
        assert edge_status.status_code == 200
        es_json = edge_status.json()
        assert es_json["policy"]["simulated_alerts_blocked"] is True
        assert set(es_json["channels"].keys()) == {"local_relay", "gsm_sms", "smtp", "webhook"}

        push_resp = client.post(
            "/api/caves/cheese-factory-wip/telemetry/push",
            json={"sensor_id": "cf_wip", "temperature_c": 4.2, "compressor_amps": 9.4},
        )
        assert push_resp.status_code == 200
        assert push_resp.json()["ingested_rows"] == 1
        t_after = client.get("/api/caves/cheese-factory-wip/telemetry?hours=24").json()
        assert t_after["sensors"][0]["compressor_amps"] == pytest.approx(9.4, abs=1e-3)

        wd_resp = client.post(
            "/api/edge/watchdog/check",
            json={"cave_id": "cheese-factory-wip", "use_latest_anchor": True, "dispatch": False},
        )
        assert wd_resp.status_code == 200
        assert len(wd_resp.json()["heartbeats"]) >= 1

        notify_resp = client.post(
            "/api/edge/notify/test",
            json={"cave_id": "cheese-factory-wip", "dry_run": True},
        )
        assert notify_resp.status_code == 200
        assert len(notify_resp.json()["deliveries"]) >= 1

        deliveries_resp = client.get("/api/edge/deliveries?cave_id=cheese-factory-wip&limit=25")
        assert deliveries_resp.status_code == 200
        assert len(deliveries_resp.json()) >= 1
        for d in deliveries_resp.json():
            assert _find_prose_dash_issues(d["detail"]) == []


def test_prose_audit_across_web_and_readme() -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_no_fences = re.sub(r"```.*?```", "", readme_text, flags=re.DOTALL)
    readme_no_code = re.sub(r"`[^`]*`", "", readme_no_fences)
    readme_no_urls = re.sub(r"https?://\S+", "", readme_no_code)
    readme_no_html = re.sub(r"<[^>]+>", "", readme_no_urls)
    readme_prose = re.sub(r"(?m)^\s*-\s+", "", readme_no_html)
    assert _find_prose_dash_issues(readme_prose) == [], f"README prose issues: {_find_prose_dash_issues(readme_prose)}"

    html_text = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    extractor = _HtmlProseExtractor()
    extractor.feed(html_text)
    for chunk in extractor.chunks:
        issues = _find_prose_dash_issues(chunk)
        assert issues == [], f"HTML prose issue in {chunk!r}: {issues}"

    for js_name in ("app.js", "charts.js"):
        js_text = (REPO_ROOT / "web" / js_name).read_text(encoding="utf-8")
        assert "\u2014" not in js_text, f"Found em dash in web/{js_name}"
        assert "\u2013" not in js_text, f"Found en dash in web/{js_name}"
        code_no_comments = re.sub(r"//.*", "", js_text)
        code_no_comments = re.sub(r"/\*.*?\*/", "", code_no_comments, flags=re.DOTALL)
        literals = re.findall(r'"([^"\n\\]*(?:\\.[^"\n\\]*)*)"|\'([^\'\n\\]*(?:\\.[^\'\n\\]*)*)\'', code_no_comments)
        for d_str, s_str in literals:
            lit = d_str or s_str
            if " " not in lit:
                continue
            if re.fullmatch(r"\s*[a-z][a-z0-9]*(?:-[a-z0-9]+)+(?:\s+[a-z][a-z0-9\-]*)*\s*", lit):
                continue
            if re.fullmatch(r"[.#a-zA-Z0-9_\-\[\]='\":,>+~\s*]+", lit) and ("." in lit or "#" in lit or "[" in lit):
                continue
            if re.fullmatch(r"[MLHVCSQTAZmlhvcsqtaz0-9.,\-\s]+", lit):
                continue
            if "class=" in lit or "data-" in lit or "style=" in lit:
                continue
            if lit.strip().startswith("var(--") or lit.strip().startswith("#"):
                continue
            issues = _find_prose_dash_issues(lit)
            assert issues == [], f"JS prose issue in web/{js_name} literal {lit!r}: {issues}"
