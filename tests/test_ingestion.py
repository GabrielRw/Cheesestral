"""Tests for unscaled Zenodo datasets, real event windows, incipient overlays, weather, and caches."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from cheesestral.config import (
    CHEESE_FACTORY_DIR,
    DEFAULT_CAVE_MAP,
    DEFAULT_TIMESTRAL_MODEL_ID,
    FALLBACK_TIMESTRAL_MODEL_ID,
    LARGE_TIMESTRAL_MODEL_ID,
    LIGHTWEIGHT_TIMESTRAL_MODEL_ID,
    SAMPLE_DATA_DIR,
    SAMPLE_RIND_PHOTOS_DIR,
    WEATHER_CACHE_DIR,
    ZENODO_DIR,
    ZENODO_HVAC_DIR,
)
from cheesestral.ingestion.datasets import (
    inject_compressor_drift,
    inject_condensation_event,
    inject_cooling_humidifier_conflict,
    inject_dead_compressor_fault,
    inject_hygrometer_drift,
    inject_incipient_compressor_drift,
    inject_incipient_condensation,
    inject_incipient_conflict,
    inject_incipient_ct_compressor_fault,
    inject_incipient_hygrometer_drift,
    load_cheese_factory_telemetry,
    load_cheese_factory_weather,
    load_experiment_actions,
    load_real_event_windows,
    load_zenodo_cave_telemetry,
)
from cheesestral.ingestion.sensors import parse_sensor_export, parse_sensor_file
from cheesestral.ingestion.weather import (
    align_weather_to_timestamps,
    fetch_historical_weather,
    load_cached_weather,
)


def test_hohenheim_raw_unscaled_matches_overview_and_no_fake_actuators() -> None:
    points = load_zenodo_cave_telemetry("hohenheim-cold-room", zenodo_dir=ZENODO_DIR, resample_minutes=15)
    assert len(points) > 3000
    assert {p.sensor_id for p in points} == {"dht22_4", "dht22_6", "dht22_7", "dht22_8"}
    assert all(p.compressor_on is None for p in points)
    assert all(p.humidifier_on is None for p in points)
    assert all(p.dew_point_c is not None for p in points[:20])
    # Real door zone precursor mean temperature from SENSOR01 and SENSOR02.
    assert all(p.aux_temp_c is not None for p in points)
    assert all(p.aux_power is None for p in points)
    assert all(p.compressor_amps is None for p in points)

    # Verify zero amplitude damping by comparing SENSOR06 raw mean against overview.csv.
    ov = pd.read_csv(ZENODO_DIR / "overview.csv", sep=";").set_index("Sensor")
    overview_mean_t = float(ov.loc["Temperature mean", "SENSOR06"])
    s6_temps = [p.temperature_c for p in points if p.sensor_id == "dht22_6"]
    assert abs((sum(s6_temps) / len(s6_temps)) - overview_mean_t) < 0.25
    assert max(s6_temps) > 18.0
    assert min(s6_temps) < 6.0


def test_hospital_ahu03_independent_dataset_and_real_valve_channel() -> None:
    cave = DEFAULT_CAVE_MAP["hospital-ahu03"]
    assert cave.has_matched_weather is False
    assert cave.latitude is None and cave.longitude is None

    points = load_zenodo_cave_telemetry("hospital-ahu03", hvac_dir=ZENODO_HVAC_DIR, resample_minutes=15)
    assert len(points) > 2000
    assert {p.sensor_id for p in points} == {"ahu03_fresh", "ahu03_supply"}
    # Real Cold_Valve2 duty is present while humidifier_on stays honestly None.
    assert all(p.compressor_on is not None and 0.0 <= p.compressor_on <= 1.0 for p in points)
    assert all(p.humidifier_on is None for p in points)
    assert all(p.aux_temp_c is not None for p in points)
    assert all(p.aux_power is not None and 0.0 <= p.aux_power <= 1.0 for p in points)
    assert all(p.compressor_amps is None for p in points)
    assert any(p.aux_power > 0.0 for p in points)
    ahu_csv = pd.read_csv(ZENODO_HVAC_DIR / "ahu03_binned_240.csv")
    assert "frost_temp" in ahu_csv.columns
    assert "fresh_damper" in ahu_csv.columns
    assert LARGE_TIMESTRAL_MODEL_ID == "mistralai/Timestral-123M"

    hohenheim_cfg = DEFAULT_CAVE_MAP["hohenheim-cold-room"]
    assert hohenheim_cfg.dataset_source != cave.dataset_source
    assert not (set(hohenheim_cfg.sensor_ids) & set(cave.sensor_ids))
    assert hohenheim_cfg.latitude == 48.7124 and hohenheim_cfg.longitude == 9.2116


def test_real_event_windows_both_sites() -> None:
    actions = load_experiment_actions(ZENODO_DIR)
    assert len(actions) > 5

    hohenheim_events = load_real_event_windows("hohenheim-cold-room", min_door_minutes=20.0, zenodo_dir=ZENODO_DIR)
    assert len(hohenheim_events) >= 15
    door_events = [e for e in hohenheim_events if e.event_type == "door_opened_sustained"]
    assert all(e.duration_minutes >= 20.0 for e in door_events)

    ahu_events = load_real_event_windows("hospital-ahu03", hvac_dir=ZENODO_HVAC_DIR)
    assert {e.event_type for e in ahu_events} == {"damper_fault", "valve_fault"}


def test_fault_overlays_and_incipient_ramps() -> None:
    base = load_zenodo_cave_telemetry("hohenheim-cold-room", zenodo_dir=ZENODO_DIR, max_steps=160)

    drift = inject_compressor_drift(base, drift_total_c=2.5, window_fraction=0.35)
    conflict = inject_cooling_humidifier_conflict(base, temp_amp_c=1.0, rh_amp_pct=8.0, window_fraction=0.30)
    cond = inject_condensation_event(base, rh_target_pct=98.0, temp_bump_c=1.0, window_fraction=0.25)
    hygro = inject_hygrometer_drift(base, sensor_id="dht22_8", rh_drift_pct=-15.0, window_fraction=0.35)

    assert len(drift) == len(base)
    assert drift[-1].temperature_c > base[-1].temperature_c + 1.5
    assert max(abs(a.humidity_rh - b.humidity_rh) for a, b in zip(conflict, base)) > 5.0
    assert cond[-1].humidity_rh > base[-1].humidity_rh
    assert [p for p in hygro if p.sensor_id == "dht22_8"][-1].humidity_rh < [p for p in base if p.sensor_id == "dht22_8"][-1].humidity_rh - 10.0

    # Incipient ramps stay identical before onset_idx and grow smoothly after.
    inc_drift = inject_incipient_compressor_drift(base, onset_idx=80, slope_c_per_hour=0.06, step_minutes=15)
    inc_conflict = inject_incipient_conflict(base, onset_idx=80, step_minutes=15)
    inc_cond = inject_incipient_condensation(base, onset_idx=80, step_minutes=15)
    inc_hygro = inject_incipient_hygrometer_drift(base, onset_idx=80, sensor_id="dht22_8", step_minutes=15)

    assert inc_drift[0].temperature_c == base[0].temperature_c
    assert inc_drift[-1].temperature_c > base[-1].temperature_c + 0.8
    assert max(abs(a.humidity_rh - b.humidity_rh) for a, b in zip(inc_conflict, base)) > 3.0
    assert inc_cond[-1].humidity_rh > base[-1].humidity_rh + 4.0
    assert [p for p in inc_hygro if p.sensor_id == "dht22_8"][-1].humidity_rh < [p for p in base if p.sensor_id == "dht22_8"][-1].humidity_rh - 5.0


def test_stuttgart_weather_cache_and_missing_coords_guard() -> None:
    weather = load_cached_weather("hohenheim-cold-room", cache_dir=WEATHER_CACHE_DIR)
    assert len(weather) >= 240
    assert weather[0].source == "historical_forecast"
    assert load_cached_weather("hospital-ahu03", cache_dir=WEATHER_CACHE_DIR) == []

    with pytest.raises(ValueError, match="no verified geographic coordinates"):
        fetch_historical_weather("hospital-ahu03", "2024-09-01", "2024-09-02")

    target_ts = [
        datetime(2024, 9, 5, 12, 0, tzinfo=timezone.utc),
        datetime(2024, 9, 5, 12, 15, tzinfo=timezone.utc),
        datetime(2024, 9, 5, 12, 30, tzinfo=timezone.utc),
    ]
    aligned = align_weather_to_timestamps(weather, target_ts)
    assert len(aligned) == 3
    assert aligned[0].timestamp == target_ts[0]
    assert aligned[1].shortwave_radiation >= 0.0


def test_sensor_parsers_govee_inkbird_zenodo_generic_json() -> None:
    govee = parse_sensor_file(SAMPLE_DATA_DIR / "govee_sample.csv", cave_id="hohenheim-cold-room", fmt="auto")
    assert len(govee) == 12
    assert 11.0 <= govee[0].temperature_c <= 12.0

    inkbird = parse_sensor_file(SAMPLE_DATA_DIR / "inkbird_sample.csv", cave_id="hospital-ahu03", fmt="auto")
    assert len(inkbird) == 12
    assert 91.0 <= inkbird[0].humidity_rh <= 93.0

    zenodo_csv = "Date;Time;Temperature;Humidity\n02.09.2024;09:35:25;10.5;88.2\n02.09.2024;09:35:30;nan;88.2\n"
    z_points = parse_sensor_export(zenodo_csv, cave_id="hohenheim-cold-room", fmt="auto", sensor_id="z1")
    assert len(z_points) == 1
    assert z_points[0].temperature_c == 10.5

    generic_csv = "timestamp,temp_c,rh,sensor_id\n2024-09-10T10:00:00Z,11.7,89.1,probe_a\n"
    gen_points = parse_sensor_export(generic_csv, cave_id="hohenheim-cold-room", fmt="auto")
    assert len(gen_points) == 1
    assert gen_points[0].sensor_id == "probe_a"

    json_export = '[{"timestamp":"2024-09-10T10:00:00Z","temperature_c":12.1,"humidity_rh":91.5,"sensor_id":"j1"}]'
    j_points = parse_sensor_export(json_export, cave_id="hospital-ahu03", fmt="auto")
    assert len(j_points) == 1
    assert j_points[0].sensor_id == "j1"


def test_timestral_28m_offline_cache_loads() -> None:
    from timestral import TimestralForecaster

    fc = TimestralForecaster.from_pretrained("mistralai/Timestral-28M", device="cpu", local_files_only=True)
    assert fc.supports_covariates is True
    assert fc.supports_known_covariates is True


def test_cheese_factory_wip_real_telemetry_ambient_and_cridb_images() -> None:
    from PIL import Image

    cave = DEFAULT_CAVE_MAP["cheese-factory-wip"]
    assert cave.has_humidity is False
    assert cave.has_matched_weather is True
    assert cave.latitude is None and cave.longitude is None

    pts = load_cheese_factory_telemetry(cheese_factory_dir=CHEESE_FACTORY_DIR, room="wip", resample_minutes=15)
    assert len(pts) == 2368
    assert {p.sensor_id for p in pts} == {"cf_wip"}
    assert all(p.humidity_rh is None for p in pts)
    assert all(p.dew_point_c is None for p in pts)
    assert all(p.humidifier_on is None for p in pts)
    assert all(p.compressor_on is not None and 0.0 <= p.compressor_on <= 1.0 for p in pts)
    assert all(p.compressor_amps is not None and p.compressor_amps >= 0.0 for p in pts)
    assert cave.rated_compressor_amps == 16.0
    assert cave.stale_sensor_minutes == 15
    assert all(p.aux_temp_c is not None for p in pts)
    assert all(p.aux_power is not None and 0.0 <= p.aux_power <= 1.0 for p in pts)
    assert DEFAULT_TIMESTRAL_MODEL_ID == "mistralai/Timestral-28M"
    assert LIGHTWEIGHT_TIMESTRAL_MODEL_ID == "mistralai/Timestral-5M"
    assert FALLBACK_TIMESTRAL_MODEL_ID == "mistralai/Timestral-5M"

    # Verify incipient CT compressor fault and breaker trip fault overlays.
    ct_fault = inject_incipient_ct_compressor_fault(pts[-160:], onset_idx=80, step_minutes=15)
    assert ct_fault[0].compressor_amps == pts[-160].compressor_amps
    assert ct_fault[96].compressor_amps > pts[-160 + 96].compressor_amps + 1.5
    assert ct_fault[96].temperature_c == pts[-160 + 96].temperature_c
    assert ct_fault[-1].temperature_c > pts[-1].temperature_c + 1.0

    dead = inject_dead_compressor_fault(pts[-160:], onset_idx=80, step_minutes=15)
    assert dead[80].compressor_amps == 0.0
    assert dead[80].compressor_on == 0.0
    assert dead[-1].temperature_c > pts[-1].temperature_c + 5.0
    temps = [p.temperature_c for p in pts]
    assert min(temps) < 1.0 and max(temps) > 12.0

    # Real measured exterior ambient Ext_temp without fabricated RH or solar radiation.
    weather = load_cheese_factory_weather(cheese_factory_dir=CHEESE_FACTORY_DIR, resample_minutes=15)
    assert len(weather) == len(pts)
    assert all(w.source == "archive" for w in weather)
    assert all(w.relative_humidity_2m is None for w in weather)
    assert all(w.shortwave_radiation is None for w in weather)
    assert load_cached_weather("cheese-factory-wip")[0].temperature_2m == weather[0].temperature_2m

    # Real defrost or thermal spike windows detected directly from measured WIP temperature.
    events = load_real_event_windows("cheese-factory-wip")
    assert len(events) >= 1
    assert all(e.event_type == "defrost_or_thermal_spike" for e in events)

    # Real CR-IDB Nikon D750 Day 18 and Day 30 cheese wheel photographs present and valid.
    for name in ("cridb_day18_wheel.jpg", "cridb_day30_wheel.jpg"):
        photo_path = SAMPLE_RIND_PHOTOS_DIR / name
        assert photo_path.exists() and photo_path.stat().st_size > 100_000
        with Image.open(photo_path) as im:
            assert im.size == (1800, 1800)
            assert im.mode == "RGB"


def test_xlsx_zip_bomb_and_xml_dtd_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Oversized decompressed XLSX XML entries and DTD/entity declarations are rejected."""
    import io
    import zipfile
    from cheesestral.ingestion import sensors

    monkeypatch.setattr(sensors, "MAX_XLSX_XML_ENTRY_BYTES", 4096)

    bomb_buf = io.BytesIO()
    big_xml = (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        + ("<row><c r=\"A1\"><v>1</v></c></row>" * 700)
        + "</sheetData></worksheet>"
    ).encode("utf-8")
    assert len(big_xml) > 4096
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", big_xml)
    with pytest.raises(ValueError, match="uncompressed size"):
        parse_sensor_export(bomb_buf.getvalue(), cave_id="hohenheim-cold-room", fmt="xlsx")

    dtd_buf = io.BytesIO()
    dtd_xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY xxe "x">]>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData/></worksheet>'
    ).encode("utf-8")
    with zipfile.ZipFile(dtd_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", dtd_xml)
    with pytest.raises(ValueError, match="DTD or entity"):
        parse_sensor_export(dtd_buf.getvalue(), cave_id="hohenheim-cold-room", fmt="xlsx")

