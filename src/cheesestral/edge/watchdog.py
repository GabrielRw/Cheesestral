"""Probe freshness and gateway connectivity watchdog for edge sites."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from cheesestral.compliance.haccp import get_latest_telemetry_per_sensor, resolve_open_alerts
from cheesestral.config import get_settings
from cheesestral.schemas import AlertEvent, CaveConfig, ProbeHeartbeat


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evaluate_site_heartbeats(
    cave: CaveConfig,
    reference_time: datetime | None = None,
    stale_minutes: int | None = None,
    gateway_offline_minutes: int | None = None,
    db_path: Path | str | None = None,
) -> tuple[list[ProbeHeartbeat], list[AlertEvent]]:
    """Evaluate sensor freshness and emit or auto resolve offline alerts."""
    settings = get_settings()
    now = _as_utc(reference_time or datetime.now(timezone.utc))
    stale_thresh = int(
        stale_minutes
        if stale_minutes is not None
        else getattr(cave, "stale_sensor_minutes", settings.stale_sensor_minutes)
    )
    gw_thresh = int(
        gateway_offline_minutes
        if gateway_offline_minutes is not None
        else max(stale_thresh * 2, settings.gateway_offline_minutes)
    )

    latest_points = get_latest_telemetry_per_sensor(cave.cave_id, db_path=db_path)
    latest_by_sensor = {pt.sensor_id: pt for pt in latest_points}
    all_sensor_ids = sorted(set(cave.sensor_ids) | set(latest_by_sensor.keys()))

    heartbeats: list[ProbeHeartbeat] = []
    stale_heartbeats: list[ProbeHeartbeat] = []
    online_sensors: list[str] = []

    for sensor_id in all_sensor_ids:
        pt = latest_by_sensor.get(sensor_id)
        if pt is None:
            hb = ProbeHeartbeat(
                cave_id=cave.cave_id,
                sensor_id=sensor_id,
                last_seen_at=None,
                age_minutes=None,
                status="offline",
            )
            heartbeats.append(hb)
            stale_heartbeats.append(hb)
            continue

        last_seen = _as_utc(pt.timestamp)
        age_min = round(max(0.0, (now - last_seen).total_seconds() / 60.0), 2)
        if age_min <= stale_thresh:
            status = "online"
            online_sensors.append(sensor_id)
        elif age_min <= gw_thresh:
            status = "stale"
        else:
            status = "offline"

        hb = ProbeHeartbeat(
            cave_id=cave.cave_id,
            sensor_id=sensor_id,
            last_seen_at=last_seen,
            age_minutes=age_min,
            status=status,
        )
        heartbeats.append(hb)
        if status != "online":
            stale_heartbeats.append(hb)

    alerts: list[AlertEvent] = []
    all_offline = (not heartbeats) or all(hb.status == "offline" for hb in heartbeats)

    if all_offline:
        ages = [hb.age_minutes for hb in heartbeats if hb.age_minutes is not None]
        max_age = max(ages) if ages else None
        if max_age is not None:
            detail = (
                f"No probe telemetry arrived for {cave.name} within {gw_thresh} minutes. "
                f"Oldest reading age is {max_age:.1f} minutes. Check gateway power and local network."
            )
        else:
            detail = (
                f"No telemetry readings have ever been recorded for {cave.name}. "
                "Verify collector daemon and sensor wiring."
            )
        alerts.append(
            AlertEvent(
                id=f"gw_off_{uuid.uuid4().hex[:10]}",
                cave_id=cave.cave_id,
                created_at=now,
                category="gateway_offline",
                severity="critical",
                title="Gateway offline detected",
                detail=detail,
                sensor_id=None,
                lead_time_hours=None,
                metric_value=max_age,
                simulated=False,
                last_seen_at=now,
            )
        )
        return heartbeats, alerts

    # Gateway is reachable so auto resolve any open gateway offline incident
    resolve_open_alerts(
        cave_id=cave.cave_id,
        category="gateway_offline",
        resolution_note="Gateway telemetry resumed within freshness window.",
        resolved_at=now,
        db_path=db_path,
    )

    for sensor_id in online_sensors:
        resolve_open_alerts(
            cave_id=cave.cave_id,
            category="sensor_offline",
            sensor_id=sensor_id,
            resolution_note=f"Probe {sensor_id} resumed reporting fresh readings.",
            resolved_at=now,
            db_path=db_path,
        )

    for hb in stale_heartbeats:
        severity = "critical" if hb.status == "offline" else "warning"
        if hb.age_minutes is not None:
            detail = (
                f"Probe {hb.sensor_id} in {cave.name} has not reported for {hb.age_minutes:.1f} minutes "
                f"(threshold {stale_thresh} minutes). Check probe battery, cable, or radio link."
            )
        else:
            detail = (
                f"Probe {hb.sensor_id} in {cave.name} has reported zero readings. "
                "Verify sensor registration and wiring."
            )
        alerts.append(
            AlertEvent(
                id=f"probe_off_{uuid.uuid4().hex[:10]}",
                cave_id=cave.cave_id,
                created_at=now,
                category="sensor_offline",
                severity=severity,
                title=f"Sensor {hb.sensor_id} {hb.status}",
                detail=detail,
                sensor_id=hb.sensor_id,
                lead_time_hours=None,
                metric_value=hb.age_minutes,
                simulated=False,
                last_seen_at=now,
            )
        )

    return heartbeats, alerts
