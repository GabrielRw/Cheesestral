"""SQLite backed HACCP and FSMA compliance store for Cheesestral."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from cheesestral.schemas import (
    AlertEvent,
    CaveConfig,
    ComplianceSummary,
    LabeledEventWindow,
    NotificationDeliveryRecord,
    RindAuditRecord,
    TelemetryPoint,
    WeatherCovariatePoint,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FALLBACK_DB_PATH = REPO_ROOT / "data" / "cheesestral.db"

_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[str] = set()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS caves (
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
    wall_thermal_factor REAL NOT NULL DEFAULT 0.06,
    wall_thermal_lag_hours REAL NOT NULL DEFAULT 12.0,
    dataset_source TEXT NOT NULL DEFAULT 'zenodo_15130001_cold_storage',
    has_matched_weather INTEGER NOT NULL DEFAULT 1,
    has_humidity INTEGER NOT NULL DEFAULT 1,
    rated_compressor_amps REAL,
    stale_sensor_minutes INTEGER NOT NULL DEFAULT 15,
    sensor_ids_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry (
    cave_id TEXT NOT NULL,
    sensor_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    temperature_c REAL NOT NULL,
    humidity_rh REAL,
    co2_ppm REAL,
    compressor_on REAL,
    humidifier_on REAL,
    dew_point_c REAL,
    aux_temp_c REAL,
    aux_power REAL,
    compressor_amps REAL,
    PRIMARY KEY (cave_id, sensor_id, timestamp)
);

CREATE INDEX IF NOT EXISTS idx_telemetry_cave_time
    ON telemetry (cave_id, timestamp);

CREATE TABLE IF NOT EXISTS weather_covariates (
    timestamp TEXT NOT NULL,
    latitude REAL NOT NULL DEFAULT 0.0,
    longitude REAL NOT NULL DEFAULT 0.0,
    temperature_2m REAL NOT NULL,
    relative_humidity_2m REAL,
    shortwave_radiation REAL,
    source TEXT NOT NULL,
    PRIMARY KEY (timestamp, latitude, longitude)
);

CREATE INDEX IF NOT EXISTS idx_weather_time
    ON weather_covariates (timestamp);

CREATE TABLE IF NOT EXISTS alerts (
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
    resolved_at TEXT,
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    last_seen_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_cave_created
    ON alerts (cave_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_alerts_open_dedup
    ON alerts (cave_id, category, sensor_id, acknowledged);

CREATE TABLE IF NOT EXISTS corrective_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    action TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_corrective_actions_alert
    ON corrective_actions (alert_id, created_at DESC);

CREATE TABLE IF NOT EXISTS rind_audits (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    cave_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    camera_mode TEXT NOT NULL,
    provider_used TEXT NOT NULL,
    day_start INTEGER NOT NULL,
    day_current INTEGER NOT NULL,
    image_before_path TEXT,
    image_after_path TEXT NOT NULL,
    summary TEXT NOT NULL,
    surface_change_score REAL NOT NULL,
    findings_json TEXT NOT NULL,
    disclaimer TEXT NOT NULL,
    metrics_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rind_audits_cave_created
    ON rind_audits (cave_id, created_at DESC);

CREATE TABLE IF NOT EXISTS notification_deliveries (
    id TEXT PRIMARY KEY,
    alert_id TEXT NOT NULL,
    cave_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    recipient TEXT NOT NULL,
    status TEXT NOT NULL,
    escalated INTEGER NOT NULL DEFAULT 0,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notification_deliveries_lookup
    ON notification_deliveries (alert_id, channel, created_at DESC);

CREATE TABLE IF NOT EXISTS event_labels (
    id TEXT PRIMARY KEY,
    cave_id TEXT NOT NULL,
    label TEXT NOT NULL,
    start_ts TEXT NOT NULL,
    end_ts TEXT NOT NULL,
    notes TEXT,
    source TEXT NOT NULL DEFAULT 'operator',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_event_labels_cave_time
    ON event_labels (cave_id, start_ts DESC);
"""

_CAVE_MIGRATIONS: list[tuple[str, str]] = [
    ("wall_thermal_factor", "REAL NOT NULL DEFAULT 0.06"),
    ("wall_thermal_lag_hours", "REAL NOT NULL DEFAULT 12.0"),
    ("dataset_source", "TEXT NOT NULL DEFAULT 'zenodo_15130001_cold_storage'"),
    ("has_matched_weather", "INTEGER NOT NULL DEFAULT 1"),
    ("has_humidity", "INTEGER NOT NULL DEFAULT 1"),
    ("rated_compressor_amps", "REAL"),
    ("stale_sensor_minutes", "INTEGER NOT NULL DEFAULT 15"),
]

_ALERT_MIGRATIONS: list[tuple[str, str]] = [
    ("occurrence_count", "INTEGER NOT NULL DEFAULT 1"),
    ("last_seen_at", "TEXT"),
]

_TELEMETRY_MIGRATIONS: list[tuple[str, str]] = [
    ("aux_temp_c", "REAL"),
    ("aux_power", "REAL"),
    ("compressor_amps", "REAL"),
]


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the SQLite database file path from explicit input or config."""
    if db_path is not None:
        return Path(db_path)
    try:
        from cheesestral import config  # type: ignore[attr-defined]

        get_settings = getattr(config, "get_settings", None)
        if callable(get_settings):
            settings = get_settings()
            value = getattr(settings, "db_path", None)
            if value is not None:
                return Path(value)
        for attr in ("DEFAULT_DB_PATH", "DB_PATH", "SQLITE_DB_PATH"):
            value = getattr(config, attr, None)
            if value is not None:
                return Path(value)
    except Exception:
        pass
    return FALLBACK_DB_PATH


def _db_cache_key(path: Path) -> str:
    return str(path.resolve())


def _to_iso(dt: datetime) -> str:
    """Normalize a datetime to fixed width sortable UTC ISO 8601 text."""
    if dt.tzinfo is None:
        dt_utc = dt.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _from_iso(value: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a UTC aware datetime."""
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    resolved = _resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def _session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _apply_column_migrations(
    conn: sqlite3.Connection,
    table_name: str,
    migrations: Sequence[tuple[str, str]],
) -> None:
    """Safely add missing columns to an existing SQLite table."""
    existing_cols = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    for col_name, col_def in migrations:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")


def _ensure_nullable_cave_coords(conn: sqlite3.Connection) -> None:
    """Recreate caves table only if legacy schema enforced NOT NULL on latitude or longitude."""
    info = {row["name"]: row for row in conn.execute("PRAGMA table_info(caves)").fetchall()}
    lat_nn = int(info["latitude"]["notnull"]) if "latitude" in info else 0
    lon_nn = int(info["longitude"]["notnull"]) if "longitude" in info else 0
    if not (lat_nn or lon_nn):
        return
    conn.executescript(
        """
        CREATE TABLE caves_new (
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
            wall_thermal_factor REAL NOT NULL DEFAULT 0.06,
            wall_thermal_lag_hours REAL NOT NULL DEFAULT 12.0,
            dataset_source TEXT NOT NULL DEFAULT 'zenodo_15130001_cold_storage',
            has_matched_weather INTEGER NOT NULL DEFAULT 1,
            has_humidity INTEGER NOT NULL DEFAULT 1,
            rated_compressor_amps REAL,
            stale_sensor_minutes INTEGER NOT NULL DEFAULT 15,
            sensor_ids_json TEXT NOT NULL
        );
        INSERT INTO caves_new (
            cave_id, name, cheese_style, target_temp_c, temp_tolerance_c,
            target_rh_pct, rh_tolerance_pct, latitude, longitude,
            wall_u_factor, wall_thermal_factor, wall_thermal_lag_hours,
            dataset_source, has_matched_weather, has_humidity,
            rated_compressor_amps, stale_sensor_minutes, sensor_ids_json
        )
        SELECT
            cave_id, name, cheese_style, target_temp_c, temp_tolerance_c,
            target_rh_pct, rh_tolerance_pct, latitude, longitude,
            wall_u_factor, wall_thermal_factor, wall_thermal_lag_hours,
            dataset_source, has_matched_weather, has_humidity,
            rated_compressor_amps, stale_sensor_minutes, sensor_ids_json
        FROM caves;
        DROP TABLE caves;
        ALTER TABLE caves_new RENAME TO caves;
        """
    )


def _ensure_nullable_telemetry_rh(conn: sqlite3.Connection) -> None:
    """Recreate telemetry table only if legacy schema enforced NOT NULL on humidity_rh."""
    info = {row["name"]: row for row in conn.execute("PRAGMA table_info(telemetry)").fetchall()}
    if "humidity_rh" not in info or int(info["humidity_rh"]["notnull"]) == 0:
        return
    has_aux_temp = "aux_temp_c" in info
    has_aux_power = "aux_power" in info
    has_comp_amps = "compressor_amps" in info
    aux_temp_expr = "aux_temp_c" if has_aux_temp else "NULL"
    aux_power_expr = "aux_power" if has_aux_power else "NULL"
    comp_amps_expr = "compressor_amps" if has_comp_amps else "NULL"
    conn.executescript(
        f"""
        CREATE TABLE telemetry_new (
            cave_id TEXT NOT NULL,
            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_rh REAL,
            co2_ppm REAL,
            compressor_on REAL,
            humidifier_on REAL,
            dew_point_c REAL,
            aux_temp_c REAL,
            aux_power REAL,
            compressor_amps REAL,
            PRIMARY KEY (cave_id, sensor_id, timestamp)
        );
        INSERT INTO telemetry_new (
            cave_id, sensor_id, timestamp, temperature_c, humidity_rh,
            co2_ppm, compressor_on, humidifier_on, dew_point_c,
            aux_temp_c, aux_power, compressor_amps
        )
        SELECT
            cave_id, sensor_id, timestamp, temperature_c, humidity_rh,
            co2_ppm, compressor_on, humidifier_on, dew_point_c,
            {aux_temp_expr}, {aux_power_expr}, {comp_amps_expr}
        FROM telemetry;
        DROP TABLE telemetry;
        ALTER TABLE telemetry_new RENAME TO telemetry;
        CREATE INDEX IF NOT EXISTS idx_telemetry_cave_time
            ON telemetry (cave_id, timestamp);
        """
    )


def _ensure_nullable_weather_cols(conn: sqlite3.Connection) -> None:
    """Recreate weather_covariates table only if legacy schema enforced NOT NULL on RH or radiation."""
    info = {row["name"]: row for row in conn.execute("PRAGMA table_info(weather_covariates)").fetchall()}
    rh_nn = int(info["relative_humidity_2m"]["notnull"]) if "relative_humidity_2m" in info else 0
    rad_nn = int(info["shortwave_radiation"]["notnull"]) if "shortwave_radiation" in info else 0
    if not (rh_nn or rad_nn):
        return
    conn.executescript(
        """
        CREATE TABLE weather_covariates_new (
            timestamp TEXT NOT NULL,
            latitude REAL NOT NULL DEFAULT 0.0,
            longitude REAL NOT NULL DEFAULT 0.0,
            temperature_2m REAL NOT NULL,
            relative_humidity_2m REAL,
            shortwave_radiation REAL,
            source TEXT NOT NULL,
            PRIMARY KEY (timestamp, latitude, longitude)
        );
        INSERT INTO weather_covariates_new (
            timestamp, latitude, longitude, temperature_2m,
            relative_humidity_2m, shortwave_radiation, source
        )
        SELECT
            timestamp, latitude, longitude, temperature_2m,
            relative_humidity_2m, shortwave_radiation, source
        FROM weather_covariates;
        DROP TABLE weather_covariates;
        ALTER TABLE weather_covariates_new RENAME TO weather_covariates;
        CREATE INDEX IF NOT EXISTS idx_weather_time
            ON weather_covariates (timestamp);
        """
    )


def init_db(db_path: Path | str | None = None) -> Path:
    """Create database tables and indexes once per database path, applying safe migrations."""
    resolved = _resolve_db_path(db_path)
    cache_key = _db_cache_key(resolved)

    with _INIT_LOCK:
        if cache_key in _INITIALIZED_DBS and resolved.exists():
            return resolved
        if cache_key in _INITIALIZED_DBS and not resolved.exists():
            _INITIALIZED_DBS.discard(cache_key)

        with _session(resolved) as conn:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                pass
            conn.executescript(SCHEMA_SQL)
            _apply_column_migrations(conn, "caves", _CAVE_MIGRATIONS)
            _apply_column_migrations(conn, "alerts", _ALERT_MIGRATIONS)
            _apply_column_migrations(conn, "telemetry", _TELEMETRY_MIGRATIONS)
            _ensure_nullable_cave_coords(conn)
            _ensure_nullable_telemetry_rh(conn)
            _ensure_nullable_weather_cols(conn)

        _INITIALIZED_DBS.add(cache_key)
    return resolved


def _row_to_cave(row: sqlite3.Row) -> CaveConfig:
    keys = set(row.keys())
    wall_u = float(row["wall_u_factor"])
    wall_thermal = float(row["wall_thermal_factor"]) if "wall_thermal_factor" in keys and row["wall_thermal_factor"] is not None else wall_u
    wall_lag = float(row["wall_thermal_lag_hours"]) if "wall_thermal_lag_hours" in keys and row["wall_thermal_lag_hours"] is not None else 12.0
    dataset_source = str(row["dataset_source"]) if "dataset_source" in keys and row["dataset_source"] else "zenodo_15130001_cold_storage"
    has_weather = bool(row["has_matched_weather"]) if "has_matched_weather" in keys and row["has_matched_weather"] is not None else True
    has_humidity = bool(row["has_humidity"]) if "has_humidity" in keys and row["has_humidity"] is not None else True

    kwargs: dict[str, object] = {
        "cave_id": row["cave_id"],
        "name": row["name"],
        "cheese_style": row["cheese_style"],
        "target_temp_c": float(row["target_temp_c"]),
        "temp_tolerance_c": float(row["temp_tolerance_c"]),
        "target_rh_pct": float(row["target_rh_pct"]),
        "rh_tolerance_pct": float(row["rh_tolerance_pct"]),
        "latitude": float(row["latitude"]) if row["latitude"] is not None else None,
        "longitude": float(row["longitude"]) if row["longitude"] is not None else None,
        "wall_u_factor": wall_thermal,
        "sensor_ids": json.loads(row["sensor_ids_json"]),
    }
    fields = CaveConfig.model_fields
    if "wall_thermal_factor" in fields:
        kwargs["wall_thermal_factor"] = wall_thermal
    if "wall_thermal_lag_hours" in fields:
        kwargs["wall_thermal_lag_hours"] = wall_lag
    if "dataset_source" in fields:
        kwargs["dataset_source"] = dataset_source
    if "has_matched_weather" in fields:
        kwargs["has_matched_weather"] = has_weather
    if "has_humidity" in fields:
        kwargs["has_humidity"] = has_humidity
    if "rated_compressor_amps" in fields:
        kwargs["rated_compressor_amps"] = (
            float(row["rated_compressor_amps"])
            if "rated_compressor_amps" in keys and row["rated_compressor_amps"] is not None
            else None
        )
    if "stale_sensor_minutes" in fields:
        kwargs["stale_sensor_minutes"] = (
            int(row["stale_sensor_minutes"])
            if "stale_sensor_minutes" in keys and row["stale_sensor_minutes"] is not None
            else 15
        )
    return CaveConfig(**kwargs)  # type: ignore[arg-type]


def upsert_caves(caves: Sequence[CaveConfig], db_path: Path | str | None = None) -> int:
    """Insert or update cave specifications in SQLite."""
    if not caves:
        return 0
    resolved = init_db(db_path)
    rows = []
    for cave in caves:
        wall_thermal = float(getattr(cave, "wall_thermal_factor", cave.wall_u_factor))
        wall_lag = float(getattr(cave, "wall_thermal_lag_hours", 12.0))
        dataset_source = str(getattr(cave, "dataset_source", "zenodo_15130001_cold_storage"))
        has_weather = 1 if bool(getattr(cave, "has_matched_weather", True)) else 0
        has_humidity = 1 if bool(getattr(cave, "has_humidity", True)) else 0
        rated_amps = getattr(cave, "rated_compressor_amps", None)
        stale_mins = int(getattr(cave, "stale_sensor_minutes", 15))
        rows.append(
            (
                cave.cave_id,
                cave.name,
                cave.cheese_style,
                float(cave.target_temp_c),
                float(cave.temp_tolerance_c),
                float(cave.target_rh_pct),
                float(cave.rh_tolerance_pct),
                float(cave.latitude) if cave.latitude is not None else None,
                float(cave.longitude) if cave.longitude is not None else None,
                wall_thermal,
                wall_thermal,
                wall_lag,
                dataset_source,
                has_weather,
                has_humidity,
                float(rated_amps) if rated_amps is not None else None,
                stale_mins,
                json.dumps(list(cave.sensor_ids)),
            )
        )
    with _session(resolved) as conn:
        conn.executemany(
            """
            INSERT INTO caves (
                cave_id, name, cheese_style, target_temp_c, temp_tolerance_c,
                target_rh_pct, rh_tolerance_pct, latitude, longitude,
                wall_u_factor, wall_thermal_factor, wall_thermal_lag_hours,
                dataset_source, has_matched_weather, has_humidity,
                rated_compressor_amps, stale_sensor_minutes, sensor_ids_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cave_id) DO UPDATE SET
                name = excluded.name,
                cheese_style = excluded.cheese_style,
                target_temp_c = excluded.target_temp_c,
                temp_tolerance_c = excluded.temp_tolerance_c,
                target_rh_pct = excluded.target_rh_pct,
                rh_tolerance_pct = excluded.rh_tolerance_pct,
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                wall_u_factor = excluded.wall_u_factor,
                wall_thermal_factor = excluded.wall_thermal_factor,
                wall_thermal_lag_hours = excluded.wall_thermal_lag_hours,
                dataset_source = excluded.dataset_source,
                has_matched_weather = excluded.has_matched_weather,
                has_humidity = excluded.has_humidity,
                rated_compressor_amps = excluded.rated_compressor_amps,
                stale_sensor_minutes = excluded.stale_sensor_minutes,
                sensor_ids_json = excluded.sensor_ids_json
            """,
            rows,
        )
    return len(rows)


def get_cave(cave_id: str, db_path: Path | str | None = None) -> CaveConfig | None:
    """Fetch a single cave configuration by identifier."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        row = conn.execute("SELECT * FROM caves WHERE cave_id = ?", (cave_id,)).fetchone()
    return _row_to_cave(row) if row is not None else None


def list_caves(db_path: Path | str | None = None) -> list[CaveConfig]:
    """Return all configured caves ordered by identifier."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        rows = conn.execute("SELECT * FROM caves ORDER BY cave_id ASC").fetchall()
    return [_row_to_cave(row) for row in rows]


def insert_telemetry(points: Sequence[TelemetryPoint], db_path: Path | str | None = None) -> int:
    """Insert or replace telemetry readings for caves and sensors."""
    if not points:
        return 0
    resolved = init_db(db_path)
    rows = []
    for pt in points:
        aux_temp = getattr(pt, "aux_temp_c", None)
        aux_power = getattr(pt, "aux_power", None)
        comp_amps = getattr(pt, "compressor_amps", None)
        rows.append(
            (
                pt.cave_id,
                pt.sensor_id,
                _to_iso(pt.timestamp),
                float(pt.temperature_c),
                float(pt.humidity_rh) if pt.humidity_rh is not None else None,
                float(pt.co2_ppm) if pt.co2_ppm is not None else None,
                float(pt.compressor_on) if pt.compressor_on is not None else None,
                float(pt.humidifier_on) if pt.humidifier_on is not None else None,
                float(pt.dew_point_c) if pt.dew_point_c is not None else None,
                float(aux_temp) if aux_temp is not None else None,
                float(aux_power) if aux_power is not None else None,
                float(comp_amps) if comp_amps is not None else None,
            )
        )
    with _session(resolved) as conn:
        conn.executemany(
            """
            INSERT INTO telemetry (
                cave_id, sensor_id, timestamp, temperature_c, humidity_rh,
                co2_ppm, compressor_on, humidifier_on, dew_point_c,
                aux_temp_c, aux_power, compressor_amps
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cave_id, sensor_id, timestamp) DO UPDATE SET
                temperature_c = excluded.temperature_c,
                humidity_rh = excluded.humidity_rh,
                co2_ppm = excluded.co2_ppm,
                compressor_on = excluded.compressor_on,
                humidifier_on = excluded.humidifier_on,
                dew_point_c = excluded.dew_point_c,
                aux_temp_c = excluded.aux_temp_c,
                aux_power = excluded.aux_power,
                compressor_amps = excluded.compressor_amps
            """,
            rows,
        )
    return len(rows)


def _row_to_telemetry(row: sqlite3.Row) -> TelemetryPoint:
    keys = set(row.keys())
    kwargs: dict[str, object] = {
        "timestamp": _from_iso(row["timestamp"]),
        "cave_id": row["cave_id"],
        "sensor_id": row["sensor_id"],
        "temperature_c": float(row["temperature_c"]),
        "humidity_rh": float(row["humidity_rh"]) if row["humidity_rh"] is not None else None,
        "co2_ppm": float(row["co2_ppm"]) if row["co2_ppm"] is not None else None,
        "compressor_on": float(row["compressor_on"]) if row["compressor_on"] is not None else None,
        "humidifier_on": float(row["humidifier_on"]) if row["humidifier_on"] is not None else None,
        "dew_point_c": float(row["dew_point_c"]) if row["dew_point_c"] is not None else None,
    }
    fields = TelemetryPoint.model_fields
    if "aux_temp_c" in fields:
        kwargs["aux_temp_c"] = float(row["aux_temp_c"]) if "aux_temp_c" in keys and row["aux_temp_c"] is not None else None
    if "aux_power" in fields:
        kwargs["aux_power"] = float(row["aux_power"]) if "aux_power" in keys and row["aux_power"] is not None else None
    if "compressor_amps" in fields:
        kwargs["compressor_amps"] = (
            float(row["compressor_amps"])
            if "compressor_amps" in keys and row["compressor_amps"] is not None
            else None
        )
    return TelemetryPoint(**kwargs)  # type: ignore[arg-type]


def get_telemetry(
    cave_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
    sensor_id: str | None = None,
    limit: int | None = None,
    db_path: Path | str | None = None,
) -> list[TelemetryPoint]:
    """Query telemetry readings for a cave ordered chronologically."""
    resolved = init_db(db_path)
    clauses = ["cave_id = ?"]
    params: list[object] = [cave_id]
    if start is not None:
        clauses.append("timestamp >= ?")
        params.append(_to_iso(start))
    if end is not None:
        clauses.append("timestamp <= ?")
        params.append(_to_iso(end))
    if sensor_id is not None:
        clauses.append("sensor_id = ?")
        params.append(sensor_id)

    where_sql = " AND ".join(clauses)
    if limit is not None and limit > 0:
        query = (
            f"SELECT * FROM ("
            f"SELECT * FROM telemetry WHERE {where_sql} ORDER BY timestamp DESC, sensor_id DESC LIMIT ?"
            f") ORDER BY timestamp ASC, sensor_id ASC"
        )
        params.append(int(limit))
    else:
        query = f"SELECT * FROM telemetry WHERE {where_sql} ORDER BY timestamp ASC, sensor_id ASC"

    with _session(resolved) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_telemetry(row) for row in rows]


def get_latest_telemetry_per_sensor(
    cave_id: str,
    db_path: Path | str | None = None,
) -> list[TelemetryPoint]:
    """Fetch the most recent reading for each sensor in a cave using indexed SQL."""
    resolved = init_db(db_path)
    query = """
        SELECT t.*
        FROM telemetry t
        INNER JOIN (
            SELECT sensor_id, MAX(timestamp) AS max_ts
            FROM telemetry
            WHERE cave_id = ?
            GROUP BY sensor_id
        ) latest
            ON t.cave_id = ?
           AND t.sensor_id = latest.sensor_id
           AND t.timestamp = latest.max_ts
        ORDER BY t.sensor_id ASC
    """
    with _session(resolved) as conn:
        rows = conn.execute(query, (cave_id, cave_id)).fetchall()
    return [_row_to_telemetry(row) for row in rows]


def get_telemetry_summary_stats(
    cave_id: str,
    db_path: Path | str | None = None,
) -> dict:
    """Compute cave telemetry counts and latest snapshot averages via indexed SQL."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        totals = conn.execute(
            """
            SELECT MAX(timestamp) AS latest_ts,
                   COUNT(*) AS total_rows,
                   COUNT(DISTINCT sensor_id) AS sensor_count
            FROM telemetry
            WHERE cave_id = ?
            """,
            (cave_id,),
        ).fetchone()
        latest_avgs = conn.execute(
            """
            SELECT AVG(t.temperature_c) AS avg_temp_c,
                   AVG(t.humidity_rh) AS avg_rh_pct,
                   AVG(t.dew_point_c) AS avg_dew_point_c
            FROM telemetry t
            INNER JOIN (
                SELECT sensor_id, MAX(timestamp) AS max_ts
                FROM telemetry
                WHERE cave_id = ?
                GROUP BY sensor_id
            ) latest
                ON t.cave_id = ?
               AND t.sensor_id = latest.sensor_id
               AND t.timestamp = latest.max_ts
            """,
            (cave_id, cave_id),
        ).fetchone()

    latest_ts_raw = totals["latest_ts"] if totals is not None else None
    return {
        "latest_ts": _from_iso(latest_ts_raw) if latest_ts_raw else None,
        "avg_temp_c": round(float(latest_avgs["avg_temp_c"]), 2) if latest_avgs and latest_avgs["avg_temp_c"] is not None else None,
        "avg_rh_pct": round(float(latest_avgs["avg_rh_pct"]), 2) if latest_avgs and latest_avgs["avg_rh_pct"] is not None else None,
        "avg_dew_point_c": round(float(latest_avgs["avg_dew_point_c"]), 2) if latest_avgs and latest_avgs["avg_dew_point_c"] is not None else None,
        "sensor_count": int(totals["sensor_count"]) if totals is not None else 0,
        "total_rows": int(totals["total_rows"]) if totals is not None else 0,
    }


def upsert_weather(
    points: Sequence[WeatherCovariatePoint],
    db_path: Path | str | None = None,
    latitude: float = 0.0,
    longitude: float = 0.0,
) -> int:
    """Insert or update external weather covariate records."""
    if not points:
        return 0
    resolved = init_db(db_path)
    lat = round(float(latitude), 4)
    lon = round(float(longitude), 4)
    rows = [
        (
            _to_iso(pt.timestamp),
            lat,
            lon,
            float(pt.temperature_2m),
            float(pt.relative_humidity_2m) if pt.relative_humidity_2m is not None else None,
            float(pt.shortwave_radiation) if pt.shortwave_radiation is not None else None,
            pt.source,
        )
        for pt in points
    ]
    with _session(resolved) as conn:
        conn.executemany(
            """
            INSERT INTO weather_covariates (
                timestamp, latitude, longitude, temperature_2m,
                relative_humidity_2m, shortwave_radiation, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(timestamp, latitude, longitude) DO UPDATE SET
                temperature_2m = excluded.temperature_2m,
                relative_humidity_2m = excluded.relative_humidity_2m,
                shortwave_radiation = excluded.shortwave_radiation,
                source = excluded.source
            """,
            rows,
        )
    return len(rows)


def get_weather(
    start: datetime | None = None,
    end: datetime | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    db_path: Path | str | None = None,
) -> list[WeatherCovariatePoint]:
    """Query cached external weather covariates ordered chronologically."""
    resolved = init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if start is not None:
        clauses.append("timestamp >= ?")
        params.append(_to_iso(start))
    if end is not None:
        clauses.append("timestamp <= ?")
        params.append(_to_iso(end))
    if latitude is not None:
        clauses.append("ABS(latitude - ?) < 0.001")
        params.append(float(latitude))
    if longitude is not None:
        clauses.append("ABS(longitude - ?) < 0.001")
        params.append(float(longitude))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM weather_covariates {where_sql} ORDER BY timestamp ASC"
    with _session(resolved) as conn:
        rows = conn.execute(query, params).fetchall()

    results: list[WeatherCovariatePoint] = []
    seen_ts: set[str] = set()
    for row in rows:
        ts_str = row["timestamp"]
        if latitude is None and longitude is None and ts_str in seen_ts:
            continue
        seen_ts.add(ts_str)
        results.append(
            WeatherCovariatePoint(
                timestamp=_from_iso(ts_str),
                temperature_2m=float(row["temperature_2m"]),
                relative_humidity_2m=float(row["relative_humidity_2m"]) if row["relative_humidity_2m"] is not None else None,
                shortwave_radiation=float(row["shortwave_radiation"]) if row["shortwave_radiation"] is not None else None,
                source=row["source"],
            )
        )
    return results


def _row_to_alert(row: sqlite3.Row) -> AlertEvent:
    keys = set(row.keys())
    occ = int(row["occurrence_count"]) if "occurrence_count" in keys and row["occurrence_count"] is not None else 1
    last_seen_raw = row["last_seen_at"] if "last_seen_at" in keys else None
    kwargs: dict[str, object] = {
        "id": row["id"],
        "cave_id": row["cave_id"],
        "created_at": _from_iso(row["created_at"]),
        "category": row["category"],
        "severity": row["severity"],
        "title": row["title"],
        "detail": row["detail"],
        "sensor_id": row["sensor_id"],
        "lead_time_hours": float(row["lead_time_hours"]) if row["lead_time_hours"] is not None else None,
        "metric_value": float(row["metric_value"]) if row["metric_value"] is not None else None,
        "acknowledged": bool(row["acknowledged"]),
        "corrective_action": row["corrective_action"],
        "resolved_at": _from_iso(row["resolved_at"]) if row["resolved_at"] else None,
    }
    fields = AlertEvent.model_fields
    if "simulated" in fields:
        kwargs["simulated"] = False
    if "occurrence_count" in fields:
        kwargs["occurrence_count"] = max(1, occ)
    if "last_seen_at" in fields:
        kwargs["last_seen_at"] = _from_iso(last_seen_raw) if last_seen_raw else _from_iso(row["created_at"])
    return AlertEvent(**kwargs)  # type: ignore[arg-type]


def save_alerts(alerts: Sequence[AlertEvent], db_path: Path | str | None = None) -> int:
    """Persist real alert events with open incident deduplication, excluding simulated alerts."""
    real_alerts = [alert for alert in alerts if not bool(getattr(alert, "simulated", False))]
    if not real_alerts:
        return 0

    resolved = init_db(db_path)
    persisted = 0
    with _session(resolved) as conn:
        for alert in real_alerts:
            seen_dt = getattr(alert, "last_seen_at", None) or alert.created_at
            seen_iso = _to_iso(seen_dt)
            created_iso = _to_iso(alert.created_at)
            sensor_key = alert.sensor_id or ""

            by_id = conn.execute(
                "SELECT id, acknowledged FROM alerts WHERE id = ?",
                (alert.id,),
            ).fetchone()
            if by_id is not None and int(by_id["acknowledged"]) == 1:
                conn.execute(
                    """
                    UPDATE alerts
                    SET severity = ?,
                        title = ?,
                        detail = ?,
                        sensor_id = ?,
                        lead_time_hours = ?,
                        metric_value = ?,
                        last_seen_at = COALESCE(?, last_seen_at)
                    WHERE id = ?
                    """,
                    (
                        alert.severity,
                        alert.title,
                        alert.detail,
                        alert.sensor_id,
                        float(alert.lead_time_hours) if alert.lead_time_hours is not None else None,
                        float(alert.metric_value) if alert.metric_value is not None else None,
                        seen_iso,
                        alert.id,
                    ),
                )
                persisted += 1
                continue

            open_match = conn.execute(
                """
                SELECT id FROM alerts
                WHERE cave_id = ?
                  AND category = ?
                  AND COALESCE(sensor_id, '') = ?
                  AND acknowledged = 0
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (alert.cave_id, alert.category, sensor_key),
            ).fetchone()
            if open_match is not None:
                conn.execute(
                    """
                    UPDATE alerts
                    SET severity = ?,
                        title = ?,
                        detail = ?,
                        lead_time_hours = ?,
                        metric_value = ?,
                        occurrence_count = occurrence_count + 1,
                        last_seen_at = ?
                    WHERE id = ?
                    """,
                    (
                        alert.severity,
                        alert.title,
                        alert.detail,
                        float(alert.lead_time_hours) if alert.lead_time_hours is not None else None,
                        float(alert.metric_value) if alert.metric_value is not None else None,
                        seen_iso,
                        open_match["id"],
                    ),
                )
                persisted += 1
                continue

            occ_init = max(1, int(getattr(alert, "occurrence_count", 1)))
            conn.execute(
                """
                INSERT INTO alerts (
                    id, cave_id, created_at, category, severity, title, detail,
                    sensor_id, lead_time_hours, metric_value, acknowledged,
                    corrective_action, resolved_at, occurrence_count, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.id,
                    alert.cave_id,
                    created_iso,
                    alert.category,
                    alert.severity,
                    alert.title,
                    alert.detail,
                    alert.sensor_id,
                    float(alert.lead_time_hours) if alert.lead_time_hours is not None else None,
                    float(alert.metric_value) if alert.metric_value is not None else None,
                    1 if alert.acknowledged else 0,
                    alert.corrective_action,
                    _to_iso(alert.resolved_at) if alert.resolved_at is not None else None,
                    occ_init,
                    seen_iso,
                ),
            )
            persisted += 1
    return persisted


def list_alerts(
    cave_id: str | None = None,
    include_acknowledged: bool = True,
    limit: int | None = None,
    db_path: Path | str | None = None,
) -> list[AlertEvent]:
    """Return stored alerts ordered newest first."""
    resolved = init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if cave_id is not None:
        clauses.append("cave_id = ?")
        params.append(cave_id)
    if not include_acknowledged:
        clauses.append("acknowledged = 0")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = ""
    if limit is not None and limit > 0:
        limit_sql = "LIMIT ?"
        params.append(int(limit))

    query = f"SELECT * FROM alerts {where_sql} ORDER BY created_at DESC, rowid DESC {limit_sql}"
    with _session(resolved) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_alert(row) for row in rows]


def acknowledge_alert(
    alert_id: str,
    corrective_action: str,
    resolved_at: datetime | None = None,
    db_path: Path | str | None = None,
) -> AlertEvent:
    """Acknowledge an alert and record its corrective action audit entry."""
    action_text = corrective_action.strip()
    if not action_text:
        raise ValueError("Corrective action note must not be empty.")

    resolved = init_db(db_path)
    resolved_dt = resolved_at or datetime.now(timezone.utc)
    resolved_iso = _to_iso(resolved_dt)

    with _session(resolved) as conn:
        existing = conn.execute("SELECT id FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if existing is None:
            raise KeyError(f"Alert not found: {alert_id}")

        conn.execute(
            """
            UPDATE alerts
            SET acknowledged = 1,
                corrective_action = ?,
                resolved_at = ?
            WHERE id = ?
            """,
            (action_text, resolved_iso, alert_id),
        )
        conn.execute(
            """
            INSERT INTO corrective_actions (alert_id, action, created_at)
            VALUES (?, ?, ?)
            """,
            (alert_id, action_text, resolved_iso),
        )
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return _row_to_alert(row)


def _row_to_rind_audit(row: sqlite3.Row) -> RindAuditRecord:
    return RindAuditRecord(
        id=row["id"],
        batch_id=row["batch_id"],
        cave_id=row["cave_id"],
        created_at=_from_iso(row["created_at"]),
        camera_mode=row["camera_mode"],
        provider_used=row["provider_used"],
        day_start=int(row["day_start"]),
        day_current=int(row["day_current"]),
        image_before_path=row["image_before_path"],
        image_after_path=row["image_after_path"],
        summary=row["summary"],
        surface_change_score=float(row["surface_change_score"]),
        findings=json.loads(row["findings_json"]),
        disclaimer=row["disclaimer"],
        metrics=json.loads(row["metrics_json"]),
    )


def save_rind_audit(record: RindAuditRecord, db_path: Path | str | None = None) -> RindAuditRecord:
    """Insert or update a visual rind inspection record."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        conn.execute(
            """
            INSERT INTO rind_audits (
                id, batch_id, cave_id, created_at, camera_mode, provider_used,
                day_start, day_current, image_before_path, image_after_path,
                summary, surface_change_score, findings_json, disclaimer, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                summary = excluded.summary,
                surface_change_score = excluded.surface_change_score,
                findings_json = excluded.findings_json,
                disclaimer = excluded.disclaimer,
                metrics_json = excluded.metrics_json
            """,
            (
                record.id,
                record.batch_id,
                record.cave_id,
                _to_iso(record.created_at),
                record.camera_mode,
                record.provider_used,
                int(record.day_start),
                int(record.day_current),
                record.image_before_path,
                record.image_after_path,
                record.summary,
                float(record.surface_change_score),
                json.dumps(list(record.findings)),
                record.disclaimer,
                json.dumps(dict(record.metrics)),
            ),
        )
    return record


def list_rind_audits(
    cave_id: str | None = None,
    batch_id: str | None = None,
    limit: int | None = None,
    db_path: Path | str | None = None,
) -> list[RindAuditRecord]:
    """List visual rind audit records ordered newest first."""
    resolved = init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if cave_id is not None:
        clauses.append("cave_id = ?")
        params.append(cave_id)
    if batch_id is not None:
        clauses.append("batch_id = ?")
        params.append(batch_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = ""
    if limit is not None and limit > 0:
        limit_sql = "LIMIT ?"
        params.append(int(limit))

    query = f"SELECT * FROM rind_audits {where_sql} ORDER BY created_at DESC, rowid DESC {limit_sql}"
    with _session(resolved) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_rind_audit(row) for row in rows]


def build_compliance_summary(
    cave_id: str,
    days: int = 7,
    reference_time: datetime | None = None,
    db_path: Path | str | None = None,
) -> ComplianceSummary:
    """Aggregate telemetry KPIs, alerts, and rind audits into a ComplianceSummary."""
    if days <= 0:
        raise ValueError("days must be a positive integer.")

    resolved = init_db(db_path)
    cave = get_cave(cave_id, db_path=resolved)
    cave_name = cave.name if cave is not None else cave_id
    target_temp = cave.target_temp_c if cave is not None else 8.5
    temp_tol = cave.temp_tolerance_c if cave is not None else 2.5
    target_rh = cave.target_rh_pct if cave is not None else 78.0
    rh_tol = cave.rh_tolerance_pct if cave is not None else 10.0

    with _session(resolved) as conn:
        latest_row = conn.execute(
            "SELECT MAX(timestamp) AS max_ts FROM telemetry WHERE cave_id = ?",
            (cave_id,),
        ).fetchone()

    if reference_time is not None:
        period_end = reference_time.astimezone(timezone.utc) if reference_time.tzinfo else reference_time.replace(tzinfo=timezone.utc)
    elif latest_row is not None and latest_row["max_ts"]:
        period_end = _from_iso(latest_row["max_ts"])
    else:
        period_end = datetime.now(timezone.utc)

    period_start = period_end - timedelta(days=days)
    readings = get_telemetry(cave_id=cave_id, start=period_start, end=period_end, db_path=resolved)

    total_readings = len(readings)
    if total_readings > 0:
        temps = [pt.temperature_c for pt in readings]
        rhs = [pt.humidity_rh for pt in readings if pt.humidity_rh is not None]
        in_spec_temp = sum(1 for val in temps if abs(val - target_temp) <= temp_tol)
        in_spec_temp_pct = round(100.0 * in_spec_temp / total_readings, 2)
        min_temp_c = round(min(temps), 2)
        max_temp_c = round(max(temps), 2)
        if rhs:
            in_spec_rh = sum(1 for val in rhs if abs(val - target_rh) <= rh_tol)
            in_spec_rh_pct = round(100.0 * in_spec_rh / len(rhs), 2)
            min_rh_pct = round(min(rhs), 2)
            max_rh_pct = round(max(rhs), 2)
        else:
            in_spec_rh_pct = 0.0
            min_rh_pct = 0.0
            max_rh_pct = 0.0
    else:
        in_spec_temp_pct = 0.0
        in_spec_rh_pct = 0.0
        min_temp_c = 0.0
        max_temp_c = 0.0
        min_rh_pct = 0.0
        max_rh_pct = 0.0

    alerts = [
        alert
        for alert in list_alerts(cave_id=cave_id, include_acknowledged=True, db_path=resolved)
        if not bool(getattr(alert, "simulated", False))
    ]
    rind_audits = list_rind_audits(cave_id=cave_id, db_path=resolved)

    return ComplianceSummary(
        cave_id=cave_id,
        cave_name=cave_name,
        period_start=period_start,
        period_end=period_end,
        total_readings=total_readings,
        in_spec_temp_pct=in_spec_temp_pct,
        in_spec_rh_pct=in_spec_rh_pct,
        min_temp_c=min_temp_c,
        max_temp_c=max_temp_c,
        min_rh_pct=min_rh_pct,
        max_rh_pct=max_rh_pct,
        alerts=alerts,
        rind_audits=rind_audits,
    )


def _row_to_delivery(row: sqlite3.Row) -> NotificationDeliveryRecord:
    return NotificationDeliveryRecord(
        id=row["id"],
        alert_id=row["alert_id"],
        cave_id=row["cave_id"],
        channel=row["channel"],
        recipient=row["recipient"],
        status=row["status"],
        escalated=bool(row["escalated"]),
        detail=row["detail"],
        created_at=_from_iso(row["created_at"]),
    )


def record_notification_delivery(
    record: NotificationDeliveryRecord,
    db_path: Path | str | None = None,
) -> NotificationDeliveryRecord:
    """Persist one outbound alert notification delivery attempt in SQLite."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        conn.execute(
            """
            INSERT INTO notification_deliveries (
                id, alert_id, cave_id, channel, recipient,
                status, escalated, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                escalated = excluded.escalated,
                detail = excluded.detail
            """,
            (
                record.id,
                record.alert_id,
                record.cave_id,
                record.channel,
                record.recipient,
                record.status,
                1 if record.escalated else 0,
                record.detail,
                _to_iso(record.created_at),
            ),
        )
    return record


def list_notification_deliveries(
    cave_id: str | None = None,
    alert_id: str | None = None,
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[NotificationDeliveryRecord]:
    """List outbound notification delivery audit records ordered newest first."""
    resolved = init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if cave_id is not None:
        clauses.append("cave_id = ?")
        params.append(cave_id)
    if alert_id is not None:
        clauses.append("alert_id = ?")
        params.append(alert_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = ""
    if limit > 0:
        limit_sql = "LIMIT ?"
        params.append(int(limit))

    query = f"SELECT * FROM notification_deliveries {where_sql} ORDER BY created_at DESC, rowid DESC {limit_sql}"
    with _session(resolved) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_delivery(row) for row in rows]


def get_last_sent_delivery(
    alert_id: str,
    channel: str,
    db_path: Path | str | None = None,
) -> NotificationDeliveryRecord | None:
    """Fetch the most recent sent or dry run delivery for an alert and channel."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        row = conn.execute(
            """
            SELECT * FROM notification_deliveries
            WHERE alert_id = ?
              AND channel = ?
              AND status IN ('sent', 'dry_run')
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (alert_id, channel),
        ).fetchone()
    return _row_to_delivery(row) if row is not None else None


def resolve_open_alerts(
    cave_id: str,
    category: str,
    sensor_id: str | None = None,
    resolution_note: str | None = None,
    resolved_at: datetime | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Auto resolve matching open alerts and optionally log a corrective action entry."""
    resolved = init_db(db_path)
    resolved_dt = resolved_at or datetime.now(timezone.utc)
    resolved_iso = _to_iso(resolved_dt)
    note = (resolution_note or "Condition returned to normal operating bounds.").strip()

    with _session(resolved) as conn:
        if sensor_id is not None:
            matching = conn.execute(
                """
                SELECT id FROM alerts
                WHERE cave_id = ? AND category = ? AND COALESCE(sensor_id, '') = ? AND acknowledged = 0
                """,
                (cave_id, category, sensor_id),
            ).fetchall()
        else:
            matching = conn.execute(
                """
                SELECT id FROM alerts
                WHERE cave_id = ? AND category = ? AND acknowledged = 0
                """,
                (cave_id, category),
            ).fetchall()

        if not matching:
            return 0

        ids = [row["id"] for row in matching]
        for alert_id in ids:
            conn.execute(
                """
                UPDATE alerts
                SET acknowledged = 1,
                    corrective_action = COALESCE(corrective_action, ?),
                    resolved_at = ?
                WHERE id = ?
                """,
                (note, resolved_iso, alert_id),
            )
            conn.execute(
                """
                INSERT INTO corrective_actions (alert_id, action, created_at)
                VALUES (?, ?, ?)
                """,
                (alert_id, note, resolved_iso),
            )
    return len(ids)


def _row_to_event_label(row: sqlite3.Row) -> LabeledEventWindow:
    return LabeledEventWindow(
        id=str(row["id"]),
        cave_id=str(row["cave_id"]),
        label=str(row["label"]),
        start_ts=_from_iso(str(row["start_ts"])),
        end_ts=_from_iso(str(row["end_ts"])),
        notes=row["notes"],
        source=str(row["source"]),  # type: ignore[arg-type]
        created_at=_from_iso(str(row["created_at"])),
    )


def save_event_label(
    record: LabeledEventWindow,
    db_path: Path | str | None = None,
) -> LabeledEventWindow:
    """Persist one operator or bootstrapped event label window in SQLite."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO event_labels (
                id, cave_id, label, start_ts, end_ts, notes, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.cave_id,
                record.label.strip(),
                _to_iso(record.start_ts),
                _to_iso(record.end_ts),
                record.notes,
                record.source,
                _to_iso(record.created_at),
            ),
        )
    return record


def save_event_labels(
    records: Sequence[LabeledEventWindow],
    db_path: Path | str | None = None,
) -> int:
    """Persist a batch of labeled event windows cleanly in a single transaction."""
    if not records:
        return 0
    resolved = init_db(db_path)
    rows = [
        (
            r.id,
            r.cave_id,
            r.label.strip(),
            _to_iso(r.start_ts),
            _to_iso(r.end_ts),
            r.notes,
            r.source,
            _to_iso(r.created_at),
        )
        for r in records
    ]
    with _session(resolved) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO event_labels (
                id, cave_id, label, start_ts, end_ts, notes, source, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def list_event_labels(
    cave_id: str,
    db_path: Path | str | None = None,
) -> list[LabeledEventWindow]:
    """Return all labeled event windows for one site sorted newest first."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        rows = conn.execute(
            """
            SELECT * FROM event_labels
            WHERE cave_id = ?
            ORDER BY start_ts DESC, created_at DESC
            """,
            (cave_id,),
        ).fetchall()
    return [_row_to_event_label(row) for row in rows]


def delete_event_label(
    label_id: str,
    cave_id: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a labeled event window by ID (optionally scoped to one site)."""
    resolved = init_db(db_path)
    with _session(resolved) as conn:
        if cave_id is not None:
            cur = conn.execute(
                "DELETE FROM event_labels WHERE id = ? AND cave_id = ?",
                (label_id, cave_id),
            )
        else:
            cur = conn.execute("DELETE FROM event_labels WHERE id = ?", (label_id,))
    return cur.rowcount > 0
