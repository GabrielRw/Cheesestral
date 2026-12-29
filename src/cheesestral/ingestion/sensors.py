"""Auto detecting parsers for Govee, Inkbird, Zenodo, and generic CSV or JSON sensor exports."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from cheesestral.ingestion.datasets import compute_dew_point_c
from cheesestral.schemas import TelemetryPoint

SensorExportFormat = Literal["auto", "govee", "inkbird", "zenodo", "generic", "json"]


def _parse_timestamp(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    for fmt in (
        "%d.%m.%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
    ):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _fahrenheit_to_celsius(temp_f: float) -> float:
    return (temp_f - 32.0) * 5.0 / 9.0


def _detect_format(text: str) -> SensorExportFormat:
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return "json"
    first_lines = [line.strip() for line in text.splitlines()[:5] if line.strip()]
    header = first_lines[0].lower() if first_lines else ""
    if ";" in header and "date" in header and "time" in header:
        return "zenodo"
    if "timestamp for sample frequency" in header or "temperature_celsius" in header:
        return "govee"
    if "temperature_fahrenheit" in header:
        return "govee"
    if "inkbird" in header or ("datetime" in header and "temp" in header and "humi" in header):
        return "inkbird"
    if "time" in header and "temperature(" in header and "humidity(" in header:
        return "inkbird"
    return "generic"


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        for low, original in lower_map.items():
            if cand in low:
                return original
    return None


def _parse_json_export(text: str, cave_id: str, sensor_id: str) -> list[TelemetryPoint]:
    payload = json.loads(text)
    if isinstance(payload, dict):
        for key in ("readings", "data", "telemetry", "points", "records"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
        else:
            rows = [payload]
    else:
        rows = payload

    points: list[TelemetryPoint] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("timestamp") or row.get("time") or row.get("datetime")
        temp_raw = row.get("temperature_c") if row.get("temperature_c") is not None else row.get("temperature")
        rh_raw = row.get("humidity_rh") if row.get("humidity_rh") is not None else row.get("humidity")
        if ts_raw is None or temp_raw is None or rh_raw is None:
            continue
        temp_c = float(temp_raw)
        rh = float(rh_raw)
        row_sensor = str(row.get("sensor_id") or sensor_id)
        points.append(
            TelemetryPoint(
                timestamp=_parse_timestamp(str(ts_raw)),
                cave_id=cave_id,
                sensor_id=row_sensor,
                temperature_c=round(temp_c, 3),
                humidity_rh=round(rh, 3),
                co2_ppm=float(row["co2_ppm"]) if row.get("co2_ppm") is not None else None,
                compressor_on=float(row["compressor_on"]) if row.get("compressor_on") is not None else None,
                humidifier_on=float(row["humidifier_on"]) if row.get("humidifier_on") is not None else None,
                dew_point_c=round(compute_dew_point_c(temp_c, rh), 3),
            )
        )
    return points


def _parse_zenodo_csv(text: str, cave_id: str, sensor_id: str) -> list[TelemetryPoint]:
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    points: list[TelemetryPoint] = []
    for row in reader:
        date_val = (row.get("Date") or "").strip()
        time_val = (row.get("Time") or "").strip()
        temp_val = (row.get("Temperature") or "").strip()
        rh_val = (row.get("Humidity") or "").strip()
        if not date_val or not time_val or temp_val.lower() in ("", "nan") or rh_val.lower() in ("", "nan"):
            continue
        try:
            temp_c = float(temp_val)
            rh = float(rh_val)
            ts = _parse_timestamp(f"{date_val} {time_val}")
        except ValueError:
            continue
        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id=sensor_id,
                temperature_c=round(temp_c, 3),
                humidity_rh=round(rh, 3),
                dew_point_c=round(compute_dew_point_c(temp_c, rh), 3),
            )
        )
    return points


def _parse_delimited_csv(
    text: str,
    cave_id: str,
    sensor_id: str,
    fmt: SensorExportFormat,
) -> list[TelemetryPoint]:
    # Strip optional comment or metadata preamble lines before header row.
    lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        return []
    sample = "\n".join(lines[:3])
    delimiter = ";" if sample.count(";") > sample.count(",") else "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    if not reader.fieldnames:
        return []
    fields = list(reader.fieldnames)

    ts_col = _find_column(fields, ["timestamp", "datetime", "date_time", "time"])
    date_col = _find_column(fields, ["date"]) if ts_col is None or "date" != ts_col.lower() else ts_col
    temp_c_col = _find_column(fields, ["temperature_celsius", "temperature_c", "temp_c", "temperature(c)", "temp(c)"])
    temp_f_col = _find_column(fields, ["temperature_fahrenheit", "temperature_f", "temp_f", "temperature(f)", "temp(f)"])
    temp_any_col = _find_column(fields, ["temperature", "temp"])
    rh_col = _find_column(fields, ["relative_humidity", "humidity_rh", "humidity", "humi", "rh"])
    sensor_col = _find_column(fields, ["sensor_id", "probe", "device", "sensor"])
    co2_col = _find_column(fields, ["co2_ppm", "co2"])

    is_fahrenheit = False
    temp_col = temp_c_col
    if temp_col is None and temp_f_col is not None:
        temp_col = temp_f_col
        is_fahrenheit = True
    if temp_col is None and temp_any_col is not None:
        temp_col = temp_any_col
        if "f)" in temp_any_col.lower() or "fahrenheit" in temp_any_col.lower() or "°f" in temp_any_col.lower():
            is_fahrenheit = True

    if temp_col is None or rh_col is None or (ts_col is None and date_col is None):
        raise ValueError(f"Could not map required timestamp, temperature, and humidity columns for format {fmt}: {fields}")

    points: list[TelemetryPoint] = []
    for row in reader:
        if date_col and ts_col and date_col != ts_col and ts_col.strip().lower() == "time":
            ts_str = f"{(row.get(date_col) or '').strip()} {(row.get(ts_col) or '').strip()}".strip()
        else:
            ts_str = (row.get(ts_col or date_col or "") or "").strip()
        temp_str = (row.get(temp_col) or "").strip()
        rh_str = (row.get(rh_col) or "").strip()
        if not ts_str or not temp_str or not rh_str:
            continue
        if temp_str.lower() == "nan" or rh_str.lower() == "nan":
            continue
        try:
            ts = _parse_timestamp(ts_str)
            temp_val = float(temp_str.replace(",", "."))
            if is_fahrenheit:
                temp_val = _fahrenheit_to_celsius(temp_val)
            rh_val = float(rh_str.replace(",", ".").replace("%", ""))
        except ValueError:
            continue

        row_sensor = (row.get(sensor_col) or "").strip() if sensor_col else ""
        if not row_sensor:
            row_sensor = sensor_id
        co2_val = None
        if co2_col and (row.get(co2_col) or "").strip():
            try:
                co2_val = float((row.get(co2_col) or "").strip())
            except ValueError:
                co2_val = None

        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id=row_sensor,
                temperature_c=round(temp_val, 3),
                humidity_rh=round(rh_val, 3),
                co2_ppm=co2_val,
                dew_point_c=round(compute_dew_point_c(temp_val, rh_val), 3),
            )
        )
    return points


def parse_sensor_export(
    content: str | bytes,
    cave_id: str,
    fmt: SensorExportFormat = "auto",
    sensor_id: str = "uploaded_probe",
) -> list[TelemetryPoint]:
    """Parse uploaded CSV or JSON sensor export bytes into canonical TelemetryPoint objects."""
    if isinstance(content, bytes):
        text = content.decode("utf-8-sig", errors="replace")
    else:
        text = content.lstrip("\ufeff")

    resolved_fmt: SensorExportFormat = _detect_format(text) if fmt == "auto" else fmt
    if resolved_fmt == "json":
        return _parse_json_export(text, cave_id=cave_id, sensor_id=sensor_id)
    if resolved_fmt == "zenodo":
        return _parse_zenodo_csv(text, cave_id=cave_id, sensor_id=sensor_id)
    return _parse_delimited_csv(text, cave_id=cave_id, sensor_id=sensor_id, fmt=resolved_fmt)


def parse_sensor_file(
    path: Path,
    cave_id: str,
    fmt: SensorExportFormat = "auto",
    sensor_id: str | None = None,
) -> list[TelemetryPoint]:
    """Parse a sensor export file from disk into canonical TelemetryPoint objects."""
    resolved_sensor = sensor_id or path.stem
    return parse_sensor_export(path.read_bytes(), cave_id=cave_id, fmt=fmt, sensor_id=resolved_sensor)
