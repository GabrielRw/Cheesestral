"""Auto detecting parsers for Govee, Inkbird, Zenodo, French dairy loggers, CSV, JSON, and XLSX."""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from cheesestral.ingestion.datasets import compute_dew_point_c
from cheesestral.schemas import TelemetryPoint

SensorExportFormat = Literal["auto", "govee", "inkbird", "zenodo", "generic", "json", "xlsx"]

_TIMESTAMP_CANDIDATES: list[str] = [
    "timestamp",
    "datetime",
    "date_time",
    "date/heure",
    "date heure",
    "date et heure",
    "horodatage",
    "time",
    "heure",
]
_DATE_CANDIDATES: list[str] = ["date"]
_TEMP_C_CANDIDATES: list[str] = [
    "temperature_celsius",
    "temperature_c",
    "temp_c",
    "temperature(c)",
    "temp(c)",
    "temperature (°c)",
    "temp (°c)",
    "t°c",
    "t (°c)",
    "temp c",
]
_TEMP_F_CANDIDATES: list[str] = [
    "temperature_fahrenheit",
    "temperature_f",
    "temp_f",
    "temperature(f)",
    "temp(f)",
    "temperature (°f)",
    "temp (°f)",
]
_TEMP_ANY_CANDIDATES: list[str] = ["temperature", "temp", "t°", "ch1"]
_RH_CANDIDATES: list[str] = [
    "relative_humidity",
    "humidity_rh",
    "humidity",
    "humidite",
    "hygrometrie",
    "humi",
    "%hr",
    "%rh",
    "hr",
    "rh",
]
_SENSOR_CANDIDATES: list[str] = [
    "sensor_id",
    "probe",
    "device",
    "sensor",
    "sonde",
    "capteur",
    "voie",
]
_CO2_CANDIDATES: list[str] = ["co2_ppm", "co2"]


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    cleaned = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", cleaned.strip().lower())


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace")


def _parse_float_locale(raw: str) -> float:
    text = raw.strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    text = re.sub(r"(?i)(°c|°f|%hr|%rh|%|hr|rh)$", "", text).strip()
    text = re.sub(r"(?i)(?<=[0-9.,])([cf])$", "", text).strip()
    if not text or text.lower() in ("nan", "none", "null", "n/a", "-"):
        raise ValueError(f"Empty or non numeric value: {raw!r}")
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    return float(text)


def _excel_serial_to_datetime(serial: float) -> datetime:
    base = datetime(1899, 12, 30, tzinfo=timezone.utc)
    dt = base + timedelta(days=serial)
    # Round tiny floating point drift to nearest second when very close.
    rounded = dt.replace(microsecond=0)
    if abs((dt - rounded).total_seconds()) < 1e-3:
        return rounded
    if abs((rounded + timedelta(seconds=1) - dt).total_seconds()) < 1e-3:
        return rounded + timedelta(seconds=1)
    return dt


def _parse_timestamp(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    for fmt in (
        "%d.%m.%Y %H:%M:%S",
        "%d.%m.%Y %H:%M",
        "%d.%m.%y %H:%M:%S",
        "%d.%m.%y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%y %H:%M:%S",
        "%d/%m/%y %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%d.%m.%Y",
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
    header = _strip_accents(first_lines[0]) if first_lines else ""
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


def _candidate_matches(norm_col: str, norm_cand: str) -> bool:
    if norm_col == norm_cand:
        return True
    if len(norm_cand) <= 3:
        tokens = [tok for tok in re.split(r"[^a-z0-9°%]+", norm_col) if tok]
        return norm_cand in tokens
    return norm_cand in norm_col


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    norm_pairs = [(_strip_accents(col), col) for col in columns]
    for cand in candidates:
        norm_cand = _strip_accents(cand)
        for norm_col, original in norm_pairs:
            if _candidate_matches(norm_col, norm_cand):
                return original
    return None


def _find_column_index(columns: list[str], candidates: list[str]) -> int | None:
    norm_cols = [_strip_accents(col) for col in columns]
    for cand in candidates:
        norm_cand = _strip_accents(cand)
        for idx, norm_col in enumerate(norm_cols):
            if _candidate_matches(norm_col, norm_cand):
                return idx
    return None


def _map_column_indices(fields: list[str]) -> dict[str, int | bool | None]:
    ts_idx = _find_column_index(fields, _TIMESTAMP_CANDIDATES)
    date_idx = _find_column_index(fields, _DATE_CANDIDATES)
    if ts_idx is None and date_idx is not None:
        ts_idx = date_idx

    temp_c_idx = _find_column_index(fields, _TEMP_C_CANDIDATES)
    temp_f_idx = _find_column_index(fields, _TEMP_F_CANDIDATES)
    temp_any_idx = _find_column_index(fields, _TEMP_ANY_CANDIDATES)
    rh_idx = _find_column_index(fields, _RH_CANDIDATES)
    sensor_idx = _find_column_index(fields, _SENSOR_CANDIDATES)
    co2_idx = _find_column_index(fields, _CO2_CANDIDATES)

    is_fahrenheit = False
    temp_idx = temp_c_idx
    if temp_idx is None and temp_f_idx is not None:
        temp_idx = temp_f_idx
        is_fahrenheit = True
    if temp_idx is None and temp_any_idx is not None:
        temp_idx = temp_any_idx
        norm_name = _strip_accents(fields[temp_any_idx])
        if "f)" in norm_name or "fahrenheit" in norm_name or "°f" in norm_name:
            is_fahrenheit = True

    return {
        "ts_idx": ts_idx,
        "date_idx": date_idx,
        "temp_idx": temp_idx,
        "rh_idx": rh_idx,
        "sensor_idx": sensor_idx,
        "co2_idx": co2_idx,
        "is_fahrenheit": is_fahrenheit,
    }


def _locate_header_row(rows: list[list[str]], max_scan: int = 40) -> int | None:
    limit = min(len(rows), max_scan)
    for idx in range(limit):
        row = rows[idx]
        if len(row) < 2:
            continue
        mapping = _map_column_indices(row)
        if mapping["ts_idx"] is not None and mapping["temp_idx"] is not None:
            return idx
    return None


def _parse_table_rows(
    rows: list[list[str]],
    cave_id: str,
    sensor_id: str,
    fmt: SensorExportFormat,
    *,
    excel_serial_dates: bool = False,
) -> list[TelemetryPoint]:
    header_idx = _locate_header_row(rows)
    if header_idx is None:
        sample_fields = rows[0] if rows else []
        raise ValueError(
            f"Could not map required timestamp and temperature columns for format {fmt}: {sample_fields}"
        )

    fields = rows[header_idx]
    mapping = _map_column_indices(fields)
    ts_idx = mapping["ts_idx"]
    date_idx = mapping["date_idx"]
    temp_idx = mapping["temp_idx"]
    rh_idx = mapping["rh_idx"]
    sensor_idx = mapping["sensor_idx"]
    co2_idx = mapping["co2_idx"]
    is_fahrenheit = bool(mapping["is_fahrenheit"])

    assert isinstance(ts_idx, int) and isinstance(temp_idx, int)
    ts_norm = _strip_accents(fields[ts_idx])
    split_date_time = (
        isinstance(date_idx, int)
        and date_idx != ts_idx
        and ts_norm in ("time", "heure", "horaire")
    )

    def _cell(row: list[str], idx: int | None) -> str:
        if idx is None or idx >= len(row):
            return ""
        return row[idx].strip()

    points: list[TelemetryPoint] = []
    for row in rows[header_idx + 1 :]:
        if not any(cell.strip() for cell in row):
            continue
        raw_ts = _cell(row, ts_idx)
        raw_date = _cell(row, date_idx) if split_date_time else ""
        temp_str = _cell(row, temp_idx)
        rh_str = _cell(row, rh_idx) if isinstance(rh_idx, int) else ""

        if not raw_ts and not raw_date:
            continue
        if not temp_str or temp_str.lower() in ("nan", "none", "null", "n/a"):
            continue

        try:
            if excel_serial_dates:
                if split_date_time and raw_date and raw_ts:
                    try:
                        d_num = float(raw_date.replace(",", "."))
                        t_num = float(raw_ts.replace(",", "."))
                        if 20000.0 <= d_num <= 80000.0 and 0.0 <= t_num < 1.5:
                            ts = _excel_serial_to_datetime(d_num + t_num)
                        else:
                            ts = _parse_timestamp(f"{raw_date} {raw_ts}")
                    except ValueError:
                        ts = _parse_timestamp(f"{raw_date} {raw_ts}")
                else:
                    try:
                        serial_val = float(raw_ts.replace(",", "."))
                        if 20000.0 <= serial_val <= 80000.0:
                            ts = _excel_serial_to_datetime(serial_val)
                        else:
                            ts = _parse_timestamp(raw_ts)
                    except ValueError:
                        ts = _parse_timestamp(raw_ts)
            elif split_date_time:
                ts = _parse_timestamp(f"{raw_date} {raw_ts}".strip())
            else:
                ts = _parse_timestamp(raw_ts)

            temp_val = _parse_float_locale(temp_str)
            if is_fahrenheit:
                temp_val = _fahrenheit_to_celsius(temp_val)

            rh_val: float | None = None
            dp_val: float | None = None
            if rh_str and rh_str.lower() not in ("nan", "none", "null", "n/a", "-"):
                try:
                    rh_val = _parse_float_locale(rh_str)
                    dp_val = round(compute_dew_point_c(temp_val, rh_val), 3)
                except ValueError:
                    rh_val = None
                    dp_val = None
        except ValueError:
            continue

        row_sensor = _cell(row, sensor_idx) if isinstance(sensor_idx, int) else ""
        if not row_sensor:
            row_sensor = sensor_id

        co2_val: float | None = None
        if isinstance(co2_idx, int):
            raw_co2 = _cell(row, co2_idx)
            if raw_co2:
                try:
                    co2_val = _parse_float_locale(raw_co2)
                except ValueError:
                    co2_val = None

        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id=row_sensor,
                temperature_c=round(temp_val, 3),
                humidity_rh=round(rh_val, 3) if rh_val is not None else None,
                co2_ppm=co2_val,
                dew_point_c=dp_val,
            )
        )
    return points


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
            temp_c = _parse_float_locale(temp_val)
            rh = _parse_float_locale(rh_val)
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
    lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        return []

    # Try candidate delimiters to locate the true header row past metadata preambles.
    best_delimiter = ","
    for delim in (";", "\t", ","):
        parsed_preview = list(csv.reader(io.StringIO("\n".join(lines[:40])), delimiter=delim))
        if _locate_header_row(parsed_preview) is not None:
            best_delimiter = delim
            break
    else:
        sample = "\n".join(lines[:5])
        if sample.count(";") > sample.count(","):
            best_delimiter = ";"
        elif sample.count("\t") > sample.count(","):
            best_delimiter = "\t"

    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=best_delimiter))
    return _parse_table_rows(rows, cave_id=cave_id, sensor_id=sensor_id, fmt=fmt, excel_serial_dates=False)


def _col_letters_to_index(cell_ref: str) -> int | None:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    if not letters:
        return None
    col_idx = 0
    for ch in letters:
        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
    return col_idx - 1


def _strip_xml_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


MAX_XLSX_XML_ENTRY_BYTES: int = 20 * 1024 * 1024
MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES: int = 25 * 1024 * 1024


def _read_xlsx_xml_entry(
    zf: zipfile.ZipFile,
    name: str,
    max_bytes: int = MAX_XLSX_XML_ENTRY_BYTES,
) -> bytes:
    """Safely read an XLSX XML entry with strict uncompressed byte and DTD guards."""
    info = zf.getinfo(name)
    if info.file_size > max_bytes:
        raise ValueError("XLSX entry exceeds maximum uncompressed size limit.")
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("XLSX entry exceeds maximum uncompressed size limit.")
            chunks.append(chunk)
    data = b"".join(chunks)
    upper = data.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("XLSX XML DTD or entity declarations are not allowed.")
    return data


def _parse_xlsx_export(raw_bytes: bytes, cave_id: str, sensor_id: str) -> list[TelemetryPoint]:
    """Parse the first worksheet of an .xlsx export using only the Python standard library."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid XLSX archive.") from exc

    with zf:
        names = set(zf.namelist())
        total_bytes_read = 0
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_bytes = _read_xlsx_xml_entry(
                zf,
                "xl/sharedStrings.xml",
                max_bytes=min(MAX_XLSX_XML_ENTRY_BYTES, MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES),
            )
            total_bytes_read += len(ss_bytes)
            ss_root = ET.fromstring(ss_bytes)
            for si in ss_root:
                if _strip_xml_ns(si.tag) != "si":
                    continue
                parts: list[str] = []
                for node in si.iter():
                    if _strip_xml_ns(node.tag) == "t" and node.text:
                        parts.append(node.text)
                shared_strings.append("".join(parts))

        if "xl/worksheets/sheet1.xml" in names:
            sheet_name = "xl/worksheets/sheet1.xml"
        else:
            candidates = sorted(
                n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            if not candidates:
                raise ValueError("XLSX archive contains no worksheets.")
            sheet_name = candidates[0]

        remaining_bytes = MAX_XLSX_TOTAL_UNCOMPRESSED_BYTES - total_bytes_read
        sheet_bytes = _read_xlsx_xml_entry(
            zf,
            sheet_name,
            max_bytes=min(MAX_XLSX_XML_ENTRY_BYTES, remaining_bytes),
        )
        sheet_root = ET.fromstring(sheet_bytes)
        rows: list[list[str]] = []
        for elem in sheet_root.iter():
            if _strip_xml_ns(elem.tag) != "row":
                continue
            row_map: dict[int, str] = {}
            max_col = -1
            next_col = 0
            for cell in elem:
                if _strip_xml_ns(cell.tag) != "c":
                    continue
                ref = cell.attrib.get("r", "")
                col_idx = _col_letters_to_index(ref)
                if col_idx is None:
                    col_idx = next_col
                next_col = col_idx + 1
                cell_type = cell.attrib.get("t", "")

                value = ""
                if cell_type == "inlineStr":
                    parts = [
                        n.text
                        for n in cell.iter()
                        if _strip_xml_ns(n.tag) == "t" and n.text
                    ]
                    value = "".join(parts)
                else:
                    v_text = ""
                    for child in cell:
                        if _strip_xml_ns(child.tag) == "v" and child.text is not None:
                            v_text = child.text
                            break
                    if cell_type == "s":
                        try:
                            s_idx = int(v_text)
                            value = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                        except ValueError:
                            value = ""
                    else:
                        value = v_text

                row_map[col_idx] = value
                if col_idx > max_col:
                    max_col = col_idx
            if max_col >= 0:
                rows.append([row_map.get(i, "") for i in range(max_col + 1)])

    return _parse_table_rows(rows, cave_id=cave_id, sensor_id=sensor_id, fmt="xlsx", excel_serial_dates=True)


def parse_sensor_export(
    content: str | bytes,
    cave_id: str,
    fmt: SensorExportFormat = "auto",
    sensor_id: str = "uploaded_probe",
) -> list[TelemetryPoint]:
    """Parse uploaded CSV, JSON, or XLSX sensor export bytes into canonical TelemetryPoint objects."""
    if isinstance(content, bytes) and (fmt == "xlsx" or (fmt == "auto" and content.startswith(b"PK\x03\x04"))):
        return _parse_xlsx_export(content, cave_id=cave_id, sensor_id=sensor_id)

    if isinstance(content, bytes):
        text = _decode_bytes(content)
    else:
        text = content.lstrip("\ufeff")

    resolved_fmt: SensorExportFormat = _detect_format(text) if fmt == "auto" else fmt
    if resolved_fmt == "json":
        return _parse_json_export(text, cave_id=cave_id, sensor_id=sensor_id)
    if resolved_fmt == "zenodo":
        pts = _parse_zenodo_csv(text, cave_id=cave_id, sensor_id=sensor_id)
        if pts:
            return pts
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
