"""Tests for French dairy logger CSV and pure Python XLSX ingestion."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from fastapi.testclient import TestClient

from cheesestral.api.app import create_app
from cheesestral.api.state import AppState
from cheesestral.ingestion.sensors import parse_sensor_export


def _build_minimal_xlsx(rows: list[list[str | float | int]]) -> bytes:
    """Create a minimal valid XLSX workbook in memory without external dependencies."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def _intern(text: str) -> int:
        if text not in ss_index:
            ss_index[text] = len(shared_strings)
            shared_strings.append(text)
        return ss_index[text]

    sheet_rows_xml: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells_xml: list[str] = []
        for c_idx, val in enumerate(row):
            col_letter = chr(ord("A") + c_idx)
            ref = f"{col_letter}{r_idx}"
            if isinstance(val, (int, float)):
                cells_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                idx = _intern(str(val))
                cells_xml.append(f'<c r="{ref}" t="s"><v>{idx}</v></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    ss_items = "".join(f"<si><t>{escape(s)}</t></si>" for s in shared_strings)
    shared_strings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows_xml)}</sheetData></worksheet>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="Mesures" sheetId="1" r:id="rId1" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
        "</workbook>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        "</Types>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


def test_parse_french_cp1252_semicolon_csv_with_metadata_preamble() -> None:
    raw_text = "\n".join(
        [
            "Appareil;JRI MySirius",
            "Site;Hâloir Comté Nord",
            "Export;29/12/2026 09:00",
            "",
            "Date/Heure;Température (°C);Humidité (%HR);Sonde",
            "01/09/2024 08:00;12,4;89,5;Hâloir_01",
            "01/09/2024 08:15;12,6;90,1;Hâloir_01",
            "01/09/2024 08:30;12,3;88,9;Hâloir_01",
        ]
    )
    raw_bytes = raw_text.encode("cp1252")

    points = parse_sensor_export(raw_bytes, cave_id="hohenheim-cold-room", fmt="auto")
    assert len(points) == 3
    assert points[0].timestamp == datetime(2024, 9, 1, 8, 0, tzinfo=timezone.utc)
    assert points[0].temperature_c == 12.4
    assert points[0].humidity_rh == 89.5
    assert points[0].dew_point_c is not None
    assert points[0].dew_point_c < points[0].temperature_c
    assert points[0].sensor_id == "Hâloir_01"
    assert points[2].temperature_c == 12.3
    assert points[2].humidity_rh == 88.9


def test_parse_french_split_date_heure_and_units() -> None:
    raw_text = "\n".join(
        [
            "Enregistreur;Testo 174H",
            "Date;Heure;Temp (°C);Hygrométrie (%)",
            "02.09.2024;09:15;11,8 °C;91,2 %",
            "02.09.2024;09:30;11,9 °C;90,8 %",
        ]
    )
    points = parse_sensor_export(raw_text.encode("utf-8"), cave_id="hohenheim-cold-room", fmt="auto")
    assert len(points) == 2
    assert points[0].timestamp == datetime(2024, 9, 2, 9, 15, tzinfo=timezone.utc)
    assert points[0].temperature_c == 11.8
    assert points[0].humidity_rh == 91.2
    assert points[0].dew_point_c is not None


def test_parse_french_temperature_only_csv_allows_missing_humidity() -> None:
    raw_text = "\n".join(
        [
            "Date/Heure;Température (°C)",
            "03/09/2024 10:00;4,2",
            "03/09/2024 10:15;4,5",
        ]
    )
    points = parse_sensor_export(raw_text.encode("cp1252"), cave_id="cheese-factory-wip", fmt="auto")
    assert len(points) == 2
    assert points[0].temperature_c == 4.2
    assert points[0].humidity_rh is None
    assert points[0].dew_point_c is None
    assert points[1].temperature_c == 4.5


def test_parse_and_upload_french_xlsx_with_serial_dates(tmp_path: Path) -> None:
    # Excel serial 45536.0 == 2024-09-01 00:00:00 UTC
    xlsx_bytes = _build_minimal_xlsx(
        [
            ["Export", "ELPRO LIBERO"],
            ["Local", "Cave Affinage"],
            ["Date/Heure", "Température (°C)", "Humidité (%HR)", "Capteur"],
            [45536.5, 13.1, 88.4, "ELPRO_A"],
            [45536.510416666664, 13.3, 88.9, "ELPRO_A"],
        ]
    )

    points = parse_sensor_export(xlsx_bytes, cave_id="hohenheim-cold-room", fmt="auto")
    assert len(points) == 2
    assert points[0].timestamp == datetime(2024, 9, 1, 12, 0, tzinfo=timezone.utc)
    assert points[0].temperature_c == 13.1
    assert points[0].humidity_rh == 88.4
    assert points[0].sensor_id == "ELPRO_A"
    assert points[0].dew_point_c is not None
    assert points[1].timestamp == datetime(2024, 9, 1, 12, 15, tzinfo=timezone.utc)

    db_path = tmp_path / "xlsx_upload.db"
    state = AppState(db_path=db_path)
    state.ensure_initialized()
    client = TestClient(create_app(state=state))

    resp = client.post(
        "/api/caves/hohenheim-cold-room/ingest-csv",
        data={"format": "auto"},
        files={
            "file": (
                "haloir_export.xlsx",
                xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ingested_rows"] == 2
    assert body["sensor_ids"] == ["ELPRO_A"]
