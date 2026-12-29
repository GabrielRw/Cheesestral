"""Audit ready HACCP and FSMA PDF exporter using ReportLab and Pillow."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from cheesestral.schemas import CaveConfig, ComplianceSummary, ForecastResult

# Mistral inspired Swiss palette
INK_DARK = colors.HexColor("#141414")
INK_MUTED = colors.HexColor("#524F49")
PAPER_BG = colors.HexColor("#FFFDF7")
PANEL_BG = colors.HexColor("#F7F3E9")
BORDER_WARM = colors.HexColor("#E6E1D6")

SUNRISE_YELLOW = "#FFD800"
SUNRISE_AMBER = "#FFA800"
SUNRISE_ORANGE = "#FF7000"
SUNRISE_DEEP = "#FF4200"
SUNRISE_RED = "#E10500"

BRAND_ORANGE = colors.HexColor(SUNRISE_ORANGE)
BRAND_RED = colors.HexColor(SUNRISE_RED)
BRAND_AMBER = colors.HexColor(SUNRISE_AMBER)
GOOD_GREEN = colors.HexColor("#1D6F42")

SUNRISE_BANDS = [
    SUNRISE_YELLOW,
    SUNRISE_AMBER,
    SUNRISE_ORANGE,
    SUNRISE_DEEP,
    SUNRISE_RED,
]


def _safe_text(value: object) -> str:
    """Escape XML special characters for safe ReportLab Paragraph rendering."""
    return escape(str(value))


def _prose_safe(value: object) -> str:
    """Convert identifiers or prose text cleanly for report readability without dashes."""
    text = str(value)
    text = text.replace("\u2014", ", ").replace("\u2013", " to ").replace("_", " ")
    return _safe_text(text)


def _format_dt(dt: datetime | None) -> str:
    if dt is None:
        return "Not recorded"
    dt_utc = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return dt_utc.strftime("%Y/%m/%d %H:%M UTC")


def render_pixel_logo_png(cell_size: int = 8) -> bytes:
    """Render a crisp pixel art Cheesestral cheese wedge icon using flat sunrise bands."""
    grid_size = 16
    scale = max(2, int(cell_size))
    img = Image.new("RGB", (grid_size, grid_size), (20, 20, 20))
    draw = ImageDraw.Draw(img)

    # Strict 90 degree square pixel wedge rows (x_start, x_end inclusive)
    wedge_rows: dict[int, tuple[int, int]] = {
        3: (10, 12),
        4: (8, 12),
        5: (6, 13),
        6: (4, 13),
        7: (2, 13),
        8: (2, 13),
        9: (2, 13),
        10: (2, 13),
        11: (2, 13),
        12: (2, 13),
    }

    # Three neat square Swiss hole cutouts hinting at an M silhouette
    holes = {
        (5, 8),
        (5, 9),
        (8, 10),
        (8, 11),
        (11, 8),
        (11, 9),
    }

    for y, (x0, x1) in wedge_rows.items():
        band_idx = min(len(SUNRISE_BANDS) - 1, (y - 3) // 2)
        fill_hex = SUNRISE_BANDS[band_idx]
        for x in range(x0, x1 + 1):
            if (x, y) not in holes:
                draw.point((x, y), fill=fill_hex)

    upscaled = img.resize((grid_size * scale, grid_size * scale), resample=Image.Resampling.NEAREST)
    buf = io.BytesIO()
    upscaled.save(buf, format="PNG")
    return buf.getvalue()


def _make_thumbnail(path_str: str | None, max_px: int = 240) -> io.BytesIO | None:
    """Load and resize an image into an in memory PNG buffer if the path exists."""
    if not path_str:
        return None
    path = Path(path_str)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_px, max_px), resample=Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            buf.seek(0)
            return buf
    except Exception:
        return None


def _draw_page_chrome(canvas, doc) -> None:
    """Draw a minimal Swiss header sunrise bar and footer on every page."""
    canvas.saveState()
    page_w, page_h = letter
    bar_h = 4
    seg_w = page_w / len(SUNRISE_BANDS)
    for idx, hex_color in enumerate(SUNRISE_BANDS):
        canvas.setFillColor(colors.HexColor(hex_color))
        canvas.rect(idx * seg_w, page_h - bar_h, seg_w + 0.5, bar_h, stroke=0, fill=1)

    canvas.setStrokeColor(BORDER_WARM)
    canvas.setLineWidth(0.6)
    canvas.line(0.6 * inch, 0.5 * inch, page_w - 0.6 * inch, 0.5 * inch)

    canvas.setFillColor(INK_MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(0.6 * inch, 0.34 * inch, "Cheesestral Aging Cave Compliance Record (FSMA and HACCP Ready)")
    canvas.drawRightString(page_w - 0.6 * inch, 0.34 * inch, f"Page {doc.page}")
    canvas.restoreState()


def export_haccp_pdf(
    summary: ComplianceSummary,
    output_path: Path | str | None = None,
    cave: CaveConfig | None = None,
    forecast: ForecastResult | None = None,
    facility_name: str = "Cheesestral Aging Facility",
) -> bytes:
    """Generate an audit ready HACCP and FSMA PDF report and return its bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title=f"Cheesestral HACCP Report {summary.cave_name}",
        author=facility_name,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CheesestralTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=22,
        textColor=INK_DARK,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "CheesestralSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=INK_MUTED,
        spaceAfter=4,
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=INK_DARK,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCopy",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12,
        textColor=INK_DARK,
    )
    small_style = ParagraphStyle(
        "SmallCopy",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=INK_MUTED,
    )
    kpi_label_style = ParagraphStyle(
        "KpiLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9,
        textColor=INK_MUTED,
    )
    kpi_value_style = ParagraphStyle(
        "KpiValue",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=INK_DARK,
    )
    kpi_sub_style = ParagraphStyle(
        "KpiSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=INK_MUTED,
    )

    story: list = []

    # 1. Header Banner with Pixel Art Cheesestral Logo
    logo_buf = io.BytesIO(render_pixel_logo_png(cell_size=8))
    logo_img = RLImage(logo_buf, width=0.72 * inch, height=0.72 * inch)
    generated_at = datetime.now(timezone.utc)
    header_text = [
        Paragraph("CHEESESTRAL", ParagraphStyle("Brand", parent=small_style, fontName="Helvetica-Bold", fontSize=8.5, textColor=BRAND_ORANGE, spaceAfter=1)),
        Paragraph("HACCP and FSMA Compliance Report", title_style),
        Paragraph(
            f"{_prose_safe(facility_name)} | Cave: {_prose_safe(summary.cave_name)} | "
            f"Period: {_format_dt(summary.period_start)} to {_format_dt(summary.period_end)}",
            subtitle_style,
        ),
        Paragraph(f"Generated: {_format_dt(generated_at)} | Record integrity: Local SQLite archive", small_style),
    ]
    header_table = Table([[logo_img, header_text]], colWidths=[0.9 * inch, 6.4 * inch])
    header_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, -1), PAPER_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_WARM),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 10))

    # 2. Facility and Cave Specifications
    story.append(Paragraph("1. Facility and Cave Specifications", section_style))
    cave_style_label = _prose_safe(cave.cheese_style) if cave else "Artisan cave aging"
    temp_spec = (
        f"{cave.target_temp_c:.1f} C (tolerance plus or minus {cave.temp_tolerance_c:.1f} C)"
        if cave
        else "Configured in local database"
    )
    has_humidity = bool(getattr(cave, "has_humidity", True)) if cave else True
    rh_spec = (
        f"{cave.target_rh_pct:.1f}% (tolerance plus or minus {cave.rh_tolerance_pct:.1f}%)"
        if (cave and has_humidity)
        else ("Not instrumented" if cave else "Configured in local database")
    )
    coords = (
        f"{cave.latitude:.4f}, {cave.longitude:.4f}"
        if (cave and cave.latitude is not None and cave.longitude is not None)
        else "Not specified"
    )
    wall_thermal = float(getattr(cave, "wall_thermal_factor", cave.wall_u_factor)) if cave else 0.06
    wall_lag = float(getattr(cave, "wall_thermal_lag_hours", 12.0)) if cave else 12.0
    wall_spec = f"{wall_thermal:.2f} (dimensionless interior factor)"
    lag_spec = f"{wall_lag:.1f} hours"
    sensors = ", ".join(_prose_safe(s) for s in cave.sensor_ids) if cave and cave.sensor_ids else "All linked probes"

    spec_rows = [
        [Paragraph("<b>Facility</b>", body_style), Paragraph(_prose_safe(facility_name), body_style), Paragraph("<b>Cave Name</b>", body_style), Paragraph(_prose_safe(summary.cave_name), body_style)],
        [Paragraph("<b>Cave Code</b>", body_style), Paragraph(_prose_safe(summary.cave_id), body_style), Paragraph("<b>Cheese Style</b>", body_style), Paragraph(cave_style_label, body_style)],
        [Paragraph("<b>Temperature Target</b>", body_style), Paragraph(temp_spec, body_style), Paragraph("<b>Humidity Target</b>", body_style), Paragraph(rh_spec, body_style)],
        [Paragraph("<b>Site Coordinates</b>", body_style), Paragraph(coords, body_style), Paragraph("<b>Total Readings</b>", body_style), Paragraph(str(summary.total_readings), body_style)],
        [Paragraph("<b>Wall Thermal Factor</b>", body_style), Paragraph(wall_spec, body_style), Paragraph("<b>Thermal Lag</b>", body_style), Paragraph(lag_spec, body_style)],
        [Paragraph("<b>Active Probes</b>", body_style), Paragraph(sensors, body_style), Paragraph("<b>Dataset Source</b>", body_style), Paragraph(_prose_safe(getattr(cave, "dataset_source", "Local telemetry archive")) if cave else "Local telemetry archive", body_style)],
    ]
    spec_table = Table(spec_rows, colWidths=[1.35 * inch, 2.3 * inch, 1.35 * inch, 2.3 * inch])
    spec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), PANEL_BG),
                ("BACKGROUND", (2, 0), (2, -1), PANEL_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_WARM),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(spec_table)

    # 3. Compliance KPI Cards and Telemetry Summary
    story.append(Paragraph("2. Temperature and Humidity Compliance KPIs", section_style))
    real_alerts = [a for a in summary.alerts if not bool(getattr(a, "simulated", False))]
    total_alerts = len(real_alerts)
    acked_alerts = sum(1 for a in real_alerts if a.acknowledged)
    open_alerts = total_alerts - acked_alerts

    kpi_cells = [
        [
            Paragraph("TEMP IN SPEC", kpi_label_style),
            Paragraph("RH IN SPEC", kpi_label_style),
            Paragraph("TEMP RANGE", kpi_label_style),
            Paragraph("RH RANGE", kpi_label_style),
            Paragraph("ALERT LOG", kpi_label_style),
        ],
        [
            Paragraph(f"{summary.in_spec_temp_pct:.1f}%", kpi_value_style),
            Paragraph(f"{summary.in_spec_rh_pct:.1f}%" if has_humidity else "Not instrumented", ParagraphStyle("RhKpi", parent=kpi_value_style, fontSize=15 if has_humidity else 10.5)),
            Paragraph(f"{summary.min_temp_c:.1f} to {summary.max_temp_c:.1f} C", ParagraphStyle("RangeT", parent=kpi_value_style, fontSize=11.5)),
            Paragraph(f"{summary.min_rh_pct:.1f} to {summary.max_rh_pct:.1f}%" if has_humidity else "Not instrumented", ParagraphStyle("RangeR", parent=kpi_value_style, fontSize=11.5 if has_humidity else 10.5)),
            Paragraph(f"{open_alerts} open", ParagraphStyle("AlertsK", parent=kpi_value_style, fontSize=13, textColor=BRAND_RED if open_alerts > 0 else GOOD_GREEN)),
        ],
        [
            Paragraph("Target band adherence", kpi_sub_style),
            Paragraph("Moisture band adherence" if has_humidity else "Humidity sensor absent", kpi_sub_style),
            Paragraph(f"{summary.total_readings} telemetry points", kpi_sub_style),
            Paragraph("Observed cave envelope" if has_humidity else "Temperature only site", kpi_sub_style),
            Paragraph(f"{acked_alerts} acknowledged of {total_alerts}", kpi_sub_style),
        ],
    ]
    kpi_table = Table(kpi_cells, colWidths=[1.46 * inch] * 5)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PAPER_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_WARM),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_WARM),
                ("LINEABOVE", (0, 0), (-1, 0), 2.0, BRAND_ORANGE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_table)

    # 4. Excursion and Corrective Action Audit Table
    story.append(Paragraph("3. Excursion and Corrective Action Audit Table", section_style))
    if real_alerts:
        alert_rows = [
            [
                Paragraph("<b>Timestamp</b>", body_style),
                Paragraph("<b>Severity</b>", body_style),
                Paragraph("<b>Category and Event</b>", body_style),
                Paragraph("<b>Lead Time</b>", body_style),
                Paragraph("<b>Status</b>", body_style),
                Paragraph("<b>Corrective Action</b>", body_style),
            ]
        ]
        for alert in real_alerts:
            lead_str = f"{alert.lead_time_hours:.1f} h" if alert.lead_time_hours is not None else "Active"
            status_str = "Acknowledged" if alert.acknowledged else "Open"
            occ_count = int(getattr(alert, "occurrence_count", 1) or 1)
            if occ_count > 1:
                status_str = f"{status_str}<br/>({occ_count} occurrences)"
            action_str = _prose_safe(alert.corrective_action) if alert.corrective_action else "Pending operator review"
            cat_label = _prose_safe(alert.category)
            sev_color = BRAND_RED if alert.severity == "critical" else (BRAND_AMBER if alert.severity == "warning" else INK_MUTED)
            alert_rows.append(
                [
                    Paragraph(_format_dt(alert.created_at), small_style),
                    Paragraph(f"<b>{_prose_safe(alert.severity.upper())}</b>", ParagraphStyle("Sev", parent=small_style, textColor=sev_color)),
                    Paragraph(f"<b>{_prose_safe(alert.title)}</b><br/>{cat_label}", small_style),
                    Paragraph(lead_str, small_style),
                    Paragraph(status_str, small_style),
                    Paragraph(action_str, small_style),
                ]
            )
        alert_table = Table(
            alert_rows,
            colWidths=[1.08 * inch, 0.72 * inch, 1.8 * inch, 0.65 * inch, 0.85 * inch, 2.2 * inch],
            repeatRows=1,
        )
        alert_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), INK_DARK),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER_BG, PANEL_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.45, BORDER_WARM),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(alert_table)
    else:
        story.append(Paragraph("No excursions or early warning alerts were recorded during this period.", body_style))

    # 5. Timestral 24h to 48h Risk Summary
    story.append(Paragraph("4. Timestral Predictive Risk Summary", section_style))
    if forecast is not None:
        max_temp_p90 = max(forecast.temp_forecast.p90) if forecast.temp_forecast.p90 else 0.0
        min_temp_p10 = min(forecast.temp_forecast.p10) if forecast.temp_forecast.p10 else 0.0
        max_rh_p90 = max(forecast.rh_forecast.p90) if forecast.rh_forecast.p90 else 0.0
        min_rh_p10 = min(forecast.rh_forecast.p10) if forecast.rh_forecast.p10 else 0.0
        min_margin = min(forecast.condensation_margin_p90_c) if forecast.condensation_margin_p90_c else 0.0
        risk_label = "Critical condensation risk" if min_margin < 0.5 else ("Elevated condensation watch" if min_margin < 1.5 else "Low risk within spec")
        cov_label = "Weather covariates applied" if forecast.used_covariates else "Internal telemetry only"

        fc_rows = [
            [Paragraph("<b>Model Engine</b>", body_style), Paragraph(_prose_safe(forecast.model_used), body_style), Paragraph("<b>Horizon</b>", body_style), Paragraph(f"{forecast.horizon_hours} hours ({forecast.step_minutes} minute steps)", body_style)],
            [Paragraph("<b>Covariates</b>", body_style), Paragraph(cov_label, body_style), Paragraph("<b>Inference Time</b>", body_style), Paragraph(f"{forecast.inference_ms:.1f} ms on local hardware", body_style)],
            [Paragraph("<b>Temp Envelope (P10 to P90)</b>", body_style), Paragraph(f"{min_temp_p10:.1f} to {max_temp_p90:.1f} C", body_style), Paragraph("<b>RH Envelope (P10 to P90)</b>", body_style), Paragraph(f"{min_rh_p10:.1f} to {max_rh_p90:.1f}%", body_style)],
            [Paragraph("<b>Min Condensation Margin P90</b>", body_style), Paragraph(f"{min_margin:.2f} C", body_style), Paragraph("<b>Forecast Risk Rating</b>", body_style), Paragraph(f"<b>{risk_label}</b>", body_style)],
        ]
        fc_table = Table(fc_rows, colWidths=[1.8 * inch, 1.85 * inch, 1.8 * inch, 1.85 * inch])
        fc_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), PANEL_BG),
                    ("BACKGROUND", (2, 0), (2, -1), PANEL_BG),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_WARM),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(fc_table)
    else:
        story.append(Paragraph("No Timestral forecast snapshot was attached to this export.", body_style))

    # 6. Pixtral Visual Rind and Aging Log Summaries
    story.append(Paragraph("5. Visual Rind and Aging Log Summaries", section_style))
    if summary.rind_audits:
        for audit in summary.rind_audits:
            findings_html = "<br/>".join(f"• {_prose_safe(item)}" for item in audit.findings) if audit.findings else "No notable visual anomalies logged."
            info_para = Paragraph(
                f"<b>Batch {_prose_safe(audit.batch_id)}</b> | Day {audit.day_start} to Day {audit.day_current} | "
                f"Mode: {_prose_safe(audit.camera_mode)} | Provider: {_prose_safe(audit.provider_used)} | "
                f"Surface change score: <b>{audit.surface_change_score:.1f} / 100</b><br/>"
                f"{_prose_safe(audit.summary)}<br/>{findings_html}<br/>"
                f"<i>{_prose_safe(audit.disclaimer)}</i>",
                small_style,
            )

            before_buf = _make_thumbnail(audit.image_before_path, max_px=180)
            after_buf = _make_thumbnail(audit.image_after_path, max_px=180)
            thumbs: list = []
            if before_buf is not None:
                thumbs.append(RLImage(before_buf, width=0.9 * inch, height=0.9 * inch))
            if after_buf is not None:
                thumbs.append(RLImage(after_buf, width=0.9 * inch, height=0.9 * inch))

            if thumbs:
                row_data = [[info_para] + thumbs]
                col_w = [7.3 * inch - len(thumbs) * 1.0 * inch] + [1.0 * inch] * len(thumbs)
            else:
                row_data = [[info_para]]
                col_w = [7.3 * inch]

            audit_card = Table(row_data, colWidths=col_w)
            audit_card.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), PAPER_BG),
                        ("BOX", (0, 0), (-1, -1), 0.6, BORDER_WARM),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(audit_card)
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No visual rind inspection audits were attached during this reporting period.", body_style))

    # 7. QA Signoff Block
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.7, color=BORDER_WARM))
    story.append(Spacer(1, 6))
    signoff_table = Table(
        [
            [
                Paragraph("<b>Quality Assurance Reviewer:</b> ____________________________", small_style),
                Paragraph("<b>Date Reviewed:</b> __________________", small_style),
            ],
            [
                Paragraph("Record retained under local preventive controls verification procedures.", small_style),
                Paragraph("Signature: _______________________", small_style),
            ],
        ],
        colWidths=[4.3 * inch, 3.0 * inch],
    )
    signoff_table.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(signoff_table)

    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    pdf_bytes = buffer.getvalue()

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(pdf_bytes)

    return pdf_bytes
