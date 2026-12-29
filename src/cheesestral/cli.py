"""Command line interface for Cheesestral local climate intelligence."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

import httpx
import uvicorn

from cheesestral.api.state import AppState, apply_fault_scenario
from cheesestral.compliance import haccp
from cheesestral.compliance.pdf_export import export_haccp_pdf
from cheesestral.config import (
    CHEESE_FACTORY_DIR,
    DEFAULT_CAVES,
    WEATHER_CACHE_DIR,
    ZENODO_API_URL,
    ZENODO_DIR,
    ZENODO_HVAC_API_URL,
    ZENODO_HVAC_DIR,
    ensure_directories,
    get_settings,
)
from cheesestral.edge.collector import EdgeCollectorDaemon, WatchedFolderCollector
from cheesestral.edge.notifier import AlertDispatcher
from cheesestral.edge.watchdog import evaluate_site_heartbeats
from cheesestral.forecasting.backtest import run_rolling_backtest
from cheesestral.forecasting.detectors import run_all_detectors
from cheesestral.forecasting.icl import (
    bootstrap_site_event_labels,
    classify_event_window,
    reconstruct_outage_gaps,
)
from cheesestral.ingestion.datasets import (
    AHU03_EXTRACTED_CSV,
    AHU03_XLSX_NAME,
    get_dataset_date_bounds,
    load_cave_telemetry,
)
from cheesestral.ingestion.weather import fetch_historical_weather, load_cached_weather
from cheesestral.vision.pixtral_addon import get_sample_rind_paths, inspect_rind

DEFAULT_CLI_CAVE: str = "hohenheim-cold-room"


def _download_zenodo_record(api_url: str, target_dir: Path, force: bool = False) -> None:
    """Download CSV, XLSX, or ZIP assets for a Zenodo record."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        meta_resp = client.get(api_url)
        meta_resp.raise_for_status()
        metadata = meta_resp.json()
        files = metadata.get("files") or []
        for item in files:
            key = str(item.get("key") or "")
            links = item.get("links") or {}
            dl_url = links.get("self")
            if not dl_url or not key:
                continue
            target = target_dir / key
            if target.exists() and not force:
                continue
            if key.lower().endswith((".zip", ".csv", ".xlsx")):
                with client.stream("GET", dl_url) as stream:
                    stream.raise_for_status()
                    with target.open("wb") as handle:
                        for chunk in stream.iter_bytes():
                            handle.write(chunk)
                if key.lower().endswith(".zip"):
                    with zipfile.ZipFile(target, "r") as zf:
                        zf.extractall(target_dir)


def _download_cheese_factory_if_needed(force: bool = False) -> bool:
    """Download the real cheese factory WIP CSV from GitHub when absent or forced."""
    CHEESE_FACTORY_DIR.mkdir(parents=True, exist_ok=True)
    csv_target = CHEESE_FACTORY_DIR / "SensorData_1min_202108022132.csv"
    readme_target = CHEESE_FACTORY_DIR / "README.md"
    raw_base = "https://raw.githubusercontent.com/cnrd-dev/cheese-factory/HEAD"
    if not csv_target.exists() or force:
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            with client.stream("GET", f"{raw_base}/data/SensorData_1min_202108022132.csv") as stream:
                stream.raise_for_status()
                with csv_target.open("wb") as handle:
                    for chunk in stream.iter_bytes():
                        handle.write(chunk)
            if not readme_target.exists() or force:
                r = client.get(f"{raw_base}/README.md")
                if r.status_code == 200:
                    readme_target.write_bytes(r.content)
    return csv_target.exists()


def _download_datasets_if_needed(force: bool = False) -> tuple[list[Path], bool, bool]:
    """Verify or fetch Zenodo 15130001, Zenodo 23401404, and Cheese Factory WIP datasets."""
    ensure_directories()
    sensor_files = sorted(ZENODO_DIR.glob("SENSOR*_preprocessed.csv"))
    if not sensor_files or force:
        _download_zenodo_record(ZENODO_API_URL, ZENODO_DIR, force=force)
        sensor_files = sorted(ZENODO_DIR.glob("SENSOR*_preprocessed.csv"))

    ahu03_csv = ZENODO_HVAC_DIR / AHU03_EXTRACTED_CSV
    ahu03_xlsx = ZENODO_HVAC_DIR / AHU03_XLSX_NAME
    if (not ahu03_csv.exists() and not ahu03_xlsx.exists()) or force:
        _download_zenodo_record(ZENODO_HVAC_API_URL, ZENODO_HVAC_DIR, force=force)
    ahu03_ready = ahu03_csv.exists() or ahu03_xlsx.exists()
    cf_ready = _download_cheese_factory_if_needed(force=force)
    return sensor_files, ahu03_ready, cf_ready


def _invoke_forecast(
    engine: Any,
    cave: Any,
    telemetry: list[Any],
    weather: list[Any] | None,
    horizon_hours: int,
    backend: str,
    use_weather_covariates: bool,
) -> Any:
    """Invoke TimestralEngine.forecast cleanly with optional weather toggle."""
    kwargs: dict[str, Any] = {
        "cave": cave,
        "telemetry": telemetry,
        "weather": weather if (weather and use_weather_covariates) else None,
        "horizon_hours": horizon_hours,
        "backend": backend,
    }
    try:
        return engine.forecast(**kwargs, use_weather_covariates=use_weather_covariates)
    except TypeError:
        return engine.forecast(**kwargs)


def _invoke_detectors(cave: Any, forecast: Any, telemetry: list[Any], simulated: bool) -> list[Any]:
    """Invoke run_all_detectors propagating the simulated isolation flag."""
    try:
        return run_all_detectors(
            cave=cave,
            forecast=forecast,
            telemetry=telemetry,
            simulated=simulated,
        )
    except TypeError:
        alerts = run_all_detectors(cave=cave, forecast=forecast, telemetry=telemetry)
        if simulated:
            return [a.model_copy(update={"simulated": True}) for a in alerts]
        return alerts


def _cmd_download_data(args: argparse.Namespace) -> int:
    sensor_files, ahu03_ready, cf_ready = _download_datasets_if_needed(force=args.force)
    print(f"Zenodo 15130001 cold storage files ready: {len(sensor_files)} in {ZENODO_DIR}")
    print(f"Zenodo 23401404 AHU03 dataset ready: {ahu03_ready} in {ZENODO_HVAC_DIR}")
    print(f"Cheese factory WIP dataset ready: {cf_ready} in {CHEESE_FACTORY_DIR}")

    for cave in DEFAULT_CAVES:
        if not cave.has_matched_weather:
            print(f"No matched outdoor weather coordinates published for {cave.cave_id}; skipping weather fetch.")
            continue
        cached = load_cached_weather(cave.cave_id, cache_dir=WEATHER_CACHE_DIR)
        if cached and not args.force:
            print(
                f"Weather cache ready for {cave.cave_id}: {len(cached)} hourly rows"
            )
            continue
        if cave.latitude is None or cave.longitude is None:
            print(f"Site {cave.cave_id} uses local measured ambient temperature; skipping external fetch.")
            continue
        telemetry = load_cave_telemetry(cave.cave_id, zenodo_dir=ZENODO_DIR, hvac_dir=ZENODO_HVAC_DIR)
        start_dt, end_dt = get_dataset_date_bounds(telemetry)
        points = fetch_historical_weather(
            cave_id=cave.cave_id,
            start_date=start_dt.date(),
            end_date=end_dt.date(),
            latitude=cave.latitude,
            longitude=cave.longitude,
            cache_dir=WEATHER_CACHE_DIR,
            prefer_cache=not args.force,
        )
        print(f"Fetched weather covariates for {cave.cave_id}: {len(points)} hourly rows")

    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    print(f"SQLite store initialized at {db_path}")
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    cave = state.get_cave_or_raise(args.cave)
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    if not telemetry:
        print(f"No telemetry available for site {cave.cave_id}", file=sys.stderr)
        return 1

    is_simulated = args.scenario != "none"
    scenario_points = apply_fault_scenario(telemetry, args.scenario)
    use_weather = bool(not args.no_weather and cave.has_matched_weather)
    weather = state.get_cave_weather(cave) if use_weather else []
    engine = state.get_engine(model_id=args.model)
    forecast = _invoke_forecast(
        engine=engine,
        cave=cave,
        telemetry=scenario_points,
        weather=weather if weather else None,
        horizon_hours=args.horizon,
        backend=args.backend,
        use_weather_covariates=use_weather,
    )
    alerts = _invoke_detectors(
        cave=cave,
        forecast=forecast,
        telemetry=scenario_points,
        simulated=is_simulated,
    )
    if args.save_alerts:
        if is_simulated:
            print("Notice: Simulated fault preview alerts are never saved to the HACCP SQLite store.", file=sys.stderr)
        elif alerts:
            haccp.save_alerts(alerts, db_path=db_path)

    if args.json:
        print(
            json.dumps(
                {
                    "forecast": forecast.model_dump(mode="json"),
                    "alerts": [alert.model_dump(mode="json") for alert in alerts],
                    "simulated": is_simulated,
                },
                indent=2,
            )
        )
        return 0

    print(f"Site: {cave.name} ({cave.cave_id})")
    if is_simulated:
        print("SIMULATION PREVIEW: Synthetic fault overlay active (not logged to HACCP).")
    print(f"Model: {forecast.model_used} | Weather Covariates: {forecast.used_covariates} | Latency: {forecast.inference_ms:.2f} ms")
    p50_rh_text = (
        f"{forecast.rh_forecast.p50[-1]:.2f}%"
        if forecast.rh_forecast.p50
        else "not instrumented"
    )
    p50_dp_text = (
        f"{forecast.dew_point_forecast.p50[-1]:.2f} C"
        if forecast.dew_point_forecast.p50
        else "not instrumented"
    )
    margin_text = (
        f"{min(forecast.condensation_margin_p90_c):.2f} C"
        if forecast.condensation_margin_p90_c
        else "not instrumented"
    )
    print(
        f"Horizon: {forecast.horizon_hours} hours | Final P50 Temp: {forecast.temp_forecast.p50[-1]:.2f} C "
        f"| Final P50 RH: {p50_rh_text} "
        f"| Final P50 Dew Point: {p50_dp_text} "
        f"| Min Condensation Margin P90: {margin_text}"
    )
    print(f"Alerts detected: {len(alerts)}")
    for alert in alerts:
        lead = f"{alert.lead_time_hours:.1f} h" if alert.lead_time_hours is not None else "immediate"
        sim_tag = " [SIMULATED]" if getattr(alert, "simulated", False) else ""
        print(f"  [{alert.severity.upper()}]{sim_tag} {alert.title} (lead time: {lead})")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    cave = state.get_cave_or_raise(args.cave)
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    weather = state.get_cave_weather(cave) if cave.has_matched_weather else []
    report = run_rolling_backtest(
        cave=cave,
        telemetry=telemetry if telemetry else None,
        weather=weather if weather else None,
        windows=args.windows,
        backend=args.backend,
    )

    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 0

    print(f"Backtest Report: {cave.name} ({cave.cave_id})")
    print(f"Model: {report.model_used} vs {report.baseline_model}")
    print(f"Dataset: {report.dataset_source} | Weather: {report.weather_source} | Windows: {report.windows_evaluated}")
    print(
        f"Temperature: MAE {report.temp_mae_c:.4f} C (baseline {report.baseline_temp_mae_c:.4f} C) "
        f"| RMSE {report.temp_rmse_c:.4f} C | Pinball {getattr(report, 'temp_pinball_loss', 0.0):.4f} "
        f"| Coverage 80%: {report.temp_coverage_80_pct:.2f}% | Width {getattr(report, 'temp_interval_width_c', 0.0):.4f} C"
    )
    print(
        f"Humidity: MAE {report.rh_mae_pct:.4f}% (baseline {report.baseline_rh_mae_pct:.4f}%) "
        f"| RMSE {report.rh_rmse_pct:.4f}% | Pinball {getattr(report, 'rh_pinball_loss', 0.0):.4f} "
        f"| Coverage 80%: {report.rh_coverage_80_pct:.2f}% | Width {getattr(report, 'rh_interval_width_pct', 0.0):.4f}%"
    )
    print(
        f"Dew Point: MAE {getattr(report, 'dp_mae_c', 0.0):.4f} C "
        f"| RMSE {getattr(report, 'dp_rmse_c', 0.0):.4f} C | Pinball {getattr(report, 'dp_pinball_loss', 0.0):.4f} "
        f"| Coverage 80%: {getattr(report, 'dp_coverage_80_pct', 0.0):.2f}% | Width {getattr(report, 'dp_interval_width_c', 0.0):.4f} C"
    )

    ablations = getattr(report, "ablations", []) or []
    if ablations:
        print("Ablation Comparison:")
        for row in ablations:
            print(
                f"  {row.get('name', 'model')}: Temp MAE {row.get('temp_mae_c', 0.0):.4f} C "
                f"| RH MAE {row.get('rh_mae_pct', 0.0):.4f}% "
                f"| Dew MAE {row.get('dp_mae_c', 0.0):.4f} C "
                f"| Temp Cov {row.get('temp_coverage_80_pct', 0.0):.1f}% "
                f"| Avg Latency {row.get('inference_ms_avg', 0.0):.1f} ms"
            )

    fprs = getattr(report, "clean_false_positive_rates", {}) or {}
    if fprs:
        fpr_text = ", ".join(f"{k}: {v:.1f}%" for k, v in fprs.items())
        print(f"Clean False Positive Rates: {fpr_text}")

    detected = sum(1 for item in report.fault_scenarios if item.get("detected"))
    print(f"Fault scenarios detected: {detected}/{len(report.fault_scenarios)}")
    for item in report.fault_scenarios:
        name = item.get("scenario", "unknown")
        flag = "detected" if item.get("detected") else "missed"
        pre_lead = item.get("pre_breach_lead_time_hours")
        lead = item.get("lead_time_hours")
        if isinstance(pre_lead, (int, float)):
            lead_text = f"pre breach {pre_lead:.2f} h"
        elif isinstance(lead, (int, float)):
            lead_text = f"lead {lead:.2f} h"
        else:
            lead_text = "not reported"
        print(f"  {name}: {flag} ({lead_text})")

    real_eval = getattr(report, "real_event_evaluation", None)
    if real_eval:
        print(f"Real Event Evaluation: {json.dumps(real_eval)}")
    return 0


def _cmd_export_haccp(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    cave = state.get_cave_or_raise(args.cave)
    summary = haccp.build_compliance_summary(cave_id=cave.cave_id, days=args.days, db_path=db_path)

    forecast = None
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    if telemetry:
        try:
            use_weather = cave.has_matched_weather
            weather = state.get_cave_weather(cave) if use_weather else []
            forecast = _invoke_forecast(
                engine=state.get_engine(),
                cave=cave,
                telemetry=telemetry,
                weather=weather if weather else None,
                horizon_hours=24,
                backend="auto",
                use_weather_covariates=use_weather,
            )
        except Exception:
            forecast = None

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = export_haccp_pdf(
        summary=summary,
        output_path=output_path,
        cave=cave,
        forecast=forecast,
        facility_name="Cheesestral Aging Facility",
    )
    print(f"Exported HACCP PDF to {output_path} ({len(pdf_bytes)} bytes)")
    return 0


def _cmd_inspect_rind(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    cave = state.get_cave_or_raise(args.cave)

    if args.use_sample or not args.after:
        sample_before, sample_after = get_sample_rind_paths()
        before_path: Path | None = Path(args.before) if args.before else sample_before
        after_path = Path(args.after) if args.after else sample_after
    else:
        before_path = Path(args.before) if args.before else None
        after_path = Path(args.after)

    record = inspect_rind(
        cave_id=cave.cave_id,
        batch_id=args.batch,
        image_after_path=after_path,
        image_before_path=before_path,
        camera_mode=args.mode,
        day_start=args.day_start,
        day_current=args.day_current,
        provider=args.provider,
    )
    haccp.save_rind_audit(record, db_path=db_path)

    if args.json:
        print(json.dumps(record.model_dump(mode="json"), indent=2))
        return 0

    print(f"Rind Audit Saved: {record.id}")
    print(f"Site: {cave.cave_id} | Batch: {record.batch_id} | Mode: {record.camera_mode} | Provider: {record.provider_used}")
    print(f"Day {record.day_start} to Day {record.day_current} | Surface change score: {record.surface_change_score:.2f}")
    print(f"Summary: {record.summary}")
    for finding in record.findings:
        print(f"  Finding: {finding}")
    print(record.disclaimer)
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    settings = get_settings()
    watch_dir = Path(args.watch_dir) if args.watch_dir else settings.watch_dir
    modbus_targets: list[dict[str, Any]] = []
    if args.modbus_host:
        modbus_targets.append(
            {
                "host": args.modbus_host,
                "port": args.modbus_port,
                "cave_id": DEFAULT_CLI_CAVE,
            }
        )
    dispatcher = AlertDispatcher(settings=settings) if args.notify else None
    caves = haccp.list_caves(db_path=db_path)
    daemon = EdgeCollectorDaemon(
        caves=caves,
        watch_collector=WatchedFolderCollector(watch_dir),
        modbus_targets=modbus_targets,
        dispatcher=dispatcher,
        interval_seconds=args.interval,
        db_path=db_path,
    )
    if args.once:
        summary = daemon.run_cycle()
        print(json.dumps(summary, indent=2, default=str))
        return 0
    daemon.start()
    print(f"Edge collector running every {args.interval} seconds watching {watch_dir}")
    try:
        import time

        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        daemon.stop()
        print("Edge collector stopped.")
    return 0


def _cmd_watchdog(args: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    settings = get_settings()
    caves = [state.get_cave_or_raise(args.cave)] if args.cave else haccp.list_caves(db_path=db_path)
    all_alerts: list[Any] = []
    for cave in caves:
        if args.use_latest_anchor:
            stats = haccp.get_telemetry_summary_stats(cave.cave_id, db_path=db_path)
            ref_ts = stats["latest_ts"] or datetime.now(timezone.utc)
        else:
            ref_ts = datetime.now(timezone.utc)
        hbs, alerts = evaluate_site_heartbeats(
            cave,
            reference_time=ref_ts,
            stale_minutes=args.stale_minutes,
            gateway_offline_minutes=settings.gateway_offline_minutes,
            db_path=db_path,
        )
        print(f"Watchdog site {cave.cave_id}: {len(hbs)} probes checked, {len(alerts)} alerts")
        for hb in hbs:
            age = f"{hb.age_minutes:.1f} min" if hb.age_minutes is not None else "no readings"
            print(f"  {hb.sensor_id}: {hb.status} ({age})")
        if alerts:
            haccp.save_alerts(alerts, db_path=db_path)
            all_alerts.extend(alerts)
    if args.notify and all_alerts:
        deliveries = state.get_dispatcher().dispatch(all_alerts, db_path=db_path)
        print(f"Dispatched {len(deliveries)} notification attempts.")
    return 0


def _cmd_test_notify(args: argparse.Namespace) -> int:
    state = AppState()
    db_path = state.ensure_initialized(seed_if_empty=True)
    cave = state.get_cave_or_raise(args.cave)
    channels = [args.channel] if args.channel else None
    records = state.get_dispatcher().send_test_notification(
        cave_id=cave.cave_id,
        channels=channels,
        dry_run=args.dry_run,
        db_path=db_path,
    )
    print(f"Test notifications processed for {cave.cave_id}: {len(records)}")
    for rec in records:
        print(f"  {rec.channel}: {rec.status} ({rec.detail})")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    state = AppState()
    state.ensure_initialized(seed_if_empty=True)
    collector = None
    if args.enable_collector:
        collector = state.get_collector()
        collector.start()
        print("Background edge collector started alongside API server.")
    try:
        uvicorn.run(
            "cheesestral.api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
    finally:
        if collector is not None:
            collector.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser for the cheesestral command line tool."""
    parser = argparse.ArgumentParser(
        prog="cheesestral",
        description="Local first predictive climate intelligence for artisan cheese aging caves.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dl = subparsers.add_parser(
        "download-data",
        help="Verify or download Zenodo datasets and matched Open Meteo covariates.",
    )
    dl.add_argument(
        "--force",
        action="store_true",
        help="Download fresh copies even when local files already exist.",
    )
    dl.set_defaults(func=_cmd_download_data)

    fc = subparsers.add_parser(
        "forecast",
        help="Run a multivariate probabilistic forecast and early warning detection.",
    )
    fc.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    fc.add_argument("--horizon", type=int, default=24, help="Forecast horizon in hours.")
    fc.add_argument(
        "--backend",
        choices=("auto", "timestral", "statistical"),
        default="auto",
        help="Forecasting backend selection.",
    )
    fc.add_argument(
        "--model",
        default=None,
        help="Optional Timestral model identifier override.",
    )
    fc.add_argument(
        "--no-weather",
        action="store_true",
        help="Disable external Open Meteo covariates for ablation testing.",
    )
    fc.add_argument(
        "--scenario",
        choices=(
            "none",
            "compressor_drift",
            "conflict",
            "condensation",
            "hygrometer_drift",
            "incipient_compressor_drift",
            "incipient_conflict",
            "incipient_condensation",
            "incipient_hygrometer_drift",
        ),
        default="none",
        help="Optional synthetic fault overlay scenario for preview only.",
    )
    fc.add_argument(
        "--save-alerts",
        action="store_true",
        help="Persist real non simulated alerts into the local SQLite store.",
    )
    fc.add_argument("--json", action="store_true", help="Print full result as JSON.")
    fc.set_defaults(func=_cmd_forecast)

    bt = subparsers.add_parser(
        "backtest",
        help="Run a rolling origin backtest with ablations and pre breach lead times.",
    )
    bt.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    bt.add_argument("--windows", type=int, default=8, help="Number of rolling windows to evaluate.")
    bt.add_argument(
        "--backend",
        choices=("auto", "timestral", "statistical"),
        default="auto",
        help="Forecasting backend selection.",
    )
    bt.add_argument("--json", action="store_true", help="Print full report as JSON.")
    bt.set_defaults(func=_cmd_backtest)

    pdf = subparsers.add_parser(
        "export-haccp",
        help="Generate an audit ready HACCP and FSMA compliance PDF report.",
    )
    pdf.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    pdf.add_argument("--days", type=int, default=7, help="Reporting period length in days.")
    pdf.add_argument("--output", default="report.pdf", help="Output PDF file path.")
    pdf.set_defaults(func=_cmd_export_haccp)

    rind = subparsers.add_parser(
        "inspect-rind",
        help="Run comparative Day 1 versus Day N visual rind aging inspection.",
    )
    rind.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    rind.add_argument("--batch", default="BATCH_001", help="Cheese batch identifier.")
    rind.add_argument("--before", default=None, help="Path to earlier reference wheel photo.")
    rind.add_argument("--after", default=None, help="Path to current wheel photo.")
    rind.add_argument(
        "--mode",
        choices=("sentinel_camera", "phone_flip", "robot_arm"),
        default="phone_flip",
        help="Camera capture setup.",
    )
    rind.add_argument("--day-start", type=int, default=1, help="Reference aging day number.")
    rind.add_argument("--day-current", type=int, default=21, help="Current aging day number.")
    rind.add_argument(
        "--provider",
        choices=("auto", "local_openai", "mistral_api", "offline_cv"),
        default="auto",
        help="Vision provider selection.",
    )
    rind.add_argument(
        "--use-sample",
        action="store_true",
        help="Use bundled Day 1 and Day 21 sample rind photos.",
    )
    rind.add_argument("--json", action="store_true", help="Print full record as JSON.")
    rind.set_defaults(func=_cmd_inspect_rind)

    srv = subparsers.add_parser(
        "serve",
        help="Start the local Cheesestral web dashboard and REST API server.",
    )
    srv.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    srv.add_argument("--port", type=int, default=8420, help="Bind TCP port.")
    srv.add_argument("--reload", action="store_true", help="Enable automatic code reload.")
    srv.add_argument(
        "--enable-collector",
        action="store_true",
        help="Run the background edge collector loop alongside the API server.",
    )
    srv.set_defaults(func=_cmd_serve)

    col = subparsers.add_parser(
        "collect",
        help="Run the edge telemetry collector for watched folders and optional Modbus TCP.",
    )
    col.add_argument("--once", action="store_true", help="Run a single collection cycle and exit.")
    col.add_argument("--interval", type=int, default=60, help="Polling interval in seconds.")
    col.add_argument("--watch-dir", default=None, help="Directory monitored for CSV or JSON drops.")
    col.add_argument("--modbus-host", default=None, help="Optional Modbus TCP gateway host.")
    col.add_argument("--modbus-port", type=int, default=502, help="Optional Modbus TCP port.")
    col.add_argument("--notify", action="store_true", help="Dispatch alerts detected during polling.")
    col.set_defaults(func=_cmd_collect)

    wd = subparsers.add_parser(
        "watchdog",
        help="Evaluate probe heartbeats and flag stale sensors or offline gateways.",
    )
    wd.add_argument("--cave", default=None, help="Optional single site identifier.")
    wd.add_argument("--stale-minutes", type=int, default=None, help="Override stale sensor threshold.")
    wd.add_argument("--notify", action="store_true", help="Dispatch alerts through configured channels.")
    wd.add_argument(
        "--use-latest-anchor",
        action="store_true",
        help="Anchor heartbeat evaluation to each site latest stored reading.",
    )
    wd.set_defaults(func=_cmd_watchdog)

    tn = subparsers.add_parser(
        "test-notify",
        help="Send a test alert through outbound notification channels.",
    )
    tn.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    tn.add_argument(
        "--channel",
        choices=("local_relay", "gsm_sms", "smtp", "webhook"),
        default=None,
        help="Optional single outbound channel name.",
    )
    tn.add_argument(
        "--dry-run",
        action="store_true",
        help="Log test delivery without firing external hardware or network transports.",
    )
    tn.set_defaults(func=_cmd_test_notify)

    imp = subparsers.add_parser(
        "impute-gaps",
        help="Run read only bidirectional outage imputation via optional timestral-ops.",
    )
    imp.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    imp.add_argument("--model", default=None, help="Optional Timestral model ID override.")
    imp.add_argument("--min-gap-steps", type=int, default=2, help="Minimum consecutive missing steps.")
    imp.add_argument(
        "--simulate-gap-steps",
        type=int,
        default=None,
        help="Optional centered interior gap length to simulate for diagnostic MAE comparison.",
    )
    imp.add_argument("--json", action="store_true", help="Print full report as JSON.")
    imp.set_defaults(func=_cmd_impute_gaps)

    clf = subparsers.add_parser(
        "classify-events",
        help="Classify the latest site window using frozen Timestral embeddings and exact LOO Ridge.",
    )
    clf.add_argument("--cave", default=DEFAULT_CLI_CAVE, help="Target site identifier.")
    clf.add_argument("--model", default=None, help="Optional Timestral model ID override.")
    clf.add_argument(
        "--bootstrap",
        action="store_true",
        help="Seed event labels from real site action logs before classifying.",
    )
    clf.add_argument("--window-steps", type=int, default=32, help="Multivariate window step count.")
    clf.add_argument("--json", action="store_true", help="Print full result as JSON.")
    clf.set_defaults(func=_cmd_classify_events)

    return parser


def _cmd_impute_gaps(args: argparse.Namespace) -> int:
    app_state = AppState()
    db_path = app_state.ensure_initialized()
    cave = app_state.get_cave_or_raise(args.cave)
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    weather = app_state.get_cave_weather(cave) if cave.has_matched_weather else None
    report = reconstruct_outage_gaps(
        cave=cave,
        telemetry=telemetry,
        weather=weather,
        model_id=args.model,
        min_gap_steps=args.min_gap_steps,
        simulate_gap_steps=args.simulate_gap_steps,
    )
    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        print(f"Site: {report.cave_id} | Model: {report.model_used} | Gaps: {len(report.gaps)} | {report.inference_ms:.1f} ms")
        for g in report.gaps:
            mae_info = ""
            if g.bidirectional_mae is not None and g.linear_mae is not None:
                mae_info = f" | Bidir MAE: {g.bidirectional_mae:.4f} vs Linear: {g.linear_mae:.4f}"
            print(f"  {g.metric}: {g.missing_steps} steps ({g.duration_minutes:.0f} min) [{g.strategy}] P90 risk={g.excursion_risk_p90}{mae_info}")
        print(f"Notice: {report.haccp_notice}")
    return 0


def _cmd_classify_events(args: argparse.Namespace) -> int:
    app_state = AppState()
    db_path = app_state.ensure_initialized()
    cave = app_state.get_cave_or_raise(args.cave)
    telemetry = haccp.get_telemetry(cave.cave_id, db_path=db_path)
    if args.bootstrap:
        seeded = bootstrap_site_event_labels(cave, telemetry)
        haccp.save_event_labels(seeded, db_path=db_path)
    labels = haccp.list_event_labels(cave.cave_id, db_path=db_path)
    result = classify_event_window(
        cave=cave,
        telemetry=telemetry,
        labeled_windows=labels,
        model_id=args.model,
        window_steps=args.window_steps,
    )
    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        print(
            f"Site: {result.cave_id} | Predicted: {result.predicted_label} "
            f"({result.confidence * 100:.1f}%) | LOO Acc: {result.loo_accuracy * 100:.1f}% "
            f"| Mode: {result.selected_mode} | {result.inference_ms:.1f} ms"
        )
        print(f"Probabilities: {json.dumps(result.probabilities)}")
        print(f"Note: {result.advisory_note}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the cheesestral console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
