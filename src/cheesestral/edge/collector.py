"""Local field collectors: Modbus TCP, watched folder, push ingest, MQTT, and daemon."""

from __future__ import annotations

import json
import math
import shutil
import socket
import struct
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cheesestral.compliance.haccp import get_cave, insert_telemetry, resolve_open_alerts, save_alerts
from cheesestral.config import DEFAULT_CAVE_MAP, get_settings
from cheesestral.edge.notifier import AlertDispatcher
from cheesestral.edge.watchdog import evaluate_site_heartbeats
from cheesestral.ingestion.sensors import parse_sensor_file
from cheesestral.schemas import AlertEvent, CaveConfig, SensorPushReading, TelemetryPoint


def _as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_dew_point_c(temp_c: float, rh_pct: float) -> float:
    rh = max(0.1, min(100.0, float(rh_pct)))
    a = 17.625
    b = 243.04
    gamma = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return round((b * gamma) / (a - gamma), 3)


def _lookup_cave(cave_id: str, db_path: Path | str | None = None) -> CaveConfig | None:
    cave = get_cave(cave_id, db_path=db_path)
    if cave is not None:
        return cave
    return DEFAULT_CAVE_MAP.get(cave_id)


def _recv_exact(sock: socket.socket, length: int) -> bytes:
    buf = bytearray()
    while len(buf) < length:
        chunk = sock.recv(length - len(buf))
        if not chunk:
            raise ConnectionError("Modbus TCP socket closed before expected bytes arrived.")
        buf.extend(chunk)
    return bytes(buf)


class ModbusTcpReader:
    """Pure Python socket Modbus TCP client for FC03 holding and FC04 input registers."""

    def __init__(
        self,
        host: str,
        port: int = 502,
        unit_id: int = 1,
        timeout: float = 5.0,
        socket_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.unit_id = int(unit_id)
        self.timeout = float(timeout)
        self._socket_factory = socket_factory
        self._tx_id = 0

    def read_registers(
        self,
        address: int,
        count: int,
        function_code: int = 3,
        signed: bool = False,
        scale: float = 1.0,
        offset: float = 0.0,
    ) -> list[float]:
        if function_code not in (3, 4):
            raise ValueError("Modbus function_code must be 3 (holding) or 4 (input).")
        if count <= 0 or count > 125:
            raise ValueError("Modbus register count must be between 1 and 125.")

        self._tx_id = (self._tx_id + 1) & 0xFFFF
        pdu = struct.pack(">BHH", function_code, int(address), int(count))
        mbap = struct.pack(">HHHB", self._tx_id, 0, len(pdu) + 1, self.unit_id)

        conn_ctx = (
            self._socket_factory(self.host, self.port, timeout=self.timeout)
            if self._socket_factory is not None
            else socket.create_connection((self.host, self.port), timeout=self.timeout)
        )
        with conn_ctx as sock:
            sock.settimeout(self.timeout)
            sock.sendall(mbap + pdu)
            header = _recv_exact(sock, 7)
            _rx_tx, _proto, resp_len, _rx_unit = struct.unpack(">HHHB", header)
            body = _recv_exact(sock, max(0, resp_len - 1))

        if not body:
            raise RuntimeError("Empty Modbus TCP response body.")
        rx_fc = body[0]
        if rx_fc & 0x80:
            code = body[1] if len(body) > 1 else -1
            raise RuntimeError(f"Modbus exception response code {code} for function {function_code}.")
        byte_count = body[1]
        reg_bytes = body[2 : 2 + byte_count]
        expected = count * 2
        if len(reg_bytes) < expected:
            raise RuntimeError(f"Truncated Modbus register payload: got {len(reg_bytes)} expected {expected}.")

        if signed:
            raw_vals = struct.unpack(f">{count}h", reg_bytes[:expected])
        else:
            raw_vals = struct.unpack(f">{count}H", reg_bytes[:expected])
        return [round(val * scale + offset, 4) for val in raw_vals]

    def read_sensor_point(
        self,
        cave_id: str,
        sensor_id: str,
        register_map: dict[str, dict[str, Any]],
        timestamp: datetime | None = None,
    ) -> TelemetryPoint:
        """Poll mapped Modbus registers into one TelemetryPoint."""
        values: dict[str, float] = {}
        for field_name, cfg in register_map.items():
            vals = self.read_registers(
                address=int(cfg["address"]),
                count=1,
                function_code=int(cfg.get("function_code", 3)),
                signed=bool(cfg.get("signed", True)),
                scale=float(cfg.get("scale", 0.1)),
                offset=float(cfg.get("offset", 0.0)),
            )
            values[field_name] = vals[0]

        if "temperature_c" not in values:
            raise ValueError("register_map must define temperature_c.")
        temp_c = values["temperature_c"]
        rh_pct = values.get("humidity_rh")
        dew_pt = _compute_dew_point_c(temp_c, rh_pct) if rh_pct is not None else None
        return TelemetryPoint(
            timestamp=_as_utc(timestamp),
            cave_id=cave_id,
            sensor_id=sensor_id,
            temperature_c=temp_c,
            humidity_rh=rh_pct,
            compressor_amps=values.get("compressor_amps"),
            compressor_on=values.get("compressor_on"),
            humidifier_on=values.get("humidifier_on"),
            aux_temp_c=values.get("aux_temp_c"),
            aux_power=values.get("aux_power"),
            dew_point_c=dew_pt,
        )


def ingest_push_readings(
    cave_id: str,
    readings: Sequence[SensorPushReading],
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Ingest live pushed probe readings, derive safe fields, and resolve offline alerts."""
    if not readings:
        return {"ingested_rows": 0, "sensor_ids": [], "resolved_offline_alerts": 0}

    cave = _lookup_cave(cave_id, db_path=db_path)
    rated_amps = getattr(cave, "rated_compressor_amps", None) if cave is not None else None
    points: list[TelemetryPoint] = []
    seen_sensors: set[str] = set()
    latest_ts: datetime | None = None

    for item in readings:
        ts = _as_utc(item.timestamp)
        if latest_ts is None or ts > latest_ts:
            latest_ts = ts
        seen_sensors.add(item.sensor_id)

        comp_on = item.compressor_on
        if comp_on is None and item.compressor_amps is not None and rated_amps and rated_amps > 0:
            comp_on = round(max(0.0, min(1.0, float(item.compressor_amps) / float(rated_amps))), 4)

        dew_pt = (
            _compute_dew_point_c(item.temperature_c, item.humidity_rh)
            if item.humidity_rh is not None
            else None
        )
        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id=item.sensor_id,
                temperature_c=float(item.temperature_c),
                humidity_rh=float(item.humidity_rh) if item.humidity_rh is not None else None,
                compressor_amps=float(item.compressor_amps) if item.compressor_amps is not None else None,
                compressor_on=float(comp_on) if comp_on is not None else None,
                humidifier_on=float(item.humidifier_on) if item.humidifier_on is not None else None,
                aux_temp_c=float(item.aux_temp_c) if item.aux_temp_c is not None else None,
                aux_power=float(item.aux_power) if item.aux_power is not None else None,
                dew_point_c=dew_pt,
            )
        )

    ingested = insert_telemetry(points, db_path=db_path)
    resolved_count = resolve_open_alerts(
        cave_id=cave_id,
        category="gateway_offline",
        resolution_note="Live push telemetry resumed.",
        resolved_at=latest_ts,
        db_path=db_path,
    )
    for sensor_id in sorted(seen_sensors):
        resolved_count += resolve_open_alerts(
            cave_id=cave_id,
            category="sensor_offline",
            sensor_id=sensor_id,
            resolution_note=f"Probe {sensor_id} pushed fresh telemetry.",
            resolved_at=latest_ts,
            db_path=db_path,
        )

    return {
        "ingested_rows": ingested,
        "sensor_ids": sorted(seen_sensors),
        "resolved_offline_alerts": resolved_count,
    }


class WatchedFolderCollector:
    """Monitors a local drop folder for CSV and JSON sensor exports."""

    def __init__(
        self,
        watch_dir: Path | str | None = None,
        default_cave_id: str = "hohenheim-cold-room",
    ) -> None:
        self.watch_dir = Path(watch_dir or get_settings().watch_dir)
        self.default_cave_id = default_cave_id
        self.processed_dir = self.watch_dir / "processed"
        self.failed_dir = self.watch_dir / "failed"

    def _move_unique(self, src: Path, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / src.name
        if target.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            target = dest_dir / f"{src.stem}_{stamp}{src.suffix}"
        shutil.move(str(src), str(target))
        return target

    def scan_once(
        self,
        cave_id: str | None = None,
        db_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Parse and ingest every pending CSV or JSON file in the watched folder."""
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        target_cave = cave_id or self.default_cave_id
        processed_files: list[str] = []
        failed_files: list[str] = []
        ingested_rows = 0
        resolved_alerts = 0

        candidates = sorted(
            path
            for path in self.watch_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".csv", ".json")
        )
        for path in candidates:
            try:
                points = parse_sensor_file(path, cave_id=target_cave, fmt="auto")
                if not points:
                    raise ValueError("Parsed zero telemetry rows.")
                ingested_rows += insert_telemetry(points, db_path=db_path)
                sensors = sorted({pt.sensor_id for pt in points})
                latest_ts = max(_as_utc(pt.timestamp) for pt in points)
                resolved_alerts += resolve_open_alerts(
                    cave_id=target_cave,
                    category="gateway_offline",
                    resolution_note=f"Watched folder ingested {path.name}.",
                    resolved_at=latest_ts,
                    db_path=db_path,
                )
                for sid in sensors:
                    resolved_alerts += resolve_open_alerts(
                        cave_id=target_cave,
                        category="sensor_offline",
                        sensor_id=sid,
                        resolution_note=f"Watched folder ingested {path.name} for {sid}.",
                        resolved_at=latest_ts,
                        db_path=db_path,
                    )
                self._move_unique(path, self.processed_dir)
                processed_files.append(path.name)
            except Exception:
                self._move_unique(path, self.failed_dir)
                failed_files.append(path.name)

        return {
            "processed_files": processed_files,
            "failed_files": failed_files,
            "ingested_rows": ingested_rows,
            "resolved_offline_alerts": resolved_alerts,
        }


class MqttSubscriberAdapter:
    """Optional MQTT subscriber wrapping paho.mqtt.client when installed."""

    def __init__(
        self,
        broker_host: str = "127.0.0.1",
        broker_port: int = 1883,
        topic: str = "cheesestral/+/telemetry",
        db_path: Path | str | None = None,
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.topic = topic
        self.db_path = db_path
        self._client: Any | None = None
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-not-found]

            self._mqtt_mod = mqtt
            self.available = True
        except Exception:
            self._mqtt_mod = None
            self.available = False

    def parse_and_ingest(self, cave_id: str, payload: bytes | str) -> dict[str, Any]:
        """Parse a single JSON reading or JSON array and ingest via ingest_push_readings."""
        text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else str(payload)
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else [parsed]
        readings = [SensorPushReading.model_validate(item) for item in items]
        return ingest_push_readings(cave_id=cave_id, readings=readings, db_path=self.db_path)

    def start(self) -> bool:
        if not self.available or self._mqtt_mod is None:
            return False
        client = self._mqtt_mod.Client()

        def _on_message(_client: Any, _userdata: Any, msg: Any) -> None:
            parts = str(msg.topic).split("/")
            cave_id = parts[1] if len(parts) >= 3 else "hohenheim-cold-room"
            self.parse_and_ingest(cave_id, msg.payload)

        client.on_message = _on_message
        client.connect(self.broker_host, self.broker_port, keepalive=60)
        client.subscribe(self.topic)
        client.loop_start()
        self._client = client
        return True

    def stop(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None


class EdgeCollectorDaemon:
    """Background polling loop tying folder ingest, Modbus, watchdog, and dispatch."""

    def __init__(
        self,
        caves: Sequence[CaveConfig] | None = None,
        watch_collector: WatchedFolderCollector | None = None,
        modbus_targets: Sequence[dict[str, Any]] | None = None,
        dispatcher: AlertDispatcher | None = None,
        forecast_callback: Callable[[CaveConfig], list[AlertEvent]] | None = None,
        interval_seconds: int | None = None,
        db_path: Path | str | None = None,
    ) -> None:
        settings = get_settings()
        self.caves = list(caves) if caves is not None else list(DEFAULT_CAVE_MAP.values())
        self.watch_collector = watch_collector or WatchedFolderCollector(settings.watch_dir)
        self.modbus_targets = list(modbus_targets or [])
        self.dispatcher = dispatcher or AlertDispatcher(settings=settings)
        self.forecast_callback = forecast_callback
        self.interval_seconds = int(
            interval_seconds if interval_seconds is not None else settings.collector_interval_seconds
        )
        self.db_path = db_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._cycle_count = 0
        self._last_cycle_at: datetime | None = None
        self._last_summary: dict[str, Any] = {}
        self._last_error: str | None = None

    def run_cycle(self, now: datetime | None = None) -> dict[str, Any]:
        """Execute one complete edge collection, watchdog, and alert dispatch cycle."""
        cycle_time = _as_utc(now)
        folder_result = self.watch_collector.scan_once(db_path=self.db_path)
        modbus_rows = 0
        modbus_errors: list[str] = []

        for target in self.modbus_targets:
            try:
                reader: ModbusTcpReader = target.get("reader") or ModbusTcpReader(
                    host=target["host"],
                    port=int(target.get("port", 502)),
                    unit_id=int(target.get("unit_id", 1)),
                )
                pt = reader.read_sensor_point(
                    cave_id=target["cave_id"],
                    sensor_id=target["sensor_id"],
                    register_map=target["register_map"],
                    timestamp=cycle_time,
                )
                modbus_rows += insert_telemetry([pt], db_path=self.db_path)
            except Exception as exc:
                modbus_errors.append(str(exc))

        emitted_alerts: list[AlertEvent] = []
        for cave in self.caves:
            _hbs, wd_alerts = evaluate_site_heartbeats(
                cave=cave,
                reference_time=cycle_time,
                db_path=self.db_path,
            )
            emitted_alerts.extend(wd_alerts)
            if self.forecast_callback is not None:
                emitted_alerts.extend(self.forecast_callback(cave))

        if emitted_alerts:
            save_alerts(emitted_alerts, db_path=self.db_path)
        deliveries = (
            self.dispatcher.dispatch(emitted_alerts, db_path=self.db_path, now=cycle_time)
            if emitted_alerts
            else []
        )

        summary = {
            "cycle_at": cycle_time.isoformat(),
            "folder": folder_result,
            "modbus_rows": modbus_rows,
            "modbus_errors": modbus_errors,
            "alerts_emitted": len(emitted_alerts),
            "deliveries_logged": len(deliveries),
        }
        with self._lock:
            self._cycle_count += 1
            self._last_cycle_at = cycle_time
            self._last_summary = summary
            self._last_error = modbus_errors[0] if modbus_errors else None
        return summary

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_cycle()
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            self._stop_event.wait(timeout=max(1, self.interval_seconds))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="cheesestral-edge-collector")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._thread is not None and self._thread.is_alive(),
                "interval_seconds": self.interval_seconds,
                "cycle_count": self._cycle_count,
                "last_cycle_at": self._last_cycle_at.isoformat() if self._last_cycle_at else None,
                "watch_dir": str(self.watch_collector.watch_dir),
                "modbus_targets": len(self.modbus_targets),
                "last_summary": dict(self._last_summary),
                "last_error": self._last_error,
            }
