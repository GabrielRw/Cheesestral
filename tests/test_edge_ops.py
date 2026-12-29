"""Tests for offline edge collectors, Modbus TCP, probe watchdog, and alert dispatch."""

from __future__ import annotations

import socket
import struct
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from cheesestral.compliance.haccp import (
    get_telemetry,
    init_db,
    list_alerts,
    list_notification_deliveries,
    save_alerts,
    upsert_caves,
)
from cheesestral.config import Settings
from cheesestral.edge import (
    AlertDispatcher,
    EdgeCollectorDaemon,
    GsmSmsChannel,
    LocalRelayChannel,
    ModbusTcpReader,
    MqttSubscriberAdapter,
    SmtpEmailChannel,
    WatchedFolderCollector,
    WebhookChannel,
    evaluate_site_heartbeats,
    ingest_push_readings,
)
from cheesestral.schemas import AlertEvent, CaveConfig, SensorPushReading


def _edge_cave() -> CaveConfig:
    return CaveConfig(
        cave_id="cheese-factory-wip",
        name="Cheese Factory WIP Cold Room",
        cheese_style="Artisan cheese WIP storage",
        target_temp_c=4.0,
        temp_tolerance_c=2.5,
        target_rh_pct=0.0,
        rh_tolerance_pct=0.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="cheese_factory_wip_2021",
        has_matched_weather=True,
        has_humidity=False,
        rated_compressor_amps=16.0,
        stale_sensor_minutes=15,
        sensor_ids=["probe_1", "probe_2"],
    )


def _make_modbus_socket_factory(registers: list[int]):
    """Build a sandbox friendly socketpair Modbus TCP FC03 responder factory."""

    def _factory(_host: str, _port: int, timeout: float = 5.0) -> socket.socket:
        client_sock, server_sock = socket.socketpair()
        client_sock.settimeout(timeout)

        def _serve() -> None:
            with server_sock:
                req = server_sock.recv(256)
                if len(req) < 12:
                    return
                tx_id, proto, _length, unit_id, fc, addr, count = struct.unpack(">HHHBBHH", req[:12])
                selected = registers[addr : addr + count]
                payload = struct.pack(f">{len(selected)}h", *selected)
                body = struct.pack(">BB", fc, len(payload)) + payload
                header = struct.pack(">HHHB", tx_id, proto, len(body) + 1, unit_id)
                server_sock.sendall(header + body)

        threading.Thread(target=_serve, daemon=True).start()
        return client_sock

    return _factory


def test_modbus_tcp_fc03_reader() -> None:
    # Address 0: 42 => 4.2 C, Address 1: -15 => -1.5 C, Address 2: 128 => 12.8 A
    factory = _make_modbus_socket_factory([42, -15, 128])
    reader = ModbusTcpReader("127.0.0.1", port=502, unit_id=1, socket_factory=factory)
    vals = reader.read_registers(address=0, count=3, function_code=3, signed=True, scale=0.1)
    assert vals == [4.2, -1.5, 12.8]

    pt = reader.read_sensor_point(
        cave_id="cheese-factory-wip",
        sensor_id="plc_wip",
        register_map={
            "temperature_c": {"address": 0, "signed": True, "scale": 0.1},
            "aux_temp_c": {"address": 1, "signed": True, "scale": 0.1},
            "compressor_amps": {"address": 2, "signed": False, "scale": 0.1},
        },
    )
    assert pt.temperature_c == pytest.approx(4.2)
    assert pt.aux_temp_c == pytest.approx(-1.5)
    assert pt.compressor_amps == pytest.approx(12.8)


def test_watched_folder_collector_and_error_quarantine(tmp_path: Path) -> None:
    db_path = tmp_path / "folder.db"
    init_db(db_path)
    watch_dir = tmp_path / "inbox"
    watch_dir.mkdir()

    good_csv = watch_dir / "probe_export.csv"
    good_csv.write_text(
        "timestamp,temperature_c,humidity_rh\n"
        "2026-04-01T10:00:00Z,10.2,86.5\n"
        "2026-04-01T10:15:00Z,10.4,86.8\n",
        encoding="utf-8",
    )
    bad_file = watch_dir / "corrupt.json"
    bad_file.write_text("{not valid json", encoding="utf-8")

    collector = WatchedFolderCollector(watch_dir=watch_dir, default_cave_id="hohenheim-cold-room")
    result = collector.scan_once(db_path=db_path)

    assert result["processed_files"] == ["probe_export.csv"]
    assert result["failed_files"] == ["corrupt.json"]
    assert result["ingested_rows"] == 2
    assert (watch_dir / "processed" / "probe_export.csv").is_file()
    assert (watch_dir / "failed" / "corrupt.json").is_file()
    assert len(get_telemetry("hohenheim-cold-room", db_path=db_path)) == 2


def test_push_ingest_watchdog_and_auto_resolve(tmp_path: Path) -> None:
    db_path = tmp_path / "watchdog.db"
    cave = _edge_cave()
    upsert_caves([cave], db_path=db_path)

    base = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)
    # Zero telemetry triggers gateway_offline critical alert
    hbs, alerts = evaluate_site_heartbeats(cave, reference_time=base, db_path=db_path)
    assert len(alerts) == 1 and alerts[0].category == "gateway_offline"
    assert alerts[0].severity == "critical"
    save_alerts(alerts, db_path=db_path)

    # Push fresh reading for probe_1 (derives compressor_on from 8.0 / 16.0 = 0.5)
    push_res = ingest_push_readings(
        cave.cave_id,
        [
            SensorPushReading(
                sensor_id="probe_1",
                temperature_c=4.1,
                compressor_amps=8.0,
                timestamp=base,
            ),
            SensorPushReading(
                sensor_id="probe_2",
                temperature_c=4.3,
                timestamp=base - timedelta(minutes=22),
            ),
        ],
        db_path=db_path,
    )
    assert push_res["ingested_rows"] == 2
    assert push_res["resolved_offline_alerts"] >= 1

    pts = get_telemetry(cave.cave_id, sensor_id="probe_1", db_path=db_path)
    assert pts[0].compressor_on == pytest.approx(0.5)
    assert pts[0].compressor_amps == pytest.approx(8.0)

    # Now probe_1 is online and probe_2 is stale (22 min > 15 min)
    hbs, alerts = evaluate_site_heartbeats(cave, reference_time=base, db_path=db_path)
    by_id = {hb.sensor_id: hb for hb in hbs}
    assert by_id["probe_1"].status == "online"
    assert by_id["probe_2"].status == "stale"
    assert len(alerts) == 1 and alerts[0].category == "sensor_offline"
    assert alerts[0].sensor_id == "probe_2"
    save_alerts(alerts, db_path=db_path)

    # Fresh push for probe_2 auto resolves the stale sensor alert
    res2 = ingest_push_readings(
        cave.cave_id,
        [SensorPushReading(sensor_id="probe_2", temperature_c=4.2, timestamp=base)],
        db_path=db_path,
    )
    assert res2["resolved_offline_alerts"] == 1
    assert list_alerts(cave.cave_id, include_acknowledged=False, db_path=db_path) == []


def test_notifier_channels_rules_and_simulation_block(tmp_path: Path) -> None:
    db_path = tmp_path / "notify.db"
    init_db(db_path)

    at_commands: list[bytes] = []

    def mock_gsm_transport(cmd: bytes) -> bytes:
        at_commands.append(cmd)
        return b"OK\r\n"

    smtp_sent: list[object] = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            self.host = host
            self.port = port
            self.tls = False
            self.logged_in = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def starttls(self):
            self.tls = True

        def login(self, user, password):
            self.logged_in = True

        def send_message(self, msg):
            smtp_sent.append(msg)

    webhook_payloads: list[dict] = []

    def mock_webhook(request: httpx.Request) -> httpx.Response:
        import json

        webhook_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    sysfs_writes: list[tuple[str, str]] = []
    relay = LocalRelayChannel(mode="dry_run", gpio_pin=17, sysfs_writer=lambda p, v: sysfs_writes.append((p, v)))
    gsm = GsmSmsChannel(device="/dev/ttyUSB0", recipients="+15550199", transport=mock_gsm_transport)
    smtp = SmtpEmailChannel(
        host="smtp.local",
        port=587,
        user="cheese@local",
        password="secret",
        recipients="ops@local",
        smtp_factory=FakeSMTP,
    )
    client = httpx.Client(transport=httpx.MockTransport(mock_webhook))
    webhook = WebhookChannel(url="http://127.0.0.1:9999/hook", http_client=client)

    settings = Settings(
        notify_cooldown_minutes=30,
        notify_escalation_minutes=30,
        notify_quiet_start_hour=22,
        notify_quiet_end_hour=6,
    )
    dispatcher = AlertDispatcher(settings=settings, relay=relay, gsm=gsm, smtp=smtp, webhook=webhook)

    # 1. HARD BLOCK on simulated alerts
    quiet_time = datetime(2026, 4, 2, 2, 0, tzinfo=timezone.utc)
    sim_alert = AlertEvent(
        id="sim_01",
        cave_id="cheese-factory-wip",
        created_at=quiet_time,
        category="compressor_drift",
        severity="critical",
        title="Simulated compressor creep",
        detail="Must never fire any real channel.",
        simulated=True,
    )
    sim_res = dispatcher.dispatch([sim_alert], db_path=db_path, now=quiet_time)
    assert len(sim_res) == 1 and sim_res[0].status == "blocked_simulated"
    assert at_commands == [] and smtp_sent == [] and webhook_payloads == []
    assert list_notification_deliveries(db_path=db_path) == []

    # 2. Quiet hours suppress warning alerts
    warn_alert = AlertEvent(
        id="warn_01",
        cave_id="cheese-factory-wip",
        created_at=quiet_time,
        category="sensor_offline",
        severity="warning",
        title="Probe stale warning",
        detail="Delayed reading during quiet hours.",
        simulated=False,
    )
    warn_res = dispatcher.dispatch([warn_alert], db_path=db_path, now=quiet_time)
    assert all(r.status == "suppressed_quiet_hours" for r in warn_res)
    assert at_commands == [] and smtp_sent == [] and webhook_payloads == []

    # 3. Critical alert BYPASSES quiet hours and triggers AT GSM, SMTP, Webhook, and Relay dry run
    crit_alert = AlertEvent(
        id="crit_01",
        cave_id="cheese-factory-wip",
        created_at=quiet_time,
        category="gateway_offline",
        severity="critical",
        title="Gateway offline detected",
        detail="All probes silent.",
        simulated=False,
    )
    crit_res = dispatcher.dispatch([crit_alert], db_path=db_path, now=quiet_time)
    statuses = {r.channel: r.status for r in crit_res}
    assert statuses["local_relay"] == "dry_run"
    assert statuses["gsm_sms"] == "sent"
    assert statuses["smtp"] == "sent"
    assert statuses["webhook"] == "sent"
    assert any(b"AT+CMGF=1" in cmd for cmd in at_commands)
    assert any(b'AT+CMGS="+15550199"' in cmd for cmd in at_commands)
    assert len(smtp_sent) == 1
    assert len(webhook_payloads) == 1 and webhook_payloads[0]["severity"] == "critical"

    # 4. Cooldown suppresses repeat sends within 30 minutes
    repeat_res = dispatcher.dispatch(
        [crit_alert],
        db_path=db_path,
        now=quiet_time + timedelta(minutes=10),
    )
    assert all(r.status == "suppressed_cooldown" for r in repeat_res)

    # 5. Escalation triggers after 30 minutes and prioritizes gsm_sms + local_relay
    esc_res = dispatcher.dispatch(
        [crit_alert],
        db_path=db_path,
        now=quiet_time + timedelta(minutes=35),
    )
    assert esc_res[0].channel == "gsm_sms"
    assert esc_res[1].channel == "local_relay"
    assert all(r.escalated is True for r in esc_res)

    # 6. Test notification helper and channel status
    status_info = dispatcher.get_channel_status()
    assert set(status_info["channels"].keys()) == {"local_relay", "gsm_sms", "smtp", "webhook"}
    test_res = dispatcher.send_test_notification(
        "cheese-factory-wip",
        channels=["local_relay", "webhook"],
        dry_run=True,
        db_path=db_path,
    )
    assert len(test_res) == 2 and all(r.status == "dry_run" for r in test_res)
    client.close()


def test_mqtt_adapter_and_edge_daemon_cycle(tmp_path: Path) -> None:
    db_path = tmp_path / "daemon.db"
    cave = _edge_cave()
    upsert_caves([cave], db_path=db_path)

    adapter = MqttSubscriberAdapter(db_path=db_path)
    res = adapter.parse_and_ingest(
        cave.cave_id,
        '{"sensor_id": "probe_1", "temperature_c": 4.4, "compressor_amps": 9.6}',
    )
    assert res["ingested_rows"] == 1

    watch_dir = tmp_path / "daemon_inbox"
    watch_dir.mkdir()
    daemon = EdgeCollectorDaemon(
        caves=[cave],
        watch_collector=WatchedFolderCollector(watch_dir=watch_dir, default_cave_id=cave.cave_id),
        db_path=db_path,
    )
    summary = daemon.run_cycle()
    assert summary["alerts_emitted"] == 1  # probe_2 has zero readings
    status = daemon.get_status()
    assert status["cycle_count"] == 1
    assert status["running"] is False
