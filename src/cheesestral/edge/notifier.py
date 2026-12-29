"""Offline capable outbound alert dispatcher with relay, GSM SMS, SMTP, and webhook."""

from __future__ import annotations

import os
import smtplib
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Literal

import httpx

from cheesestral.compliance.haccp import get_last_sent_delivery, record_notification_delivery
from cheesestral.config import Settings, get_settings
from cheesestral.schemas import AlertEvent, NotificationDeliveryRecord

ChannelName = Literal["local_relay", "gsm_sms", "smtp", "webhook"]
DeliveryStatus = Literal[
    "sent",
    "dry_run",
    "suppressed_cooldown",
    "suppressed_quiet_hours",
    "blocked_simulated",
    "failed",
]


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _in_quiet_hours(now: datetime, start_hour: int, end_hour: int) -> bool:
    if start_hour == end_hour:
        return False
    hour = now.hour
    if start_hour < end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


def _format_alert_body(alert: AlertEvent, escalated: bool = False) -> str:
    prefix = "ESCALATED CRITICAL" if escalated else alert.severity.upper()
    lines = [
        f"[{prefix}] {alert.title}",
        f"Site: {alert.cave_id}",
        f"Category: {alert.category.replace('_', ' ')}",
    ]
    if alert.sensor_id:
        lines.append(f"Probe: {alert.sensor_id}")
    if alert.lead_time_hours is not None:
        lines.append(f"Estimated lead time: {alert.lead_time_hours:.1f} hours")
    lines.append(alert.detail)
    return "\n".join(lines)


class LocalRelayChannel:
    """Local physical alarm relay supporting disabled, dry run, sysfs, and optional GPIO."""

    channel: ChannelName = "local_relay"

    def __init__(
        self,
        mode: str = "dry_run",
        gpio_pin: int = 17,
        sysfs_writer: Callable[[str, str], None] | None = None,
    ) -> None:
        self.mode = (mode or "dry_run").strip().lower()
        self.gpio_pin = int(gpio_pin)
        self._sysfs_writer = sysfs_writer

    @property
    def configured(self) -> bool:
        return self.mode != "disabled"

    def recipient(self) -> str:
        return f"gpio_pin_{self.gpio_pin}"

    def send(
        self,
        alert: AlertEvent,
        escalated: bool = False,
        dry_run: bool = False,
    ) -> tuple[DeliveryStatus, str]:
        if self.mode == "disabled":
            return "dry_run", "Local relay channel is disabled."
        if dry_run or self.mode == "dry_run":
            action = "latch escalated siren" if escalated else "pulse alarm relay"
            return "dry_run", f"Dry run: would {action} on pin {self.gpio_pin} for {alert.title}."

        if self.mode == "sysfs":
            value_path = f"/sys/class/gpio/gpio{self.gpio_pin}/value"
            try:
                if self._sysfs_writer is not None:
                    self._sysfs_writer(value_path, "1")
                else:
                    Path(value_path).write_text("1", encoding="utf-8")
                return "sent", f"Energized sysfs relay at {value_path}."
            except Exception as exc:
                return "failed", f"Sysfs relay write failed: {exc}"

        if self.mode == "gpio":
            try:
                import RPi.GPIO as gpio  # type: ignore[import-not-found]

                gpio.setmode(gpio.BCM)
                gpio.setup(self.gpio_pin, gpio.OUT)
                gpio.output(self.gpio_pin, gpio.HIGH)
                return "sent", f"Energized BCM GPIO pin {self.gpio_pin}."
            except Exception as exc:
                return "failed", f"GPIO relay unavailable: {exc}"

        return "failed", f"Unsupported relay mode: {self.mode}"

    def status(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "configured": self.configured,
            "mode": self.mode,
            "gpio_pin": self.gpio_pin,
            "internet_required": False,
        }


class GsmSmsChannel:
    """Pure Python AT command GSM SMS driver working completely without internet."""

    channel: ChannelName = "gsm_sms"

    def __init__(
        self,
        device: str | None = None,
        recipients: Sequence[str] | str = (),
        transport: Any | None = None,
    ) -> None:
        self.device = device.strip() if device else None
        if isinstance(recipients, str):
            self.recipients = [r.strip() for r in recipients.split(",") if r.strip()]
        else:
            self.recipients = [str(r).strip() for r in recipients if str(r).strip()]
        self._transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.recipients and (self.device or self._transport is not None))

    def recipient(self) -> str:
        return ",".join(self.recipients) if self.recipients else "unconfigured"

    def _run_at_sequence(self, number: str, message: str) -> str:
        commands = [
            b"AT\r\n",
            b"AT+CMGF=1\r\n",
            f'AT+CMGS="{number}"\r\n'.encode("ascii", errors="ignore"),
            message.encode("ascii", errors="replace") + b"\x1a",
        ]
        if self._transport is not None:
            responses: list[bytes] = []
            for cmd in commands:
                if callable(self._transport):
                    resp = self._transport(cmd)
                    responses.append(resp if isinstance(resp, (bytes, bytearray)) else str(resp).encode("utf-8"))
                else:
                    self._transport.write(cmd)
                    if hasattr(self._transport, "read"):
                        resp = self._transport.read(256)
                        if resp:
                            responses.append(resp if isinstance(resp, (bytes, bytearray)) else str(resp).encode("utf-8"))
            joined = b" ".join(responses).decode("utf-8", errors="ignore")
            if "ERROR" in joined.upper():
                raise RuntimeError(f"Modem returned error: {joined.strip()}")
            return joined.strip()

        if not self.device:
            raise RuntimeError("No GSM modem device configured.")

        fd = os.open(self.device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            chunks: list[bytes] = []
            for cmd in commands:
                os.write(fd, cmd)
                time.sleep(0.15)
                try:
                    chunks.append(os.read(fd, 512))
                except BlockingIOError:
                    pass
            joined = b" ".join(chunks).decode("utf-8", errors="ignore")
            if "ERROR" in joined.upper():
                raise RuntimeError(f"Modem returned error: {joined.strip()}")
            return joined.strip()
        finally:
            os.close(fd)

    def send(
        self,
        alert: AlertEvent,
        escalated: bool = False,
        dry_run: bool = False,
    ) -> tuple[DeliveryStatus, str]:
        if dry_run or not self.configured:
            if not self.configured and not dry_run:
                return "dry_run", "GSM modem unconfigured; logged locally in dry run mode."
            return "dry_run", f"Dry run: would send AT SMS to {self.recipient()} for {alert.title}."

        body = _format_alert_body(alert, escalated=escalated)[:320]
        try:
            for number in self.recipients:
                self._run_at_sequence(number, body)
            return "sent", f"Dispatched GSM SMS to {len(self.recipients)} recipient(s)."
        except Exception as exc:
            return "failed", f"GSM SMS failed: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "configured": self.configured,
            "device": self.device,
            "recipient_count": len(self.recipients),
            "internet_required": False,
        }


class SmtpEmailChannel:
    """Standard library SMTP alert channel with STARTTLS and optional authentication."""

    channel: ChannelName = "smtp"

    def __init__(
        self,
        host: str | None = None,
        port: int = 587,
        user: str | None = None,
        password: str | None = None,
        recipients: Sequence[str] | str = (),
        smtp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.host = host.strip() if host else None
        self.port = int(port)
        self.user = user.strip() if user else None
        self.password = password
        if isinstance(recipients, str):
            self.recipients = [r.strip() for r in recipients.split(",") if r.strip()]
        else:
            self.recipients = [str(r).strip() for r in recipients if str(r).strip()]
        self._smtp_factory = smtp_factory or smtplib.SMTP

    @property
    def configured(self) -> bool:
        return bool(self.host and self.recipients)

    def recipient(self) -> str:
        return ",".join(self.recipients) if self.recipients else "unconfigured"

    def send(
        self,
        alert: AlertEvent,
        escalated: bool = False,
        dry_run: bool = False,
    ) -> tuple[DeliveryStatus, str]:
        if dry_run or not self.configured:
            if not self.configured and not dry_run:
                return "dry_run", "SMTP unconfigured; logged locally in dry run mode."
            return "dry_run", f"Dry run: would email {self.recipient()} for {alert.title}."

        msg = EmailMessage()
        prefix = "ESCALATED " if escalated else ""
        msg["Subject"] = f"[Cheesestral {prefix}{alert.severity.upper()}] {alert.title}"
        msg["From"] = self.user or "alerts@cheesestral.local"
        msg["To"] = ", ".join(self.recipients)
        msg.set_content(_format_alert_body(alert, escalated=escalated))

        try:
            with self._smtp_factory(self.host, self.port, timeout=15) as server:
                if hasattr(server, "starttls"):
                    server.starttls()
                if self.user and self.password and hasattr(server, "login"):
                    server.login(self.user, self.password)
                server.send_message(msg)
            return "sent", f"Sent SMTP alert email to {len(self.recipients)} recipient(s)."
        except Exception as exc:
            return "failed", f"SMTP send failed: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "configured": self.configured,
            "host": self.host,
            "port": self.port,
            "recipient_count": len(self.recipients),
            "internet_required": False,
        }


class WebhookChannel:
    """HTTP JSON webhook channel compatible with ntfy, Pushover, Slack, and local servers."""

    channel: ChannelName = "webhook"

    def __init__(
        self,
        url: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.url = url.strip() if url else None
        self._http_client = http_client

    @property
    def configured(self) -> bool:
        return bool(self.url)

    def recipient(self) -> str:
        return self.url or "unconfigured"

    def send(
        self,
        alert: AlertEvent,
        escalated: bool = False,
        dry_run: bool = False,
    ) -> tuple[DeliveryStatus, str]:
        if dry_run or not self.configured:
            if not self.configured and not dry_run:
                return "dry_run", "Webhook URL unconfigured; logged locally in dry run mode."
            return "dry_run", f"Dry run: would POST webhook payload to {self.recipient()}."

        payload = {
            "alert_id": alert.id,
            "cave_id": alert.cave_id,
            "category": alert.category,
            "severity": alert.severity,
            "escalated": escalated,
            "title": alert.title,
            "text": _format_alert_body(alert, escalated=escalated),
            "sensor_id": alert.sensor_id,
            "lead_time_hours": alert.lead_time_hours,
        }
        try:
            if self._http_client is not None:
                resp = self._http_client.post(self.url, json=payload, timeout=10.0)
                resp.raise_for_status()
            else:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(self.url, json=payload)
                    resp.raise_for_status()
            return "sent", f"Delivered webhook alert with status {resp.status_code}."
        except Exception as exc:
            return "failed", f"Webhook delivery failed: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "configured": self.configured,
            "url_set": bool(self.url),
            "internet_required": False,
        }


class AlertDispatcher:
    """Routes real alerts across offline and networked channels with guardrails."""

    def __init__(
        self,
        settings: Settings | None = None,
        relay: LocalRelayChannel | None = None,
        gsm: GsmSmsChannel | None = None,
        smtp: SmtpEmailChannel | None = None,
        webhook: WebhookChannel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.channels: dict[ChannelName, Any] = {
            "local_relay": relay
            or LocalRelayChannel(
                mode=self.settings.notify_relay_mode,
                gpio_pin=self.settings.notify_relay_gpio_pin,
            ),
            "gsm_sms": gsm
            or GsmSmsChannel(
                device=self.settings.notify_gsm_device,
                recipients=self.settings.notify_gsm_recipients,
            ),
            "smtp": smtp
            or SmtpEmailChannel(
                host=self.settings.notify_smtp_host,
                port=self.settings.notify_smtp_port,
                user=self.settings.notify_smtp_user,
                password=self.settings.notify_smtp_password,
                recipients=self.settings.notify_smtp_to,
            ),
            "webhook": webhook or WebhookChannel(url=self.settings.notify_webhook_url),
        }

    def get_channel_status(self) -> dict[str, Any]:
        return {
            "cooldown_minutes": self.settings.notify_cooldown_minutes,
            "escalation_minutes": self.settings.notify_escalation_minutes,
            "quiet_start_hour": self.settings.notify_quiet_start_hour,
            "quiet_end_hour": self.settings.notify_quiet_end_hour,
            "channels": {name: ch.status() for name, ch in self.channels.items()},
        }

    def dispatch(
        self,
        alerts: Sequence[AlertEvent],
        db_path: Path | str | None = None,
        now: datetime | None = None,
        dry_run: bool = False,
        channel_names: Sequence[ChannelName] | None = None,
    ) -> list[NotificationDeliveryRecord]:
        """Dispatch alerts applying simulation block, quiet hours, cooldown, and escalation."""
        current = _as_utc(now or datetime.now(timezone.utc))
        quiet_active = _in_quiet_hours(
            current,
            self.settings.notify_quiet_start_hour,
            self.settings.notify_quiet_end_hour,
        )
        records: list[NotificationDeliveryRecord] = []

        for alert in alerts:
            if bool(getattr(alert, "simulated", False)):
                records.append(
                    NotificationDeliveryRecord(
                        id=f"dlv_{uuid.uuid4().hex[:12]}",
                        alert_id=alert.id,
                        cave_id=alert.cave_id,
                        channel="local_relay",
                        recipient="blocked",
                        status="blocked_simulated",
                        escalated=False,
                        detail="Blocked simulated alert from outbound notification dispatch.",
                        created_at=current,
                    )
                )
                continue

            age_min = max(0.0, (current - _as_utc(alert.created_at)).total_seconds() / 60.0)
            escalated = (
                alert.severity == "critical"
                and not alert.acknowledged
                and age_min >= self.settings.notify_escalation_minutes
            )
            if channel_names is not None:
                ordered_channels = [name for name in channel_names if name in self.channels]
            elif escalated:
                ordered_channels = ["gsm_sms", "local_relay", "smtp", "webhook"]
            else:
                ordered_channels = ["local_relay", "gsm_sms", "smtp", "webhook"]

            for ch_name in ordered_channels:
                ch = self.channels[ch_name]
                recipient = ch.recipient()

                if quiet_active and alert.severity in ("info", "warning"):
                    rec = NotificationDeliveryRecord(
                        id=f"dlv_{uuid.uuid4().hex[:12]}",
                        alert_id=alert.id,
                        cave_id=alert.cave_id,
                        channel=ch_name,
                        recipient=recipient,
                        status="suppressed_quiet_hours",
                        escalated=False,
                        detail=f"Suppressed {alert.severity} alert during configured quiet hours.",
                        created_at=current,
                    )
                    record_notification_delivery(rec, db_path=db_path)
                    records.append(rec)
                    continue

                last_sent = get_last_sent_delivery(alert.id, ch_name, db_path=db_path)
                if last_sent is not None:
                    elapsed_min = max(
                        0.0,
                        (current - _as_utc(last_sent.created_at)).total_seconds() / 60.0,
                    )
                    allow_escalation_override = escalated and not last_sent.escalated
                    if elapsed_min < self.settings.notify_cooldown_minutes and not allow_escalation_override:
                        rec = NotificationDeliveryRecord(
                            id=f"dlv_{uuid.uuid4().hex[:12]}",
                            alert_id=alert.id,
                            cave_id=alert.cave_id,
                            channel=ch_name,
                            recipient=recipient,
                            status="suppressed_cooldown",
                            escalated=escalated,
                            detail=f"Suppressed duplicate notification within {self.settings.notify_cooldown_minutes} minute cooldown.",
                            created_at=current,
                        )
                        record_notification_delivery(rec, db_path=db_path)
                        records.append(rec)
                        continue

                status, detail = ch.send(alert, escalated=escalated, dry_run=dry_run)
                rec = NotificationDeliveryRecord(
                    id=f"dlv_{uuid.uuid4().hex[:12]}",
                    alert_id=alert.id,
                    cave_id=alert.cave_id,
                    channel=ch_name,
                    recipient=recipient,
                    status=status,
                    escalated=escalated,
                    detail=detail,
                    created_at=current,
                )
                record_notification_delivery(rec, db_path=db_path)
                records.append(rec)

        return records

    def send_test_notification(
        self,
        cave_id: str,
        channels: list[str] | None = None,
        dry_run: bool = True,
        db_path: Path | str | None = None,
    ) -> list[NotificationDeliveryRecord]:
        """Send a non simulated diagnostic ping through selected notification channels."""
        now = datetime.now(timezone.utc)
        test_alert = AlertEvent(
            id=f"test_ping_{uuid.uuid4().hex[:8]}",
            cave_id=cave_id,
            created_at=now,
            category="threshold_excursion",
            severity="info",
            title="Cheesestral notification channel check",
            detail=f"Diagnostic verification message for site {cave_id}.",
            simulated=False,
            last_seen_at=now,
        )
        selected: list[ChannelName] | None = None
        if channels:
            selected = [ch for ch in channels if ch in self.channels]  # type: ignore[misc]
        return self.dispatch(
            [test_alert],
            db_path=db_path,
            now=now,
            dry_run=dry_run,
            channel_names=selected,
        )
