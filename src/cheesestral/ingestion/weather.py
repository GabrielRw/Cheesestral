"""Open Meteo covariate client supporting historical forecast, archive, and live forecast APIs."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

from cheesestral.config import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_HISTORICAL_FORECAST_URL,
    OPEN_METEO_LIVE_FORECAST_URL,
    WEATHER_CACHE_DIR,
    get_cave_config,
)
from cheesestral.schemas import WeatherCovariatePoint

HOURLY_VARS = "temperature_2m,relative_humidity_2m,shortwave_radiation"
HISTORICAL_FORECAST_MIN_DATE = date(2021, 1, 1)


def _cache_filename(cave_id: str, mode: str, start_date: str, end_date: str) -> str:
    return f"{cave_id}_{mode}_{start_date}_{end_date}.json"


def _parse_open_meteo_payload(
    payload: dict,
    source: Literal["historical_forecast", "archive", "live_forecast", "cached"],
) -> list[WeatherCovariatePoint]:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    rhs = hourly.get("relative_humidity_2m") or []
    rads = hourly.get("shortwave_radiation") or []

    points: list[WeatherCovariatePoint] = []
    for t_str, temp, rh, rad in zip(times, temps, rhs, rads):
        if temp is None or rh is None or rad is None:
            continue
        dt = datetime.fromisoformat(t_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        points.append(
            WeatherCovariatePoint(
                timestamp=dt,
                temperature_2m=float(temp),
                relative_humidity_2m=float(rh),
                shortwave_radiation=float(rad),
                source=source,
            )
        )
    return points


def _save_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_cached_weather(
    cave_id: str,
    cache_dir: Path = WEATHER_CACHE_DIR,
) -> list[WeatherCovariatePoint]:
    """Load cached Open Meteo JSON or measured local exterior ambient series without network calls."""
    if cave_id == "cheese-factory-wip":
        from cheesestral.ingestion.datasets import load_cheese_factory_weather

        return load_cheese_factory_weather()
    if not cache_dir.exists():
        return []
    matches = sorted(cache_dir.glob(f"{cave_id}_*.json"))
    by_ts: dict[datetime, WeatherCovariatePoint] = {}
    for match in matches:
        payload = json.loads(match.read_text(encoding="utf-8"))
        source: Literal["historical_forecast", "archive", "live_forecast", "cached"] = "cached"
        if "_historical_forecast_" in match.name:
            source = "historical_forecast"
        elif "_archive_" in match.name:
            source = "archive"
        elif "_live_forecast_" in match.name:
            source = "live_forecast"
        for point in _parse_open_meteo_payload(payload, source=source):
            by_ts[point.timestamp] = point
    return [by_ts[k] for k in sorted(by_ts)]


def _resolve_coordinates(
    cave_id: str,
    latitude: float | None,
    longitude: float | None,
) -> tuple[float, float]:
    if latitude is not None and longitude is not None:
        return latitude, longitude
    cave = get_cave_config(cave_id)
    if cave.latitude is None or cave.longitude is None:
        raise ValueError(
            f"Site {cave_id} has no verified geographic coordinates for matched outdoor weather."
        )
    return cave.latitude, cave.longitude


def fetch_historical_weather(
    cave_id: str,
    start_date: date | str,
    end_date: date | str,
    latitude: float | None = None,
    longitude: float | None = None,
    cache_dir: Path = WEATHER_CACHE_DIR,
    prefer_cache: bool = True,
    timeout_s: float = 20.0,
) -> list[WeatherCovariatePoint]:
    """Fetch Open Meteo historical forecast covariates with archive fallback for pre 2021 dates."""
    start_d = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    end_d = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
    lat, lon = _resolve_coordinates(cave_id, latitude, longitude)

    use_archive = start_d < HISTORICAL_FORECAST_MIN_DATE
    mode: Literal["historical_forecast", "archive"] = "archive" if use_archive else "historical_forecast"
    api_url = OPEN_METEO_ARCHIVE_URL if use_archive else OPEN_METEO_HISTORICAL_FORECAST_URL
    cache_path = cache_dir / _cache_filename(cave_id, mode, start_d.isoformat(), end_d.isoformat())

    if prefer_cache and cache_path.exists():
        return _parse_open_meteo_payload(json.loads(cache_path.read_text(encoding="utf-8")), source=mode)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "hourly": HOURLY_VARS,
        "timezone": "UTC",
    }
    with httpx.Client(timeout=timeout_s) as client:
        response = client.get(api_url, params=params)
        response.raise_for_status()
        payload = response.json()

    _save_cache(cache_path, payload)
    return _parse_open_meteo_payload(payload, source=mode)


def fetch_live_weather_forecast(
    cave_id: str,
    forecast_days: int = 3,
    latitude: float | None = None,
    longitude: float | None = None,
    cache_dir: Path = WEATHER_CACHE_DIR,
    timeout_s: float = 20.0,
) -> list[WeatherCovariatePoint]:
    """Fetch live upcoming hourly weather forecast from Open Meteo and persist a local cache."""
    lat, lon = _resolve_coordinates(cave_id, latitude, longitude)

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": HOURLY_VARS,
        "forecast_days": max(1, min(16, int(forecast_days))),
        "timezone": "UTC",
    }
    with httpx.Client(timeout=timeout_s) as client:
        response = client.get(OPEN_METEO_LIVE_FORECAST_URL, params=params)
        response.raise_for_status()
        payload = response.json()

    today_str = datetime.now(timezone.utc).date().isoformat()
    cache_path = cache_dir / _cache_filename(cave_id, "live_forecast", today_str, f"d{forecast_days}")
    _save_cache(cache_path, payload)
    return _parse_open_meteo_payload(payload, source="live_forecast")


def align_weather_to_timestamps(
    weather_points: list[WeatherCovariatePoint],
    target_timestamps: list[datetime],
) -> list[WeatherCovariatePoint]:
    """Interpolate hourly Open Meteo covariates onto arbitrary target telemetry timestamps."""
    if not weather_points or not target_timestamps:
        return []

    w_df = pd.DataFrame(
        [
            {
                "timestamp": wp.timestamp if wp.timestamp.tzinfo else wp.timestamp.replace(tzinfo=timezone.utc),
                "temperature_2m": wp.temperature_2m,
                "relative_humidity_2m": wp.relative_humidity_2m,
                "shortwave_radiation": wp.shortwave_radiation,
            }
            for wp in weather_points
        ]
    ).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    target_idx = pd.DatetimeIndex(
        [ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc) for ts in target_timestamps]
    )
    combined_idx = w_df.index.union(target_idx).sort_values()
    aligned = w_df.reindex(combined_idx).interpolate(method="time", limit_direction="both").reindex(target_idx)

    source = weather_points[0].source
    result: list[WeatherCovariatePoint] = []
    for ts, row in zip(target_idx, aligned.itertuples(index=False)):
        result.append(
            WeatherCovariatePoint(
                timestamp=ts.to_pydatetime(),
                temperature_2m=round(float(row.temperature_2m), 3),
                relative_humidity_2m=round(float(row.relative_humidity_2m), 3)
                if pd.notna(row.relative_humidity_2m)
                else None,
                shortwave_radiation=round(max(0.0, float(row.shortwave_radiation)), 3)
                if pd.notna(row.shortwave_radiation)
                else None,
                source=source,
            )
        )
    return result
