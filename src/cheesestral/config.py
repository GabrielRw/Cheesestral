"""Central configuration, filesystem paths, and real validation site specifications."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from cheesestral.schemas import CaveConfig

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
ZENODO_DIR: Path = RAW_DATA_DIR / "zenodo_cold_storage"
ZENODO_HVAC_DIR: Path = RAW_DATA_DIR / "zenodo_hvac"
CHEESE_FACTORY_DIR: Path = RAW_DATA_DIR / "cheese_factory"
WEATHER_CACHE_DIR: Path = RAW_DATA_DIR / "weather_cache"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
SAMPLE_RIND_PHOTOS_DIR: Path = SAMPLE_DATA_DIR / "rind_photos"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
INBOX_DIR: Path = UPLOADS_DIR / "inbox"
EXPORTS_DIR: Path = DATA_DIR / "exports"
MODELS_DIR: Path = DATA_DIR / "models"
DOWNLOADS_MANIFEST_PATH: Path = DATA_DIR / "downloads_manifest.json"
DEFAULT_DB_PATH: Path = DATA_DIR / "cheesestral.db"

DEFAULT_TIMESTRAL_MODEL_ID: str = "mistralai/Timestral-28M"
LIGHTWEIGHT_TIMESTRAL_MODEL_ID: str = "mistralai/Timestral-5M"
LARGE_TIMESTRAL_MODEL_ID: str = "mistralai/Timestral-123M"
FALLBACK_TIMESTRAL_MODEL_ID: str = "mistralai/Timestral-5M"

ZENODO_RECORD_ID: str = "15130001"
ZENODO_API_URL: str = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ZENODO_HVAC_RECORD_ID: str = "23401404"
ZENODO_HVAC_API_URL: str = f"https://zenodo.org/api/records/{ZENODO_HVAC_RECORD_ID}"

OPEN_METEO_HISTORICAL_FORECAST_URL: str = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_LIVE_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"

DEFAULT_CAVES: list[CaveConfig] = [
    CaveConfig(
        cave_id="hohenheim-cold-room",
        name="Hohenheim Cold Storage Room",
        cheese_style="Cold storage validation room (Zenodo 15130001)",
        target_temp_c=8.5,
        temp_tolerance_c=2.5,
        target_rh_pct=78.0,
        rh_tolerance_pct=10.0,
        latitude=48.7124,
        longitude=9.2116,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="zenodo_15130001_cold_storage",
        has_matched_weather=True,
        sensor_ids=["dht22_4", "dht22_6", "dht22_7", "dht22_8"],
    ),
    CaveConfig(
        cave_id="hospital-ahu03",
        name="Hospital AHU03 Validation Unit",
        cheese_style="Air handling unit fault benchmark (Zenodo 23401404)",
        target_temp_c=26.4,
        temp_tolerance_c=3.0,
        target_rh_pct=29.5,
        rh_tolerance_pct=8.0,
        latitude=None,
        longitude=None,
        wall_u_factor=0.06,
        wall_thermal_factor=0.06,
        wall_thermal_lag_hours=12.0,
        dataset_source="zenodo_23401404_ahu03",
        has_matched_weather=False,
        has_humidity=True,
        sensor_ids=["ahu03_fresh", "ahu03_supply"],
    ),
    CaveConfig(
        cave_id="cheese-factory-wip",
        name="Cheese Factory WIP Cold Room",
        cheese_style="Artisan cheese work in progress cold room (cnrd-dev/cheese-factory)",
        target_temp_c=4.0,
        temp_tolerance_c=2.5,
        target_rh_pct=85.0,
        rh_tolerance_pct=10.0,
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
        sensor_ids=["cf_wip"],
    ),
]

DEFAULT_CAVE_MAP: dict[str, CaveConfig] = {cave.cave_id: cave for cave in DEFAULT_CAVES}


class Settings(BaseSettings):
    """Runtime settings read from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    db_path: Path = Field(default=DEFAULT_DB_PATH, validation_alias="CHEESESTRAL_DB_PATH")
    timestral_model_id: str = Field(
        default=DEFAULT_TIMESTRAL_MODEL_ID,
        validation_alias="CHEESESTRAL_TIMESTRAL_MODEL_ID",
    )
    timestral_device: str = Field(default="cpu", validation_alias="CHEESESTRAL_TIMESTRAL_DEVICE")
    offline_only: bool = Field(default=True, validation_alias="CHEESESTRAL_OFFLINE_ONLY")
    pixtral_base_url: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_PIXTRAL_BASE_URL",
    )
    pixtral_model_id: str = Field(
        default="mistralai/Pixtral-12B-2409",
        validation_alias="CHEESESTRAL_PIXTRAL_MODEL_ID",
    )
    pixtral_api_key: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_PIXTRAL_API_KEY",
    )
    mistral_api_key: str | None = Field(default=None, validation_alias="MISTRAL_API_KEY")
    weather_cache_dir: Path = Field(
        default=WEATHER_CACHE_DIR,
        validation_alias="CHEESESTRAL_WEATHER_CACHE_DIR",
    )
    rind_photos_dir: Path = Field(
        default=SAMPLE_RIND_PHOTOS_DIR,
        validation_alias="CHEESESTRAL_RIND_PHOTOS_DIR",
    )
    stale_sensor_minutes: int = Field(
        default=15,
        validation_alias="CHEESESTRAL_STALE_SENSOR_MINUTES",
    )
    gateway_offline_minutes: int = Field(
        default=30,
        validation_alias="CHEESESTRAL_GATEWAY_OFFLINE_MINUTES",
    )
    collector_interval_seconds: int = Field(
        default=60,
        validation_alias="CHEESESTRAL_COLLECTOR_INTERVAL_SECONDS",
    )
    auto_forecast_interval_seconds: int = Field(
        default=3600,
        validation_alias="CHEESESTRAL_AUTO_FORECAST_INTERVAL_SECONDS",
    )
    cors_allow_origins: str = Field(
        default="http://127.0.0.1:8420,http://localhost:8420",
        validation_alias="CHEESESTRAL_CORS_ORIGINS",
    )
    api_key: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_API_KEY",
    )
    watch_dir: Path = Field(
        default=INBOX_DIR,
        validation_alias="CHEESESTRAL_WATCH_DIR",
    )
    modbus_host: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_MODBUS_HOST",
    )
    modbus_port: int = Field(
        default=502,
        validation_alias="CHEESESTRAL_MODBUS_PORT",
    )
    modbus_unit_id: int = Field(
        default=1,
        validation_alias="CHEESESTRAL_MODBUS_UNIT_ID",
    )
    notify_cooldown_minutes: int = Field(
        default=30,
        validation_alias="CHEESESTRAL_NOTIFY_COOLDOWN_MINUTES",
    )
    notify_escalation_minutes: int = Field(
        default=30,
        validation_alias="CHEESESTRAL_NOTIFY_ESCALATION_MINUTES",
    )
    notify_quiet_start_hour: int = Field(
        default=22,
        validation_alias="CHEESESTRAL_NOTIFY_QUIET_START_HOUR",
    )
    notify_quiet_end_hour: int = Field(
        default=6,
        validation_alias="CHEESESTRAL_NOTIFY_QUIET_END_HOUR",
    )
    notify_relay_mode: str = Field(
        default="dry_run",
        validation_alias="CHEESESTRAL_RELAY_MODE",
    )
    notify_relay_gpio_pin: int = Field(
        default=17,
        validation_alias="CHEESESTRAL_RELAY_GPIO_PIN",
    )
    notify_gsm_device: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_GSM_DEVICE",
    )
    notify_gsm_recipients: str = Field(
        default="",
        validation_alias="CHEESESTRAL_GSM_RECIPIENTS",
    )
    notify_smtp_host: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_SMTP_HOST",
    )
    notify_smtp_port: int = Field(
        default=587,
        validation_alias="CHEESESTRAL_SMTP_PORT",
    )
    notify_smtp_user: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_SMTP_USER",
    )
    notify_smtp_password: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_SMTP_PASSWORD",
    )
    notify_smtp_to: str = Field(
        default="",
        validation_alias="CHEESESTRAL_SMTP_TO",
    )
    notify_webhook_url: str | None = Field(
        default=None,
        validation_alias="CHEESESTRAL_WEBHOOK_URL",
    )


def get_settings() -> Settings:
    """Return a fresh Settings instance populated from environment variables."""
    return Settings()


def ensure_directories() -> None:
    """Ensure local data, cache, upload, export, and model directories exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        ZENODO_DIR,
        ZENODO_HVAC_DIR,
        CHEESE_FACTORY_DIR,
        WEATHER_CACHE_DIR,
        SAMPLE_DATA_DIR,
        SAMPLE_RIND_PHOTOS_DIR,
        UPLOADS_DIR,
        INBOX_DIR,
        EXPORTS_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_cave_config(cave_id: str) -> CaveConfig:
    """Look up a default site specification by identifier."""
    if cave_id not in DEFAULT_CAVE_MAP:
        available = ", ".join(DEFAULT_CAVE_MAP)
        raise KeyError(f"Unknown cave_id: {cave_id}. Available sites: {available}")
    return DEFAULT_CAVE_MAP[cave_id]
