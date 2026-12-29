"""Real unscaled dataset loaders for Zenodo 15130001, Zenodo 23401404, and Cheese Factory 2021."""

from __future__ import annotations

import math
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from cheesestral.config import (
    CHEESE_FACTORY_DIR,
    DEFAULT_CAVES,
    ZENODO_DIR,
    ZENODO_HVAC_DIR,
    get_cave_config,
)
from cheesestral.schemas import RealEventWindow, TelemetryPoint, WeatherCovariatePoint

DATASET_SOURCE_NAME: str = "zenodo_15130001_cold_storage"
HVAC_DATASET_SOURCE_NAME: str = "zenodo_23401404_ahu03"
CHEESE_FACTORY_SOURCE_NAME: str = "cheese_factory_wip_2021"

# Raw Zenodo 15130001 interior probes that remain inside the cold room across the full campaign.
HOHENHEIM_SENSOR_FILES: list[tuple[str, str]] = [
    ("dht22_4", "SENSOR04_preprocessed.csv"),
    ("dht22_6", "SENSOR06_preprocessed.csv"),
    ("dht22_7", "SENSOR07_preprocessed.csv"),
    ("dht22_8", "SENSOR08_preprocessed.csv"),
]
# Door zone precursor probes already present in Zenodo 15130001.
HOHENHEIM_AUX_SENSOR_FILES: tuple[str, str] = (
    "SENSOR01_preprocessed.csv",
    "SENSOR02_preprocessed.csv",
)

# Nominal relative time origin for Zenodo 23401404 AHU03 (wall clock dates are not published).
AHU03_RELATIVE_ORIGIN: datetime = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
AHU03_BIN_SIZE: int = 240
AHU03_EXTRACTED_CSV: str = "ahu03_binned_240.csv"
AHU03_XLSX_NAME: str = "myData_AHU03.xlsx"

# Real cheese factory 1 minute dataset (cleanest contiguous 24.7 day window with zero missing bins).
CHEESE_FACTORY_CSV_NAME: str = "SensorData_1min_202108022132.csv"
CHEESE_FACTORY_WINDOW_START: str = "2021-05-24 08:00:00"
CHEESE_FACTORY_WINDOW_END: str = "2021-06-17 23:59:00"
CHEESE_FACTORY_ERROR_SENTINELS: tuple[float, ...] = (-99.0, -127.0, -327.0, 327.0)
CHEESE_FACTORY_MAX_CURRENT_A: float = 30.0


def compute_dew_point_c(temp_c: float, rh_pct: float) -> float:
    """Compute dew point temperature in Celsius using the Magnus Tetens formula."""
    a = 17.625
    b = 243.04
    rh_clamped = max(1.0, min(100.0, float(rh_pct)))
    gamma = math.log(rh_clamped / 100.0) + (a * float(temp_c)) / (b + float(temp_c))
    return float((b * gamma) / (a - gamma))


def parse_zenodo_sensor_csv(
    csv_path: Path,
    cave_id: str,
    sensor_id: str,
    resample_minutes: int = 15,
) -> pd.DataFrame:
    """Parse one semicolon separated Zenodo DHT22 CSV into a raw resampled DataFrame.

    No amplitude damping or setpoint shifting is applied. Only missing timestamps or
    isolated NaN gaps are linearly interpolated in time after resampling.
    """
    raw = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
    raw.columns = [str(col).strip() for col in raw.columns]

    if "Date" not in raw.columns or "Time" not in raw.columns:
        raise ValueError(f"Missing Date or Time columns in Zenodo file: {csv_path}")

    timestamps = pd.to_datetime(
        raw["Date"].astype(str).str.strip() + " " + raw["Time"].astype(str).str.strip(),
        format="%d.%m.%Y %H:%M:%S",
        errors="coerce",
        utc=True,
    )
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_c": pd.to_numeric(raw["Temperature"], errors="coerce"),
            "humidity_rh": pd.to_numeric(raw["Humidity"], errors="coerce"),
        }
    )
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    if resample_minutes > 0:
        df = df.resample(f"{resample_minutes}min").mean()

    df["temperature_c"] = df["temperature_c"].interpolate(method="time", limit_direction="both")
    df["humidity_rh"] = df["humidity_rh"].interpolate(method="time", limit_direction="both")
    df["humidity_rh"] = df["humidity_rh"].clip(lower=1.0, upper=100.0)
    df["cave_id"] = cave_id
    df["sensor_id"] = sensor_id
    return df


def _extract_ahu03_binned_csv(xlsx_path: Path, out_csv_path: Path, bin_size: int = AHU03_BIN_SIZE) -> Path:
    """Extract clean binned time series from Zenodo 23401404 myData_AHU03.xlsx without extra deps."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss.findall("x:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))

        rows: list[tuple[int, float, float, float, float, float, float, float, int, int]] = []
        with zf.open("xl/worksheets/sheet1.xml") as handle:
            for _, elem in ET.iterparse(handle, events=("end",)):
                if elem.tag.endswith("}row"):
                    rnum = int(elem.attrib.get("r", "0") or 0)
                    if rnum > 1:
                        vals: dict[str, str] = {}
                        for cell in elem:
                            match = re.match(r"([A-Z]+)", cell.attrib.get("r", ""))
                            if not match:
                                continue
                            col = match.group(1)
                            v_el = cell.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                            raw_val = v_el.text if v_el is not None else ""
                            if cell.attrib.get("t") == "s" and raw_val.isdigit():
                                raw_val = shared[int(raw_val)]
                            vals[col] = raw_val
                        rows.append(
                            (
                                int(float(vals.get("A", "0") or 0)),
                                float(vals.get("B", "nan") or "nan"),
                                float(vals.get("E", "nan") or "nan"),
                                float(vals.get("F", "nan") or "nan"),
                                float(vals.get("G", "nan") or "nan"),
                                float(vals.get("H", "nan") or "nan"),
                                float(vals.get("I", "nan") or "nan"),
                                float(vals.get("M", "nan") or "nan"),
                                int(float(vals.get("N", "0") or 0)),
                                int(float(vals.get("O", "0") or 0)),
                            )
                        )
                    elem.clear()

    df = pd.DataFrame(
        rows,
        columns=[
            "sample_idx",
            "cold_valve",
            "fresh_damper",
            "fresh_hum",
            "fresh_temp",
            "frost_temp",
            "hot_valve",
            "supply_hum",
            "gt_fault",
            "fault_code",
        ],
    )
    for col, lo, hi in (
        ("fresh_temp", 0.5, 60.0),
        ("frost_temp", -30.0, 60.0),
        ("fresh_hum", 1.0, 100.0),
        ("supply_hum", 1.0, 100.0),
    ):
        bad = (df[col] < lo) | (df[col] > hi)
        df.loc[bad, col] = np.nan

    df["bin"] = (df["sample_idx"] - 1) // bin_size
    agg = df.groupby("bin", as_index=False).agg(
        sample_start=("sample_idx", "min"),
        sample_end=("sample_idx", "max"),
        fresh_temp=("fresh_temp", "mean"),
        frost_temp=("frost_temp", "mean"),
        fresh_damper=("fresh_damper", "mean"),
        fresh_hum=("fresh_hum", "mean"),
        supply_hum=("supply_hum", "mean"),
        cold_valve=("cold_valve", "mean"),
        hot_valve=("hot_valve", "mean"),
        gt_fault=("gt_fault", "max"),
        fault_code=("fault_code", lambda s: int(s.mode().iloc[0]) if len(s.mode()) else 0),
    )
    for col in ("fresh_temp", "frost_temp", "fresh_damper", "fresh_hum", "supply_hum", "cold_valve", "hot_valve"):
        agg[col] = agg[col].interpolate(limit_direction="both").round(3)

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_csv_path, index=False)
    return out_csv_path


def _load_cheese_factory_frame(
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
    resample_minutes: int = 15,
    max_steps: int | None = None,
) -> pd.DataFrame:
    """Load and resample the contiguous real cheese factory CSV with sentinel filtering."""
    csv_path = cheese_factory_dir / CHEESE_FACTORY_CSV_NAME
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cheese factory dataset not found at {csv_path}. Run cheesestral download-data first."
        )
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    for col in ("WIP_temp", "DP_temp", "Ext_temp"):
        series = pd.to_numeric(df[col], errors="coerce")
        series = series.mask(series.isin(CHEESE_FACTORY_ERROR_SENTINELS))
        series = series.mask((series < -20.0) | (series > 55.0))
        df[col] = series

    for col in ("WIP_current", "DP_current"):
        series = pd.to_numeric(df[col], errors="coerce")
        series = series.mask((series < 0.0) | (series > 150.0))
        df[col] = series

    start_ts = pd.Timestamp(CHEESE_FACTORY_WINDOW_START, tz="UTC")
    end_ts = pd.Timestamp(CHEESE_FACTORY_WINDOW_END, tz="UTC")
    sub = df.loc[start_ts:end_ts, ["WIP_temp", "DP_temp", "Ext_temp", "WIP_current", "DP_current"]]
    if resample_minutes > 0:
        sub = sub.resample(f"{resample_minutes}min").mean()
    sub = sub.interpolate(method="time", limit_direction="both")
    if max_steps is not None and max_steps > 0:
        sub = sub.iloc[-max_steps:]
    return sub


def load_cheese_factory_telemetry(
    cave_id: str = "cheese-factory-wip",
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
    room: str = "wip",
    resample_minutes: int = 15,
    max_steps: int | None = None,
) -> list[TelemetryPoint]:
    """Load real unscaled cheese factory cold room telemetry and real compressor current.

    This dataset does not include relative humidity sensors, so humidity_rh, dew_point_c,
    and humidifier_on remain honestly None.
    """
    sub = _load_cheese_factory_frame(
        cheese_factory_dir=cheese_factory_dir,
        resample_minutes=resample_minutes,
        max_steps=max_steps,
    )
    temp_col = "WIP_temp" if room == "wip" else "DP_temp"
    curr_col = "WIP_current" if room == "wip" else "DP_current"
    aux_temp_col = "DP_temp" if room == "wip" else "WIP_temp"
    aux_curr_col = "DP_current" if room == "wip" else "WIP_current"
    sensor_id = "cf_wip" if room == "wip" else "cf_dp"

    points: list[TelemetryPoint] = []
    for ts, row in zip(sub.index, sub.itertuples(index=False)):
        temp_c = round(float(getattr(row, temp_col)), 3)
        current_a = float(getattr(row, curr_col))
        duty = round(max(0.0, min(1.0, current_a / CHEESE_FACTORY_MAX_CURRENT_A)), 4)
        aux_temp_c = round(float(getattr(row, aux_temp_col)), 3)
        aux_current_a = float(getattr(row, aux_curr_col))
        aux_power = round(max(0.0, min(1.0, aux_current_a / CHEESE_FACTORY_MAX_CURRENT_A)), 4)
        py_ts = ts.to_pydatetime()
        if py_ts.tzinfo is None:
            py_ts = py_ts.replace(tzinfo=timezone.utc)
        points.append(
            TelemetryPoint(
                timestamp=py_ts,
                cave_id=cave_id,
                sensor_id=sensor_id,
                temperature_c=temp_c,
                humidity_rh=None,
                co2_ppm=None,
                compressor_on=duty,
                compressor_amps=round(current_a, 3),
                humidifier_on=None,
                dew_point_c=None,
                aux_temp_c=aux_temp_c,
                aux_power=aux_power,
            )
        )
    return points


def load_cheese_factory_weather(
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
    resample_minutes: int = 15,
    max_steps: int | None = None,
) -> list[WeatherCovariatePoint]:
    """Load real measured exterior ambient Ext_temp from the cheese factory dataset.

    Relative humidity and shortwave radiation are absent in the source file and remain None.
    """
    sub = _load_cheese_factory_frame(
        cheese_factory_dir=cheese_factory_dir,
        resample_minutes=resample_minutes,
        max_steps=max_steps,
    )
    points: list[WeatherCovariatePoint] = []
    for ts, ext_temp in zip(sub.index, sub["Ext_temp"]):
        py_ts = ts.to_pydatetime()
        if py_ts.tzinfo is None:
            py_ts = py_ts.replace(tzinfo=timezone.utc)
        points.append(
            WeatherCovariatePoint(
                timestamp=py_ts,
                temperature_2m=round(float(ext_temp), 3),
                relative_humidity_2m=None,
                shortwave_radiation=None,
                source="archive",
            )
        )
    return points


def load_ahu03_telemetry(
    cave_id: str = "hospital-ahu03",
    hvac_dir: Path = ZENODO_HVAC_DIR,
    step_minutes: int = 15,
    max_steps: int | None = None,
) -> list[TelemetryPoint]:
    """Load real unscaled Zenodo 23401404 hospital AHU03 readings and real cooling valve channel."""
    csv_path = hvac_dir / AHU03_EXTRACTED_CSV
    if not csv_path.exists():
        xlsx_path = hvac_dir / AHU03_XLSX_NAME
        if not xlsx_path.exists():
            raise FileNotFoundError(
                f"AHU03 dataset not found in {hvac_dir}. Expected {AHU03_EXTRACTED_CSV} or {AHU03_XLSX_NAME}."
            )
        _extract_ahu03_binned_csv(xlsx_path, csv_path)

    df = pd.read_csv(csv_path)
    if max_steps is not None and max_steps > 0:
        df = df.iloc[-max_steps:].reset_index(drop=True)

    points: list[TelemetryPoint] = []
    for row in df.itertuples(index=False):
        ts = AHU03_RELATIVE_ORIGIN + timedelta(minutes=int(row.bin) * step_minutes)
        temp_c = round(float(row.fresh_temp), 3)
        fresh_rh = round(max(1.0, min(100.0, float(row.fresh_hum))), 3)
        supply_rh = round(max(1.0, min(100.0, float(row.supply_hum))), 3)
        cold_duty = round(max(0.0, min(1.0, float(row.cold_valve) / 100.0)), 4)
        hot_duty = round(max(0.0, min(1.0, float(row.hot_valve) / 100.0)), 4)
        raw_frost = getattr(row, "frost_temp", None)
        frost_c = round(float(raw_frost), 3) if raw_frost is not None and pd.notna(raw_frost) else None

        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id="ahu03_fresh",
                temperature_c=temp_c,
                humidity_rh=fresh_rh,
                co2_ppm=None,
                compressor_on=cold_duty,
                humidifier_on=None,
                dew_point_c=round(compute_dew_point_c(temp_c, fresh_rh), 3),
                aux_temp_c=frost_c,
                aux_power=hot_duty,
            )
        )
        points.append(
            TelemetryPoint(
                timestamp=ts,
                cave_id=cave_id,
                sensor_id="ahu03_supply",
                temperature_c=temp_c,
                humidity_rh=supply_rh,
                co2_ppm=None,
                compressor_on=cold_duty,
                humidifier_on=None,
                dew_point_c=round(compute_dew_point_c(temp_c, supply_rh), 3),
                aux_temp_c=frost_c,
                aux_power=hot_duty,
            )
        )
    return points


def load_zenodo_cave_telemetry(
    cave_id: str,
    zenodo_dir: Path = ZENODO_DIR,
    resample_minutes: int = 15,
    max_steps: int | None = None,
    hvac_dir: Path = ZENODO_HVAC_DIR,
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
) -> list[TelemetryPoint]:
    """Load real unscaled multi sensor telemetry for a configured monitoring site."""
    get_cave_config(cave_id)

    if cave_id == "cheese-factory-wip":
        return load_cheese_factory_telemetry(
            cave_id=cave_id,
            cheese_factory_dir=cheese_factory_dir,
            room="wip",
            resample_minutes=resample_minutes,
            max_steps=max_steps,
        )

    if cave_id == "hospital-ahu03":
        return load_ahu03_telemetry(
            cave_id=cave_id,
            hvac_dir=hvac_dir,
            step_minutes=resample_minutes,
            max_steps=max_steps,
        )

    if cave_id != "hohenheim-cold-room":
        raise KeyError(f"No real dataset loader configured for cave_id: {cave_id}")

    # Load real door zone probes (SENSOR01 and SENSOR02) as auxiliary precursor temperature.
    aux_frames: list[pd.Series] = []
    for aux_filename in HOHENHEIM_AUX_SENSOR_FILES:
        aux_path = zenodo_dir / aux_filename
        if aux_path.exists():
            aux_df = parse_zenodo_sensor_csv(
                aux_path,
                cave_id=cave_id,
                sensor_id=aux_filename,
                resample_minutes=resample_minutes,
            )
            aux_frames.append(aux_df["temperature_c"])
    aux_mean_temp: pd.Series | None = None
    if aux_frames:
        aux_mean_temp = pd.concat(aux_frames, axis=1).mean(axis=1)

    points: list[TelemetryPoint] = []
    for sensor_id, filename in HOHENHEIM_SENSOR_FILES:
        csv_path = zenodo_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Zenodo sensor file not found: {csv_path}. Run cheesestral download-data first."
            )
        df = parse_zenodo_sensor_csv(
            csv_path,
            cave_id=cave_id,
            sensor_id=sensor_id,
            resample_minutes=resample_minutes,
        )
        if max_steps is not None and max_steps > 0:
            df = df.iloc[-max_steps:]

        for ts, row in zip(df.index, df.itertuples(index=False)):
            temp_val = round(float(row.temperature_c), 3)
            rh_val = round(float(row.humidity_rh), 3)
            dp_val = round(compute_dew_point_c(temp_val, rh_val), 3)
            aux_t: float | None = None
            if aux_mean_temp is not None and ts in aux_mean_temp.index:
                raw_aux = aux_mean_temp.loc[ts]
                if pd.notna(raw_aux):
                    aux_t = round(float(raw_aux), 3)
            py_ts = ts.to_pydatetime()
            if py_ts.tzinfo is None:
                py_ts = py_ts.replace(tzinfo=timezone.utc)
            points.append(
                TelemetryPoint(
                    timestamp=py_ts,
                    cave_id=cave_id,
                    sensor_id=sensor_id,
                    temperature_c=temp_val,
                    humidity_rh=rh_val,
                    co2_ppm=None,
                    compressor_on=None,
                    humidifier_on=None,
                    dew_point_c=dp_val,
                    aux_temp_c=aux_t,
                    aux_power=None,
                )
            )
    return points


def load_cave_telemetry(
    cave_id: str,
    zenodo_dir: Path = ZENODO_DIR,
    hvac_dir: Path = ZENODO_HVAC_DIR,
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
    resample_minutes: int = 15,
    max_steps: int | None = None,
) -> list[TelemetryPoint]:
    """Convenience alias dispatching raw telemetry loads across all default sites."""
    return load_zenodo_cave_telemetry(
        cave_id=cave_id,
        zenodo_dir=zenodo_dir,
        resample_minutes=resample_minutes,
        max_steps=max_steps,
        hvac_dir=hvac_dir,
        cheese_factory_dir=cheese_factory_dir,
    )


def load_all_default_caves_telemetry(
    zenodo_dir: Path = ZENODO_DIR,
    hvac_dir: Path = ZENODO_HVAC_DIR,
    cheese_factory_dir: Path = CHEESE_FACTORY_DIR,
    resample_minutes: int = 15,
) -> dict[str, list[TelemetryPoint]]:
    """Load canonical unscaled telemetry for every default monitoring site."""
    return {
        cave.cave_id: load_zenodo_cave_telemetry(
            cave.cave_id,
            zenodo_dir=zenodo_dir,
            resample_minutes=resample_minutes,
            hvac_dir=hvac_dir,
            cheese_factory_dir=cheese_factory_dir,
        )
        for cave in DEFAULT_CAVES
    }


def load_experiment_actions(zenodo_dir: Path = ZENODO_DIR) -> list[dict]:
    """Load raw door opening and product load annotations from Zenodo 15130001."""
    actions_path = zenodo_dir / "experiment_actions.csv"
    if not actions_path.exists():
        return []
    df = pd.read_csv(actions_path, sep=";", encoding="utf-8-sig")
    records: list[dict] = []
    for row in df.to_dict(orient="records"):
        records.append({str(k).strip(): str(v).strip() for k, v in row.items()})
    return records


def load_real_event_windows(
    cave_id: str = "hohenheim-cold-room",
    min_door_minutes: float = 20.0,
    zenodo_dir: Path = ZENODO_DIR,
    hvac_dir: Path = ZENODO_HVAC_DIR,
    step_minutes: int = 15,
) -> list[RealEventWindow]:
    """Parse real documented event or labeled fault windows for evaluation."""
    windows: list[RealEventWindow] = []

    if cave_id == "hospital-ahu03":
        csv_path = hvac_dir / AHU03_EXTRACTED_CSV
        if not csv_path.exists():
            return windows
        df = pd.read_csv(csv_path)
        code_names = {1: "damper_fault", 2: "valve_fault"}
        changed = df["fault_code"].ne(df["fault_code"].shift()).cumsum()
        for _, grp in df.groupby(changed):
            fc = int(grp["fault_code"].iloc[0])
            if fc not in code_names:
                continue
            start_bin = int(grp["bin"].iloc[0])
            end_bin = int(grp["bin"].iloc[-1]) + 1
            start_ts = AHU03_RELATIVE_ORIGIN + timedelta(minutes=start_bin * step_minutes)
            end_ts = AHU03_RELATIVE_ORIGIN + timedelta(minutes=end_bin * step_minutes)
            duration_min = float((end_bin - start_bin) * step_minutes)
            windows.append(
                RealEventWindow(
                    event_type=code_names[fc],
                    start_ts=start_ts,
                    end_ts=end_ts,
                    duration_minutes=duration_min,
                    source="zenodo_23401404_ahu03_ground_truth",
                    detail=f"Raw samples {int(grp['sample_start'].iloc[0])} to {int(grp['sample_end'].iloc[-1])}",
                )
            )
        return windows

    if cave_id == "cheese-factory-wip":
        # Derive real defrost or thermal spike windows exceeding 8.0 C from unscaled WIP telemetry.
        pts = load_cheese_factory_telemetry(cave_id=cave_id, resample_minutes=step_minutes)
        in_spike = False
        spike_start: datetime | None = None
        last_ts: datetime | None = None
        for pt in pts:
            if pt.temperature_c >= 8.0 and not in_spike:
                in_spike = True
                spike_start = pt.timestamp
            elif pt.temperature_c < 8.0 and in_spike and spike_start is not None and last_ts is not None:
                dur = max(float(step_minutes), (last_ts - spike_start).total_seconds() / 60.0 + step_minutes)
                windows.append(
                    RealEventWindow(
                        event_type="defrost_or_thermal_spike",
                        start_ts=spike_start,
                        end_ts=last_ts + timedelta(minutes=step_minutes),
                        duration_minutes=round(dur, 2),
                        source=CHEESE_FACTORY_SOURCE_NAME,
                        detail=f"Measured WIP temperature excursion above 8.0 C lasting {dur:.0f} minutes",
                    )
                )
                in_spike = False
                spike_start = None
            last_ts = pt.timestamp
        return windows

    actions = load_experiment_actions(zenodo_dir)
    for row in actions:
        action = row.get("Action", "").strip()
        date_str = row.get("Date", "").strip()
        start_str = row.get("Start Time", "").strip()
        end_str = row.get("End Time", "").strip()
        if not date_str or not start_str or not end_str:
            continue
        start_ts = datetime.strptime(f"{date_str} {start_str}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        end_ts = datetime.strptime(f"{date_str} {end_str}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        duration_min = max(0.0, (end_ts - start_ts).total_seconds() / 60.0)
        low_action = action.lower()
        if low_action == "door opened" and duration_min >= min_door_minutes:
            windows.append(
                RealEventWindow(
                    event_type="door_opened_sustained",
                    start_ts=start_ts,
                    end_ts=end_ts,
                    duration_minutes=round(duration_min, 2),
                    source="zenodo_15130001_experiment_actions",
                    detail=f"Sustained door opening lasting {duration_min:.0f} minutes",
                )
            )
        elif low_action in ("products in", "products out"):
            windows.append(
                RealEventWindow(
                    event_type=low_action.replace(" ", "_"),
                    start_ts=start_ts,
                    end_ts=end_ts,
                    duration_minutes=round(duration_min, 2),
                    source="zenodo_15130001_experiment_actions",
                    detail=f"Logged room loading event: {action}",
                )
            )
    return windows


def _clone_sorted_points(points: Iterable[TelemetryPoint]) -> list[TelemetryPoint]:
    return [p.model_copy(deep=True) for p in sorted(points, key=lambda x: (x.timestamp, x.sensor_id))]


def _unique_timestamps(points: list[TelemetryPoint]) -> list[datetime]:
    return sorted({p.timestamp for p in points})


def inject_compressor_drift(
    points: list[TelemetryPoint],
    drift_total_c: float = 2.6,
    window_fraction: float = 0.35,
) -> list[TelemetryPoint]:
    """Overlay a clearly labeled synthetic progressive compressor drift onto real telemetry."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    if not timestamps:
        return cloned
    start_idx = max(0, int(len(timestamps) * (1.0 - window_fraction)))
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    span = max(1, len(timestamps) - 1 - start_idx)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= start_idx:
            progress = (rank - start_idx) / span
            ripple = 0.18 * math.sin(progress * 8.0 * math.pi)
            p.temperature_c = round(p.temperature_c + drift_total_c * (progress**1.15) + ripple, 3)
            p.compressor_on = 1.0 if progress > 0.25 else p.compressor_on
            if p.humidity_rh is not None:
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_cooling_humidifier_conflict(
    points: list[TelemetryPoint],
    temp_amp_c: float = 0.9,
    rh_amp_pct: float = 8.5,
    window_fraction: float = 0.30,
) -> list[TelemetryPoint]:
    """Overlay a synthetic anti phase cooling versus humidifier hunting oscillation."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    if not timestamps:
        return cloned
    start_idx = max(0, int(len(timestamps) * (1.0 - window_fraction)))
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= start_idx:
            step = rank - start_idx
            wave = math.sin(step * (math.pi / 2.0))
            p.temperature_c = round(p.temperature_c + temp_amp_c * wave, 3)
            if p.humidity_rh is not None:
                p.humidity_rh = round(max(15.0, min(99.5, p.humidity_rh - rh_amp_pct * wave)), 3)
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
            p.compressor_on = 1.0 if wave < 0 else 0.0
            p.humidifier_on = 1.0 if wave > 0 else 0.0
    return cloned


def inject_condensation_event(
    points: list[TelemetryPoint],
    rh_target_pct: float = 97.5,
    temp_bump_c: float = 1.2,
    window_fraction: float = 0.25,
) -> list[TelemetryPoint]:
    """Overlay a synthetic saturation event driving dew point close to wall temperature."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    if not timestamps:
        return cloned
    start_idx = max(0, int(len(timestamps) * (1.0 - window_fraction)))
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    span = max(1, len(timestamps) - 1 - start_idx)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= start_idx:
            progress = (rank - start_idx) / span
            p.temperature_c = round(p.temperature_c + temp_bump_c * progress, 3)
            if p.humidity_rh is not None:
                p.humidity_rh = round(min(99.5, p.humidity_rh + (rh_target_pct - p.humidity_rh) * min(1.0, progress * 1.4)), 3)
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_hygrometer_drift(
    points: list[TelemetryPoint],
    sensor_id: str | None = None,
    rh_drift_pct: float = -14.0,
    window_fraction: float = 0.35,
) -> list[TelemetryPoint]:
    """Overlay a synthetic single probe hygrometer drift against healthy sibling probes."""
    cloned = _clone_sorted_points(points)
    if not cloned:
        return cloned
    target_sensor = sensor_id or sorted({p.sensor_id for p in cloned})[-1]
    timestamps = _unique_timestamps(cloned)
    start_idx = max(0, int(len(timestamps) * (1.0 - window_fraction)))
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    span = max(1, len(timestamps) - 1 - start_idx)

    for p in cloned:
        if p.sensor_id != target_sensor or p.humidity_rh is None:
            continue
        rank = ts_to_rank[p.timestamp]
        if rank >= start_idx:
            progress = (rank - start_idx) / span
            p.humidity_rh = round(max(10.0, min(99.5, p.humidity_rh + rh_drift_pct * progress)), 3)
            p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_incipient_compressor_drift(
    points: list[TelemetryPoint],
    onset_idx: int,
    slope_c_per_hour: float = 0.06,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Ramp temperature upward gently from onset_idx to measure true pre breach lead time."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            p.temperature_c = round(p.temperature_c + slope_c_per_hour * elapsed_h, 3)
            if p.humidity_rh is not None:
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_incipient_conflict(
    points: list[TelemetryPoint],
    onset_idx: int,
    temp_amp_max_c: float = 1.0,
    rh_amp_max_pct: float = 9.0,
    ramp_hours: float = 24.0,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Ramp anti phase temperature and humidity hunting gradually from onset_idx."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            gain = min(1.0, elapsed_h / max(1.0, ramp_hours))
            wave = math.sin((rank - onset_idx) * (math.pi / 2.0))
            p.temperature_c = round(p.temperature_c + temp_amp_max_c * gain * wave, 3)
            if p.humidity_rh is not None:
                p.humidity_rh = round(max(10.0, min(99.5, p.humidity_rh - rh_amp_max_pct * gain * wave)), 3)
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_incipient_condensation(
    points: list[TelemetryPoint],
    onset_idx: int,
    rh_slope_pct_per_hour: float = 0.65,
    temp_slope_c_per_hour: float = 0.04,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Ramp humidity and temperature gently upward from onset_idx toward dew point saturation."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            p.temperature_c = round(p.temperature_c + temp_slope_c_per_hour * elapsed_h, 3)
            if p.humidity_rh is not None:
                p.humidity_rh = round(min(99.5, p.humidity_rh + rh_slope_pct_per_hour * elapsed_h), 3)
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_incipient_hygrometer_drift(
    points: list[TelemetryPoint],
    onset_idx: int,
    sensor_id: str | None = None,
    rh_slope_pct_per_hour: float = -0.8,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Ramp a single probe relative humidity away from healthy sibling probes after onset_idx."""
    cloned = _clone_sorted_points(points)
    if not cloned:
        return cloned
    target_sensor = sensor_id or sorted({p.sensor_id for p in cloned})[-1]
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        if p.sensor_id != target_sensor or p.humidity_rh is None:
            continue
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            p.humidity_rh = round(max(10.0, min(99.5, p.humidity_rh + rh_slope_pct_per_hour * elapsed_h)), 3)
            p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_incipient_ct_compressor_fault(
    points: list[TelemetryPoint],
    onset_idx: int,
    amps_creep_per_hour: float = 0.55,
    temp_lag_hours: float = 6.0,
    temp_slope_c_per_hour: float = 0.14,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Overlay a fouled condenser or slow refrigerant leak where current climbs before air temp.

    Compressor amperage rises immediately at onset_idx while box air temperature holds
    steady for temp_lag_hours before drifting upward past the cooling ceiling.
    """
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            base_amps = p.compressor_amps if p.compressor_amps is not None else 10.0
            new_amps = round(base_amps + amps_creep_per_hour * elapsed_h, 3)
            p.compressor_amps = new_amps
            p.compressor_on = round(max(0.0, min(1.0, new_amps / CHEESE_FACTORY_MAX_CURRENT_A)), 4)
            if elapsed_h > temp_lag_hours:
                lag_elapsed = elapsed_h - temp_lag_hours
                p.temperature_c = round(p.temperature_c + temp_slope_c_per_hour * lag_elapsed, 3)
                if p.humidity_rh is not None:
                    p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def inject_dead_compressor_fault(
    points: list[TelemetryPoint],
    onset_idx: int,
    temp_slope_c_per_hour: float = 0.35,
    step_minutes: int = 15,
) -> list[TelemetryPoint]:
    """Overlay a breaker trip where compressor current drops to zero and room temp climbs."""
    cloned = _clone_sorted_points(points)
    timestamps = _unique_timestamps(cloned)
    ts_to_rank = {ts: i for i, ts in enumerate(timestamps)}
    dt_hours = max(1.0 / 60.0, step_minutes / 60.0)

    for p in cloned:
        rank = ts_to_rank[p.timestamp]
        if rank >= onset_idx:
            elapsed_h = (rank - onset_idx) * dt_hours
            p.compressor_amps = 0.0
            p.compressor_on = 0.0
            p.temperature_c = round(p.temperature_c + temp_slope_c_per_hour * elapsed_h, 3)
            if p.humidity_rh is not None:
                p.dew_point_c = round(compute_dew_point_c(p.temperature_c, p.humidity_rh), 3)
    return cloned


def get_dataset_date_bounds(points: list[TelemetryPoint]) -> tuple[datetime, datetime]:
    """Return inclusive UTC start and end timestamps for a collection of telemetry points."""
    timestamps = [p.timestamp for p in points]
    if not timestamps:
        now = datetime.now(timezone.utc)
        return now - timedelta(days=7), now
    return min(timestamps), max(timestamps)
