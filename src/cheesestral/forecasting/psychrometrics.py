"""Psychrometric calculations and thermal lag wall modeling for aging rooms."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

# Magnus Tetens coefficients from Alduchov and Eskridge (1996)
_MAGNUS_A = 17.625
_MAGNUS_B = 243.04

# Tetens saturation vapor pressure coefficients (kPa)
_TETENS_ES0_KPA = 0.61078
_TETENS_A = 17.27
_TETENS_B = 237.3

# Specific gas constant factor for water vapor: 100000 / 461.495
_ABS_HUMIDITY_FACTOR = 216.687


def _is_scalar_pair(a: ArrayLike, b: ArrayLike) -> bool:
    return np.ndim(a) == 0 and np.ndim(b) == 0


def _saturation_vapor_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    return _TETENS_ES0_KPA * np.exp((_TETENS_A * temp_c) / (temp_c + _TETENS_B))


def dew_point_c(temp_c: ArrayLike, rh_pct: ArrayLike) -> float | np.ndarray:
    """Compute dew point temperature in Celsius using the Magnus Tetens formula.

    Supports scalar numbers as well as NumPy arrays and preserves NaN entries.
    """
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    rh_safe = np.where(np.isnan(rh), np.nan, np.clip(rh, 1e-3, 100.0))
    gamma = np.log(rh_safe / 100.0) + (_MAGNUS_A * t) / (_MAGNUS_B + t)
    td = (_MAGNUS_B * gamma) / (_MAGNUS_A - gamma)
    if _is_scalar_pair(temp_c, rh_pct):
        return float(td)
    return td


def absolute_humidity_gm3(temp_c: ArrayLike, rh_pct: ArrayLike) -> float | np.ndarray:
    """Compute absolute humidity in grams of water vapor per cubic meter.

    Supports scalar numbers as well as NumPy arrays and preserves NaN entries.
    """
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    rh_safe = np.where(np.isnan(rh), np.nan, np.clip(rh, 0.0, 100.0))
    es_hpa = _saturation_vapor_pressure_kpa(t) * 10.0
    ea_hpa = es_hpa * (rh_safe / 100.0)
    ah = _ABS_HUMIDITY_FACTOR * ea_hpa / (t + 273.15)
    if _is_scalar_pair(temp_c, rh_pct):
        return float(ah)
    return ah


def vapor_pressure_deficit_kpa(temp_c: ArrayLike, rh_pct: ArrayLike) -> float | np.ndarray:
    """Compute vapor pressure deficit in kilopascals.

    Supports scalar numbers as well as NumPy arrays and preserves NaN entries.
    """
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    rh_safe = np.where(np.isnan(rh), np.nan, np.clip(rh, 0.0, 100.0))
    es_kpa = _saturation_vapor_pressure_kpa(t)
    vpd = np.maximum(0.0, es_kpa * (1.0 - rh_safe / 100.0))
    vpd = np.where(np.isnan(t) | np.isnan(rh), np.nan, vpd)
    if _is_scalar_pair(temp_c, rh_pct):
        return float(vpd)
    return vpd


def causal_ema_lag(
    values: ArrayLike,
    lag_hours: float = 12.0,
    step_minutes: int = 15,
) -> np.ndarray:
    """Apply a causal exponential moving average with time constant lag_hours."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        return arr.copy()
    if lag_hours <= 0.0 or len(arr) <= 1:
        return arr.copy()

    dt_h = max(1.0 / 60.0, float(step_minutes) / 60.0)
    alpha = 1.0 - math.exp(-dt_h / float(lag_hours))

    out = np.empty_like(arr, dtype=float)
    state: float | None = None
    for idx, val in enumerate(arr):
        if not np.isfinite(val):
            out[idx] = state if state is not None else np.nan
            continue
        if state is None:
            state = float(val)
        else:
            state = alpha * float(val) + (1.0 - alpha) * state
        out[idx] = state
    return out


def estimate_wall_temp_c(
    indoor_temp_c: ArrayLike,
    outdoor_temp_c: ArrayLike,
    thermal_factor: float = 0.06,
    lag_hours: float = 12.0,
    step_minutes: int = 15,
    wall_u_factor: float | None = None,
) -> float | np.ndarray:
    """Estimate interior wall or ceiling surface temperature with thermal lag.

    thermal_factor is the dimensionless interior surface factor controlling the
    fraction of the indoor to effective outdoor temperature difference reaching
    the cold wall surface (0.0 means ideal insulation, 1.0 means uninsulated).
    wall_u_factor is retained as a backward compatible alias for thermal_factor.
    """
    t_in = np.asarray(indoor_temp_c, dtype=float)
    t_out = np.asarray(outdoor_temp_c, dtype=float)
    raw_factor = wall_u_factor if wall_u_factor is not None else thermal_factor
    factor = float(np.clip(raw_factor, 0.0, 1.0))

    if _is_scalar_pair(indoor_temp_c, outdoor_temp_c):
        return float(t_in - factor * (t_in - t_out))

    t_out_eff = causal_ema_lag(t_out, lag_hours=lag_hours, step_minutes=step_minutes)
    t_wall = t_in - factor * (t_in - t_out_eff)
    return t_wall
