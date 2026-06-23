"""
§3.1 Sensor Unit Conversion Algorithms
Implements acceleration unit conversion, time unit conversion, and load calculation.
"""

import pandas as pd
import numpy as np


def convert_accel_unit(df: pd.DataFrame, g: float = 9.81) -> pd.DataFrame:
    """
    Convert acceleration from raw unit (0.001g) to m/s².

    Formula: a [m/s²] = a_raw × 0.001 × g

    Args:
        df: DataFrame with columns ax, ay, az, ah in raw units (0.001g)
        g: Gravitational acceleration, default 9.81 m/s²

    Returns:
        DataFrame with converted acceleration values in m/s²
    """
    result = df.copy()
    accel_cols = ['ax', 'ay', 'az', 'ah']
    for col in accel_cols:
        if col in result.columns:
            result[col] = result[col].astype(float) * 0.001 * g
    return result


def convert_time_ms_to_s(df: pd.DataFrame, time_col: str = 'time') -> pd.DataFrame:
    """
    Convert time from milliseconds to seconds.

    Formula: t [s] = t [ms] / 1000

    Args:
        df: DataFrame with time column in ms
        time_col: Name of the time column

    Returns:
        DataFrame with time converted to seconds
    """
    result = df.copy()
    if time_col in result.columns:
        result[time_col] = result[time_col].astype(float) / 1000.0
    return result


def calc_load_by_mass(mass_g: float, g: float = 9.81) -> float:
    """
    Calculate normal load from sliding component mass.

    Formula: F_N = m[kg] × g = (mass_g / 1000) × g

    Args:
        mass_g: Mass in grams
        g: Gravitational acceleration, default 9.81 m/s²

    Returns:
        Normal load in Newtons
    """
    mass_kg = mass_g / 1000.0
    return mass_kg * g
