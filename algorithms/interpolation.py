"""
§3.2 & §5.3 Dual-Sensor Time Alignment Algorithm
Implements linear interpolation for time axis alignment and
automatic experiment start-zero detection.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


def detect_start_zero(
    signal_series: pd.Series,
    threshold_ratio: float = 0.1,
) -> float:
    """
    Find the time value where signal first exceeds threshold.

    Uses the series index as the time coordinate. Returns the index
    value (not the integer position) at the detected point.

    Args:
        signal_series: Signal time series (index = time in seconds)
        threshold_ratio: Ratio of max value for threshold (default 0.1)

    Returns:
        Time value at detection point (the index value, not position)
    """
    values = signal_series.values
    v_max = np.max(np.abs(values))
    if v_max == 0:
        return float(signal_series.index[0])

    threshold = threshold_ratio * v_max
    above = np.abs(values) > threshold
    idx = 0
    for i in range(len(above)):
        if above[i]:
            idx = i
            break
    # Return the actual index VALUE (which is the time coordinate)
    return float(signal_series.index[idx])


def interpolate_align(
    tension_df: pd.DataFrame,
    accel_df: pd.DataFrame,
    tension_time_col: str = 'time',
    accel_time_col: str = 'time',
) -> pd.DataFrame:
    """
    Align dual-sensor data using linear interpolation.

    Uses tension sensor timeline as reference. Interpolates acceleration
    data to match tension time points.

    Args:
        tension_df: Tension sensor DataFrame with time and tension columns
        accel_df: Acceleration sensor DataFrame with time, ax, ay, az, ah columns

    Returns:
        Merged DataFrame with aligned time axis containing all sensor fields
    """
    ref_time = tension_df[tension_time_col].values.astype(float)
    accel_time = accel_df[accel_time_col].values.astype(float)

    if len(accel_time) == 0 or len(ref_time) == 0:
        return tension_df.copy()

    accel_components = ['ax', 'ay', 'az', 'ah']
    interpolated = {}

    for col in accel_components:
        if col in accel_df.columns:
            values = accel_df[col].values.astype(float)
            interp_vals = np.interp(
                ref_time, accel_time, values,
                left=values[0], right=values[-1]
            )
            interpolated[col] = interp_vals

    result = pd.DataFrame()
    result['time'] = ref_time
    if 'tension' in tension_df.columns:
        result['tension'] = tension_df['tension'].values

    for col, vals in interpolated.items():
        result[col] = vals

    return result


def process_timeline(
    tension_df: pd.DataFrame,
    accel_df: pd.DataFrame,
    tension_time_col: str = 'time',
    accel_time_col: str = 'time',
) -> pd.DataFrame:
    """
    Full timeline processing: detect zero, shift both timelines,
    interpolate-align acceleration to tension timeline.

    Uses the time column values for zero detection — looks up actual
    timestamps, not integer positions.

    Args:
        tension_df: Raw tension data (time in s, tension in N)
        accel_df: Raw acceleration data (time in s, components in m/s²)
    """
    # ── Detect start times using actual time coordinates ──
    # Set index to time column temporarily for proper time-based detection
    tension_indexed = tension_df.set_index(tension_time_col)
    accel_indexed = accel_df.set_index(accel_time_col)

    # The series index is now the time column → threshold detection
    # returns the actual time value
    t_zero = detect_start_zero(tension_indexed['tension'])

    a_zero = None
    if 'ah' in accel_indexed.columns:
        a_zero = detect_start_zero(accel_indexed['ah'])

    # ── Shift timelines ──
    tension_aligned = tension_df.copy()
    tension_aligned['time'] = tension_df['time'] - t_zero

    accel_aligned = accel_df.copy()
    shift = a_zero if a_zero is not None else t_zero
    accel_aligned['time'] = accel_df['time'] - shift

    # ── Filter to non-negative times ──
    tension_aligned = tension_aligned[tension_aligned['time'] >= 0].reset_index(drop=True)
    accel_aligned = accel_aligned[accel_aligned['time'] >= 0].reset_index(drop=True)

    if len(tension_aligned) == 0 or len(accel_aligned) == 0:
        # Both sensors start at t=0, no shift needed — just align directly
        return interpolate_align(tension_df, accel_df)

    return interpolate_align(tension_aligned, accel_aligned)
