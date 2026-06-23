"""
§5 Real Experiment Data Processing Algorithms
Handles CSV validation, friction coefficient calculation with optional
inertia correction, and the full experiment processing pipeline.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

from .unit_conversion import convert_accel_unit, convert_time_ms_to_s, calc_load_by_mass
from .interpolation import process_timeline
from .statistics import calc_statistics


def validate_csv(df: pd.DataFrame, required_fields: List[str]) -> Tuple[bool, str, List[str]]:
    """
    Validate CSV data format.

    Checks:
    1. Required fields exist
    2. No completely empty data
    3. Identifies missing fields

    Args:
        df: DataFrame to validate
        required_fields: List of required column names

    Returns:
        Tuple of (is_valid, error_message, missing_fields)
    """
    if df is None or df.empty:
        return False, "CSV文件为空，无有效数据", required_fields

    missing = [f for f in required_fields if f not in df.columns]
    if missing:
        return False, f"缺少必填字段: {', '.join(missing)}", missing

    return True, "", []


def clean_data(df: pd.DataFrame, numeric_cols: List[str]) -> Tuple[pd.DataFrame, int]:
    """
    Clean data by removing rows with null or non-numeric values.

    Args:
        df: DataFrame to clean
        numeric_cols: Columns that must be numeric

    Returns:
        Tuple of (cleaned_df, removed_count)
    """
    original_len = len(df)
    result = df.copy()

    # Convert to numeric, coercing errors to NaN
    for col in numeric_cols:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors='coerce')

    # Drop rows with NaN in numeric columns
    result = result.dropna(subset=[c for c in numeric_cols if c in result.columns])

    # Remove rows with negative tension or acceleration (obvious errors)
    if 'tension' in result.columns:
        result = result[result['tension'] >= 0]

    removed = original_len - len(result)
    return result.reset_index(drop=True), removed


def calc_friction_coeff(
    df: pd.DataFrame,
    load: float,
    mass_g: float = 0,
    g: float = 9.81,
    inertia_correction: bool = False,
    tension_col: str = 'tension',
    accel_col: str = 'ah',
) -> pd.DataFrame:
    """
    Calculate friction coefficient point by point.

    Basic formula: μᵢ = F_f,i / F_N

    With inertia correction (Newton's 2nd law):
    F_f_real,i = F_tension,i - m × a_h,i
    μᵢ = F_f_real,i / F_N

    Args:
        df: DataFrame with tension and optional acceleration data
        load: Normal load F_N in N
        mass_g: Sliding component mass in g (for inertia correction)
        g: Gravitational acceleration in m/s²
        inertia_correction: Whether to apply inertia force correction
        tension_col: Name of tension column
        accel_col: Name of horizontal acceleration column

    Returns:
        DataFrame with added friction_force and friction_coefficient columns
    """
    result = df.copy()

    if load <= 0:
        result['friction_force'] = np.nan
        result['friction_coefficient'] = np.nan
        result['friction_coefficient'] = result['friction_coefficient'].astype(object)
        return result

    # Calculate friction force
    if inertia_correction and accel_col in df.columns and mass_g > 0:
        mass_kg = mass_g / 1000.0
        tension = df[tension_col].values.astype(float)
        accel = df[accel_col].values.astype(float)
        real_friction = tension - mass_kg * accel
        result['friction_force'] = np.round(real_friction, 6)
    else:
        result['friction_force'] = df[tension_col].values.astype(float)

    # Calculate friction coefficient
    result['friction_coefficient'] = np.round(
        result['friction_force'].values.astype(float) / load, 6
    )

    # Mark invalid points (negative friction or load ≤ 0)
    invalid_mask = result['friction_force'] < 0
    result.loc[invalid_mask, 'friction_coefficient'] = np.nan

    return result


def process_experiment(
    tension_df: pd.DataFrame,
    accel_df: Optional[pd.DataFrame],
    mass_g: float,
    g: float = 9.81,
    inertia_correction: bool = False,
) -> Dict:
    """
    Complete real experiment data processing pipeline.

    Steps:
    1. Validate CSV format
    2. Clean data (remove null/non-numeric)
    3. Unit conversion (acceleration: 0.001g → m/s²; time: ms → s)
    4. Time axis alignment (zero detection + interpolation)
    5. Friction coefficient calculation
    6. Statistical analysis

    Args:
        tension_df: Raw tension sensor DataFrame (time_s, tension_N)
        accel_df: Raw acceleration sensor DataFrame (time_ms, ax, ay, az, ah in 0.001g)
                  Can be None for tension-only processing
        mass_g: Sliding component mass in grams
        g: Gravitational acceleration
        inertia_correction: Enable inertia force correction

    Returns:
        Dictionary with 'data' (processed DataFrame), 'statistics' (stats dict),
        'load' (calculated normal load), 'warnings' (list of warning messages)
    """
    warnings = []
    load = calc_load_by_mass(mass_g, g)

    # Validate tension data
    valid, msg, missing = validate_csv(tension_df, ['time', 'tension'])
    if not valid:
        return {'error': msg, 'data': None, 'statistics': None, 'load': load, 'warnings': warnings}

    # Clean tension data
    tension_clean, tension_removed = clean_data(tension_df, ['time', 'tension'])
    if tension_removed > 0:
        warnings.append(f"拉力数据中剔除了 {tension_removed} 行无效数据")

    if len(tension_clean) < 5:
        warnings.append("数据量不足5行，结果仅供参考")

    has_accel = accel_df is not None and not accel_df.empty

    if has_accel:
        # Validate acceleration data
        accel_fields = ['time', 'ax', 'ay', 'az', 'ah']
        valid, msg, missing = validate_csv(accel_df, accel_fields)
        if not valid:
            warnings.append(f"加速度数据校验失败: {msg}，降级为纯拉力处理")
            has_accel = False
        else:
            # Clean acceleration data
            accel_clean, accel_removed = clean_data(accel_df, accel_fields)
            if accel_removed > 0:
                warnings.append(f"加速度数据中剔除了 {accel_removed} 行无效数据")

            # Unit conversion: acceleration 0.001g → m/s²
            accel_converted = convert_accel_unit(accel_clean, g)
            # Unit conversion: time ms → s
            accel_converted = convert_time_ms_to_s(accel_converted, 'time')

            # Timeline alignment
            merged = process_timeline(tension_clean, accel_converted)
    else:
        # Tension-only processing
        merged = tension_clean.copy()
        warnings.append("未提供加速度数据，仅进行拉力分析")

    # Calculate friction coefficient
    if inertia_correction and has_accel:
        result = calc_friction_coeff(merged, load, mass_g, g, inertia_correction=True)
    else:
        if inertia_correction and not has_accel:
            warnings.append("缺少加速度数据，无法启用惯性力修正")
        result = calc_friction_coeff(merged, load, mass_g, g, inertia_correction=False)

    # Calculate statistics
    coeffs = result['friction_coefficient'].values.astype(float)
    coeffs_valid = coeffs[np.isfinite(coeffs)]
    stats = calc_statistics(coeffs_valid)

    # Check result validity
    if stats['mean'] is not None:
        if stats['mean'] < 0 or stats['mean'] > 1:
            warnings.append(f"摩擦系数均值({stats['mean']:.4f})超出0~1合理范围，请检查数据")

    return {
        'data': result,
        'statistics': stats,
        'load': round(load, 4),
        'mass_g': mass_g,
        'g': g,
        'inertia_correction': inertia_correction and has_accel,
        'warnings': warnings,
        'data_points': len(result),
        'has_accel': has_accel,
    }
