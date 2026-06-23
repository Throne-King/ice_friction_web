"""
§3.3 Mathematical Statistics Algorithms
Computes complete statistical indicators for friction coefficient sequences.
All formulas follow standard statistical definitions.
"""

import numpy as np
from typing import Dict


def calc_statistics(coefficients: np.ndarray) -> Dict:
    """
    Calculate comprehensive statistical indicators for friction coefficient data.

    Computes:
    - Mean (arithmetic average): μ̄ = (1/n)Σμᵢ
    - Median: middle value after sorting
    - Variance (sample): S² = (1/(n-1))Σ(μᵢ - μ̄)²
    - Standard deviation: S = √S²
    - Range: R = μ_max - μ_min
    - Coefficient of variation: CV = (S / μ̄) × 100%
    - Data count and valid data count

    Args:
        coefficients: Array of friction coefficient values

    Returns:
        Dictionary with all statistical indicators
    """
    # Remove NaN and inf values
    valid = coefficients[np.isfinite(coefficients)]

    if len(valid) == 0:
        return {
            'count': len(coefficients),
            'valid_count': 0,
            'mean': None,
            'median': None,
            'variance': None,
            'std': None,
            'range': None,
            'cv': None,
            'min': None,
            'max': None,
        }

    mean_val = float(np.mean(valid))
    median_val = float(np.median(valid))

    if len(valid) > 1:
        variance = float(np.var(valid, ddof=1))  # Sample variance (n-1)
        std_val = float(np.std(valid, ddof=1))
    else:
        variance = 0.0
        std_val = 0.0

    range_val = float(np.max(valid) - np.min(valid))
    cv = (std_val / mean_val * 100.0) if mean_val != 0 else None

    return {
        'count': int(len(coefficients)),
        'valid_count': int(len(valid)),
        'mean': round(mean_val, 6),
        'median': round(median_val, 6),
        'variance': round(variance, 8),
        'std': round(std_val, 6),
        'range': round(range_val, 6),
        'cv': round(cv, 4) if cv is not None else None,
        'min': round(float(np.min(valid)), 6),
        'max': round(float(np.max(valid)), 6),
    }
