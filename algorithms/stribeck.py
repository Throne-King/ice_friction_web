"""
§6 Stribeck Curve Modeling and Fitting Algorithms
Implements 4 classical tribology models, Levenberg-Marquardt fitting,
multi-model evaluation with R²/BIC scoring, and automatic optimal model selection.
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Dict, List, Optional, Tuple
import warnings


# ──────────────────────────────────────────────────────────
# §6.2 Four Built-in Stribeck Models
# ──────────────────────────────────────────────────────────

def model_power(v, a, b, c):
    """
    Power-law model (baseline model).

    μ(v) = a × v^b + c

    Characteristics: Simple form, fast fitting, suitable for mixed-lubrication
    dominated ice friction data.
    """
    return a * np.power(np.maximum(v, 1e-10), b) + c


def model_exponential(v, a, b, c):
    """
    Exponential model.

    μ(v) = a × e^(-b × v) + c

    Characteristics: Rapid decrease at low speeds, suitable for
    boundary → mixed lubrication fast transition scenarios.
    """
    return a * np.exp(-b * v) + c


def model_tanh(v, a, b, c, d):
    """
    Hyperbolic tangent model.

    μ(v) = a × tanh(b / v) + c × v + d

    Characteristics: Complete coverage of boundary, mixed, and hydrodynamic
    three-zone characteristics. More physically meaningful.
    """
    # Prevent division by zero
    v_safe = np.maximum(v, 1e-10)
    return a * np.tanh(b / v_safe) + c * v + d


def model_ice_modified(v, mu_0, k, m, alpha):
    """
    Ice friction modified model.

    μ(v) = μ₀ + k × v^m × e^(-α × v)

    Characteristics: Optimized for ice friction low-temperature properties,
    adapts to ice surface water-film lubrication behavior.
    """
    return mu_0 + k * np.power(np.maximum(v, 1e-10), m) * np.exp(-alpha * v)


# Model registry with initial parameter guesses
MODELS = {
    'power': {
        'func': model_power,
        'name': '幂函数模型',
        'params': ['a', 'b', 'c'],
        'p0': [0.05, -0.3, 0.06],
        'bounds': ([-np.inf, -2, -np.inf], [np.inf, 2, np.inf]),
    },
    'exponential': {
        'func': model_exponential,
        'name': '指数模型',
        'params': ['a', 'b', 'c'],
        'p0': [0.1, 20, 0.05],
        'bounds': ([-np.inf, 0, -np.inf], [np.inf, 200, np.inf]),
    },
    'tanh': {
        'func': model_tanh,
        'name': '双曲正切模型',
        'params': ['a', 'b', 'c', 'd'],
        'p0': [0.02, 0.01, 0.01, 0.06],
        'bounds': ([-np.inf, 0.001, -np.inf, -np.inf], [np.inf, 1, np.inf, np.inf]),
    },
    'ice_modified': {
        'func': model_ice_modified,
        'name': '冰摩擦修正模型',
        'params': ['mu_0', 'k', 'm', 'alpha'],
        'p0': [0.06, 0.05, 0.5, 40],
        'bounds': ([0, 0, 0, 0], [np.inf, np.inf, 2, 200]),
    },
}


# ──────────────────────────────────────────────────────────
# §6.3-6.4 Fitting & Evaluation
# ──────────────────────────────────────────────────────────

def fit_model(v: np.ndarray, mu: np.ndarray, model_key: str) -> Optional[Dict]:
    """
    Fit a single Stribeck model to velocity-friction data using
    Levenberg-Marquardt nonlinear least squares.

    Args:
        v: Velocity array
        mu: Friction coefficient array
        model_key: Key in MODELS registry

    Returns:
        Dictionary with fit results or None if fitting failed
    """
    model_info = MODELS[model_key]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            popt, pcov = curve_fit(
                model_info['func'],
                v, mu,
                p0=model_info['p0'],
                bounds=model_info['bounds'],
                maxfev=10000,
                method='trf',
            )
    except (RuntimeError, ValueError, TypeError):
        return None  # Fitting did not converge

    # Calculate fitted values
    mu_fit = model_info['func'](v, *popt)

    # Calculate residuals
    residuals = mu - mu_fit
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((mu - np.mean(mu)) ** 2)

    # R²
    if ss_tot > 0:
        r_squared = 1 - ss_res / ss_tot
    else:
        r_squared = 0.0

    # BIC
    n = len(v)
    k = len(model_info['params'])
    if n > k and ss_res > 0:
        bic = n * np.log(ss_res / n) + k * np.log(n)
    else:
        bic = np.inf

    # Parameter dictionary
    params_dict = {name: round(float(val), 8) for name, val in zip(model_info['params'], popt)}

    return {
        'model_key': model_key,
        'model_name': model_info['name'],
        'params': params_dict,
        'param_values': [round(float(v), 8) for v in popt],
        'r_squared': round(float(r_squared), 6),
        'sse': round(float(ss_res), 8),
        'bic': round(float(bic), 4),
        'mu_fit': [round(float(v), 6) for v in mu_fit],
        'converged': True,
    }


def auto_fit(v: np.ndarray, mu: np.ndarray) -> Dict:
    """
    Automatic multi-model Stribeck fitting with intelligent best-model selection.

    Process:
    1. Fit all 4 models
    2. Filter out non-converged or R² < 0.5 models
    3. Score qualified models: R² (70% weight) + BIC (30% weight)
    4. Recommend highest-scoring model

    Args:
        v: Velocity array
        mu: Friction coefficient array

    Returns:
        Dictionary with all model results, recommended model, and scores
    """
    results = {}
    qualified = {}

    for model_key in MODELS:
        result = fit_model(v, mu, model_key)
        results[model_key] = result
        if result is not None and result['r_squared'] >= 0.5:
            qualified[model_key] = result

    # If no model qualified, return all results with failure flag
    if not qualified:
        return {
            'results': results,
            'recommended': None,
            'recommendation_msg': '数据质量较差，所有模型均无法完成有效拟合',
            'all_failed': True,
        }

    # Score qualified models
    # Normalize R² (higher is better, already 0-1)
    # Normalize BIC (lower is better → invert)
    bic_values = np.array([qualified[k]['bic'] for k in qualified])
    r2_values = np.array([qualified[k]['r_squared'] for k in qualified])

    # Min-max normalize BIC inverted
    if bic_values.max() - bic_values.min() > 0:
        bic_norm = 1 - (bic_values - bic_values.min()) / (bic_values.max() - bic_values.min())
    else:
        bic_norm = np.ones_like(bic_values)

    # Combined score: 70% R² + 30% BIC
    scores = 0.7 * r2_values + 0.3 * bic_norm

    # Find best model
    best_idx = np.argmax(scores)
    best_key = list(qualified.keys())[best_idx]
    best_model = qualified[best_key]

    # Build scores dict
    score_dict = {}
    for i, key in enumerate(qualified.keys()):
        score_dict[key] = {
            'r2_score': round(float(r2_values[i]), 6),
            'bic_score': round(float(bic_norm[i]), 4),
            'combined_score': round(float(scores[i]), 4),
        }

    return {
        'results': results,
        'recommended': best_key,
        'recommended_model': best_model['model_name'],
        'recommended_params': best_model['params'],
        'recommended_r2': best_model['r_squared'],
        'scores': score_dict,
        'all_failed': False,
        'recommendation_msg': f"推荐模型：{best_model['model_name']}（R²={best_model['r_squared']:.4f}）",
    }


def identify_lubrication_zones(v: np.ndarray, mu_fit: np.ndarray) -> List[Dict]:
    """
    Identify lubrication regime zones from a fitted Stribeck curve.

    Uses derivative analysis:
    - Boundary lubrication: steep negative slope (dμ/dv < -0.5)
    - Mixed lubrication: moderate negative slope (-0.5 ≤ dμ/dv < -0.02)
    - Hydrodynamic lubrication: near-zero or positive slope (dμ/dv ≥ -0.02)

    Args:
        v: Velocity array
        mu_fit: Fitted friction coefficient array

    Returns:
        List of zone dictionaries with start/end indices and labels
    """
    if len(v) < 3:
        return []

    # Calculate numerical derivative (dμ/dv)
    dv = np.diff(v)
    dmu = np.diff(mu_fit)
    with np.errstate(divide='ignore', invalid='ignore'):
        derivative = np.where(dv > 0, dmu / dv, 0)

    zones = []
    current_zone = None
    zone_start = 0

    for i in range(len(derivative)):
        d = derivative[i]

        if d < -0.5:
            zone_label = 'boundary'
            zone_name = '边界润滑区'
        elif d < -0.02:
            zone_label = 'mixed'
            zone_name = '混合润滑区'
        else:
            zone_label = 'hydrodynamic'
            zone_name = '流体润滑区'

        if current_zone != zone_label:
            if current_zone is not None and i - zone_start > 1:
                zones.append({
                    'label': current_zone,
                    'name': '边界润滑区' if current_zone == 'boundary' else
                            '混合润滑区' if current_zone == 'mixed' else '流体润滑区',
                    'start_idx': zone_start,
                    'end_idx': i,
                    'v_start': round(float(v[zone_start]), 6),
                    'v_end': round(float(v[min(i, len(v)-1)]), 6),
                })
            current_zone = zone_label
            zone_start = i

    # Add final zone
    if current_zone is not None and len(derivative) - zone_start > 1:
        zones.append({
            'label': current_zone,
            'name': '边界润滑区' if current_zone == 'boundary' else
                    '混合润滑区' if current_zone == 'mixed' else '流体润滑区',
            'start_idx': zone_start,
            'end_idx': len(v) - 1,
            'v_start': round(float(v[zone_start]), 6),
            'v_end': round(float(v[-1]), 6),
        })

    return zones
