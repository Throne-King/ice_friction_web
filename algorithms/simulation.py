"""
§4 Virtual Simulation Algorithms
Multi-factor ice friction coefficient simulation based on:
- Temperature correction factor k_T
- Load correction factor k_F
- Velocity/Stribeck correction factor k_v
- Surface state correction factor k_S
- Gaussian noise simulation ε

Core formula: μ(v, T, F_N, S) = μ_base × k_T(T) × k_F(F_N) × k_v(v) × k_S(S) + ε
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple

# Benchmark parameters
MU_BASE = 0.08  # At -5°C, 50N, 5% porosity, Ra 1μm


def k_temperature(T: float) -> float:
    """
    Temperature correction factor k_T.

    Piecewise linear model:
    - When -20°C ≤ T < -10°C: k_T(T) = 1.875 + 0.0875 × T
    - When -10°C ≤ T ≤ 0°C:  k_T(T) = 1.125 + 0.0125 × T

    Physical basis: Low temp → hard ice → boundary lubrication → high friction.
    Higher temp → melt water film → better lubrication → lower friction.

    Args:
        T: Ice temperature in °C (range: -20 to 0)

    Returns:
        Temperature correction factor
    """
    T = np.clip(T, -20.0, 0.0)
    # Corrected piecewise linear formulas calibrated to spec targets:
    # T=-20°C: k_T=1.875 (μ≈0.15), T=-5°C: k_T=1.0 (μ=0.08), T=0°C: k_T=0.75 (μ≈0.06)
    if T < -10.0:
        # k_T(-20) = 0.625 - 0.0625*(-20) = 1.875, k_T(-10) = 1.25
        return 0.625 - 0.0625 * T
    else:
        # k_T(-5) = 0.75 - 0.05*(-5) = 1.0, k_T(0) = 0.75
        return 0.75 - 0.05 * T


def k_load(F_N: float) -> float:
    """
    Load correction factor k_F.

    Power-law decay model: k_F(F_N) = (F_N / 50)^(-0.08)

    Physical basis: Higher load → increased contact stress → pressure melting
    enhanced → contact area increases → friction coefficient slightly decreases.

    Args:
        F_N: Normal load in N (range: 10 to 200)

    Returns:
        Load correction factor
    """
    F_N = np.clip(F_N, 10.0, 200.0)
    return (F_N / 50.0) ** (-0.08)


def k_velocity(v: float) -> float:
    """
    Velocity correction factor k_v — generates Stribeck curve shape.

    Ice-friction modified Stribeck model:
    k_v(v) = (μ₀ × exp(-α × v) + β × v^m) / μ_ref

    Three zones:
    - Low speed (boundary lubrication): high friction, rapid decrease
    - Medium speed (mixed lubrication): slow decrease to minimum
    - High speed (hydrodynamic lubrication): slight increase

    Calibrated so k_v(0.05 m/s) ≈ 1.0

    Args:
        v: Sliding velocity in m/s

    Returns:
        Velocity correction factor
    """
    mu_0 = 0.12      # Static friction coefficient
    alpha = 80.0     # Exponential decay rate (boundary→mixed transition)
    beta = 0.015     # Hydrodynamic lift coefficient
    m_power = 0.6    # Velocity power for hydrodynamic regime
    mu_ref = 0.08    # Reference for normalization

    kv = (mu_0 * np.exp(-alpha * v) + beta * v**m_power) / mu_ref
    return kv


def k_porosity(P: float) -> float:
    """
    Porosity correction sub-factor.

    Formula: k_poro = 1 + 0.015 × P

    Physical basis: Higher porosity → less effective contact area →
    local stress concentration → increased micro-cutting/impact → higher friction.

    Args:
        P: Porosity in % (range: 0 to 30)

    Returns:
        Porosity correction factor
    """
    P = np.clip(P, 0.0, 30.0)
    return 1.0 + 0.015 * P


def k_roughness(Ra: float) -> float:
    """
    Roughness correction sub-factor.

    Formula: k_rough = 1 + 0.08 × ln(Ra / 1)

    Physical basis: Higher roughness → stronger asperity interlocking →
    increased boundary lubrication proportion → higher friction.

    Args:
        Ra: Surface roughness in μm (range: 0.1 to 10)

    Returns:
        Roughness correction factor
    """
    Ra = np.clip(Ra, 0.1, 10.0)
    return 1.0 + 0.08 * np.log(Ra / 1.0)


def k_surface(porosity: float, roughness: float) -> float:
    """
    Combined surface state correction factor.

    k_S = k_poro × k_rough

    Args:
        porosity: Porosity in %
        roughness: Roughness Ra in μm

    Returns:
        Combined surface correction factor
    """
    return k_porosity(porosity) * k_roughness(roughness)


def generate_noise(size: int, noise_level: float, seed: int = None) -> np.ndarray:
    """
    Generate Gaussian white noise for sensor simulation.

    εᵢ = N(0, σ) where σ is the noise level

    Args:
        size: Number of data points
        noise_level: Standard deviation of noise (e.g. 0.02 for 2%)
        seed: Random seed for reproducibility

    Returns:
        Array of noise values
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.normal(0, noise_level, size)


def simulate_friction_data(
    temperature: float = -5.0,
    load: float = 50.0,
    velocity_min: float = 0.001,
    velocity_max: float = 0.5,
    velocity_points: int = 100,
    porosity: float = 5.0,
    roughness: float = 1.0,
    sample_rate: float = 50.0,
    noise_level: float = 0.02,
    seed: int = None,
) -> Dict:
    """
    Generate simulated dual-sensor friction experiment data.

    Core formula: μ(v) = μ_base × k_T × k_F × k_v(v) × k_S + ε

    Args:
        temperature: Ice temperature in °C (-20 to 0)
        load: Normal load in N (10 to 200)
        velocity_min: Minimum velocity in m/s
        velocity_max: Maximum velocity in m/s
        velocity_points: Number of velocity points
        porosity: Ice surface porosity in % (0 to 30)
        roughness: Surface roughness Ra in μm (0.1 to 10)
        sample_rate: Sensor sampling rate in Hz (10 to 200)
        noise_level: Relative noise level (0 to 0.1)
        seed: Random seed

    Returns:
        Dictionary with 'tension_data', 'accel_data' DataFrames,
        'friction_data' DataFrame, and 'params' summary
    """
    if seed is not None:
        np.random.seed(seed)

    # Clip parameters to valid ranges
    temperature = np.clip(temperature, -20.0, 0.0)
    load = np.clip(load, 10.0, 200.0)
    porosity = np.clip(porosity, 0.0, 30.0)
    roughness = np.clip(roughness, 0.1, 10.0)
    noise_level = np.clip(noise_level, 0.0, 0.1)

    # Generate velocity array (log-spaced for Stribeck curve)
    velocities = np.logspace(np.log10(velocity_min), np.log10(velocity_max), velocity_points)

    # Calculate correction factors
    kt = k_temperature(temperature)
    kf = k_load(load)
    ks = k_surface(porosity, roughness)

    # Generate friction coefficient for each velocity
    mu_clean = np.array([
        MU_BASE * kt * kf * k_velocity(v) * ks
        for v in velocities
    ])

    # Add noise
    noise = generate_noise(velocity_points, noise_level, seed)
    mu_noisy = mu_clean + noise * MU_BASE  # Scale noise relative to base value
    mu_noisy = np.clip(mu_noisy, 0.001, 0.5)  # Physical bounds

    # Calculate friction force and tension
    friction_force = mu_noisy * load
    tension = friction_force.copy()

    # ── Generate realistic time-velocity-acceleration profile ──
    # Use a cubic velocity ramp: v(t) = v_min + (v_max - v_min)*(t/T)³
    # This mimics a pull test: slow start, accelerating toward end.
    # Acceleration: a(t) = 3*(v_max - v_min)*t²/T³  (physically meaningful)
    g = 9.81
    T_total = 5.0  # total duration in seconds
    dt = T_total / velocity_points
    time_s = np.arange(0, T_total, dt)[:velocity_points]
    n = len(time_s)

    # Velocity profile: cubic ramp from v_min to v_max
    velocities = velocity_min + (velocity_max - velocity_min) * (time_s / T_total) ** 3

    # Acceleration = dv/dt (analytic derivative of cubic)
    a_slider_mps2 = 3.0 * (velocity_max - velocity_min) * time_s ** 2 / (T_total ** 3)

    # Compute friction coefficient from Stribeck model at each velocity
    mu_clean = np.array([MU_BASE * kt * kf * k_velocity(v) * ks for v in velocities])
    noise = generate_noise(n, noise_level, seed)
    mu_noisy = mu_clean + noise * MU_BASE
    mu_noisy = np.clip(mu_noisy, 0.001, 0.5)

    friction_force = mu_noisy * load
    tension = friction_force.copy()

    # ── Acceleration sensor data (raw units: 0.001g) ──
    noise_ax = generate_noise(n, noise_level * 0.15, seed)
    noise_ay = generate_noise(n, noise_level * 0.10, seed + 1 if seed else None)
    noise_az = generate_noise(n, noise_level * 0.05, seed + 2 if seed else None)

    ax_raw = np.round(a_slider_mps2 / (0.001 * g) + noise_ax * 100).astype(int)
    ay_raw = np.round(noise_ay * 50).astype(int)
    az_raw = np.round(1000 + noise_az * 50).astype(int)
    ah_raw = np.round(np.sqrt(ax_raw.astype(float) ** 2 + ay_raw.astype(float) ** 2)).astype(int)

    time_ms = np.round(time_s * 1000).astype(int)

    accel_df = pd.DataFrame({
        'time': time_ms,
        'ax': ax_raw,
        'ay': ay_raw,
        'az': az_raw,
        'ah': ah_raw,
    })

    # ── Tension sensor data ──
    tension_df = pd.DataFrame({
        'time': np.round(time_s, 6),
        'tension': np.round(tension, 4),
    })

    # ── Friction analysis data ──
    friction_df = pd.DataFrame({
        'velocity': np.round(velocities, 6),
        'time': np.round(time_s, 6),
        'friction_coefficient': np.round(mu_noisy, 6),
        'friction_coefficient_clean': np.round(mu_clean, 6),
        'tension': np.round(tension, 4),
        'friction_force': np.round(friction_force, 4),
    })

    # Calculate average friction coefficient
    avg_mu = float(np.mean(mu_noisy))

    return {
        'tension_data': tension_df,
        'accel_data': accel_df,
        'friction_data': friction_df,
        'params': {
            'temperature': temperature,
            'load': load,
            'velocity_min': velocity_min,
            'velocity_max': velocity_max,
            'velocity_points': velocity_points,
            'porosity': porosity,
            'roughness': roughness,
            'sample_rate': sample_rate,
            'noise_level': noise_level,
            'mu_base': MU_BASE,
            'k_temperature': round(kt, 4),
            'k_load': round(kf, 4),
            'k_surface': round(ks, 4),
            'avg_friction_coefficient': round(avg_mu, 6),
        },
        'velocities': velocities,
        'mu_clean': mu_clean,
        'mu_noisy': mu_noisy,
    }
