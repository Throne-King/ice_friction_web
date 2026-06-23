"""
Generate Simulated Test Data for Ice Friction Platform Verification

Produces realistic dual-sensor CSV files matching the real sensor data format
per §5.1 of the Requirements Document. Generates 4 scenarios for comprehensive testing.
"""

import os
import numpy as np
import pandas as pd

# Add parent to path for algorithm imports
import sys
sys.path.insert(0, os.path.dirname(__file__))

from algorithms.simulation import simulate_friction_data

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'Simulated data')


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_scenario(name: str, result: dict):
    """
    Save a simulation scenario as dual CSV files.

    Args:
        name: Scenario name (used as filename prefix)
        result: Simulation result dict from simulate_friction_data()
    """
    # Save tension sensor CSV
    tension_path = os.path.join(OUTPUT_DIR, f'{name}_tension.csv')
    result['tension_data'].to_csv(tension_path, index=False)

    # Save acceleration sensor CSV
    accel_path = os.path.join(OUTPUT_DIR, f'{name}_acceleration.csv')
    result['accel_data'].to_csv(accel_path, index=False)

    # Save friction analysis CSV
    friction_path = os.path.join(OUTPUT_DIR, f'{name}_friction_analysis.csv')
    result['friction_data'].to_csv(friction_path, index=False)

    # Print summary
    params = result['params']
    print(f"  ✅ {name}")
    print(f"     温度={params['temperature']}°C, 载荷={params['load']}N, "
          f"气孔率={params['porosity']}%, 粗糙度={params['roughness']}μm")
    print(f"     平均摩擦系数: {params['avg_friction_coefficient']:.4f}")
    print(f"     修正因子: k_T={params['k_temperature']:.4f}, "
          f"k_F={params['k_load']:.4f}, k_S={params['k_surface']:.4f}")
    print(f"     文件: {name}_tension.csv, {name}_acceleration.csv, {name}_friction_analysis.csv")
    print()


def main():
    """Generate all test scenarios."""
    print("=" * 60)
    print("冰摩擦实验平台 — 模拟测试数据生成器")
    print("=" * 60)
    print()
    ensure_output_dir()

    # ──────────────────────────────────────────────────────
    # Scenario 1: Default/Benchmark conditions
    # ──────────────────────────────────────────────────────
    print("📋 场景 1: 基准工况 (默认参数)")
    result1 = simulate_friction_data(
        temperature=-5.0, load=50.0,
        velocity_min=0.001, velocity_max=0.5, velocity_points=100,
        porosity=5.0, roughness=1.0,
        sample_rate=50.0, noise_level=0.02, seed=42,
    )
    save_scenario("scenario_01_benchmark", result1)

    # ──────────────────────────────────────────────────────
    # Scenario 2: Cold temperature
    # ──────────────────────────────────────────────────────
    print("📋 场景 2: 低温工况 (-15°C)")
    result2 = simulate_friction_data(
        temperature=-15.0, load=50.0,
        velocity_min=0.001, velocity_max=0.5, velocity_points=100,
        porosity=5.0, roughness=1.0,
        sample_rate=50.0, noise_level=0.02, seed=42,
    )
    save_scenario("scenario_02_cold", result2)

    # ──────────────────────────────────────────────────────
    # Scenario 3: Heavy load
    # ──────────────────────────────────────────────────────
    print("📋 场景 3: 高载荷工况 (150N)")
    result3 = simulate_friction_data(
        temperature=-5.0, load=150.0,
        velocity_min=0.001, velocity_max=0.5, velocity_points=100,
        porosity=5.0, roughness=1.0,
        sample_rate=50.0, noise_level=0.02, seed=42,
    )
    save_scenario("scenario_03_heavy_load", result3)

    # ──────────────────────────────────────────────────────
    # Scenario 4: Rough & Porous surface
    # ──────────────────────────────────────────────────────
    print("📋 场景 4: 粗糙多孔冰面 (气孔率20%, Ra 5μm)")
    result4 = simulate_friction_data(
        temperature=-5.0, load=50.0,
        velocity_min=0.001, velocity_max=0.5, velocity_points=100,
        porosity=20.0, roughness=5.0,
        sample_rate=50.0, noise_level=0.02, seed=42,
    )
    save_scenario("scenario_04_rough_porous", result4)

    # ──────────────────────────────────────────────────────
    # Scenario 5: Near melting point + high noise
    # ──────────────────────────────────────────────────────
    print("📋 场景 5: 近熔点 + 高噪声 (-1°C, 5%噪声)")
    result5 = simulate_friction_data(
        temperature=-1.0, load=50.0,
        velocity_min=0.001, velocity_max=0.5, velocity_points=150,
        porosity=5.0, roughness=1.0,
        sample_rate=100.0, noise_level=0.05, seed=42,
    )
    save_scenario("scenario_05_warm_noisy", result5)

    # ──────────────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────────────
    print("=" * 60)
    print("✅ 全部场景生成完成！")
    print(f"📁 输出目录: {OUTPUT_DIR}")
    print()
    print("📊 摩擦系数对比总结:")
    print(f"  基准工况 (-5°C, 50N, 光滑):     μ ≈ {result1['params']['avg_friction_coefficient']:.4f}")
    print(f"  低温工况 (-15°C, 50N, 光滑):    μ ≈ {result2['params']['avg_friction_coefficient']:.4f}")
    print(f"  高载荷 (-5°C, 150N, 光滑):      μ ≈ {result3['params']['avg_friction_coefficient']:.4f}")
    print(f"  粗糙多孔 (-5°C, 50N, 粗糙):     μ ≈ {result4['params']['avg_friction_coefficient']:.4f}")
    print(f"  近熔点+噪声 (-1°C, 50N, 光滑):  μ ≈ {result5['params']['avg_friction_coefficient']:.4f}")
    print()
    print("💡 验证要点:")
    print("  1. 温度越低 → 摩擦系数越大 ✓" if result2['params']['avg_friction_coefficient'] > result1['params']['avg_friction_coefficient'] else "  ✗ 温度趋势异常")
    print("  2. 载荷越大 → 摩擦系数越小 ✓" if result3['params']['avg_friction_coefficient'] < result1['params']['avg_friction_coefficient'] else "  ✗ 载荷趋势异常")
    print("  3. 表面越粗糙 → 摩擦系数越大 ✓" if result4['params']['avg_friction_coefficient'] > result1['params']['avg_friction_coefficient'] else "  ✗ 表面趋势异常")
    print("  4. 近熔点 → 摩擦系数降低 ✓" if result5['params']['avg_friction_coefficient'] < result1['params']['avg_friction_coefficient'] else "  ✗ 温度趋势异常")
    print()

    # Save a summary file
    summary = []
    for name, r in [
        ("基准工况", result1), ("低温工况", result2), ("高载荷", result3),
        ("粗糙多孔", result4), ("近熔点+噪声", result5),
    ]:
        summary.append({
            "场景": name,
            "温度_°C": r['params']['temperature'],
            "载荷_N": r['params']['load'],
            "气孔率_%": r['params']['porosity'],
            "粗糙度_μm": r['params']['roughness'],
            "平均摩擦系数": round(r['params']['avg_friction_coefficient'], 6),
            "k_T": r['params']['k_temperature'],
            "k_F": r['params']['k_load'],
            "k_S": r['params']['k_surface'],
        })
    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(OUTPUT_DIR, 'scenario_summary.csv')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"📋 场景对比摘要已保存至: {summary_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
