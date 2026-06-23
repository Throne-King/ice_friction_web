"""
Virtual Simulation Service
Orchestrates simulation parameter validation, algorithm execution,
data formatting, and persistence.
"""

import json
import pandas as pd
from typing import Dict, Optional
from sqlalchemy.orm import Session

from algorithms.simulation import simulate_friction_data
from algorithms.stribeck import auto_fit, identify_lubrication_zones
from models import SimulationRecord


def run_simulation(params: Dict) -> Dict:
    """
    Execute a virtual simulation with the given parameters.

    Args:
        params: Dictionary of simulation parameters

    Returns:
        Dictionary with simulation results including:
        - friction_data: velocity-friction data
        - stribeck_fit: multi-model fitting results
        - lubrication_zones: identified lubrication regime zones
        - params_summary: parameter summary with correction factors
    """
    # Run simulation
    result = simulate_friction_data(
        temperature=params.get('temperature', -5.0),
        load=params.get('load', 50.0),
        velocity_min=params.get('velocity_min', 0.001),
        velocity_max=params.get('velocity_max', 0.5),
        velocity_points=params.get('velocity_points', 100),
        porosity=params.get('porosity', 5.0),
        roughness=params.get('roughness', 1.0),
        sample_rate=params.get('sample_rate', 50.0),
        noise_level=params.get('noise_level', 0.02),
        seed=params.get('seed'),
    )

    # Run Stribeck fitting
    stribeck_result = auto_fit(result['velocities'], result['mu_noisy'])

    # Identify lubrication zones from recommended model
    zones = []
    if stribeck_result['recommended'] is not None:
        rec_model = stribeck_result['results'][stribeck_result['recommended']]
        if rec_model is not None:
            zones = identify_lubrication_zones(
                result['velocities'],
                rec_model['mu_fit']
            )

    # Build response
    friction_data = result['friction_data']

    return {
        'friction_data': friction_data.to_dict(orient='records'),
        'tension_data': result['tension_data'].to_dict(orient='records'),
        'accel_data': result['accel_data'].to_dict(orient='records'),
        'stribeck': {
            'results': {
                k: {
                    'model_name': v['model_name'] if v else None,
                    'r_squared': v['r_squared'] if v else None,
                    'bic': v['bic'] if v else None,
                    'converged': v['converged'] if v else False,
                    'params': v['params'] if v else None,
                    'mu_fit': v['mu_fit'] if v else None,
                }
                for k, v in stribeck_result['results'].items()
            },
            'recommended': stribeck_result['recommended'],
            'recommended_model': stribeck_result['recommended_model'],
            'recommended_r2': stribeck_result['recommended_r2'],
            'recommendation_msg': stribeck_result['recommendation_msg'],
            'all_failed': stribeck_result['all_failed'],
            'scores': stribeck_result.get('scores', {}),
        },
        'lubrication_zones': zones,
        'params_summary': result['params'],
    }


def save_simulation(db: Session, user_id: int, record_name: str, params: Dict, result: Dict) -> SimulationRecord:
    """Save simulation record to database."""
    record = SimulationRecord(
        user_id=user_id,
        record_name=record_name,
        temperature=params.get('temperature', -5.0),
        load=params.get('load', 50.0),
        velocity_min=params.get('velocity_min', 0.001),
        velocity_max=params.get('velocity_max', 0.5),
        velocity_points=params.get('velocity_points', 100),
        porosity=params.get('porosity', 5.0),
        roughness=params.get('roughness', 1.0),
        sample_rate=params.get('sample_rate', 50.0),
        noise_level=params.get('noise_level', 0.02),
        avg_friction_coeff=result['params_summary']['avg_friction_coefficient'],
        result_data_json=json.dumps(result, ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_simulation_list(db: Session, user_id: int, page: int = 1, page_size: int = 20) -> Dict:
    """Get paginated list of user's simulation records."""
    query = db.query(SimulationRecord).filter(
        SimulationRecord.user_id == user_id
    ).order_by(SimulationRecord.create_time.desc())

    total = query.count()
    records = query.offset((page - 1) * page_size).limit(page_size).all()

    items = []
    for r in records:
        items.append({
            'id': r.id,
            'record_name': r.record_name,
            'temperature': r.temperature,
            'load': r.load,
            'velocity_min': r.velocity_min,
            'velocity_max': r.velocity_max,
            'porosity': r.porosity,
            'roughness': r.roughness,
            'avg_friction_coeff': r.avg_friction_coeff,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        })

    return {
        'total': total,
        'page': page,
        'page_size': page_size,
        'items': items,
    }


def get_simulation_detail(db: Session, user_id: int, record_id: int) -> Optional[Dict]:
    """Get a single simulation record with full result data."""
    record = db.query(SimulationRecord).filter(
        SimulationRecord.id == record_id,
        SimulationRecord.user_id == user_id,
    ).first()

    if not record:
        return None

    result = json.loads(record.result_data_json) if record.result_data_json else {}

    return {
        'id': record.id,
        'record_name': record.record_name,
        'params': {
            'temperature': record.temperature,
            'load': record.load,
            'velocity_min': record.velocity_min,
            'velocity_max': record.velocity_max,
            'velocity_points': record.velocity_points,
            'porosity': record.porosity,
            'roughness': record.roughness,
            'sample_rate': record.sample_rate,
            'noise_level': record.noise_level,
        },
        'avg_friction_coeff': record.avg_friction_coeff,
        'create_time': record.create_time.isoformat() if record.create_time else None,
        'result': result,
    }


def delete_simulation(db: Session, user_id: int, record_id: int) -> bool:
    """Delete a simulation record. Returns True if deleted, False if not found."""
    record = db.query(SimulationRecord).filter(
        SimulationRecord.id == record_id,
        SimulationRecord.user_id == user_id,
    ).first()
    if not record:
        return False
    db.delete(record)
    db.commit()
    return True
