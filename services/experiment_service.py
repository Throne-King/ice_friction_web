"""
Real Experiment Processing Service
Orchestrates CSV file parsing, data processing pipeline,
result persistence, and retrieval.
"""

import json
import io
import pandas as pd
from typing import Dict, Optional
from sqlalchemy.orm import Session

from algorithms.experiment import process_experiment
from algorithms.stribeck import auto_fit
from models import ExperimentRecord


def parse_csv_file(file_content: bytes) -> pd.DataFrame:
    """
    Parse uploaded CSV file content to DataFrame.

    Args:
        file_content: Raw bytes of CSV file

    Returns:
        Parsed DataFrame
    """
    content_str = file_content.decode('utf-8-sig')  # Handle BOM
    df = pd.read_csv(io.StringIO(content_str))
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    return df


def run_experiment(
    tension_file: bytes,
    tension_filename: str,
    accel_file: Optional[bytes],
    accel_filename: Optional[str],
    mass_g: float,
    gravity: float = 9.81,
    inertia_correction: bool = False,
) -> Dict:
    """
    Execute real experiment data processing.

    Args:
        tension_file: Raw bytes of tension CSV file
        tension_filename: Original filename of tension file
        accel_file: Raw bytes of acceleration CSV file (optional)
        accel_filename: Original filename of acceleration file
        mass_g: Sliding component mass in grams
        gravity: Gravitational acceleration
        inertia_correction: Enable inertia force correction

    Returns:
        Processing result dictionary
    """
    # Parse tension file
    try:
        tension_df = parse_csv_file(tension_file)
    except Exception as e:
        return {'error': f'拉力文件解析失败: {str(e)}', 'data': None, 'statistics': None}

    # Parse acceleration file if provided
    accel_df = None
    if accel_file is not None:
        try:
            accel_df = parse_csv_file(accel_file)
        except Exception as e:
            return {'error': f'加速度文件解析失败: {str(e)}', 'data': None, 'statistics': None}

    # Process experiment data
    result = process_experiment(
        tension_df=tension_df,
        accel_df=accel_df,
        mass_g=mass_g,
        g=gravity,
        inertia_correction=inertia_correction,
    )

    if result.get('error'):
        return result

    # Add filenames
    result['force_file_name'] = tension_filename
    result['accel_file_name'] = accel_filename

    # Run Stribeck fitting if data is available
    if result['data'] is not None and len(result['data']) >= 5:
        # For real experiments, we don't have direct velocity data.
        # Use time as a proxy or skip Stribeck fitting.
        # The friction coefficient-time curve is the main output.
        result['stribeck'] = None  # Stribeck needs velocity data
    else:
        result['stribeck'] = None

    # Convert DataFrame to records for JSON serialization
    # Replace NaN/inf with None for valid JSON output
    if result['data'] is not None:
        import numpy as _np
        df_clean = result['data'].replace({_np.nan: None, _np.inf: None, -_np.inf: None})
        result['data_records'] = df_clean.to_dict(orient='records')
        result['data_preview'] = result['data_records'][:200] if len(result['data_records']) > 200 else result['data_records']
    else:
        result['data_records'] = []
        result['data_preview'] = []

    # Replace NaN in statistics too
    if result.get('statistics'):
        for k, v in result['statistics'].items():
            if v is not None and isinstance(v, float) and (_np.isnan(v) or _np.isinf(v)):
                result['statistics'][k] = None

    return result


def save_experiment(
    db: Session,
    user_id: int,
    record_name: str,
    result: Dict,
    mass_g: float,
    gravity: float,
    inertia_correction: bool,
    force_filename: str,
    accel_filename: Optional[str],
) -> ExperimentRecord:
    """Save experiment record to database."""
    stats = result.get('statistics', {})

    record = ExperimentRecord(
        user_id=user_id,
        record_name=record_name,
        mass=mass_g,
        load=result.get('load', 0),
        gravity=gravity,
        inertia_correction=1 if inertia_correction else 0,
        data_points=result.get('data_points', 0),
        avg_friction_coeff=stats.get('mean') if stats.get('mean') is not None else 0,
        friction_std=stats.get('std') if stats.get('std') is not None else 0,
        friction_min=stats.get('min'),
        friction_max=stats.get('max'),
        friction_median=stats.get('median'),
        cv=stats.get('cv'),
        force_file_name=force_filename,
        accel_file_name=accel_filename,
        result_data_json=json.dumps(result, ensure_ascii=False, default=str),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_experiment_list(db: Session, user_id: int, page: int = 1, page_size: int = 20) -> Dict:
    """Get paginated list of user's experiment records."""
    query = db.query(ExperimentRecord).filter(
        ExperimentRecord.user_id == user_id
    ).order_by(ExperimentRecord.create_time.desc())

    total = query.count()
    records = query.offset((page - 1) * page_size).limit(page_size).all()

    items = []
    for r in records:
        items.append({
            'id': r.id,
            'record_name': r.record_name,
            'mass': r.mass,
            'load': r.load,
            'data_points': r.data_points,
            'avg_friction_coeff': r.avg_friction_coeff,
            'friction_std': r.friction_std,
            'inertia_correction': bool(r.inertia_correction),
            'force_file_name': r.force_file_name,
            'accel_file_name': r.accel_file_name,
            'create_time': r.create_time.isoformat() if r.create_time else None,
        })

    return {
        'total': total,
        'page': page,
        'page_size': page_size,
        'items': items,
    }


def get_experiment_detail(db: Session, user_id: int, record_id: int) -> Optional[Dict]:
    """Get a single experiment record with full result data."""
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == record_id,
        ExperimentRecord.user_id == user_id,
    ).first()
    if not record:
        return None

    result = {}
    if record.result_data_json:
        try:
            result = json.loads(record.result_data_json)
        except json.JSONDecodeError:
            pass

    return {
        'id': record.id,
        'record_name': record.record_name,
        'config': {
            'mass': record.mass,
            'load': record.load,
            'gravity': record.gravity,
            'inertia_correction': bool(record.inertia_correction),
        },
        'statistics': {
            'mean': record.avg_friction_coeff,
            'std': record.friction_std,
            'min': record.friction_min,
            'max': record.friction_max,
            'median': record.friction_median,
            'cv': record.cv,
            'data_points': record.data_points,
        },
        'force_file_name': record.force_file_name,
        'accel_file_name': record.accel_file_name,
        'create_time': record.create_time.isoformat() if record.create_time else None,
        'result': result,
    }


def delete_experiment(db: Session, user_id: int, record_id: int) -> bool:
    """Delete an experiment record."""
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == record_id,
        ExperimentRecord.user_id == user_id,
    ).first()
    if not record:
        return False
    db.delete(record)
    db.commit()
    return True
