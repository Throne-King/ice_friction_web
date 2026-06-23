"""
Virtual Simulation API Router
Endpoints for simulating ice friction experiments and managing simulation records.
"""

import io
import csv
from fastapi import APIRouter, Depends, HTTPException, Header, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Optional

from models import get_db
from schemas import SimulationParams, SimulationSaveRequest, SimulationResponse
from services.auth_service import decode_token
from services.simulation_service import (
    run_simulation, save_simulation, get_simulation_list,
    get_simulation_detail, delete_simulation,
)

router = APIRouter()


def get_user_id(authorization: Optional[str] = Header(None)) -> int:
    """Extract user_id from JWT Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        return 1  # Default user for demo/no-auth mode
    token = authorization.replace("Bearer ", "")
    payload = decode_token(token)
    if payload is None:
        return 1  # Default user
    return payload.get('user_id', 1)


@router.post("/generate")
async def generate_simulation(params: SimulationParams):
    """
    Generate simulated friction experiment data based on input parameters.

    Returns friction coefficient data, Stribeck curve fitting results,
    and simulated dual-sensor output data.
    """
    try:
        result = run_simulation(params.model_dump())
        return SimulationResponse(data=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": 500, "msg": f"模拟生成失败: {str(e)}"})


@router.post("/save")
async def save_simulation_record(
    req: SimulationSaveRequest,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Save a simulation result to the database."""
    params = req.params.model_dump()
    result = run_simulation(params)
    record = save_simulation(db, user_id, req.record_name, params, result)
    return {
        "code": 200,
        "msg": "保存成功",
        "data": {"id": record.id, "record_name": record.record_name},
    }


@router.get("/list")
async def list_simulations(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get paginated list of saved simulation records."""
    result = get_simulation_list(db, user_id, page, page_size)
    return {"code": 200, "msg": "success", "data": result}


@router.get("/{record_id}")
async def get_simulation(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get a single simulation record with full result data."""
    detail = get_simulation_detail(db, user_id, record_id)
    if detail is None:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})
    return {"code": 200, "msg": "success", "data": detail}


@router.delete("/{record_id}")
async def delete_simulation_record(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Delete a simulation record."""
    success = delete_simulation(db, user_id, record_id)
    if not success:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})
    return {"code": 200, "msg": "删除成功"}


@router.get("/export/{record_id}")
async def export_simulation_csv(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Export simulation data as CSV files (returns friction data CSV)."""
    detail = get_simulation_detail(db, user_id, record_id)
    if detail is None:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})

    result = detail.get('result', {})
    friction_data = result.get('friction_data', [])

    if not friction_data:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "无数据可导出"})

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['time', 'velocity', 'friction_coefficient', 'tension', 'friction_force'])
    for row in friction_data:
        writer.writerow([
            row.get('time', ''),
            row.get('velocity', ''),
            row.get('friction_coefficient', ''),
            row.get('tension', ''),
            row.get('friction_force', ''),
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=simulation_{record_id}.csv"},
    )
