"""
Real Experiment Processing API Router
Endpoints for uploading and processing real dual-sensor experiment data.
"""

import io
import csv
from fastapi import APIRouter, Depends, HTTPException, Header, Query, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import Optional

from models import get_db
from services.auth_service import decode_token
from services.experiment_service import (
    run_experiment, save_experiment, get_experiment_list,
    get_experiment_detail, delete_experiment,
)

router = APIRouter()


def get_user_id(authorization: Optional[str] = Header(None)) -> int:
    """Extract user_id from JWT Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        return 1
    token = authorization.replace("Bearer ", "")
    payload = decode_token(token)
    if payload is None:
        return 1
    return payload.get('user_id', 1)


@router.post("/upload")
async def upload_and_process(
    mass_g: float = Form(..., gt=0, description="滑动部件质量 (g)"),
    gravity: float = Form(9.81, description="重力加速度 (m/s²)"),
    inertia_correction: bool = Form(False, description="是否启用惯性力修正"),
    record_name: Optional[str] = Form(None, max_length=100, description="记录名称"),
    tension_file: UploadFile = File(..., description="拉力传感器CSV文件"),
    accel_file: Optional[UploadFile] = File(None, description="加速度传感器CSV文件"),
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """
    Upload dual-sensor CSV files and process experiment data.

    Process includes:
    1. CSV parsing and format validation
    2. Unit conversion (accel: 0.001g→m/s², time: ms→s)
    3. Automatic time zero detection and alignment
    4. Friction coefficient calculation (with optional inertia correction)
    5. Statistical analysis
    """
    # Read uploaded files
    try:
        tension_content = await tension_file.read()
    except Exception:
        raise HTTPException(status_code=400, detail={"code": 400, "msg": "拉力文件读取失败"})

    accel_content = None
    accel_filename = None
    if accel_file is not None:
        try:
            accel_content = await accel_file.read()
            accel_filename = accel_file.filename
        except Exception:
            raise HTTPException(status_code=400, detail={"code": 400, "msg": "加速度文件读取失败"})

    # Check file sizes
    if len(tension_content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail={"code": 400, "msg": "拉力文件超过10MB限制"})
    if accel_content and len(accel_content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail={"code": 400, "msg": "加速度文件超过10MB限制"})

    # Check file types
    if not tension_file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail={"code": 400, "msg": "拉力文件必须是CSV格式"})
    if accel_file and not accel_file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail={"code": 400, "msg": "加速度文件必须是CSV格式"})

    # Run experiment processing
    result = run_experiment(
        tension_file=tension_content,
        tension_filename=tension_file.filename,
        accel_file=accel_content,
        accel_filename=accel_filename,
        mass_g=mass_g,
        gravity=gravity,
        inertia_correction=inertia_correction,
    )

    if result.get('error'):
        raise HTTPException(status_code=400, detail={"code": 400, "msg": result['error']})

    # Auto-save if user is authenticated
    auto_name = record_name or f"实验_{tension_file.filename.replace('.csv', '')}"
    try:
        record = save_experiment(
            db=db,
            user_id=user_id,
            record_name=auto_name,
            result=result,
            mass_g=mass_g,
            gravity=gravity,
            inertia_correction=inertia_correction,
            force_filename=tension_file.filename,
            accel_filename=accel_filename,
        )
        record_id = record.id
    except Exception:
        record_id = None

    return {
        "code": 200,
        "msg": "处理完成",
        "data": {
            "record_id": record_id,
            "record_name": auto_name,
            "load": result.get('load'),
            "data_points": result.get('data_points'),
            "statistics": result.get('statistics'),
            "warnings": result.get('warnings', []),
            "has_accel": result.get('has_accel', False),
            "inertia_correction": result.get('inertia_correction', False),
            "data_preview": result.get('data_preview', []),
            "data_records_count": len(result.get('data_records', [])),
        },
    }


@router.get("/list")
async def list_experiments(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get paginated list of saved experiment records."""
    result = get_experiment_list(db, user_id, page, page_size)
    return {"code": 200, "msg": "success", "data": result}


@router.get("/{record_id}")
async def get_experiment(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get a single experiment record with full result data."""
    detail = get_experiment_detail(db, user_id, record_id)
    if detail is None:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})
    return {"code": 200, "msg": "success", "data": detail}


@router.delete("/{record_id}")
async def delete_experiment_record(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Delete an experiment record."""
    success = delete_experiment(db, user_id, record_id)
    if not success:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})
    return {"code": 200, "msg": "删除成功"}


@router.get("/export/{record_id}")
async def export_experiment_csv(
    record_id: int,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Export processed experiment data as CSV."""
    detail = get_experiment_detail(db, user_id, record_id)
    if detail is None:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "记录不存在"})

    result = detail.get('result', {})
    data_records = result.get('data_records', [])

    if not data_records:
        raise HTTPException(status_code=404, detail={"code": 404, "msg": "无数据可导出"})

    output = io.StringIO()
    writer = csv.writer(output)

    # Write header with all available fields
    all_keys = set()
    for row in data_records[:100]:  # Sample first 100 rows for keys
        all_keys.update(row.keys())
    headers = ['time', 'tension', 'ah', 'friction_force', 'friction_coefficient']
    headers = [h for h in headers if h in all_keys] + sorted(all_keys - set(headers))
    writer.writerow(headers)

    for row in data_records:
        writer.writerow([row.get(k, '') for k in headers])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=experiment_{record_id}.csv"},
    )
