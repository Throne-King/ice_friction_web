"""
AI Assistant API Router
Endpoints for AI-powered tribology Q&A and conversation management.
"""

from fastapi import APIRouter, Depends, HTTPException, Header, Query
from sqlalchemy.orm import Session
from typing import Optional

from models import get_db
from schemas import ChatRequest
from services.auth_service import decode_token
from services.ai_service import chat_with_ai, get_chat_history, get_sessions
from services.simulation_service import get_simulation_detail
from services.experiment_service import get_experiment_detail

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


@router.post("/chat")
async def chat(
    req: ChatRequest,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """
    Send a message to the AI assistant and get a response.

    The AI automatically receives context about the current experiment/simulation
    if context_type and context_id are provided.
    """
    # Fetch context data if requested
    context_data = None
    if req.context_type and req.context_id:
        try:
            if req.context_type == 'simulation':
                detail = get_simulation_detail(db, user_id, req.context_id)
                if detail:
                    context_data = {
                        'temperature': detail.get('params', {}).get('temperature'),
                        'load': detail.get('params', {}).get('load'),
                        'velocity_min': detail.get('params', {}).get('velocity_min'),
                        'velocity_max': detail.get('params', {}).get('velocity_max'),
                        'porosity': detail.get('params', {}).get('porosity'),
                        'roughness': detail.get('params', {}).get('roughness'),
                        'avg_friction_coeff': detail.get('avg_friction_coeff'),
                    }
            elif req.context_type == 'experiment':
                detail = get_experiment_detail(db, user_id, req.context_id)
                if detail:
                    context_data = {
                        'mass': detail.get('config', {}).get('mass'),
                        'load': detail.get('config', {}).get('load'),
                        'data_points': detail.get('statistics', {}).get('data_points'),
                        'statistics': detail.get('statistics', {}),
                    }
        except Exception:
            pass  # Context fetch failure is non-fatal

    try:
        result = await chat_with_ai(
            db=db,
            user_id=user_id,
            message=req.message,
            session_id=req.session_id,
            context_type=req.context_type,
            context_data=context_data,
        )
        return {"code": 200, "msg": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail={"code": 500, "msg": f"AI服务异常: {str(e)}"})


@router.get("/sessions")
async def list_sessions(
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get list of chat sessions for the current user."""
    sessions = get_sessions(db, user_id)
    return {"code": 200, "msg": "success", "data": sessions}


@router.get("/history/{session_id}")
async def history(
    session_id: str,
    db: Session = Depends(get_db),
    user_id: int = Depends(get_user_id),
):
    """Get chat history for a specific session."""
    records = get_chat_history(db, user_id, session_id, limit=50)
    messages = [
        {
            'role': r.role,
            'content': r.content,
            'time': r.create_time.isoformat() if r.create_time else None,
        }
        for r in records
    ]
    return {"code": 200, "msg": "success", "data": {"session_id": session_id, "messages": messages}}
