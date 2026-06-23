"""
Authentication API Router
Endpoints: POST /api/auth/register, POST /api/auth/login
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from models import get_db
from schemas import RegisterRequest, LoginRequest
from services.auth_service import register_user, login_user

router = APIRouter()


@router.post("/register")
async def register(req: RegisterRequest, db: Session = Depends(get_db)):
    """
    Register a new user account.

    - username: 3-50 characters, must be unique
    - password: minimum 6 characters
    """
    success, msg, user = register_user(db, req.username, req.password)
    if not success:
        raise HTTPException(status_code=400, detail={"code": 400, "msg": msg})
    return {"code": 200, "msg": msg, "data": {"username": user.username, "user_id": user.user_id}}


@router.post("/login")
async def login(req: LoginRequest, db: Session = Depends(get_db)):
    """
    Login with username and password.

    Returns JWT access token valid for 7 days.
    """
    success, msg, data = login_user(db, req.username, req.password)
    if not success:
        raise HTTPException(status_code=401, detail={"code": 401, "msg": msg})
    return {"code": 200, "msg": msg, "data": data}
