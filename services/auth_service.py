"""
Authentication Service
Handles user registration, login, JWT token management, and password hashing.
"""

import bcrypt
import jwt
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from sqlalchemy.orm import Session
from models import User
from config import JWT_SECRET_KEY, JWT_ALGORITHM, JWT_EXPIRATION_MINUTES


def hash_password(password: str) -> str:
    """Hash password with bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')


def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against bcrypt hash."""
    return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))


def create_token(user_id: int, username: str) -> str:
    """Create JWT token with user ID and expiration."""
    payload = {
        'user_id': user_id,
        'username': username,
        'exp': datetime.now(timezone.utc) + timedelta(minutes=JWT_EXPIRATION_MINUTES),
        'iat': datetime.now(timezone.utc),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    """Decode and validate JWT token. Returns payload or None."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


def register_user(db: Session, username: str, password: str) -> Tuple[bool, str, Optional[User]]:
    """
    Register a new user.

    Returns:
        Tuple of (success, message, user_or_none)
    """
    # Check if username exists
    existing = db.query(User).filter(User.username == username).first()
    if existing:
        return False, "用户名已存在", None

    # Validate password strength
    if len(password) < 6:
        return False, "密码长度不能少于6位", None

    # Create user
    user = User(
        username=username,
        password_hash=hash_password(password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return True, "注册成功", user


def login_user(db: Session, username: str, password: str) -> Tuple[bool, str, Optional[dict]]:
    """
    Authenticate user and return JWT token.

    Returns:
        Tuple of (success, message, token_data_or_none)
    """
    user = db.query(User).filter(User.username == username).first()
    if not user:
        return False, "用户名或密码错误", None

    if not verify_password(password, user.password_hash):
        return False, "用户名或密码错误", None

    token = create_token(user.user_id, user.username)
    return True, "登录成功", {
        'access_token': token,
        'token_type': 'bearer',
        'username': user.username,
        'user_id': user.user_id,
    }


def get_current_user(db: Session, token: str) -> Optional[User]:
    """Get current user from JWT token."""
    payload = decode_token(token)
    if payload is None:
        return None
    user_id = payload.get('user_id')
    if user_id is None:
        return None
    return db.query(User).filter(User.user_id == user_id).first()
