"""
Pydantic Request/Response Schemas
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime


# ─── Auth ────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, description="用户名")
    password: str = Field(..., min_length=6, max_length=100, description="密码")

class LoginRequest(BaseModel):
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    user_id: int

class MessageResponse(BaseModel):
    code: int = 200
    msg: str
    data: Optional[Any] = None


# ─── Simulation ──────────────────────────────────────────

class SimulationParams(BaseModel):
    """Parameters for virtual simulation experiment"""
    temperature: float = Field(-5.0, ge=-20.0, le=0.0, description="冰面温度 (°C)")
    load: float = Field(50.0, ge=10.0, le=200.0, description="法向载荷 (N)")
    velocity_min: float = Field(0.001, ge=0.0001, le=0.1, description="最小速度 (m/s)")
    velocity_max: float = Field(0.5, ge=0.01, le=2.0, description="最大速度 (m/s)")
    velocity_points: int = Field(100, ge=10, le=1000, description="速度点数")
    porosity: float = Field(5.0, ge=0.0, le=30.0, description="表面气孔率 (%)")
    roughness: float = Field(1.0, ge=0.1, le=10.0, description="表面粗糙度 Ra (μm)")
    sample_rate: float = Field(50.0, ge=10.0, le=200.0, description="采样率 (Hz)")
    noise_level: float = Field(0.02, ge=0.0, le=0.1, description="噪声水平")
    seed: Optional[int] = Field(None, description="随机种子")

class SimulationSaveRequest(BaseModel):
    record_name: str = Field(..., min_length=1, max_length=100, description="记录名称")
    params: SimulationParams

class SimulationResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: Optional[Dict[str, Any]] = None


# ─── Experiment ──────────────────────────────────────────

class ExperimentConfig(BaseModel):
    """Configuration for real experiment processing"""
    mass_g: float = Field(..., gt=0, le=50000, description="滑动部件质量 (g)")
    gravity: float = Field(9.81, gt=0, le=20.0, description="重力加速度 (m/s²)")
    inertia_correction: bool = Field(False, description="是否启用惯性力修正")
    record_name: Optional[str] = Field(None, max_length=100, description="记录名称")


# ─── AI Chat ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="会话ID，新建会话可不传")
    message: str = Field(..., min_length=1, max_length=2000, description="用户消息")
    context_type: Optional[str] = Field(None, description="上下文类型: simulation/experiment")
    context_id: Optional[int] = Field(None, description="关联的模拟/实验记录ID")

class ChatResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: Optional[Dict[str, Any]] = None


# ─── Common ──────────────────────────────────────────────

class PaginationParams(BaseModel):
    page: int = Field(1, ge=1, description="页码")
    page_size: int = Field(20, ge=1, le=100, description="每页数量")

class DeleteResponse(BaseModel):
    code: int = 200
    msg: str = "删除成功"
