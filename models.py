"""
SQLAlchemy ORM Models
Based on §6.2 of System Overview — 4 core tables:
- sys_user: User account information
- simulation_record: Virtual simulation experiment records
- experiment_record: Real experiment records
- ai_chat_record: AI conversation records
"""

from sqlalchemy import (
    Column, Integer, String, Float,
    DateTime, Text, ForeignKey, Index, create_engine
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from datetime import datetime, timezone
from config import DATABASE_URL

Base = declarative_base()


class User(Base):
    """§6.2 Table 1: User information table"""
    __tablename__ = 'sys_user'

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    email = Column(String(100), nullable=True)
    create_time = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    update_time = Column(
        DateTime, nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )

    # Relationships
    simulations = relationship('SimulationRecord', back_populates='user', cascade='all, delete-orphan')
    experiments = relationship('ExperimentRecord', back_populates='user', cascade='all, delete-orphan')
    chat_records = relationship('AIChatRecord', back_populates='user', cascade='all, delete-orphan')


class SimulationRecord(Base):
    """§6.2 Table 2: Simulation experiment record table"""
    __tablename__ = 'simulation_record'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('sys_user.user_id'), nullable=False, index=True)
    record_name = Column(String(100), nullable=False)
    temperature = Column(Float, nullable=False)
    load = Column(Float, nullable=False)
    velocity_min = Column(Float, nullable=False)
    velocity_max = Column(Float, nullable=False)
    velocity_points = Column(Integer, nullable=False, default=100)
    porosity = Column(Float, nullable=False)
    roughness = Column(Float, nullable=False)
    sample_rate = Column(Float, nullable=False, default=50.0)
    noise_level = Column(Float, nullable=False, default=0.02)
    avg_friction_coeff = Column(Float, nullable=False)
    result_data_json = Column(Text, nullable=True)  # JSON-serialized friction data
    create_time = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    user = relationship('User', back_populates='simulations')


class ExperimentRecord(Base):
    """§6.2 Table 3: Real experiment record table"""
    __tablename__ = 'experiment_record'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('sys_user.user_id'), nullable=False, index=True)
    record_name = Column(String(100), nullable=False)
    mass = Column(Float, nullable=False)  # grams
    load = Column(Float, nullable=False)  # N
    gravity = Column(Float, nullable=False, default=9.81)
    inertia_correction = Column(Integer, nullable=False, default=0)  # 0 or 1
    data_points = Column(Integer, nullable=False)
    avg_friction_coeff = Column(Float, nullable=False)
    friction_std = Column(Float, nullable=False)
    friction_min = Column(Float, nullable=True)
    friction_max = Column(Float, nullable=True)
    friction_median = Column(Float, nullable=True)
    cv = Column(Float, nullable=True)  # Coefficient of variation
    force_file_name = Column(String(255), nullable=True)
    accel_file_name = Column(String(255), nullable=True)
    result_data_json = Column(Text, nullable=True)  # JSON-serialized results
    create_time = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    user = relationship('User', back_populates='experiments')


class AIChatRecord(Base):
    """§6.2 Table 4: AI conversation record table"""
    __tablename__ = 'ai_chat_record'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('sys_user.user_id'), nullable=False, index=True)
    session_id = Column(String(64), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    create_time = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    user = relationship('User', back_populates='chat_records')

    __table_args__ = (
        Index('idx_user_session', 'user_id', 'session_id'),
        Index('idx_session_time', 'session_id', 'create_time'),
    )


# Database engine and session
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency that provides a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
