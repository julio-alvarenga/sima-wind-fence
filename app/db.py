import os, json, tempfile
from datetime import datetime, timezone, timedelta
from sqlalchemy import (create_engine, Column, Integer, Float, String, Text,
                        DateTime, ForeignKey, inspect, text)
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool
from .engine import DEFAULTS

IS_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
DATA_DIR = os.getenv(
    "DATA_DIR",
    os.path.join(tempfile.gettempdir(), "sima_data") if IS_SERVERLESS else "data",
)

default_sqlite = f"sqlite:///{os.path.join(DATA_DIR, 'sima.db').replace(os.sep, '/')}"
url = os.getenv("DATABASE_URL", default_sqlite)
if url.startswith("postgres://"):
    url = url.replace("postgres://", "postgresql+psycopg2://", 1)
elif url.startswith("postgresql://"):
    url = url.replace("postgresql://", "postgresql+psycopg2://", 1)

engine_kwargs = {"pool_pre_ping": True}
if url.startswith("sqlite"):
    os.makedirs(DATA_DIR, exist_ok=True)
    engine_kwargs["connect_args"] = {"check_same_thread": False}
elif IS_SERVERLESS:
    engine_kwargs["poolclass"] = NullPool

engine = create_engine(url, **engine_kwargs)
SessionLocal = sessionmaker(engine, expire_on_commit=False)

SESSION_TTL = timedelta(days=int(os.getenv("SESSION_DAYS", "7")))


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_dirs():
    for d in ("", "uploads", "wind", "failures", "models"):
        os.makedirs(os.path.join(DATA_DIR, d) if d else DATA_DIR, exist_ok=True)


def ensure_schema():
    """Migração leve: adiciona colunas novas sem perder dados existentes."""
    insp = inspect(engine)
    if "sessions" not in insp.get_table_names():
        return
    cols = {c["name"] for c in insp.get_columns("sessions")}
    ts_type = "TIMESTAMP" if engine.dialect.name == "postgresql" else "DATETIME"
    with engine.begin() as conn:
        if "expires" not in cols:
            conn.execute(text(f"ALTER TABLE sessions ADD COLUMN expires {ts_type}"))
        if "ip" not in cols:
            conn.execute(text("ALTER TABLE sessions ADD COLUMN ip VARCHAR(45)"))


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True)
    pw = Column(String(200))
    role = Column(String(20))


class Session(Base):
    __tablename__ = "sessions"
    token = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    created = Column(DateTime, default=now)
    expires = Column(DateTime)
    ip = Column(String(45))


class Asset(Base):
    __tablename__ = "assets"
    id = Column(Integer, primary_key=True)
    code = Column(String(10), unique=True)
    km = Column(Float)
    height = Column(Integer)
    age = Column(Integer)
    zone = Column(String(30))
    cf = Column(Float)
    wind = Column(Float)
    clamps = Column(Integer)
    fatigue = Column(Float)


class Inspection(Base):
    __tablename__ = "inspections"
    id = Column(Integer, primary_key=True)
    asset_id = Column(Integer, ForeignKey("assets.id"), index=True)
    ts = Column(DateTime, default=now)
    bad = Column(Integer)
    severity = Column(Float)
    conf = Column(Float)
    defect = Column(String(60))
    source = Column(String(30))
    model_version = Column(String(80))
    n_samples = Column(Integer)
    n_bad = Column(Integer)
    image = Column(String(300))
    by = Column(String(50))


class Setting(Base):
    __tablename__ = "settings"
    key = Column(String(50), primary_key=True)
    value = Column(Text)


class Recommendation(Base):
    __tablename__ = "recommendations"
    id = Column(Integer, primary_key=True)
    asset_id = Column(Integer, ForeignKey("assets.id"), index=True)
    ts = Column(DateTime, default=now)
    score = Column(Integer)
    level = Column(Integer)
    action = Column(String(30))
    total = Column(Float)
    alternatives = Column(Text)
    factors = Column(Text)
    params = Column(Text)
    model_version = Column(String(120))
    status = Column(String(20), default="pendente")
    final_action = Column(String(30))
    decided_by = Column(String(50))
    decided_at = Column(DateTime)
    note = Column(Text)


def get_params(db):
    s = db.get(Setting, "params")
    return {**DEFAULTS, **(json.loads(s.value) if s else {})}


def set_params(db, p):
    s = db.get(Setting, "params")
    if s:
        s.value = json.dumps(p)
    else:
        db.add(Setting(key="params", value=json.dumps(p)))
    db.commit()