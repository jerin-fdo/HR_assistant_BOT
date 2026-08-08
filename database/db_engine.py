"""
Database engine and session factory.
Supports SQLite (default/dev) and PostgreSQL (production via DATABASE_URL).
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from database.models import Base
from config.settings import settings
from loguru import logger


def _make_engine():
    kwargs = dict(pool_pre_ping=True)
    if settings.is_sqlite:
        # SQLite needs check_same_thread=False for FastAPI's thread model
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10
    return create_engine(settings.postgres_url, **kwargs)


engine = _make_engine()

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified.")


@contextmanager
def get_db_session() -> Session:
    """Context manager for safe DB sessions."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
