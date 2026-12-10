"""
Database connection. The address comes from the DATABASE_URL environment variable, never from the code:

  development / tests   sqlite:///insureclaim_dev.db   (default, no install needed)
  production            postgresql+psycopg2://user:password@host:5432/insureclaim
"""
import os
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.db.models import Base

DEFAULT_URL = "sqlite:///insureclaim_dev.db"


# Creates the engine for the given URL (or DATABASE_URL, or the SQLite default).
def make_engine(url: Optional[str] = None):
    url = url or os.environ.get("DATABASE_URL", DEFAULT_URL)
    options = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    return create_engine(url, **options)


# Creates the tables that do not exist yet (development and tests; PostgreSQL gets migrations later).
def init_db(engine) -> None:
    Base.metadata.create_all(engine)


# A factory that gives one database session per request.
def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)