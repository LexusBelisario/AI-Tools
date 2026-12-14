# common_db_runtime.py

import os
import contextvars
from typing import Dict, Optional, Any

from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from jose import jwt
from jose.exceptions import JWTError


# =========================
# Request-scoped context
# =========================
_request_ctx: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "request_ctx", default=None
)


def set_request_context(ctx: Optional[Dict[str, Any]]) -> None:
    _request_ctx.set(ctx)


def clear_request_context() -> None:
    _request_ctx.set(None)


def get_request_context() -> Optional[Dict[str, Any]]:
    return _request_ctx.get()


# =========================
# ENV helpers
# =========================
def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def env_default_context() -> Optional[Dict[str, Any]]:
    """
    Database context taken straight from .env (no token / other app needed):
        COMMON_DB_NAME    exact database name
        COMMON_DB_SCHEMA  schema name (default: public)
    Returns None when COMMON_DB_NAME is not set.
    """
    db = _env("COMMON_DB_NAME")
    if not db:
        return None
    return {"db": db, "schema": _env("COMMON_DB_SCHEMA") or "public", "user": "env"}


def _jwt_secret() -> str:
    return _env("JWT_SECRET") or _env("SECRET_KEY")


def _jwt_alg() -> str:
    return _env("JWT_ALGORITHM") or "HS256"


# =========================
# Engine cache (per db_name)
# =========================
_ENGINE_CACHE: Dict[str, Any] = {}


def _make_engine(db_name: str):
    host = _env("COMMON_DB_HOST")
    port = _env("COMMON_DB_PORT", "5432")
    user = _env("COMMON_DB_USER")
    password = _env("COMMON_DB_PASSWORD")
    sslmode = _env("COMMON_DB_SSLMODE", "require")

    if not host or not user:
        raise HTTPException(
            status_code=500,
            detail="COMMON_DB_HOST/COMMON_DB_USER not configured in .env",
        )

    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}?sslmode={sslmode}"
    return create_engine(url, pool_pre_ping=True, future=True)


def _get_engine(db_name: str):
    if db_name not in _ENGINE_CACHE:
        _ENGINE_CACHE[db_name] = _make_engine(db_name)
    return _ENGINE_CACHE[db_name]


# =========================
# Token decode
# =========================
def _decode_token(token: str) -> Dict[str, Any]:
    secret = _jwt_secret()
    alg = _jwt_alg()

    if not secret:
        raise HTTPException(status_code=500, detail="JWT secret not configured (.env)")

    try:
        return jwt.decode(token, secret, algorithms=[alg])
    except JWTError as e:
        raise HTTPException(status_code=401, detail=f"Signature verification failed. ({str(e)})")


# =========================
# Validation cache
# =========================
# Caches successful validation results so repeated calls (middleware +
# route handler, or multiple requests for the same LGU) don't each
# open fresh connections to verify the same db/schema.
_VALID_DB_CACHE: set = set()        # set of db_name strings
_VALID_SCHEMA_CACHE: set = set()    # set of (db_name, schema_name) tuples


def _validate_database_exists(db_name: str) -> bool:
    """
    Check if a database with the exact name exists in PostgreSQL.
    Uses a cached engine to the 'postgres' database and caches results.
    """
    if db_name in _VALID_DB_CACHE:
        return True

    try:
        engine = _get_engine("postgres")
        with engine.connect() as conn:
            result = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db_name"),
                {"db_name": db_name},
            )
            if result.fetchone() is not None:
                _VALID_DB_CACHE.add(db_name)
                return True
            return False
    except Exception as e:
        print(f"Warning: Could not validate database '{db_name}': {e}")
        return False


def _validate_schema_exists(db_name: str, schema_name: str) -> bool:
    """
    Check if a schema with the exact name exists in the given database.
    Caches results so repeated calls are instant.
    """
    cache_key = (db_name, schema_name)
    if cache_key in _VALID_SCHEMA_CACHE:
        return True

    try:
        engine = _get_engine(db_name)
        with engine.connect() as conn:
            result = conn.execute(
                text("SELECT 1 FROM information_schema.schemata WHERE schema_name = :schema_name"),
                {"schema_name": schema_name},
            )
            if result.fetchone() is not None:
                _VALID_SCHEMA_CACHE.add(cache_key)
                return True
            return False
    except Exception as e:
        print(f"Warning: Could not validate schema '{schema_name}' in '{db_name}': {e}")
        return False


# =========================
# Token → context resolution
# =========================
def resolve_common_context_from_token(
    token: Optional[str],
    db_override: Optional[str] = None,
    schema_override: Optional[str] = None
) -> Dict[str, Any]:
    """
    Decode a generic JWT and resolve database context.

    Expected token claims:
        - user             : username / identifier
        - province_access  : exact database name   (e.g. 'PH04034_Laguna')
        - municipal_access : exact schema name      (e.g. 'PH0403406_Calauan')

    Headers X-Target-DB / X-Target-Schema can override the token values.
    Precedence: headers > token claims > .env (COMMON_DB_NAME / COMMON_DB_SCHEMA).
    The token is optional when COMMON_DB_NAME is set in .env.
    """
    env_ctx = env_default_context() or {}
    payload = {}
    if token:
        try:
            payload = _decode_token(token)
        except HTTPException:
            # Expired/invalid token (e.g. stale one cached in the browser):
            # ignore it when .env already defines the database, else fail as before.
            if not env_ctx:
                raise
            print("Warning: invalid/expired token ignored, using COMMON_DB_NAME from .env")

    # --- extract user ---
    user = payload.get("user") or env_ctx.get("user")

    # --- resolve database name ---
    db_name = db_override or payload.get("province_access") or env_ctx.get("db")

    if not db_name:
        raise HTTPException(
            status_code=401,
            detail=(
                "No database selected: token has no 'province_access' and "
                "COMMON_DB_NAME is not set in .env. "
                f"Token claims: {list(payload.keys())}"
            ),
        )

    if not _validate_database_exists(db_name):
        raise HTTPException(
            status_code=401,
            detail=f"Database '{db_name}' does not exist.",
        )

    # --- resolve schema name ---
    schema = schema_override or payload.get("municipal_access") or env_ctx.get("schema")

    if not schema:
        raise HTTPException(
            status_code=401,
            detail=(
                "No schema selected: token has no 'municipal_access' and "
                f"COMMON_DB_SCHEMA is not set in .env. Token claims: {list(payload.keys())}"
            ),
        )

    if not _validate_schema_exists(db_name, schema):
        raise HTTPException(
            status_code=401,
            detail=f"Schema '{schema}' does not exist in database '{db_name}'.",
        )

    return {"db": str(db_name), "schema": str(schema), "user": user}


# =========================
# Public API used by routes
# =========================
def get_request_session() -> Session:
    ctx = get_request_context() or env_default_context()
    if not ctx:
        raise HTTPException(
            status_code=401,
            detail="No request context set (missing token, and COMMON_DB_NAME not set in .env)",
        )

    db_name = ctx.get("db")
    if not db_name:
        raise HTTPException(status_code=401, detail="No db in request context")

    engine = _get_engine(db_name)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return SessionLocal()


def connect_common_db(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stateless 'connect': validates we can open a session to ctx['db'].
    """
    set_request_context(ctx)
    try:
        s = get_request_session()
        try:
            s.execute(text("SELECT 1"))
            s.commit()
        finally:
            s.close()
        return {"connected": True, "context": ctx, "meta": get_common_db_meta()}
    finally:
        clear_request_context()


def list_schemas(db_name: Optional[str] = None) -> Dict[str, Any]:
    """List user schemas (with table counts) in db_name, default COMMON_DB_NAME."""
    db_name = db_name or _env("COMMON_DB_NAME")
    if not db_name:
        raise HTTPException(status_code=400, detail="No db given and COMMON_DB_NAME not set in .env")
    with _get_engine(db_name).connect() as conn:
        rows = conn.execute(text(
            "SELECT n.nspname, COUNT(c.oid) FILTER (WHERE c.relkind IN ('r','p')) "
            "FROM pg_namespace n LEFT JOIN pg_class c ON c.relnamespace = n.oid "
            "WHERE n.nspname NOT LIKE 'pg\\_%' AND n.nspname <> 'information_schema' "
            "GROUP BY n.nspname ORDER BY n.nspname"
        )).fetchall()
    return {"db": db_name, "schemas": [{"schema": r[0], "tables": r[1]} for r in rows]}


def disconnect_common_db() -> Dict[str, Any]:
    clear_request_context()
    return {"connected": False, "context": None, "meta": get_common_db_meta()}


def get_common_db_meta() -> Dict[str, Any]:
    return {
        "host": _env("COMMON_DB_HOST"),
        "port": _env("COMMON_DB_PORT", "5432"),
        "user": _env("COMMON_DB_USER"),
        "sslmode": _env("COMMON_DB_SSLMODE", "require"),
        "alg": _jwt_alg(),
        "env_mode": env_default_context() is not None,
        "env_db": _env("COMMON_DB_NAME"),
        "env_schema": (_env("COMMON_DB_SCHEMA") or "public") if _env("COMMON_DB_NAME") else "",
    }