from pathlib import Path

import asyncpg
from pgvector.asyncpg import register_vector

from app.core.config import Settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


async def init_schema(settings: Settings) -> None:
    """Apply schema.sql atomically without requiring pgvector type registration yet."""
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema file not found: {SCHEMA_PATH}")

    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    conn = await asyncpg.connect(dsn=settings.database_url)
    try:
        # Plain execute() with no bind params runs multi-statement DDL cleanly.
        async with conn.transaction():
            await conn.execute(sql)
    finally:
        await conn.close()


async def create_db_pool(settings: Settings) -> asyncpg.Pool:
    """Create a bounded async connection pool with pgvector codec registered."""
    return await asyncpg.create_pool(
        dsn=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        command_timeout=30.0,
        init=register_vector,
    )


async def check_db_health(pool: asyncpg.Pool) -> dict[str, str | bool]:
    """Verify connectivity, pgvector extension, and required tables."""
    async with pool.acquire() as conn:
        pgvector_version = await conn.fetchval(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
        )
        documents_table = await conn.fetchval(
            "SELECT to_regclass('public.documents');"
        )
        chunks_table = await conn.fetchval(
            "SELECT to_regclass('public.document_chunks');"
        )
    return {
        "connected": True,
        "pgvector_version": str(pgvector_version or "missing"),
        "documents_table_exists": documents_table is not None,
        "chunks_table_exists": chunks_table is not None,
    }