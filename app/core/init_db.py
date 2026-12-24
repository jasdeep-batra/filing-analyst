import asyncio

from app.core.config import get_settings
from app.core.db import check_db_health, create_db_pool, init_schema


async def main() -> None:
    settings = get_settings()
    target = f"{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    print(f"Initializing schema on {target} ...")

    await init_schema(settings)
    pool = await create_db_pool(settings)
    try:
        health = await check_db_health(pool)
        print(f"DB health: {health}")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())