"""Prepare the database once before deploying with DB_INIT_ON_STARTUP=false."""
import asyncio

from sqlalchemy import text

import app.models  # Register mapped tables before calling create_all.
from app.database import Base, engine


async def initialize_schema() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS h3;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(
            "ALTER TABLE stops ADD COLUMN IF NOT EXISTS name VARCHAR(255);"
        ))


async def main() -> None:
    try:
        await initialize_schema()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
