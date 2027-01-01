import asyncio

import asyncpg
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.chat_sessions import ChatSessionStore
from app.config import settings
from app.database import engine
from app.init_db import initialize_schema
from app.request_timing import RequestTimingMiddleware
from routers.chat import router as chat_router
from routers.mobility_places import router as mobility_places_router
from routers.points import router as points_router
from routers.routes import router as routes_router
from routers.stops import router as stops_router
from routers.point_types import router as point_types_router
from routers.hexagons import router as hexagons_router

from routers.debug import router as debug_router

READINESS_TIMEOUT_SECONDS = 3

if settings.DEBUG_ENABLED and not (settings.DEBUG_USER and settings.DEBUG_PASSWORD):
    raise RuntimeError('Configure debug credentials before enabling debug endpoints')

app = FastAPI()
app.state.redis = Redis.from_url(
    settings.REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=2,
    retry=Retry(NoBackoff(), 0),
)
app.state.chat_sessions = ChatSessionStore(app.state.redis, settings.CHAT_SESSION_TTL_SECONDS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "PUT", "POST"] if settings.DEBUG_ENABLED else ["GET", "PUT"],
    allow_headers=["Authorization"],
)
app.add_middleware(RequestTimingMiddleware)
if settings.DEBUG_ENABLED:
    app.include_router(debug_router)
app.include_router(points_router)
app.include_router(routes_router)
app.include_router(stops_router)
app.include_router(point_types_router)
app.include_router(hexagons_router)
app.include_router(chat_router)
app.include_router(mobility_places_router)


@app.get("/readyz", include_in_schema=False)
async def readiness() -> Response:
    try:
        async with asyncio.timeout(READINESS_TIMEOUT_SECONDS):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            ready = await app.state.redis.ping()
    except (SQLAlchemyError, asyncpg.PostgresError, asyncpg.InterfaceError, RedisError, OSError):
        ready = False
    return Response(status_code=200 if ready else 503)


@app.on_event("startup")
async def on_startup():
    if settings.DB_INIT_ON_STARTUP:
        await initialize_schema()


@app.on_event("startup")
async def warm_chat_ai():
    if settings.CHAT_PRELOAD_AI:
        from app.chat_service import preload_ai
        await preload_ai()


@app.on_event("shutdown")
async def close_chat_store():
    await app.state.chat_sessions.close()
