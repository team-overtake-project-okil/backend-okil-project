import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from asyncpg import InvalidPasswordError
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.exc import OperationalError


@pytest.mark.parametrize("failure, status", [
    (None, 200),
    ("postgres", 503),
    ("login", 503),
    ("redis", 503),
    ("timeout", 503),
])
def test_readiness(monkeypatch, failure, status):
    monkeypatch.setenv("DB_URL", "postgresql://test:test@127.0.0.1/test")
    import main

    engine = MagicMock()
    execute = AsyncMock()
    engine.connect.return_value.__aenter__.return_value.execute = execute
    ping = AsyncMock(return_value=True)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main.app.state.redis, "ping", ping)
    if failure == "login":
        engine.connect.return_value.__aenter__.side_effect = InvalidPasswordError("private")
    if failure == "postgres":
        execute.side_effect = OperationalError(None, None, Exception("private"))
    if failure == "redis":
        ping.side_effect = RedisConnectionError("private")
    if failure == "timeout":
        execute.side_effect = TimeoutError()

    async def check():
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            response = await client.get("/readyz")
        assert response.status_code == status
        assert response.content == b""
        if failure == "login":
            execute.assert_not_awaited()
        else:
            execute.assert_awaited_once()
        if status == 200:
            ping.assert_awaited_once()

    asyncio.run(check())
