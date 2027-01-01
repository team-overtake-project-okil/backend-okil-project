import hashlib
import json
import secrets
import time
from collections.abc import Callable
from typing import NotRequired, TypedDict, TypeVar

from redis.asyncio import Redis
from redis.exceptions import WatchError

from app.chat_protocol import SESSION_TOKEN_PATTERN

MAX_SESSION_TURNS = 15
T = TypeVar("T")


class AddressSelection(TypedDict):
    id: str
    address: str
    score: int


class ChatTurn(TypedDict):
    requestId: str
    question: str
    answer: str
    requestContext: NotRequired[str]
    nextPrompt: NotRequired[str]
    activeQuestion: NotRequired[str]
    activeIntent: NotRequired[str]
    activeHexId: NotRequired[str]
    locationCleared: NotRequired[bool]
    addressSelection: NotRequired[AddressSelection]
    hexAlias: NotRequired[str]
    hexAliasId: NotRequired[str]
    offerQuestion: NotRequired[str]
    offerIntent: NotRequired[str]
    offerHexId: NotRequired[str]
    social: NotRequired[bool]


class PendingReply(TypedDict):
    attempt: str
    deadline: float
    requestId: NotRequired[str]
    question: NotRequired[str]
    requestContext: NotRequired[str]


class ChatSession(TypedDict):
    history: list[ChatTurn]
    pending: PendingReply | None


class ChatSessionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ChatSessionStore:
    def __init__(self, redis: Redis, ttl: int):
        self.redis = redis
        self.ttl = ttl

    async def close(self) -> None:
        await self.redis.aclose()

    @staticmethod
    def _key(token: str) -> str:
        return "chat:session:" + hashlib.sha256(token.encode("ascii")).hexdigest()

    async def create(self) -> str:
        while True:
            token = secrets.token_urlsafe(32)
            created = await self.redis.set(
                self._key(token),
                json.dumps({"history": [], "pending": None}),
                ex=self.ttl,
                nx=True,
            )
            if created:
                return token

    async def snapshot(self, token: str) -> ChatSession:
        raw = await self.redis.get(self._key(token))
        if raw is None:
            raise ChatSessionError("session_expired", "This chat session has expired.")
        return json.loads(raw)

    async def history(self, token: str) -> list[ChatTurn]:
        return (await self.snapshot(token))["history"]

    async def clear(self, token: str) -> bool:
        if not isinstance(token, str) or not SESSION_TOKEN_PATTERN.fullmatch(token):
            raise ChatSessionError("invalid_message", "Invalid sessionToken.")
        # DEL is atomic and idempotent. Concurrent WATCH/SET XX updates cannot
        # recreate this key, including replies running on another server.
        return bool(await self.redis.delete(self._key(token)))

    async def _update(
        self, token: str, change: Callable[[ChatSession], T], *, refresh_ttl: bool = True
    ) -> T:
        key = self._key(token)
        # WATCH prevents concurrent sockets from claiming or overwriting the same session.
        for _ in range(5):
            try:
                async with self.redis.pipeline() as pipe:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        raise ChatSessionError("session_expired", "This chat session has expired.")
                    session: ChatSession = json.loads(raw)
                    result = change(session)
                    updated = json.dumps(session)
                    if updated == raw:
                        return result
                    pipe.multi()
                    if refresh_ttl:
                        pipe.set(key, updated, xx=True, ex=self.ttl)
                    else:
                        pipe.set(key, updated, xx=True, keepttl=True)
                    (saved,) = await pipe.execute()
                    if not saved:
                        raise ChatSessionError("session_expired", "This chat session has expired.")
                    return result
            except WatchError:
                continue
        raise ChatSessionError("busy", "The chat session is busy. Try again.")

    async def begin(
        self, token: str, request_id: str, question: str, attempt: str, lease_seconds: int,
        *, request_context: str | None = None,
    ) -> tuple[list[ChatTurn], str | None]:
        def claim(session: ChatSession) -> tuple[list[ChatTurn], str | None]:
            history = session["history"]
            for turn in history:
                if turn["requestId"] == request_id:
                    if turn["question"] != question or (
                        "requestContext" in turn and turn["requestContext"] != request_context
                    ):
                        raise ChatSessionError("request_id_reused", "Use a new requestId when the question or map settings change.")
                    return history, turn["answer"]

            if len(history) >= MAX_SESSION_TURNS:
                raise ChatSessionError(
                    "session_limit_reached",
                    f"Досягнуто ліміту в {MAX_SESSION_TURNS} запитів. Очистіть чат, щоб почати нову розмову.",
                )

            now = time.time()
            pending = session["pending"]
            if pending and pending["deadline"] > now:
                raise ChatSessionError("busy", "A reply is already being prepared.")
            if pending and pending.get("requestId") == request_id and (
                pending.get("question") != question
                or ("requestContext" in pending and pending["requestContext"] != request_context)
            ):
                raise ChatSessionError("request_id_reused", "Use a new requestId when the question or map settings change.")
            pending_reply: PendingReply = {"attempt": attempt, "deadline": now + lease_seconds,
                                           "requestId": request_id, "question": question}
            if request_context is not None:
                pending_reply["requestContext"] = request_context
            session["pending"] = pending_reply
            return history, None

        return await self._update(token, claim)

    async def complete(self, token: str, attempt: str, turn: ChatTurn) -> None:
        def save(session: ChatSession) -> None:
            pending = session["pending"]
            if not pending or pending["attempt"] != attempt or pending["deadline"] <= time.time():
                raise ChatSessionError("request_interrupted", "This reply can no longer be saved.")
            saved_turn = {**turn, "requestContext": pending["requestContext"]} if "requestContext" in pending else turn
            session["history"].append(saved_turn)
            session["pending"] = None

        await self._update(token, save)

    async def abort(self, token: str, attempt: str) -> None:
        def release(session: ChatSession) -> None:
            pending = session["pending"]
            if pending and pending["attempt"] == attempt:
                pending["deadline"] = 0

        await self._update(token, release, refresh_ttl=False)
