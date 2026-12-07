import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import h3
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from starlette.websockets import WebSocketDisconnect

fakeredis = pytest.importorskip("fakeredis", reason="Install tests/requirements-chat.txt")

from app import ai_assistant, chat_service, hex_addresses
from app.chat_service import ChatReplyError
from app.chat_sessions import ChatSessionError, ChatSessionStore
from app.intent_classifier import Intent
from routers import chat

ORIGIN = "http://localhost:5173"


@pytest.fixture
def client(monkeypatch):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    store = ChatSessionStore(redis, 1800)

    @asynccontextmanager
    async def lifespan(app):
        yield
        await store.close()

    app = FastAPI(lifespan=lifespan)
    app.state.chat_sessions = store
    app.include_router(chat.router)
    monkeypatch.setattr(chat.settings, "CORS_ORIGINS", [ORIGIN])
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
    monkeypatch.setattr(chat_service, "get_hex_addresses", AsyncMock(return_value={}))
    reply = AsyncMock(return_value="OKIL — відповідь AI на основі даних.")
    monkeypatch.setattr(chat, "generate_reply", reply)
    monkeypatch.setattr(chat, "generate_next_prompt", AsyncMock(return_value=None))
    with TestClient(app) as http:
        yield http, reply, store


def connect(http):
    return http.websocket_connect("/ws/chat", headers={"origin": ORIGIN})


def open_session(ws, token=None):
    ws.send_json({"type": "session.open", **({"sessionToken": token} if token else {})})
    event = ws.receive_json()
    assert event["type"] == "session.ready"
    return event


def send(ws, request_id="req_1", text="Що таке OKIL?"):
    # Exact payload emitted by Chat.tsx in frontend PR #95.
    ws.send_json({"type": "message.send", "requestId": request_id, "text": text})


def accepted(ws, request_id="req_1"):
    assert ws.receive_json() == {"type": "message.accepted", "requestId": request_id}
    assert ws.receive_json() == {"type": "answer.status", "requestId": request_id, "stage": "generating"}


def test_streamed_sentences_reconcile_with_saved_answer(client):
    http, reply, _ = client
    answer = "Перше речення. Друге речення!"

    async def generate(question, history, *, state, on_part):
        await on_part(answer)
        return answer

    reply.side_effect = generate
    with connect(http) as ws:
        ready = open_session(ws)
        ws.send_json({"type": "message.send", "text": "Покажи рейтинг", "requestId": "r", "stream": True})
        accepted(ws, "r")
        chunks = [ws.receive_json(), ws.receive_json()]
        assert all(event["type"] == "answer.delta" and event["requestId"] == "r" for event in chunks)
        assert "".join(event["text"] for event in chunks) == answer
        assert ws.receive_json()["text"] == answer
        assert open_session(ws, ready["sessionToken"])["history"][0]["answer"] == answer


def test_ecology_criteria_answer_reaches_chat_without_ai_providers(client, monkeypatch):
    http, _, _ = client
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)
    question = "Які критерії екології в проєкті OKIL?"
    with connect(http) as ws:
        session = open_session(ws)
        send(ws, text=question)
        accepted(ws)
        event = ws.receive_json()
        assert event["type"] == "answer.completed"
        assert "немає окремої категорії «Екологія»" in event["text"]
        assert "Якість повітря й рівень шуму не входять" in event["text"]
        saved = open_session(ws, session["sessionToken"])["history"][0]
        assert saved["answer"] == event["text"]


def test_frontend_payload_gets_answer_and_session_restores_without_duplicate_ai_call(client):
    http, reply, _ = client
    with connect(http) as ws:
        ready = open_session(ws)
        assert ready["history"] == []
        send(ws)
        accepted(ws)
        assert ws.receive_json() == {"type": "answer.completed", "requestId": "req_1", "text": reply.return_value}
    with connect(http) as ws:
        restored = open_session(ws, ready["sessionToken"])
        assert restored["history"] == [{"requestId": "req_1", "question": "Що таке OKIL?", "answer": reply.return_value}]
        send(ws)
        assert ws.receive_json()["type"] == "message.accepted"
        assert ws.receive_json()["type"] == "answer.completed"
        reply.assert_awaited_once_with("Що таке OKIL?", [], state={}, on_part=None)
        send(ws, "req_2", "Як працює карта?")
        accepted(ws, "req_2")
        assert ws.receive_json()["type"] == "answer.completed"
        assert reply.await_args_list[-1].args[1] == restored["history"]


@pytest.mark.parametrize("code", ["ai_failed", "ai_unavailable", "context_required", "invalid_context"])
def test_ai_errors_keep_socket_open_do_not_save_failed_turn_and_allow_retry(client, code):
    http, reply, _ = client
    reply.side_effect = [ChatReplyError(code, "Зрозуміла помилка AI."), "Відновлена відповідь"]
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
        assert ws.receive_json() == {"type": "error", "requestId": "req_1", "code": code, "message": "Зрозуміла помилка AI."}
        chat.generate_next_prompt.assert_not_awaited()
        assert open_session(ws, ready["sessionToken"])["history"] == []
        send(ws)
        accepted(ws)
        assert ws.receive_json()["text"] == "Відновлена відповідь"


def test_timeout_releases_session_and_can_retry(client, monkeypatch):
    http, reply, _ = client

    async def pending(*args, **kwargs):
        await asyncio.Event().wait()

    reply.side_effect = pending
    monkeypatch.setattr(chat, "REPLY_TIMEOUT_SECONDS", 0.02)
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
        assert ws.receive_json()["code"] == "reply_timeout"
        assert open_session(ws, ready["sessionToken"])["history"] == []
        reply.side_effect = None
        send(ws)
        accepted(ws)
        assert ws.receive_json()["type"] == "answer.completed"


def test_disconnect_cancels_reply_and_releases_redis_claim(client):
    http, reply, _ = client
    cancelled = threading.Event()

    async def pending(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    reply.side_effect = pending
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
    assert cancelled.wait(2)
    reply.side_effect = None
    with connect(http) as ws:
        assert open_session(ws, ready["sessionToken"])["history"] == []
        send(ws)
        accepted(ws)
        assert ws.receive_json()["type"] == "answer.completed"


def test_request_id_conflict_is_preserved(client):
    http, reply, _ = client
    with connect(http) as ws:
        open_session(ws)
        send(ws)
        accepted(ws)
        ws.receive_json()
        send(ws, text="Інше питання")
        assert ws.receive_json()["code"] == "request_id_reused"
        reply.assert_awaited_once()


def test_concurrent_sockets_cannot_generate_two_replies_in_same_session(client):
    http, reply, _ = client

    async def pending(*args, **kwargs):
        await asyncio.Event().wait()

    reply.side_effect = pending
    with connect(http) as first, connect(http) as second:
        ready = open_session(first)
        open_session(second, ready["sessionToken"])
        send(first)
        accepted(first)
        send(second, "req_2", "Інше питання")
        assert second.receive_json()["code"] == "busy"
        reply.assert_awaited_once()


def test_validation_errors_do_not_call_ai(client):
    http, reply, _ = client
    with connect(http) as ws:
        send(ws)
        assert ws.receive_json()["code"] == "session_required"
        open_session(ws)
        send(ws, text=" ")
        assert ws.receive_json()["code"] == "invalid_message"
        reply.assert_not_awaited()


def test_redis_failure_returns_existing_error_without_ai(client, monkeypatch):
    http, reply, store = client
    monkeypatch.setattr(store, "create", AsyncMock(side_effect=RedisConnectionError("private URL")))
    with connect(http) as ws:
        ws.send_json({"type": "session.open"})
        event = ws.receive_json()
        assert event["code"] == "storage_unavailable"
        assert "private" not in event["message"]
        reply.assert_not_awaited()


def test_origin_check_remains_in_place(client):
    http, reply, _ = client
    with pytest.raises(WebSocketDisconnect):
        with http.websocket_connect("/ws/chat", headers={"origin": "https://untrusted.test"}):
            pytest.fail("Untrusted Origin must be rejected")
    reply.assert_not_awaited()


@pytest.mark.parametrize("candidate, accepted_offer", [
    ("Які категорії оцінює OKIL?", True),
    ("Які критерії якості повітря в OKIL?", False),
])
def test_completed_answer_only_offers_supported_followups(client, monkeypatch, candidate, accepted_offer):
    http, _, _ = client
    selector = AsyncMock(return_value=candidate)
    service = SimpleNamespace(client=SimpleNamespace(next_prompt=selector))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)
    monkeypatch.setattr(chat, "generate_next_prompt", chat_service.generate_next_prompt)
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws, text="Які критерії екології в проєкті OKIL?")
        accepted(ws)
        event = ws.receive_json()
        assert event["type"] == "answer.completed"
        saved = open_session(ws, token)["history"][0]
        assert saved["answer"] == event["text"]
        if accepted_offer:
            assert event["nextPrompt"] == saved["nextPrompt"] == candidate
            assert saved["offerIntent"] == "project_info"
        else:
            assert "nextPrompt" not in event and "nextPrompt" not in saved
            assert "offerIntent" not in saved
    selector.assert_awaited_once()


@pytest.mark.parametrize("obsolete", [
    "Як порівняти Львів і Київ за ціною оренди в OKIL?",
    "Чи є аптеки поблизу цієї ділянки?",  # The saved turn has no cell.
])
def test_obsolete_follow_up_is_hidden_on_reconnect_and_replay(client, obsolete):
    http, reply, store = client
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
    question = "Що таке OKIL?"
    saved = {"requestId": "req_1", "question": question, "answer": "Мапа Львова."}
    http.portal.call(store.begin, token, "req_1", question, "seed", 60)
    http.portal.call(store.complete, token, "seed", {
        **saved, "nextPrompt": obsolete, "offerQuestion": obsolete, "offerIntent": "project_info",
    })
    with connect(http) as ws:
        assert open_session(ws, token)["history"] == [saved]
        send(ws, text=question)
        assert ws.receive_json()["type"] == "message.accepted"
        assert ws.receive_json() == {"type": "answer.completed", "requestId": "req_1", "text": saved["answer"]}
    reply.assert_not_awaited()


def test_next_prompt_is_plain_text_saved_restored_and_replayed_without_ai(client, monkeypatch):
    http, reply, _ = client
    suggestion = "Які категорії оцінює OKIL?"
    generate = AsyncMock(return_value=suggestion)
    monkeypatch.setattr(chat, "generate_next_prompt", generate)
    expected = {
        "type": "answer.completed", "requestId": "req_1",
        "text": reply.return_value, "nextPrompt": suggestion,
    }
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
        assert ws.receive_json() == expected
    with connect(http) as ws:
        restored = open_session(ws, ready["sessionToken"])
        assert restored["history"] == [{
            "requestId": "req_1", "question": "Що таке OKIL?",
            "answer": reply.return_value, "nextPrompt": suggestion,
        }]
        send(ws)
        assert ws.receive_json() == {"type": "message.accepted", "requestId": "req_1"}
        assert ws.receive_json() == expected
    reply.assert_awaited_once()
    generate.assert_awaited_once()
    assert generate.await_args.args == ("Що таке OKIL?", reply.return_value, [])


@pytest.mark.parametrize("failure", ["error", "timeout", "invalid", "none"])
def test_optional_generation_failure_delivers_and_saves_main_answer(client, monkeypatch, failure):
    http, reply, _ = client
    cancelled = threading.Event()

    async def suggest(*args):
        if failure == "error":
            raise RuntimeError("private provider error")
        if failure == "timeout":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return {"unexpected": "object"} if failure == "invalid" else None

    provider = AsyncMock(side_effect=suggest)
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=SimpleNamespace(
        client=SimpleNamespace(next_prompt=provider),
    )))
    monkeypatch.setattr(chat, "generate_next_prompt", chat_service.generate_next_prompt)
    # The remaining reply budget is smaller than the optional generation timeout.
    monkeypatch.setattr(chat, "REPLY_TIMEOUT_SECONDS", 0.05)
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
        assert ws.receive_json() == {"type": "answer.completed", "requestId": "req_1", "text": reply.return_value}
        assert open_session(ws, ready["sessionToken"])["history"] == [{
            "requestId": "req_1", "question": "Що таке OKIL?", "answer": reply.return_value,
        }]
        send(ws)
        assert ws.receive_json()["type"] == "message.accepted"
        assert "nextPrompt" not in ws.receive_json()
        provider.assert_awaited_once()
    if failure == "timeout":
        assert cancelled.is_set()


def test_disconnect_during_next_prompt_cancels_provider_and_releases_session(client, monkeypatch):
    http, reply, _ = client
    started = threading.Event()
    cancelled = threading.Event()

    async def pending(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    provider = AsyncMock(side_effect=pending)
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=SimpleNamespace(
        client=SimpleNamespace(next_prompt=provider),
    )))
    monkeypatch.setattr(chat, "generate_next_prompt", chat_service.generate_next_prompt)
    with connect(http) as ws:
        ready = open_session(ws)
        send(ws)
        accepted(ws)
        assert started.wait(2)
    assert cancelled.wait(2)
    provider.side_effect = None
    provider.return_value = None
    with connect(http) as ws:
        assert open_session(ws, ready["sessionToken"])["history"] == []
        send(ws)
        accepted(ws)
        assert ws.receive_json()["text"] == reply.return_value

def test_full_session_sends_all_history_to_groq_and_rejects_new_requests(client, monkeypatch):
    http, _, _ = client
    cell = "891e7688363ffff"
    questions = [
        f"Поясни, як розрахували загальну оцінку цієї ділянки з урахуванням категорії {number}?"
        for number in range(1, 16)
    ]
    questions[0] = f"{questions[0]} {cell}"
    answers = [f"Відповідь {number}" for number in range(1, 16)]
    groq = ai_assistant.GroqClient("fixture-key", "fixture-model")
    complete = AsyncMock(side_effect=[*answers, "Відповідь нового чату"])
    monkeypatch.setattr(groq, "_complete", complete)
    monkeypatch.setattr(ai_assistant, "get_hex_information", AsyncMock(return_value={"h3_id": cell, "rating": 79}))

    async def parse_query(question):
        part = SimpleNamespace(text=question, match=SimpleNamespace(intent=Intent.HEX_SCORE))
        return SimpleNamespace(relevant_parts=[part], unrelated_parts=[])

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(execute=AsyncMock())

    service = chat_service.ChatAIService(
        SimpleNamespace(parse_query=parse_query), groq, ai_assistant.answer_intent, session
    )
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)

    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        for number, (question, answer) in enumerate(zip(questions[:-1], answers[:-1]), 1):
            request_id = f"req_{number}"
            send(ws, request_id, question)
            accepted(ws, request_id)
            assert ws.receive_json()["text"] == answer

    with connect(http) as ws:
        assert len(open_session(ws, token)["history"]) == 14
        send(ws, "req_15", questions[-1])
        accepted(ws, "req_15")
        assert ws.receive_json() == {"type": "answer.completed", "requestId": "req_15", "text": answers[-1]}

        messages = complete.await_args.args[0]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1:-1] == [
            message
            for question, answer in zip(questions[:-1], answers[:-1])
            for message in [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        ]
        assert messages[-1]["role"] == "user"
        assert questions[-1] in messages[-1]["content"]
        assert '"rating": 79' in messages[-1]["content"]
        assert chat.generate_next_prompt.await_count == 14

        send(ws, "req_16", "Ще одне питання")
        error = ws.receive_json()
        assert (error["type"], error["requestId"], error["code"]) == ("error", "req_16", "session_limit_reached")
        restored = open_session(ws, token)["history"]
        assert [(turn["question"], turn["answer"]) for turn in restored] == list(zip(questions, answers))

        send(ws, "req_15", questions[-1])
        assert ws.receive_json() == {"type": "message.accepted", "requestId": "req_15"}
        assert ws.receive_json() == {"type": "answer.completed", "requestId": "req_15", "text": answers[-1]}
        assert complete.await_count == 15

        assert clear_session(ws, token)["deleted"] is True
        assert open_session(ws)["history"] == []
        send(ws, "new_1", questions[0])
        accepted(ws, "new_1")
        assert ws.receive_json()["text"] == "Відповідь нового чату"
        assert [message["role"] for message in complete.await_args.args[0]["messages"]] == ["system", "user"]


def test_named_hex_followups_use_the_named_cell_and_compare_both_central_scores(client, monkeypatch):
    http, _, _ = client
    named_cell = "891e7689c93ffff"
    current_cell = "891e7689c1bffff"
    scores = {
        named_cell: {"h3_id": named_cell, "overall_rating": 93, "categories": [{"category": "health", "score": 99}]},
        current_cell: {"h3_id": current_cell, "overall_rating": 93, "categories": [{"category": "health", "score": 97}]},
    }

    def attached(question, cell):
        return f"Ділянка Львова (H3: {cell}). Оцінка комфорту: 1/100. Категорії: Здоров'я: 1/100.\n\n{question}"

    def sent_facts(complete):
        content = complete.await_args.args[0]["messages"][-1]["content"]
        return json.loads(content.split("Факти для відповіді:\n", 1)[1])

    def localized_score(cell, health):
        return {
            "Ділянка": cell, "Загальна оцінка зі 100": 93,
            "Категорії": [{"Назва": "Здоров’я", "Бал зі 100": health}],
        }

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(execute=AsyncMock())

    groq = ai_assistant.GroqClient("fixture-key", "fixture-model")
    complete = AsyncMock(return_value="Відповідь із даних БД")
    classifier = SimpleNamespace(parse_query=AsyncMock(side_effect=AssertionError("Expected explicit routing")))
    service = chat_service.ChatAIService(classifier, groq, ai_assistant.answer_intent, session)
    monkeypatch.setattr(groq, "_complete", complete)
    monkeypatch.setattr(ai_assistant, "get_hex_overview_information", AsyncMock(return_value=scores[named_cell]))
    monkeypatch.setattr(ai_assistant, "get_hex_information", AsyncMock(side_effect=lambda db, cell: scores[cell]))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)

    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws, "brief", attached("дай коротку довідку по цьому гексі назви його міхновських", named_cell))
        accepted(ws, "brief")
        assert ws.receive_json()["type"] == "answer.completed"
        assert sent_facts(complete) == localized_score(named_cell, 99)

    with connect(http) as ws:
        history = open_session(ws, token)["history"]
        assert history[0]["hexAlias"] == "міхновських"
        assert history[0]["hexAliasId"] == named_cell

        send(ws, "health", "розкажи що по здоров'ї в міхновських?")
        accepted(ws, "health")
        assert ws.receive_json()["type"] == "answer.completed"
        assert sent_facts(complete) == localized_score(named_cell, 99)

        send(ws, "recall", "пригадай гекс міхновських")
        accepted(ws, "recall")
        event = ws.receive_json()
        assert event["type"] == "answer.completed"
        assert named_cell in event["text"]
        assert complete.await_count == 2

        send(ws, "compare", attached(
            "напиши порівняння цього гексу та гексу міхновських із мого попереднього запиту", current_cell
        ))
        accepted(ws, "compare")
        assert ws.receive_json()["type"] == "answer.completed"
        assert sent_facts(complete) == {
            "Поточна або перша ділянка": localized_score(current_cell, 97),
            "Попередня або друга ділянка": {**localized_score(named_cell, 99), "Назва в чаті": "міхновських"},
        }
        assert open_session(ws, token)["history"][-1]["activeIntent"] == "compare_hexagons"
        messages = complete.await_args.args[0]["messages"]
        assert messages[1]["content"] == history[0]["question"]
        assert messages[2]["content"] == history[0]["answer"]


def test_named_education_comparison_links_both_aliases_without_using_the_map_selection(client, monkeypatch):
    http, _, _ = client
    theater = "891e768830bffff"
    church = "891e7688343ffff"
    selected = "891e7689c77ffff"
    addresses = {theater: "проспект Вʼячеслава Чорновола, 1", church: "Городоцька вулиця, 55"}
    scores = {
        theater: {"h3_id": theater, "overall_rating": 92, "categories": [{"category": "study", "score": 64}]},
        church: {"h3_id": church, "overall_rating": 93, "categories": [{"category": "study", "score": 86}]},
    }

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(execute=AsyncMock())

    classifier = SimpleNamespace(parse_query=AsyncMock(side_effect=AssertionError("Expected explicit routing")))
    model = SimpleNamespace(answer=AsyncMock(side_effect=AssertionError("Expected database-backed response")))
    service = chat_service.ChatAIService(classifier, model, ai_assistant.answer_intent, session)
    lookup = AsyncMock(side_effect=lambda db, cell: scores[cell])
    monkeypatch.setattr(ai_assistant, "get_hex_information", lookup)
    monkeypatch.setattr(ai_assistant, "get_neighborhood_information", AsyncMock(return_value={
        "center_h3_id": theater, "center_hexagon": {"h3_id": theater, "overall_rating": 92, "study": 64},
        "neighbor_hexagons": [],
    }))
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value=addresses))
    monkeypatch.setattr(chat_service, "get_hex_addresses", AsyncMock(return_value=addresses))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)

    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        for request_id, cell, question in [
            ("theater", theater, 'цей гекс під назвою "Театр"'),
            ("church", church, "цей гекс назви Церква"),
            ("compare", selected, "де вища оцінка за освітою церква чи театр?"),
        ]:
            send(ws, request_id, (
                f"Ділянка Львова (H3: {cell}). Оцінка комфорту: 79/100. Категорії: Освіта: 71/100.\n\n{question}"
            ))
            accepted(ws, request_id)
            event = ws.receive_json()
            assert event["type"] == "answer.completed"
        history = open_session(ws, token)["history"]

    assert [(item["hexAlias"], item["hexAliasId"]) for item in history[:2]] == [("Театр", theater), ("Церква", church)]
    assert history[-1]["activeIntent"] == "compare_hexagons"
    assert history[-1]["activeHexId"] == church
    answer = event["text"]
    assert f"[«Церква» · {addresses[church]}](/?hex={church}#map) — **86/100**" in answer
    assert f"[«Театр» · {addresses[theater]}](/?hex={theater}#map) — **64/100**" in answer
    assert all(value not in answer for value in (selected, "79/100", "71/100", "92/100", "93/100"))
    assert "**22**" in answer
    assert [call.args[1] for call in lookup.await_args_list] == [church, theater]
    model.answer.assert_not_awaited()


@pytest.mark.parametrize(("question", "expected_alias", "uses_model"), [
    ('цей гекс під назвою "Театр"', "Театр", False),
    ("Які оцінки мають сусідні гекси цієї ділянки?", None, False),
    ("Окремо розкажи, які оцінки в сусідніх гексів навколо цього", None, False),
    ("Поясни, які оцінки мають сусідні гекси цієї ділянки?", None, True),
])
def test_neighborhood_reply_keeps_all_confirmed_neighbors_without_technical_ids(
    client, monkeypatch, question, expected_alias, uses_model,
):
    http, _, _ = client
    cell = "891e768830bffff"
    neighbors = [item for item in h3.grid_disk(cell, 1) if item != cell]
    scores = [{"h3_id": item, "overall_rating": rating} for rating, item in enumerate(neighbors, 86)]
    addresses = {item: f"Вулиця, {index}" for index, item in enumerate([cell, *neighbors], 1)}
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value=addresses))
    lookup = AsyncMock(return_value={
        "center_h3_id": cell, "center_hexagon": {"h3_id": cell, "overall_rating": 92, "study": 64},
        "neighbor_hexagons": scores,
    })
    monkeypatch.setattr(ai_assistant, "get_neighborhood_information", lookup)

    async def classify(text):
        part = SimpleNamespace(text=text, match=SimpleNamespace(intent=Intent.HEX_SCORE))
        return SimpleNamespace(relevant_parts=[part], unrelated_parts=[])

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(execute=AsyncMock())

    model = SimpleNamespace(answer=AsyncMock(return_value=(
        f"Коротко\n- **h3_id:** {cell}\n- **Загальна оцінка:** 92/100"
    )))
    service = chat_service.ChatAIService(SimpleNamespace(parse_query=classify), model, ai_assistant.answer_intent, session)
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)

    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws, "neighbors", (
            f"Ділянка Львова (H3: {cell}). Оцінка комфорту: 92/100. Категорії: Спорт: 84/100.\n\n{question}"
        ))
        accepted(ws, "neighbors")
        event = ws.receive_json()
        assert event["type"] == "answer.completed"
        saved = open_session(ws, token)["history"][-1]

    answer = event["text"]
    assert "h3_id" not in answer.casefold()
    assert f"[{addresses[cell]}](/?hex={cell}#map)" in answer
    assert "**Сусідні ділянки та їхні загальні оцінки**" in answer
    for row in scores:
        item = row["h3_id"]
        assert f"[{addresses[item]}](/?hex={item}#map) — **{row['overall_rating']}/100**" in answer
    assert saved["activeIntent"] == "neighborhood_context"
    assert saved.get("hexAlias") == expected_alias
    assert saved["answer"] == answer
    assert lookup.await_args.args[1] == cell
    if expected_alias:
        assert "**Гекс «Театр» — 92/100**" in answer
        assert "Освіта — 64/100" in answer
        assert answer.count("(/?hex=") == 7
    if uses_model:
        model.answer.assert_awaited_once()
    else:
        model.answer.assert_not_awaited()
        for neighbor in neighbors:
            assert answer.count(f"/?hex={neighbor}#map") == 1


@pytest.mark.parametrize(("question", "saved_question", "expected_scores", "category"), [
    (
        "назви 3 найгірші з рейтингом не 0",
        "Покажи 3 найгірших гексів без нульових оцінок",
        [12, 20, 35],
        None,
    ),
    (
        "назви найгірші гекси з оцінкою більшою за 35",
        "Покажи 5 найгірших гексів з оцінкою понад 35",
        [36, 41, 59, 65, 72],
        None,
    ),
    (
        "назви 3 найгірші гекси за спортом від 36 до 65",
        "Покажи 3 найгірших гексів за спортом з оцінкою від 36 до 65",
        [36, 41, 59],
        "sport",
    ),
])
def test_worst_rank_shows_only_matching_scores_with_addresses_or_map_locations(
    client, monkeypatch, question, saved_question, expected_scores, category,
):
    from routers import hexagons

    http, _, _ = client
    score_key = "category_score" if category else "overall_rating"
    cells = sorted(h3.grid_disk("891e7689c93ffff", 2))[:12]
    scores = [
        {"h3_id": cell, score_key: rating}
        for cell, rating in zip(cells, [0, 0, 65, 20, 41, 0, 12, 35, 36, 72, 59, 90])
    ]
    first = next(row["h3_id"] for row in scores if row[score_key] == expected_scores[0])

    async def addresses(ids):
        assert list(ids) == [
            next(row["h3_id"] for row in scores if row[score_key] == score) for score in expected_scores
        ]
        return {first: "вулиця Прикладна, 12"}

    rate = AsyncMock(return_value=scores)
    monkeypatch.setattr(hexagons, "rate_all_hexagons", rate)
    monkeypatch.setattr(ai_assistant, "get_hex_addresses", addresses)

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(execute=AsyncMock())

    groq = ai_assistant.GroqClient("fixture-key", "fixture-model")
    complete = AsyncMock(side_effect=AssertionError("Ranked addresses should be formatted on the server"))
    monkeypatch.setattr(groq, "_complete", complete)
    service = chat_service.ChatAIService(
        SimpleNamespace(parse_query=AsyncMock(side_effect=AssertionError("Expected explicit routing"))),
        groq, ai_assistant.answer_intent, session,
    )
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(chat, "generate_reply", chat_service.generate_reply)

    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws, "rank", question)
        accepted(ws, "rank")
        event = ws.receive_json()
        assert event["type"] == "answer.completed"
        answer = event["text"]
        history = open_session(ws, token)["history"]
        assert history[-1]["activeQuestion"] == saved_question
        assert history[-1]["answer"] == answer

    rows = [line for line in answer.splitlines() if line.startswith("- ")]
    assert [int(line.rsplit("**", 2)[1].split("/")[0]) for line in rows] == expected_scores
    assert f"[вулиця Прикладна, 12](/?hex={first}#map)" in rows[0]
    assert "Знайти ці ділянки можна за наведеними адресами." in answer
    for row, score in zip(rows[1:], expected_scores[1:]):
        cell = next(item["h3_id"] for item in scores if item[score_key] == score)
        assert f"[Показати ділянку в Околі](/?hex={cell}#map)" in row
    assert rate.await_args.kwargs.get("category") == category
    if category:
        assert "Спорт" in answer
    complete.assert_not_awaited()


def clear_session(ws, token, request_id="clear_1"):
    ws.send_json({"type": "session.clear", "requestId": request_id, "sessionToken": token})
    return ws.receive_json()


def test_clear_deletes_only_current_session_and_allows_new_conversation(client):
    http, reply, store = client
    with connect(http) as ws, connect(http) as other:
        token = open_session(ws)["sessionToken"]
        other_token = open_session(other)["sessionToken"]
        send(ws)
        accepted(ws)
        ws.receive_json()
        assert clear_session(ws, token) == {"type": "session.cleared", "requestId": "clear_1", "deleted": True}
        assert http.portal.call(store.redis.exists, store._key(token)) == 0
        assert open_session(other, other_token)["history"] == []
        send(ws, "after_clear")
        assert ws.receive_json()["code"] == "session_required"
        assert open_session(ws)["sessionToken"] != token
        ws.send_json({"type": "session.open", "sessionToken": token})
        assert ws.receive_json()["code"] == "session_expired"


@pytest.mark.parametrize("bad_token", [None, "invalid", "і" * 43, "a" * 43])
def test_clear_rejects_missing_invalid_or_different_token(client, bad_token):
    http, _, _ = client
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        event = clear_session(ws, bad_token)
        assert event["type"] == "error"
        assert event["requestId"] == "clear_1"
        assert event["code"] in {"invalid_message", "session_required"}
        assert open_session(ws, token)["history"] == []


def test_shared_sockets_can_clear_already_deleted_session_idempotently(client):
    http, _, _ = client
    with connect(http) as first, connect(http) as second:
        token = open_session(first)["sessionToken"]
        open_session(second, token)
        assert clear_session(first, token)["deleted"] is True
        assert clear_session(second, token)["deleted"] is False
        assert open_session(second)["history"] == []


def test_clear_cancels_own_reply(client):
    http, reply, _ = client
    cancelled = threading.Event()

    async def pending(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    reply.side_effect = pending
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws)
        accepted(ws)
        assert clear_session(ws, token)["type"] == "session.cleared"
        assert cancelled.wait(2)
        assert open_session(ws)["history"] == []


def test_reply_on_another_socket_cannot_recreate_deleted_history(client):
    http, reply, store = client
    release = asyncio.Event()

    async def pending(*args, **kwargs):
        await release.wait()
        return "Late answer"

    reply.side_effect = pending
    with connect(http) as first, connect(http) as second:
        token = open_session(first)["sessionToken"]
        open_session(second, token)
        send(first)
        accepted(first)
        assert clear_session(second, token)["deleted"] is True
        http.portal.call(release.set)
        assert first.receive_json()["code"] == "session_expired"
        assert http.portal.call(store.redis.exists, store._key(token)) == 0


def test_clear_storage_failure_preserves_session_for_retry(client, monkeypatch):
    http, _, store = client
    original = store.clear
    monkeypatch.setattr(store, "clear", AsyncMock(side_effect=RedisConnectionError("private URL")))
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        event = clear_session(ws, token)
        assert event["code"] == "storage_unavailable"
        assert event["requestId"] == "clear_1"
        assert "private" not in event["message"]
        monkeypatch.setattr(store, "clear", original)
        assert clear_session(ws, token)["deleted"] is True


def test_clear_store_validates_token_and_expired_session(client):
    http, _, store = client
    with pytest.raises(ChatSessionError, match="Invalid sessionToken"):
        http.portal.call(store.clear, "bad")
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        http.portal.call(store.redis.delete, store._key(token))
        assert clear_session(ws, token)["deleted"] is False


def test_clear_requires_valid_request_id(client):
    http, _, _ = client
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        assert clear_session(ws, token, " ")["code"] == "invalid_message"
        assert clear_session(ws, token)["deleted"] is True


def test_clear_removes_saved_next_prompt_and_new_session_does_not_replay_it(client, monkeypatch):
    http, reply, store = client
    suggestion = "Які категорії оцінює OKIL?"
    generate = AsyncMock(return_value=suggestion)
    monkeypatch.setattr(chat, "generate_next_prompt", generate)
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws)
        accepted(ws)
        assert ws.receive_json()["nextPrompt"] == suggestion
        assert open_session(ws, token)["history"][0]["nextPrompt"] == suggestion

        assert clear_session(ws, token)["deleted"] is True
        assert http.portal.call(store.redis.exists, store._key(token)) == 0
        fresh = open_session(ws)
        assert fresh["sessionToken"] != token
        assert fresh["history"] == []

        # Reusing an ID in the new session must generate a fresh answer.
        send(ws)
        accepted(ws)
        assert ws.receive_json()["nextPrompt"] == suggestion
        assert reply.await_count == 2
        assert generate.await_count == 2
        assert reply.await_args.args[1] == []
        assert generate.await_args.args[2] == []


def test_clear_during_next_prompt_cancels_provider_and_discards_turn(client, monkeypatch):
    http, _, store = client
    started = threading.Event()
    cancelled = threading.Event()

    async def pending(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    provider = AsyncMock(side_effect=pending)
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=SimpleNamespace(
        client=SimpleNamespace(next_prompt=provider),
    )))
    monkeypatch.setattr(chat, "generate_next_prompt", chat_service.generate_next_prompt)
    with connect(http) as ws:
        token = open_session(ws)["sessionToken"]
        send(ws)
        accepted(ws)
        assert started.wait(2)
        assert clear_session(ws, token)["type"] == "session.cleared"
        assert cancelled.wait(2)
        assert http.portal.call(store.redis.exists, store._key(token)) == 0
        assert open_session(ws)["history"] == []
        ws.send_json({"type": "session.open", "sessionToken": token})
        assert ws.receive_json()["code"] == "session_expired"
    provider.assert_awaited_once()


def test_other_socket_clear_during_next_prompt_cannot_restore_deleted_turn(client, monkeypatch):
    http, _, store = client
    started = threading.Event()
    release = asyncio.Event()

    async def pending(*args, **kwargs):
        started.set()
        await release.wait()
        return "Які категорії оцінює OKIL?"

    monkeypatch.setattr(chat, "generate_next_prompt", AsyncMock(side_effect=pending))
    with connect(http) as first, connect(http) as second:
        token = open_session(first)["sessionToken"]
        open_session(second, token)
        send(first)
        accepted(first)
        assert started.wait(2)
        assert clear_session(second, token)["deleted"] is True
        http.portal.call(release.set)
        assert first.receive_json()["code"] == "session_expired"
        assert http.portal.call(store.redis.exists, store._key(token)) == 0
