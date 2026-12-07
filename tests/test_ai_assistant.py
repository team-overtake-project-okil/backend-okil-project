import asyncio
import json
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.exc import DBAPIError

from app import ai_assistant
from app.ai_assistant import (
    GROQ_CHAT_COMPLETIONS_URL,
    MAX_COMPLETION_TOKENS,
    GroqClient,
    answer_intent,
    format_poi_answer,
    get_hex_information,
    get_poi_information,
    get_project_information,
)
from app.intent_classifier import Intent


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def mappings(self):
        return self

    def all(self):
        return self._rows


class FakeDatabase:
    bind = None

    def __init__(self, results):
        self._results = iter(results)
        self.statements = []

    async def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return next(self._results)


def test_get_hex_information_returns_score_and_explanations(monkeypatch):
    hexagon = {
        "h3_id": "8928308280bffff",
        "health": 80,
        "study": 60,
        "daily": 70,
        "mobility": 90,
        "sport": 50,
        "enjoyment": 65,
        "food": 75,
        "security": 85,
    }

    async def fetch_hexagon(db, h3_id):
        assert h3_id == hexagon["h3_id"]
        return hexagon

    async def fetch_explanations(db, received_hexagon, weights):
        assert received_hexagon is hexagon
        assert set(weights) == set(hexagon) - {"h3_id"}
        return {
            category: {"explanation": f"Explanation for {category}"}
            for category in weights
        }

    monkeypatch.setattr(ai_assistant.settings, "EXTERNAL_TRANSPORT_ENABLED", False)
    monkeypatch.setattr(ai_assistant, "fetch_hexagon", fetch_hexagon)
    monkeypatch.setattr(
        ai_assistant,
        "fetch_hexagon_explanations",
        fetch_explanations,
    )

    result = asyncio.run(get_hex_information(object(), hexagon["h3_id"]))

    assert result["h3_id"] == hexagon["h3_id"]
    assert 0 < result["overall_rating"] <= 100
    assert result["categories"][0]["explanation"] == "Explanation for health"


def test_get_hex_information_returns_none_when_hex_is_missing(monkeypatch):
    async def fetch_hexagon(db, h3_id):
        return None

    monkeypatch.setattr(ai_assistant, "fetch_hexagon", fetch_hexagon)

    assert asyncio.run(get_hex_information(object(), "8928308280bffff")) is None


def test_get_poi_information_reads_points_and_stops():
    db = FakeDatabase(
        [
            FakeResult([{"name": "Кафе", "type": "cafe", "category": "food"}]),
            FakeResult(
                [
                    {
                        "name": "Площа Ринок",
                        "type": "gtfs_stop",
                        "category": "mobility",
                    }
                ]
            ),
        ]
    )

    result = asyncio.run(get_poi_information(db, "8928308280bffff"))

    assert [item["name"] for item in result["objects"]] == [
        "Кафе",
        "Площа Ринок",
    ]
    assert result["objects"][0]["category_name"] == "Харчування"
    assert result["objects"][0]["type_name"] == "Кафе"
    assert result["truncated"] is False
    assert len(db.statements) == 2
    for statement in db.statements:
        sql = str(statement)
        assert "ST_DWithin" in sql
        assert "point_types.radius_of_influence_3" in sql
        assert "hex_table.geom" in sql


def test_format_poi_answer_reports_no_stops_when_database_has_none():
    answer = format_poi_answer(
        {
            "h3_id": "891e76c6db3ffff",
            "objects": [
                {
                    "name": "Inside Dental Center",
                    "type": "dentistry",
                    "category": "health",
                    "category_name": "Здоров'я",
                },
                {
                    "name": "Аптека",
                    "type": "pharmacy",
                    "category": "daily",
                    "category_name": "Щоденні потреби",
                },
            ],
            "total_returned": 2,
            "truncated": False,
        }
    )

    assert "891e76c6db3ffff" in answer
    assert "Inside Dental Center" in answer
    assert answer.splitlines()[-1].endswith("немає.")
    assert "gtfs_stop" not in answer


def test_format_poi_answer_handles_empty_hex():
    answer = format_poi_answer(
        {
            "h3_id": "891e76c6db3ffff",
            "objects": [],
            "total_returned": 0,
            "truncated": False,
        }
    )

    assert answer == "У межах радіусів пошуку навколо 891e76c6db3ffff не знайдено місць або зупинок."


def test_get_project_information_selects_only_relevant_knowledge_text():
    from sqlalchemy.dialects import postgresql

    db = FakeDatabase([FakeResult([{"text": "Радіуси визначають дистанційний бал."}])])
    vector = [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)
    result = asyncio.run(get_project_information(db, vector))

    assert result["knowledge_fragments"] == ["Радіуси визначають дистанційний бал."]
    assert "point_types" not in result
    compiled = db.statements[0].compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert sql.startswith("SELECT ai_knowledge.content AS text")
    assert "ORDER BY ai_knowledge.embedding <=>" in sql
    assert " LIMIT " in " ".join(sql.split())
    assert vector == compiled.params["knowledge_query"]
    assert ai_assistant.EMBEDDING_MODEL in compiled.params.values()
    assert ai_assistant.PROJECT_KNOWLEDGE_LIMIT in compiled.params.values()


@pytest.mark.parametrize("question", ["Що таке окіл", "Що таке проєкт OKIL?", "Що це за Окіл?"])
def test_project_definition_uses_verified_overview_without_db_or_groq(question):
    result = asyncio.run(answer_intent(object(), object(), question, Intent.PROJECT_INFO))

    assert "мапа міської інфраструктури Львова" in result
    assert "за власними пріоритетами" in result


def test_project_methodology_question_passes_retrieved_text_to_groq(monkeypatch):
    class Client:
        async def answer(self, question, intent, context):
            assert intent is Intent.PROJECT_INFO
            assert context["knowledge_fragments"] == ["Перший радіус дає максимальний бал типу."]
            return "Пояснення радіусів"

    db = FakeDatabase([FakeResult([{"text": "Перший радіус дає максимальний бал типу."}])])
    monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(db))
    vector = [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)
    result = asyncio.run(
        answer_intent(db, Client(), "Як працюють радіуси в Околі?", Intent.PROJECT_INFO,
                      query_embedding=vector)
    )
    assert result == "Пояснення радіусів"


@pytest.mark.parametrize("rows", [[], [{"text": "Окіл охоплює Львів."}]])
def test_ecology_criteria_question_uses_complete_scoring_catalog(rows, monkeypatch):
    question = "Які критерії екології в проєкті OKIL?"
    db = FakeDatabase([FakeResult(rows)])
    monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(db))
    client = AsyncMock()
    vector = [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)

    asyncio.run(answer_intent(db, client, question, Intent.PROJECT_INFO, query_embedding=vector))

    client.answer.assert_awaited_once()
    _, _, context = client.answer.await_args.args
    catalog, *retrieved = context["knowledge_fragments"]
    assert "Повний перелік" in catalog
    assert all(name in catalog for name in ai_assistant.CATEGORY_NAMES.values())
    assert "еколог" not in catalog.casefold()
    assert retrieved == [row["text"] for row in rows]


def test_hex_score_also_receives_relevant_vector_knowledge(monkeypatch):
    expected_vector = [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)
    score_context = {"h3_id": "8928308280bffff", "overall_rating": 72, "categories": []}

    async def get_hex_information(db, h3_id):
        assert h3_id == score_context["h3_id"]
        return dict(score_context)

    async def get_knowledge_fragments(db, vector):
        assert vector == expected_vector
        return ["Нульовий бал активної категорії може знизити загальну оцінку."]

    class Client:
        async def answer(self, question, intent, context):
            assert intent is Intent.HEX_SCORE
            assert context["overall_rating"] == 72
            assert context["knowledge_fragments"] == [
                "Нульовий бал активної категорії може знизити загальну оцінку."
            ]
            return "Оцінка з поясненням"

    monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(None))
    monkeypatch.setattr(ai_assistant, "get_hex_information", get_hex_information)
    monkeypatch.setattr(ai_assistant, "get_knowledge_fragments", get_knowledge_fragments)
    result = asyncio.run(
        answer_intent(
            FakeDatabase([]), Client(), "Чому така оцінка?", Intent.HEX_SCORE,
            score_context["h3_id"], query_embedding=expected_vector,
        )
    )

    assert result == "Оцінка з поясненням"


def test_project_info_without_matching_knowledge_skips_groq(monkeypatch):
    async def embed(question):
        assert question == "Який бюджет Околу?"
        return [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)

    monkeypatch.setattr(ai_assistant, "create_embedder", lambda: embed)
    db = FakeDatabase([FakeResult([])])
    monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(db))
    result = asyncio.run(answer_intent(db, object(), "Який бюджет Околу?", Intent.PROJECT_INFO))
    assert result == ai_assistant.PROJECT_KNOWLEDGE_MISSING


@pytest.mark.parametrize("intent,service,context", [
    (Intent.HEX_SCORE, "get_hex_information", {"overall_rating": 72}),
    (Intent.POI, "get_poi_information", {"objects": [{"name": "Школа"}]}),
    (Intent.TRANSIT_LINES, "get_transit_lines_information", {"routes": ["3А"]}),
])
def test_failed_vector_query_keeps_structured_answer(monkeypatch, intent, service, context):
    primary_db = FakeDatabase([])
    lookup_db = FakeDatabase([])
    structured = AsyncMock(return_value=context)
    search = AsyncMock(side_effect=DBAPIError(None, None, RuntimeError(), connection_invalidated=True))
    client = Mock(answer=AsyncMock(return_value="Відповідь"))
    monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(lookup_db))
    monkeypatch.setattr(ai_assistant, service, structured)
    monkeypatch.setattr(ai_assistant, "get_knowledge_fragments", search)

    cell = "8928308280bffff"
    vector = [1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1)
    result = asyncio.run(answer_intent(primary_db, client, "Запит", intent, cell, query_embedding=vector))

    assert result == "Відповідь"
    structured.assert_awaited_once_with(primary_db, cell)
    search.assert_awaited_once_with(lookup_db, vector)
    assert client.answer.await_args.args[2] == {**context, "knowledge_fragments": []}


def test_groq_sends_context_and_returns_answer(monkeypatch):
    requests = []

    class FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "Ось відповідь."}}]}

    class FakeClient:
        def __init__(self, *, timeout):
            assert timeout == 60.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, headers, json):
            requests.append((url, headers, json))
            return FakeResponse()

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    groq = GroqClient("test-api-key", "test-model")

    answer = asyncio.run(
        groq.answer(
            "Поясни цей гекс",
            Intent.HEX_SCORE,
            {"h3_id": "8928308280bffff"},
        )
    )

    assert answer == "Ось відповідь."
    url, headers, body = requests[0]
    assert url == GROQ_CHAT_COMPLETIONS_URL
    assert headers["Authorization"] == "Bearer test-api-key"
    assert body["model"] == "test-model"
    assert body["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    assert "8928308280bffff" in body["messages"][1]["content"]


def test_groq_prompt_limits_poi_answer_to_database_rows(monkeypatch):
    requests = []

    class FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "Ось відповідь."}}]}

    class FakeClient:
        def __init__(self, *, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, headers, json):
            requests.append(json)
            return FakeResponse()

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    groq = GroqClient("test-api-key", "test-model")

    asyncio.run(
        groq.answer(
            "Які зупинки тут є?",
            Intent.POI,
            {
                "h3_id": "891e76c6db3ffff",
                "objects": [
                    {"name": "Inside Dental Center", "type": "dentistry"}
                ],
            },
        )
    )

    user_message = requests[0]["messages"][1]["content"]
    assert "Не перелічуй типи, яких немає у списку" in user_message
    assert "891e76c6db3ffff" in user_message
    assert "Inside Dental Center" in user_message


def test_groq_reports_rate_limit_without_fallback_models(monkeypatch):
    requested_models = []

    class FakeResponse:
        status_code = 429
        text = "temporarily rate-limited"

        def raise_for_status(self):
            raise AssertionError("The client handles HTTP errors directly")

    class FakeClient:
        def __init__(self, *, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, headers, json):
            requested_models.append(json["model"])
            return FakeResponse()

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    groq = GroqClient("test-api-key", "test-model")

    with pytest.raises(RuntimeError, match="Groq returned HTTP 429"):
        asyncio.run(
            groq.answer(
                "Поясни гекс",
                Intent.HEX_SCORE,
                {"h3_id": "8928308280bffff"},
            )
        )

    assert requested_models == ["test-model"]


def test_groq_does_not_return_incomplete_length_limited_answer(monkeypatch):
    requested_models = []

    class FakeResponse:
        status_code = 200
        text = ""

        def __init__(self, finish_reason, content):
            self._finish_reason = finish_reason
            self._content = content

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": self._finish_reason,
                        "message": {"content": self._content},
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, headers, json):
            requested_models.append(json["model"])
            return FakeResponse("length", "Обрізана відповідь...")

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    groq = GroqClient("test-api-key", "test-model")

    with pytest.raises(RuntimeError, match="output limit"):
        asyncio.run(
            groq.answer(
                "Поясни гекс",
                Intent.HEX_SCORE,
                {"h3_id": "8928308280bffff"},
            )
        )

    assert requested_models == ["test-model"]


def test_groq_requires_api_key():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqClient("")


def test_answer_intent_does_not_call_model_for_unknown_hex(monkeypatch):
    async def get_hex_information(db, h3_id):
        return None

    class UnusedGroq:
        async def answer(self, question, intent, context) -> str:
            pytest.fail("Groq must not be called when the hex is missing")

    monkeypatch.setattr(ai_assistant, "get_hex_information", get_hex_information)

    answer = asyncio.run(
        answer_intent(
            object(),
            UnusedGroq(),
            "Поясни оцінку",
            Intent.HEX_SCORE,
            "8928308280bffff",
        )
    )

    assert "не знайдено" in answer


def test_answer_intent_sends_database_pois_to_llm(monkeypatch):
    observed = {}

    async def get_poi_information(db, h3_id):
        assert h3_id == "891e76c6db3ffff"
        return {
            "h3_id": h3_id,
            "objects": [
                {
                    "name": "Inside Dental Center",
                    "type": "dentistry",
                    "category": "health",
                    "category_name": "Здоров'я",
                }
            ],
            "total_returned": 1,
            "truncated": False,
        }

    class FakeGroq:
        async def answer(self, question, intent, context):
            observed.update(question=question, intent=intent, context=context)
            return "Біля цього гекса є стоматологія Inside Dental Center."

    monkeypatch.setattr(ai_assistant, "get_poi_information", get_poi_information)
    monkeypatch.setattr(ai_assistant, "get_knowledge_fragments", AsyncMock(return_value=[]))

    answer = asyncio.run(
        answer_intent(
            FakeDatabase([]),
            FakeGroq(),
            "Які місця у цьому гексі?",
            Intent.POI,
            "891e76c6db3ffff",
            query_embedding=[1.0] + [0.0] * (ai_assistant.EMBEDDING_DIMENSIONS - 1),
        )
    )

    assert answer == "Біля цього гекса є стоматологія Inside Dental Center."
    assert observed["intent"] is Intent.POI
    assert observed["context"]["h3_id"] == "891e76c6db3ffff"
    assert observed["context"]["objects"][0]["name"] == "Inside Dental Center"


def test_answer_intent_returns_empty_poi_result_without_calling_llm(monkeypatch):
    async def get_poi_information(db, h3_id):
        return {
            "h3_id": h3_id,
            "objects": [],
            "total_returned": 0,
            "truncated": False,
        }

    class UnusedGroq:
        async def answer(self, question, intent, context) -> str:
            pytest.fail("Do not ask the model to invent POIs for an empty cell")

    monkeypatch.setattr(ai_assistant, "get_poi_information", get_poi_information)

    answer = asyncio.run(
        answer_intent(
            object(),
            UnusedGroq(),
            "Які зупинки у цьому гексі?",
            Intent.POI,
            "891e76c6db3ffff",
        )
    )

    assert "не знайдено місць або зупинок" in answer


@pytest.mark.parametrize("payload, expected", [
    ({"next_prompt": "Які категорії оцінює OKIL?"}, "Які категорії оцінює OKIL?"),
    ({"next_prompt": None}, None), ({}, None), ([], None),
    ({"next_prompt": {"text": "Питання?"}}, None),
])
def test_groq_next_prompt_uses_bounded_context_and_optional_json(monkeypatch, payload, expected):
    requests = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    class FakeClient:
        def __init__(self, *, timeout):
            assert timeout == 3.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, *, headers, json):
            assert url == GROQ_CHAT_COMPLETIONS_URL
            requests.append(json)
            return FakeResponse()

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    groq = GroqClient("test-key", "test-model")
    groq.last_used_model = "main-answer-model"
    result = asyncio.run(groq.next_prompt(
        "Що таке OKIL?", "а" * 9000, None,
        ["old", "q1", "q2", "q3"], ["old", "s1", "s2", "s3"], ["Які категорії оцінює OKIL?"],
    ))
    assert result == expected
    assert groq.last_used_model == "main-answer-model"
    body = requests[0]
    assert body["model"] == "test-model"
    assert body["max_completion_tokens"] == ai_assistant.NEXT_PROMPT_MAX_TOKENS
    assert json.loads(body["messages"][1]["content"]) == {
        "question": "Що таке OKIL?", "answer": "а" * 8000, "h3_id": None,
        "allowed_questions": ["Які категорії оцінює OKIL?"],
        "recent_questions": ["q1", "q2", "q3"], "previous_suggestions": ["s1", "s2", "s3"],
    }



@pytest.mark.parametrize(("question", "changes", "only"), [
    ("Врахуй тільки освіту", {"study": 1.0}, True),
    ("Вимкни безпеку й дозвілля", {"security": 0.0, "enjoyment": 0.0}, False),
    ("Збільш важливість транспорту і вимкни їжу", {"mobility": 2.0, "food": 0.0}, False),
    ("Постав освіту на максимум", {"study": 5.0}, False),
])
def test_simulated_weights_use_scoring_categories(question, changes, only):
    expected = ai_assistant.HexagonWeights().model_dump()
    if only:
        expected = dict.fromkeys(expected, 0.0)
    expected.update(changes)

    assert ai_assistant.extract_simulated_weights(question) == expected


def test_top_hexagons_uses_final_rating_for_every_candidate(monkeypatch):
    monkeypatch.setattr(ai_assistant.settings, "EXTERNAL_TRANSPORT_ENABLED", False)
    categories = ("health", "study", "daily", "sport", "enjoyment", "food", "security")
    high_sum = dict.fromkeys(categories, 100) | {"security": 1}
    balanced = dict.fromkeys(categories, 80)
    rows = [
        {"h3_id": str(index), **high_sum} for index in range(15)
    ] + [{"h3_id": "balanced", **balanced}]
    db = FakeDatabase([FakeResult(rows)])

    result = asyncio.run(ai_assistant.get_top_hexagons_information(db))

    assert result["total_evaluated"] == 16
    assert result["top_hexagons"][0]["h3_id"] == "balanced"
    assert result["top_hexagons"][0]["overall_rating"] == 80
    assert len(db.statements) == 1

    weights = ai_assistant.extract_simulated_weights("лише освіта")
    weighted = asyncio.run(ai_assistant.get_top_hexagons_information(
        FakeDatabase([FakeResult(rows)]), limit=1, user_weights=weights
    ))
    assert weighted["top_hexagons"][0]["overall_rating"] == 100
    assert weighted["top_hexagons"][0]["h3_id"] != "balanced"


def test_infrastructure_gaps_use_all_point_and_stop_types(monkeypatch):
    monkeypatch.setattr(ai_assistant, "get_hex_information", AsyncMock(return_value={
        "overall_rating": 80,
        "categories": [
            {"category": "mobility", "score": 0, "enabled": False},
            {"category": "study", "score": 50, "enabled": True},
        ],
    }))
    db = FakeDatabase([
        FakeResult([
            {"type": "school", "category": "study"},
            {"type": "gtfs_stop", "category": "mobility"},
            {"type": "cafe", "category": "food"},
        ]),
        FakeResult(["school", "gtfs_stop"]),
    ])

    result = asyncio.run(ai_assistant.get_infrastructure_gaps_information(db, "891e76c6db3ffff"))

    assert result["missing_object_types_in_hex"] == {
        ai_assistant.CATEGORY_NAMES["food"]: [ai_assistant.TYPE_NAMES["cafe"]],
    }
    assert [item["category"] for item in result["weakest_categories"]] == ["study"]
    type_query = str(db.statements[1])
    assert "UNION" in type_query
    assert "LIMIT" not in type_query
