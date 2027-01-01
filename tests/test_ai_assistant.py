import asyncio
import json
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.exc import DBAPIError

from app import ai_assistant, hex_addresses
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


def test_nearby_parks_have_readable_names_and_individual_distances(monkeypatch):
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
    parks = [
        {"name": "Сквер (біля вул. Шевченка Т., 386; 392; 402; 403; 404; 405; 406)", "distance_m": 271},
        {"name": "Сквер (на вул. Величковського І., 16а)", "distance_m": 606},
    ]
    db = FakeDatabase([FakeResult([dict(p, type="park", category="enjoyment") for p in parks]), FakeResult([])])
    answer = asyncio.run(answer_intent(db, None, "Які тут парки?", Intent.POI, "891e7689c8fffff"))
    assert "- Сквер (біля вул. Т. Шевченка, 386, 392, 402–406) — 271 м" in answer
    assert "- Сквер (на вул. І. Величковського, 16а) — 606 м" in answer


@pytest.mark.parametrize("inside", [False, True])
def test_park_points_are_grouped_before_chat_counts_and_formatting(inside):
    rows = [
        dict(type="park", category="enjoyment", park_external_id=f"park_{n:012x}_0",
             name=f"Сквер (на вул. Шеремети П. (ділянка {n}))", park_position=b"a", distance_m=632)
        for n in (1, 2, 3, 4, 5, 7, 8)
    ]
    rows.extend([
        dict(type="park", category="enjoyment", name="Кортумова гора",
             park_external_id=f"park_99eebb5551dc_{index}", distance_m=distance)
        for index, distance in [(1, 1282), (0, 1428)]
    ])
    db = FakeDatabase([FakeResult(rows), FakeResult([])])
    result = asyncio.run(get_poi_information(db, "891e7688077ffff", inside_cell=inside))
    assert result["total_returned"] == 2
    assert [(p["name"], p["distance_m"]) for p in result["objects"]] == [
        ("Сквер на вул. П. Шеремети", 632), ("Кортумова гора", 1282),
    ]
    assert all("park_position" not in p and "park_external_id" not in p for p in result["objects"])


def test_english_park_list_preserves_place_names(monkeypatch):
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
    db = FakeDatabase([FakeResult([dict(name="Стрийський парк", type="park", category="enjoyment",
                                        distance_m=271)]), FakeResult([])])
    token = ai_assistant.language.set("en")
    try:
        answer = asyncio.run(answer_intent(db, None, "Show parks nearby", Intent.POI, "891e7689c8fffff"))
        assert "**Nearby places**" in answer and "**Parks**" in answer
        assert "Стрийський парк — 271 m" in answer
    finally:
        ai_assistant.language.reset(token)


def test_poi_provider_context_prioritizes_named_and_nearby_places():
    objects = [
        {"name": f"Кафе {i}", "category_name": "Їжа", "type_name": "Кафе", "distance_m": i}
        for i in range(1, 40)
    ]
    nearest = {"name": "Здорова родина", "category_name": "Щоденні потреби", "type_name": "Аптеки", "distance_m": 40}
    requested = {**nearest, "name": "Аптека Івасюка", "distance_m": 50}
    context = {"objects": [*objects, nearest, requested], "total_returned": 41}
    examples = ai_assistant.model_poi_context(context, "Яка найближча аптека? Чи є Аптека Івасюка?")["objects"]

    assert requested in examples
    assert nearest in examples
    assert len(examples) == ai_assistant.MAX_POI_EXAMPLES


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


def test_groq_uses_readable_format_instructions_only_for_hex_comparisons(monkeypatch):
    groq = GroqClient("test-key", "test-model")
    complete = AsyncMock(return_value="Поточна ділянка має на 10 балів вищу оцінку комфорту.")
    monkeypatch.setattr(groq, "_complete", complete)
    history = [{
        "requestId": "previous",
        "question": "Порівняй дві ділянки",
        "answer": "Ключові факти: Previous hex, overall_rating = 81",
    }]
    facts = {"current_hex": {"overall_rating": 91}, "previous_hex": {"overall_rating": 81}}

    asyncio.run(groq.answer("Яка різниця?", Intent.COMPARE_HEXAGONS, facts, history=history))
    messages = complete.await_args.args[0]["messages"]
    assert messages[0] == {
        "role": "system",
        "content": ai_assistant.SYSTEM_PROMPT + "\n" + ai_assistant.HEX_COMPARISON_FORMAT,
    }
    assert messages[2] == {"role": "assistant", "content": history[0]["answer"]}
    assert json.loads(messages[-1]["content"].split("Факти для відповіді:\n", 1)[1]) == {
        "Поточна або перша ділянка": {"Загальна оцінка зі 100": 91},
        "Попередня або друга ділянка": {"Загальна оцінка зі 100": 81},
    }

    asyncio.run(groq.answer("Який тут бал?", Intent.HEX_SCORE, facts["current_hex"]))
    assert complete.await_args.args[0]["messages"][0]["content"] == ai_assistant.SYSTEM_PROMPT


def test_groq_receives_ukrainian_category_labels_and_no_fake_mobility_score(monkeypatch):
    groq = GroqClient("test-key", "test-model")
    complete = AsyncMock(return_value="Загальна оцінка — 92 зі 100.")
    monkeypatch.setattr(groq, "_complete", complete)
    data = {
        "overall_rating": 92,
        "categories": [
            {"category": "health", "score": 95, "enabled": True, "weight": 0.2, "explanation": "Поруч є поліклініка."},
            {"category": "study", "score": 77, "enabled": True},
            {"category": "sport", "score": 79, "enabled": False},
            {"category": "mobility", "score": 0, "enabled": False, "weight": 0, "explanation": "Нульова оцінка."},
        ],
    }

    asyncio.run(groq.answer("Розкажи про загальну оцінку гекса", Intent.HEX_SCORE, data))

    messages = complete.await_args.args[0]["messages"]
    facts = json.loads(messages[-1]["content"].split("Факти для відповіді:\n", 1)[1])
    assert facts == {
        "Загальна оцінка зі 100": 92,
        "Категорії": [
            {"Назва": "Здоров’я", "Бал зі 100": 95, "Нормалізована вага": 0.2, "Пояснення": "Поруч є поліклініка."},
            {"Назва": "Освіта", "Бал зі 100": 77},
            {"Назва": "Спорт", "Бал зі 100": 79, "Участь у загальній оцінці": "Не враховується"},
            {"Назва": "Мобільність", "Участь у загальній оцінці": "Не враховується"},
        ],
    }
    assert data["categories"][-1]["score"] == 0
    assert "зваженим геометричним середнім" in messages[0]["content"]
    assert "enabled" not in messages[0]["content"] + messages[-1]["content"]


@pytest.mark.parametrize("locale", ["uk", "en"])
def test_groq_prompt_limits_poi_answer_to_database_rows(monkeypatch, locale):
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

    async def reply():
        token = ai_assistant.language.set(locale)
        try:
            return await groq.answer(
                "Які зупинки тут є?",
                Intent.POI,
                {
                    "h3_id": "891e76c6db3ffff",
                    "objects": [{"name": "Inside Dental Center", "type": "dentistry"}],
                },
            )
        finally:
            ai_assistant.language.reset(token)

    asyncio.run(reply())
    instructions = requests[0]["messages"][0]["content"]
    assert ("Write every heading, explanation and list label in English" in instructions) == (locale == "en")

    user_message = requests[0]["messages"][1]["content"]
    if locale == "en":
        assert "Only list place types present in the supplied records" in user_message
    else:
        assert "Не перелічуй типи, яких немає у списку" in user_message
    assert "891e76c6db3ffff" in user_message
    assert "Inside Dental Center" in user_message


def test_groq_limits_dense_poi_context_and_preserves_chat_history(monkeypatch):
    complete = AsyncMock(return_value="Огляд ділянки")
    groq = GroqClient("test-key", "test-model")
    monkeypatch.setattr(groq, "_complete", complete)
    park = {"name": "Парк", "category_name": "Дозвілля", "type_name": "Парки"}
    pharmacies = [
        {"name": f"Аптека {number}", "category_name": "Здоров’я", "type_name": "Аптеки"}
        for number in range(100)
    ]
    context = {"objects": [*pharmacies, park], "total_objects_returned": 101, "truncated": False}
    history = [{"requestId": "previous", "question": "Що тут є?", "answer": "Тут є аптеки."}]

    asyncio.run(groq.answer("Дай огляд ділянки", Intent.HEX_OVERVIEW, context, history=history))

    messages = complete.await_args.args[0]["messages"]
    assert messages[1:3] == [
        {"role": "user", "content": history[0]["question"]},
        {"role": "assistant", "content": history[0]["answer"]},
    ]
    facts = json.loads(messages[-1]["content"].split("Факти для відповіді:\n", 1)[1])
    assert facts["truncated"] is True
    assert len(facts["objects"]) == ai_assistant.MAX_POI_EXAMPLES
    assert park in facts["objects"]
    assert facts["total_objects_returned"] == 101
    assert facts["object_counts_by_type"] == [
        {"category": "Здоров’я", "type": "Аптеки", "count": 100},
        {"category": "Дозвілля", "type": "Парки", "count": 1},
    ]
    assert len(context["objects"]) == 101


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


def test_groq_retries_a_short_rate_limit_with_the_same_prompt(monkeypatch):
    refused = ai_assistant.httpx.Response(429, headers={"retry-after": "2"})
    completed = ai_assistant.httpx.Response(200, json={"choices": [{"message": {"content": "Готово"}}]})
    post_request = AsyncMock(side_effect=[refused, completed])
    sleep = AsyncMock()

    class FakeClient:
        def __init__(self, *, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        post = staticmethod(post_request)

    monkeypatch.setattr(ai_assistant.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(ai_assistant.asyncio, "sleep", sleep)
    client = GroqClient("test-key")

    assert asyncio.run(client.answer("Поясни оцінку", Intent.HEX_SCORE, {})) == "Готово"
    sleep.assert_awaited_once_with(3)
    assert post_request.await_args_list[0] == post_request.await_args_list[1]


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
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
    observed = {}

    async def get_poi_information(db, h3_id, *, inside_cell):
        assert inside_cell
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
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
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
            "Які зупинки поблизу цього гекса?",
            Intent.POI,
            "891e76c6db3ffff",
        )
    )

    assert "не знайдено місць або зупинок" in answer
    assert "/?hex=891e76c6db3ffff#map" in answer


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


@pytest.mark.parametrize(("requested", "expected"), [("4", 4.0), ("0.5", 0.5), ("0,5", 0.5)])
def test_simulated_numeric_weights_follow_the_requested_value(requested, expected):
    weights = ai_assistant.extract_simulated_weights(f"Встанови вагу освіти {requested} у гексі")
    assert weights["study"] == expected


@pytest.mark.parametrize(("question", "study", "sport"), [
    ("Встанови вагу освіти 4, а спорту 2 для цього гекса", 4.0, 2.0),
    ("Встанови вагу освіти 0,5 та спорту 2.5", 0.5, 2.5),
    ("Встанови вагу освіти й спорту 3", 3.0, 3.0),
])
def test_simulated_weights_associate_each_number_with_its_category(question, study, sport):
    weights = ai_assistant.extract_simulated_weights(question)
    assert weights["study"] == study
    assert weights["sport"] == sport
    assert weights["health"] == 1.0


@pytest.mark.parametrize("question,expected", [
    ("Збільш вагу освіти на 1.", {"study": 4}),
    ("Зменш вагу спорту на 1", {"sport": 3}),
    ("Зменш вагу спорту до 1", {"sport": 1}),
    ("Що буде без мобільності, але з освітою?", {"mobility": 0, "study": 3}),
    ("Increase the education weight by 1", {"study": 4}),
    ("Скинь мої пріоритети", ai_assistant.HexagonWeights().model_dump()),
])
def test_simulation_uses_current_weights_without_mutation(question, expected):
    weights = {**ai_assistant.HexagonWeights().model_dump(), "study": 3, "sport": 4}
    assert ai_assistant.extract_simulated_weights(question, weights) == {**weights, **expected}
    assert weights["study"] == 3 and weights["sport"] == 4


def test_relative_simulation_rejects_out_of_range_result():
    with pytest.raises(ai_assistant.InvalidSimulatedWeight):
        ai_assistant.extract_simulated_weights("Збільш вагу спорту на 2", {"sport": 4})


def test_transport_only_simulation_never_presents_missing_data_as_zero(monkeypatch):
    question = "Який результат, якщо транспорт для мене єдиний пріоритет?"
    weights = ai_assistant.extract_simulated_weights(question)
    assert weights["mobility"] == 1 and sum(weights.values()) == 1
    monkeypatch.setattr(ai_assistant, "fetch_hexagon", AsyncMock(return_value={}))
    monkeypatch.setattr(ai_assistant, "_mobility_scores", AsyncMock(return_value={}))
    answer = asyncio.run(answer_intent(object(), None, question, Intent.WEIGHTS_SIMULATION, "cell"))
    assert "недоступний" in answer and "/100" not in answer


def test_comparison_recalculates_on_a_common_basis_when_one_mobility_lookup_fails(monkeypatch):
    a, b = "891e7689c8fffff", "891e768b38fffff"
    def scores(cell, enabled, rating):
        return {"h3_id": cell, "overall_rating": rating,
                "categories": [{"category": "mobility", "enabled": enabled, "score": 85}]}
    lookup = AsyncMock(side_effect=[scores(a, True, 90), scores(b, False, 70), scores(a, False, 80)])
    monkeypatch.setattr(ai_assistant, "get_hex_information", lookup)
    monkeypatch.setattr(ai_assistant, "_retrieve_chat_knowledge", AsyncMock(return_value=[]))
    client = Mock(answer=AsyncMock(return_value="Перша краща."))
    asyncio.run(answer_intent(object(), client, "Порівняй", Intent.COMPARE_HEXAGONS, a,
                              comparison_h3_id=b, comparison_addresses={a: "А", b: "Б"}))
    assert lookup.await_args.args[1] == a and lookup.await_args.args[2]["mobility"] == 0
    facts = client.answer.await_args.args[2]
    assert facts["current_hex"]["overall_rating"] == 80
    assert facts["previous_hex"]["overall_rating"] == 70


def test_inside_area_type_filter_uses_polygon_and_excludes_other_types(monkeypatch):
    cell = "891e7689c8fffff"
    lookup = AsyncMock(return_value={"h3_id": cell, "objects": [
        {"type": "pharmacy", "name": "Аптека 1", "distance_m": 20},
        {"type": "school", "name": "Ліцей", "distance_m": 30},
    ]})
    monkeypatch.setattr(ai_assistant, "get_poi_information", lookup)
    db = object()
    answer = asyncio.run(answer_intent(db, None, "Які аптеки є в межах цього гекса?", Intent.POI, cell,
                                       selected_address="Шевченка, 418"))
    lookup.assert_awaited_once_with(db, cell, inside_cell=True)
    assert "У межах ділянки" in answer and "Аптека 1" in answer and "Ліцей" not in answer


def test_rank_difference_uses_first_two_scores(monkeypatch):
    top = AsyncMock(return_value={"top_hexagons": [{"overall_rating": 94}, {"overall_rating": 90}]})
    monkeypatch.setattr(ai_assistant, "get_top_hexagons_information", top)
    answer = asyncio.run(answer_intent(object(), None, "На скільки балів друге місце відстає від першого?",
                                       Intent.TOP_HEXAGONS, None))
    assert top.await_args.kwargs["limit"] == 2
    assert "**4**" in answer


def test_textual_rank_priority_is_sent_to_the_database(monkeypatch):
    rank = AsyncMock(return_value={"top_hexagons": []})
    monkeypatch.setattr(ai_assistant, "get_top_hexagons_information", rank)
    client = type("Client", (), {"answer": AsyncMock(return_value="Рейтинг")})()
    asyncio.run(answer_intent(object(), client, "Покажи топ 10 гексів з пріоритетом на освіту", Intent.TOP_HEXAGONS))

    _, options = rank.await_args
    assert options["limit"] == 10
    assert options["user_weights"]["study"] > options["user_weights"]["health"]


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


def test_nonzero_ranking_can_return_fewer_candidates_and_keeps_map_priorities(monkeypatch):
    from routers import hexagons

    rate = AsyncMock(return_value=[
        {"h3_id": "891e7689c93ffff", "overall_rating": 0},
        {"h3_id": "891e7689c1bffff", "overall_rating": 22},
    ])
    monkeypatch.setattr(hexagons, "rate_all_hexagons", rate)
    monkeypatch.setattr(ai_assistant, "get_hex_addresses", AsyncMock(return_value={}))
    client = type("Client", (), {"answer": AsyncMock(return_value="Рейтинг")})()
    db = object()

    answer = asyncio.run(answer_intent(
        db, client, "Покажи 3 найгірші гекси з пріоритетом на освіту без нульових оцінок", Intent.TOP_HEXAGONS,
    ))

    assert rate.await_args.args[1].study > rate.await_args.args[1].health
    assert "22/100" in answer
    assert "0/100" not in answer
    assert "Знайдено 1 із 3" in answer
    client.answer.assert_not_awaited()

    rate.return_value = [{"h3_id": "891e7689c93ffff", "overall_rating": 0}]
    response = asyncio.run(answer_intent(db, client, "Покажи 3 найгірші гекси без нульових оцінок",
                                         Intent.TOP_HEXAGONS))

    assert "немає ділянок" in response
    client.answer.assert_not_awaited()


@pytest.mark.parametrize(("condition", "expected_scores"), [
    ("більшою за 35", [36]),
    ("не менше ніж 35", [36, 35]),
    ("нижчою за 35", [34]),
    ("не вище за 35", [35, 34]),
    ("> 34,5", [36, 35]),
    ("≥ 35", [36, 35]),
    ("<= 35", [35, 34]),
    ("35", [35]),
    ("рівно 35", [35]),
    ("не дорівнює 35", [36, 34]),
    ("від 34 до 35", [35, 34]),
    ("між 35 і 36", [36, 35]),
    ("35+", [36, 35]),
])
def test_rank_score_filter_applies_the_requested_boundary(monkeypatch, condition, expected_scores):
    from routers import hexagons

    from app.chat_dialogue import rank_score_filter

    rate = AsyncMock(return_value=[{"overall_rating": item} for item in (35, 34, 36)])
    monkeypatch.setattr(hexagons, "rate_all_hexagons", rate)

    facts = asyncio.run(ai_assistant.get_top_hexagons_information(
        object(), score_filter=rank_score_filter(f"Покажи найкращі гекси з оцінкою {condition}"),
    ))

    assert [row["overall_rating"] for row in facts["top_hexagons"]] == expected_scores


def test_category_ranking_uses_category_scores_and_skips_missing_data(monkeypatch):
    from routers import hexagons

    monkeypatch.setattr(hexagons.settings, "EXTERNAL_TRANSPORT_ENABLED", False)
    rows = [
        {"h3_id": "a", "sport": 90},
        {"h3_id": "b", "sport": 43},
        {"h3_id": "c", "sport": 40},
        {"h3_id": "d", "sport": 61},
        {"h3_id": "missing", "sport": None},
        {"h3_id": "zero", "sport": 0},
    ]
    from app.chat_dialogue import rank_score_filter

    db = FakeDatabase([FakeResult(rows)])
    facts = asyncio.run(ai_assistant.get_top_hexagons_information(
        db, limit=3, worst=True, category="sport", user_weights={"sport": 0.0},
        score_filter=rank_score_filter("з оцінкою від 40 до 60"),
    ))

    assert facts == {
        "bottom_hexagons": [{"h3_id": "c", "category_score": 40}, {"h3_id": "b", "category_score": 43}],
        "category_name": "Спорт",
        "total_evaluated": 5,
    }


def test_mobility_ranking_keeps_a_real_zero_separate_from_missing_scores(monkeypatch):
    from routers import hexagons

    monkeypatch.setattr(hexagons.settings, "EXTERNAL_TRANSPORT_ENABLED", True)
    mobility = AsyncMock(return_value={"a": 0, "b": 48.8})
    monkeypatch.setattr(hexagons, "get_mobility_scores", mobility)
    db = FakeDatabase([FakeResult([{"h3_id": cell} for cell in "abc"])])

    result = asyncio.run(ai_assistant.get_top_hexagons_information(
        db, worst=True, user_weights={"mobility": 0.0}, category="mobility",
    ))

    assert result["bottom_hexagons"] == [{"h3_id": "a", "category_score": 0}, {"h3_id": "b", "category_score": 49}]
    assert result["total_evaluated"] == 2
    mobility.assert_awaited_once()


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


def test_english_summary_and_pharmacy_hours_keep_names(monkeypatch):
    monkeypatch.setattr(ai_assistant, "get_poi_information", AsyncMock(return_value={
        "objects": [{"type": "pharmacy", "name": "Ліки", "distance_m": 200}],
    }))
    token = ai_assistant.language.set("en")
    try:
        summary = ai_assistant.named_hexagon_summary("Дім", {
            "overall_rating": 92, "study": 80, "h3_id": "891e7689c8fffff",
        })
        assert "Area “Дім”" in summary and "Education — 80/100" in summary
        answer = asyncio.run(answer_intent(None, None, "О котрій відкривається найближча аптека?",
                                           Intent.POI, "891e7689c8fffff"))
        assert "Ліки" in answer and "200 m" in answer and "opening hours" in answer
    finally:
        ai_assistant.language.reset(token)
