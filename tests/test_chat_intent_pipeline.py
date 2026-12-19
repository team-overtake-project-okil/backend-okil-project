"""Question -> intent -> answering service, wired with the real components.

The real ``IntentClassifier``, ``ChatAIService`` and ``answer_intent`` are used.
Only the sentence-embedding model, the database lookups and Groq are replaced,
so these tests check routing and payloads, not language-model quality.
"""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from unittest.mock import AsyncMock, Mock

import h3
import pytest

from app import ai_assistant, hex_addresses
from app.ai_assistant import answer_intent
from app.chat_service import ChatAIService, ChatReplyError
from app.intent_classifier import (
    EMBEDDING_DIMENSIONS,
    INTENT_DESCRIPTIONS,
    Intent,
    IntentClassifier,
)

CELL = h3.latlng_to_cell(49.84, 24.03, 9)
OTHER_CELL = h3.latlng_to_cell(49.82, 23.99, 9)

# One-hot centroid per intent; queries are embedded by simple keyword rules.
INTENT_AXIS = {intent: index for index, intent in enumerate(Intent)}
UNRELATED_AXIS = len(Intent)
KEYWORDS = (
    ("повний огляд", Intent.HEX_OVERVIEW), ("зручність транспорту", Intent.MOBILITY_ROUTES),
    ("який варіант", Intent.COMPARE_HEXAGONS),
    ("вагу освіти", Intent.WEIGHTS_SIMULATION), ("кращих гексів", Intent.TOP_HEXAGONS),
    ("номери маршрутів", Intent.TRANSIT_LINES), ("сусідні ділянки", Intent.NEIGHBORHOOD_CONTEXT),
    ("бракує інфраструктури", Intent.INFRASTRUCTURE_GAPS),
    ("оцінк", Intent.HEX_SCORE), ("проєкт", Intent.PROJECT_INFO), ("місц", Intent.POI),
)


def one_hot(axis, value=1.0):
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[axis] = value
    return vector


async def keyword_embedder(text):
    lowered = text.lower()
    for keyword, intent in KEYWORDS:
        if keyword in lowered:
            return one_hot(INTENT_AXIS[intent])
    return one_hot(UNRELATED_AXIS)


def make_classifier():
    centroids = {intent: one_hot(axis) for intent, axis in INTENT_AXIS.items()}
    return IntentClassifier(keyword_embedder, centroids)


CONTEXTS = {
    Intent.POI: {"h3_id": CELL, "objects": [{"name": "Аптека", "type": "pharmacy"}], "total_returned": 1},
    Intent.HEX_SCORE: {"h3_id": CELL, "overall_rating": 72, "categories": []},
    Intent.COMPARE_HEXAGONS: {
        "current_hex": {"h3_id": CELL, "overall_rating": 72, "categories": []},
        "previous_hex": {"h3_id": OTHER_CELL, "overall_rating": 72, "categories": []},
    },
    Intent.PROJECT_INFO: {"project": "OKIL", "knowledge_fragments": ["Довідка про Окіл."]},
    Intent.HEX_OVERVIEW: {"h3_id": CELL, "categories": [], "objects": []},
    Intent.MOBILITY_ROUTES: {"h3_id": CELL, "stops_in_hex": []},
    Intent.TOP_HEXAGONS: {"top_hexagons": [{"h3_id": CELL, "overall_rating": 72}]},
    Intent.TRANSIT_LINES: {"h3_id": CELL, "unique_routes": ["4"]},
    Intent.NEIGHBORHOOD_CONTEXT: {"center_h3_id": CELL, "neighbor_hexagons": []},
    Intent.INFRASTRUCTURE_GAPS: {"h3_id": CELL, "missing_object_types_in_hex": {}},
}
HELPERS = {
    Intent.POI: "get_poi_information",
    Intent.HEX_SCORE: "get_hex_information",
    Intent.PROJECT_INFO: "get_project_information",
    Intent.HEX_OVERVIEW: "get_hex_overview_information",
    Intent.MOBILITY_ROUTES: "get_mobility_information",
    Intent.TOP_HEXAGONS: "get_top_hexagons_information",
    Intent.TRANSIT_LINES: "get_transit_lines_information",
    Intent.NEIGHBORHOOD_CONTEXT: "get_neighborhood_information",
    Intent.INFRASTRUCTURE_GAPS: "get_infrastructure_gaps_information",
}
CONTEXTS.update({intent: {"knowledge_fragments": []} for intent in Intent if intent not in CONTEXTS})


class Pipeline:
    def __init__(self, monkeypatch):
        self.db = Mock(execute=AsyncMock(), bind=None)
        self.knowledge_db = Mock()
        monkeypatch.setattr(ai_assistant, "AsyncSession", lambda *, bind: nullcontext(self.knowledge_db))
        self.session_opened = False
        self.groq = Mock(answer=AsyncMock(side_effect=lambda q, intent, ctx, **options: f"AI:{intent.value}"))
        monkeypatch.setattr(ai_assistant, "get_hex_addresses", AsyncMock(return_value={}))
        monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={}))
        self.fetch_hexagon = AsyncMock(return_value={
            **dict.fromkeys(ai_assistant.CHAT_CATEGORY_NAMES, 80), "sport": 40, "h3_id": CELL,
        })
        monkeypatch.setattr(ai_assistant, "fetch_hexagon", self.fetch_hexagon)
        monkeypatch.setattr(ai_assistant, "_mobility_scores", AsyncMock(return_value={}))
        self.services = {
            intent: AsyncMock(side_effect=lambda *args, _intent=intent, **options: dict(CONTEXTS[_intent]))
            for intent in HELPERS
        }
        self.services[Intent.HEX_SCORE].side_effect = (
            lambda db, cell, **options: {**CONTEXTS[Intent.HEX_SCORE], "h3_id": cell}
        )
        for intent, name in HELPERS.items():
            monkeypatch.setattr(ai_assistant, name, self.services[intent])
        self.services["knowledge"] = AsyncMock(return_value=[])
        monkeypatch.setattr(ai_assistant, "get_knowledge_fragments", self.services["knowledge"])
        monkeypatch.setattr(ai_assistant, "create_embedder", lambda: keyword_embedder)

        @asynccontextmanager
        async def session():
            self.session_opened = True
            yield self.db

        self.service = ChatAIService(
            make_classifier(), self.groq, answer_intent, session, Intent.PROJECT_INFO, Intent.HEX_SCORE
        )

    def reply(self, text, history=()):
        return asyncio.run(self.service.reply(text, list(history)))

    def groq_calls(self):
        return [(call.args[1], call.args[2]) for call in self.groq.answer.await_args_list]


@pytest.fixture
def pipeline(monkeypatch):
    return Pipeline(monkeypatch)


# --- contract of the supported intents ------------------------------------------


def test_supported_intent_values_are_unchanged():
    assert {intent.value for intent in Intent} == {
        "poi", "hex_score", "project_info", "hex_overview", "mobility_routes",
        "top_hexagons", "weights_simulation", "transit_lines",
        "neighborhood_context", "compare_hexagons", "infrastructure_gaps",
    }


def test_every_intent_has_a_description_and_a_routing_case():
    """Fails when an intent is added without descriptions or a test here."""
    assert set(INTENT_DESCRIPTIONS) == set(Intent)
    assert all(text.strip() for text in INTENT_DESCRIPTIONS.values())
    assert set(CONTEXTS) | {Intent.WEIGHTS_SIMULATION} == set(Intent)


def test_intent_scenarios_are_non_empty_and_unique_across_intents():
    """Each scenario is embedded separately; a duplicate would blur two intents' centroids."""
    scenarios = [
        scenario.strip()
        for description in INTENT_DESCRIPTIONS.values()
        for scenario in description.split("\n\n")
    ]
    assert all(scenarios)
    assert len(scenarios) == len(set(scenarios))


# --- each intent reaches its own service and the model --------------------------


@pytest.mark.parametrize(
    "question, expected",
    [
        (f"Які місця є в цій ділянці {CELL}?", Intent.POI),
        (f"Поясни оцінку ділянки {CELL}", Intent.HEX_SCORE),
        (f"Який варіант обрати: {CELL} чи {OTHER_CELL}?", Intent.COMPARE_HEXAGONS),
        ("Розкажи про проєкт", Intent.PROJECT_INFO),
        (f"Дай повний огляд {CELL}", Intent.HEX_OVERVIEW),
        (f"Яка зручність транспорту в {CELL}", Intent.MOBILITY_ROUTES),
        (f"Встанови вагу освіти 0.5 для {CELL}", Intent.WEIGHTS_SIMULATION),
        ("Покажи 5 найкращих гексів", Intent.TOP_HEXAGONS),
        (f"Які номери маршрутів поруч із {CELL}", Intent.TRANSIT_LINES),
        (f"Як виглядають сусідні ділянки біля {CELL}", Intent.NEIGHBORHOOD_CONTEXT),
        (f"Чи бракує інфраструктури в {CELL}", Intent.INFRASTRUCTURE_GAPS),
    ],
)
def test_question_is_routed_to_the_matching_service(pipeline, question, expected):
    answer = pipeline.reply(question)

    if expected is Intent.TOP_HEXAGONS:
        assert f"[Показати ділянку в Околі](/?hex={CELL}#map)" in answer
        assert "72/100" in answer
    elif expected is Intent.PROJECT_INFO:
        assert answer == f"AI:{expected.value}"
    elif expected is Intent.WEIGHTS_SIMULATION:
        assert "Освіта — 1 → 0,5" in answer
        assert "/?hex=" not in answer
        pipeline.fetch_hexagon.assert_awaited_once_with(pipeline.db, CELL)
    elif expected is Intent.COMPARE_HEXAGONS:
        assert answer.startswith(f"AI:{expected.value}\n\n")
        assert "На мапі Околу" in answer
        assert f"/?hex={CELL}#map" in answer
        assert f"/?hex={OTHER_CELL}#map" in answer
    elif expected is Intent.NEIGHBORHOOD_CONTEXT:
        assert f"/?hex={CELL}#map" in answer
    else:
        assert answer == f"AI:{expected.value}"
    helper_intent = Intent.HEX_SCORE if expected is Intent.COMPARE_HEXAGONS else expected
    lookup_count = 2 if expected is Intent.COMPARE_HEXAGONS else 1
    for intent, service in pipeline.services.items():
        if intent == "knowledge":
            skips_knowledge = {Intent.PROJECT_INFO, Intent.TOP_HEXAGONS, Intent.WEIGHTS_SIMULATION}
            assert service.await_count == (0 if expected in skips_knowledge else 1)
            continue
        assert service.await_count == (lookup_count if intent is helper_intent else 0), intent
    # The model gets the facts from that service, never anything the user typed.
    direct = {Intent.TOP_HEXAGONS, Intent.WEIGHTS_SIMULATION}
    expected_context = CONTEXTS.get(expected, {})
    if expected is not Intent.PROJECT_INFO:
        expected_context = {**expected_context, "knowledge_fragments": []}
    assert pipeline.groq_calls() == ([] if expected in direct else [(expected, expected_context)])


def test_weight_simulation_compares_against_applied_weights(pipeline):
    weights = {**ai_assistant.HexagonWeights().model_dump(), "mobility": 0, "study": 2}
    answer = asyncio.run(pipeline.service.reply(
        f"Встанови вагу освіти 0,5, а спорту 0 для {CELL}", [], user_weights=weights,
    ))

    assert "**75/100 → 80/100**" in answer
    assert "**+5**" in answer
    assert "Освіта — 2 → 0,5" in answer
    assert "Спорт — 1 → 0 (виключено з розрахунку)" in answer
    assert weights["study"] == 2 and weights["sport"] == 1
    pipeline.fetch_hexagon.assert_awaited_once_with(pipeline.db, CELL)
    assert pipeline.groq_calls() == []


def test_h3_scoped_services_receive_the_database_session_and_cell(pipeline):
    pipeline.reply(f"Які місця поруч {CELL}?")
    pipeline.reply(f"Поясни оцінку {CELL}")
    pipeline.services[Intent.POI].assert_awaited_once_with(pipeline.db, CELL)
    pipeline.services[Intent.HEX_SCORE].assert_awaited_once_with(pipeline.db, CELL)
    assert pipeline.services["knowledge"].await_count == 2


def test_pharmacy_hours_and_schools_do_not_list_unrequested_places(pipeline):
    pipeline.services[Intent.POI].side_effect = None
    pipeline.services[Intent.POI].return_value = {
        "h3_id": CELL,
        "objects": [
            {"type": "cafe", "name": "Зайве кафе", "distance_m": 50},
            {"type": "pharmacy", "name": "Подорожник", "distance_m": 235},
            {"type": "pharmacy", "name": "Інша аптека", "distance_m": 279},
            {"type": "school", "name": "Ліцей №17", "distance_m": 524},
        ],
    }
    question = "О котрій зачиняється найближча аптека? А ще покажи школи поруч"
    answer = pipeline.reply(
        f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 88/100. Категорії: Освіта: 92/100.\n\n{question}"
    )

    assert "Подорожник" in answer and "У базі немає годин роботи аптек" in answer
    assert "Ліцей №17 — 524 м" in answer
    assert "Зайве кафе" not in answer and "Інша аптека" not in answer
    assert pipeline.groq_calls() == []


def test_project_question_needs_no_h3_context(pipeline):
    assert pipeline.reply("Розкажи про проєкт") == "AI:project_info"
    pipeline.services[Intent.PROJECT_INFO].assert_awaited_once_with(
        pipeline.knowledge_db, tuple(one_hot(INTENT_AXIS[Intent.PROJECT_INFO])),
    )


def test_h3_context_can_come_from_an_earlier_question(pipeline):
    history = [{"requestId": "r1", "question": f"Оцінка {CELL}", "answer": "..."}]
    assert pipeline.reply("Які місця поруч?", history) == "AI:poi"
    pipeline.services[Intent.POI].assert_awaited_once_with(pipeline.db, CELL)


# --- several questions in one message --------------------------------------------


def test_combined_question_returns_one_answer_per_part_in_order(pipeline):
    answer = pipeline.reply(f"Поясни оцінку {CELL}. Які місця поруч?")

    assert answer == "AI:hex_score\n\nAI:poi"
    assert [intent for intent, _ in pipeline.groq_calls()] == [Intent.HEX_SCORE, Intent.POI]


def test_short_score_omits_map_link_unless_requested(pipeline):
    header = f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 88/100. Категорії: Освіта: 92/100.\n\n"
    assert pipeline.reply(header + "Який бал освіти в цьому гексі? А ще хто виграв футбольний чемпіонат?") == "AI:hex_score"
    assert f"/?hex={CELL}#map" in pipeline.reply(header + "Який бал освіти в цьому гексі та яка його адреса?")


def test_embedding_failure_for_merged_questions_keeps_both_answers(pipeline, monkeypatch):
    embed = AsyncMock(side_effect=ai_assistant.EmbeddingAPIError("offline"))
    monkeypatch.setattr(ai_assistant, "create_embedder", lambda: embed)

    answer = pipeline.reply(f"Поясни оцінку {CELL}. Яка оцінка? Які місця поруч?")

    assert answer == "AI:hex_score\n\nAI:poi"
    # Only the merged question needs a fresh vector. POI reuses its classifier vector.
    assert embed.await_count == 1
    pipeline.services["knowledge"].assert_awaited_once_with(
        pipeline.knowledge_db, tuple(one_hot(INTENT_AXIS[Intent.POI])),
    )


def test_project_knowledge_failure_keeps_other_answer(pipeline):
    from sqlalchemy.exc import SQLAlchemyError

    pipeline.services[Intent.PROJECT_INFO].side_effect = SQLAlchemyError("knowledge unavailable")

    answer = pipeline.reply(f"Поясни оцінку {CELL}. Розкажи про проєкт.")

    assert answer == f"AI:hex_score\n\n{ai_assistant.PROJECT_KNOWLEDGE_UNAVAILABLE}"


def test_unrelated_part_of_a_combined_question_is_ignored(pipeline):
    answer = pipeline.reply("Розкажи про проєкт. Дай рецепт борщу")

    assert answer == "AI:project_info"
    assert len(pipeline.groq_calls()) == 1


# --- unsupported and incomplete questions ------------------------------------------


@pytest.mark.parametrize("question", ["Дай рецепт борщу", "Яка завтра погода?", "2 + 2"])
def test_unsupported_question_gets_a_polite_answer_without_database_or_model(pipeline, question):
    answer = pipeline.reply(question)

    assert "OKIL" in answer
    assert not pipeline.session_opened
    pipeline.groq.answer.assert_not_awaited()
    assert all(service.await_count == 0 for service in pipeline.services.values())


@pytest.mark.parametrize("question", ["Які місця поруч?", "Поясни оцінку цієї ділянки"])
def test_h3_scoped_question_without_a_cell_asks_for_one_before_any_lookup(pipeline, question):
    with pytest.raises(ChatReplyError) as error:
        pipeline.reply(question)

    assert error.value.code == "context_required"
    assert not pipeline.session_opened
    pipeline.groq.answer.assert_not_awaited()


# --- answer_intent contract ---------------------------------------------------------


@pytest.mark.parametrize("intent", [
    Intent.POI, Intent.HEX_SCORE, Intent.HEX_OVERVIEW, Intent.MOBILITY_ROUTES,
    Intent.WEIGHTS_SIMULATION, Intent.TRANSIT_LINES, Intent.NEIGHBORHOOD_CONTEXT, Intent.INFRASTRUCTURE_GAPS,
])
def test_answer_intent_requires_an_h3_id_for_h3_scoped_intents(pipeline, intent):
    with pytest.raises(ValueError, match="H3 ID"):
        asyncio.run(answer_intent(pipeline.db, pipeline.groq, "Питання", intent, None))
    pipeline.groq.answer.assert_not_awaited()


def test_answer_intent_rejects_an_unsupported_intent(pipeline):
    with pytest.raises(ValueError, match="Unsupported intent"):
        asyncio.run(answer_intent(pipeline.db, pipeline.groq, "Питання", "not-an-intent", CELL))
    pipeline.groq.answer.assert_not_awaited()


def test_failure_of_the_model_is_not_hidden_as_an_answer(pipeline):
    pipeline.groq.answer.side_effect = RuntimeError("Groq returned HTTP 503")
    with pytest.raises(RuntimeError):
        pipeline.reply("Розкажи про проєкт")


@pytest.mark.parametrize("question", [
    "Як обрати ділянку для життя?", "Що означають оцінки категорій?",
    "How do I choose an area to live in?", "What do the category scores mean?",
])
@pytest.mark.parametrize("lookup_fails", [False, True])
def test_starter_uses_model_without_selected_area(pipeline, question, lookup_fails):
    if lookup_fails:
        pipeline.services[Intent.PROJECT_INFO].side_effect = TimeoutError()
    assert pipeline.reply(question) == "AI:project_info"
    pipeline.groq.answer.assert_awaited_once()
    prompt, intent, context = pipeline.groq.answer.await_args.args
    assert (prompt, intent) == (question, Intent.PROJECT_INFO)
    assert context["knowledge_fragments"]
