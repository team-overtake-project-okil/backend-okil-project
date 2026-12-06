import asyncio
import sys
from contextlib import asynccontextmanager
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import h3
import pytest
from sqlalchemy.exc import InterfaceError

from app import chat_service
from app.intent_classifier import Intent as AssistantIntent
from app.chat_service import ChatAIService, ChatReplyError, hex_context

CELL = h3.latlng_to_cell(49.84, 24.03, 9)
OTHER_CELL = h3.latlng_to_cell(49.82, 23.99, 9)


class Intent(str, Enum):
    PROJECT = "project_info"
    POI = "poi"
    SCORE = "hex_score"


def part(text, intent):
    return SimpleNamespace(text=text, match=SimpleNamespace(intent=intent))


def turn(question, answer="AI answer", **metadata):
    return {"requestId": "previous", "question": question, "answer": answer, **metadata}


def backend(parts, answer="Відповідь AI"):
    classifier = SimpleNamespace(parse_query=AsyncMock(return_value=SimpleNamespace(relevant_parts=parts, unrelated_parts=[])))
    answer_intent = AsyncMock(return_value=answer)
    db = Mock(execute=AsyncMock())

    @asynccontextmanager
    async def session():
        yield db

    service = ChatAIService(classifier, object(), answer_intent, session)
    return service, answer_intent, db


def test_current_context_overrides_history_and_case_is_normalized():
    assert hex_context(f"Оцінка {CELL.upper()}", [turn(OTHER_CELL)]) == CELL


def test_single_cell_followup_uses_recorded_target_after_a_two_h3_comparison():
    previous = turn(f"Порівняй гекси {CELL} та {OTHER_CELL}", activeHexId=CELL)
    assert hex_context("А які тут аптеки?", [previous]) == CELL


def test_last_user_question_provides_context_not_assistant_answer():
    assert hex_context("А які місця?", [turn(CELL), turn("Дякую", OTHER_CELL)]) == CELL
    assert hex_context("Які місця?", [turn("Що таке OKIL?", CELL)]) is None


@pytest.mark.parametrize("text", ["000000000000000", h3.latlng_to_cell(49.84, 24.03, 8), f"{CELL} і {OTHER_CELL}"])
def test_invalid_or_ambiguous_current_context_never_reuses_old_cell(text):
    with pytest.raises(ChatReplyError) as error:
        hex_context(text, [turn(CELL)])
    assert error.value.code == "invalid_context"


def test_existing_history_can_resolve_a_hex_name_without_saved_alias_fields():
    service, answer, db = backend([])
    history = [turn(f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 93/100. Категорії: Освіта: 90/100.\n\n"
                    "дай коротку довідку по цьому гексі назви його міхновських"), turn(f"Ділянка {OTHER_CELL}")]
    question = "розкажи що по здоров’ї в Міхновських?"

    asyncio.run(service.reply(question, history))

    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.HEX_SCORE, CELL, history=history)
    service.classifier.parse_query.assert_not_awaited()


def test_unknown_hex_name_in_comparison_asks_for_context():
    service, answer, _ = backend([])
    question = f"Порівняй цей гекс {CELL} та гекс міхновських."
    result = asyncio.run(service.reply(question, []))
    assert "два різні гекси" in result
    answer.assert_not_awaited()


@pytest.mark.parametrize("question", [
    "Порівняй Альфа і Бета",
    "Де вища оцінка за освітою — в Альфі чи Беті?",
    "Де вища оцінка за освітою Альфа чи Бета?",
])
def test_comparison_uses_both_named_cells_even_if_a_third_is_attached(question):
    service, answer, db = backend([])
    history = [
        turn(f"{CELL} назви цей гекс Альфа", hexAlias="Альфа", hexAliasId=CELL),
        turn(f"{OTHER_CELL} назви цей гекс Бета", hexAlias="Бета", hexAliasId=OTHER_CELL),
    ]
    third_cell = h3.latlng_to_cell(49.83, 24.0, 9)
    text = f"Ділянка Львова (H3: {third_cell}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n{question}"

    asyncio.run(service.reply(text, history, user_weights={"health": 5}, mobility={"transportation": "car"}))

    answer.assert_awaited_once_with(
        db, service.client, question, AssistantIntent.COMPARE_HEXAGONS, CELL, history=history,
        comparison_h3_id=OTHER_CELL, comparison_names={CELL: "Альфа", OTHER_CELL: "Бета"},
        user_weights={"health": 5}, mobility={"transportation": "car"},
    )


def test_unknown_named_alternative_does_not_use_an_unrelated_selected_cell():
    service, answer, _ = backend([])
    history = [turn(f"{CELL} назви цей гекс Альфа", hexAlias="Альфа", hexAliasId=CELL)]
    text = (f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n"
            "Де вища оцінка за освітою Альфа чи Бета?")

    assert asyncio.run(service.reply(text, history)) == chat_service.NEED_COMPARISON_CELLS
    answer.assert_not_awaited()


def test_current_and_named_comparison_keeps_selected_cell_neighborhood_separate():
    compare = "Порівняй цей гекс із Міхновських"
    neighbors = "Окремо розкажи, які оцінки в сусідніх гексів навколо цього"
    service, answer, db = backend([part(compare, Intent.SCORE), part(neighbors, Intent.SCORE)])
    history = [turn(f"{CELL} цей гекс назви Міхновських")]
    text = (f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n"
            f"{compare}. {neighbors}")

    asyncio.run(service.reply(text, history))

    compare_call, neighbors_call = answer.await_args_list
    assert compare_call.args == (db, service.client, compare, AssistantIntent.COMPARE_HEXAGONS, OTHER_CELL)
    assert compare_call.kwargs == {"history": history, "comparison_h3_id": CELL, "comparison_names": {CELL: "Міхновських"}}
    assert neighbors_call.args == (db, service.client, neighbors, AssistantIntent.NEIGHBORHOOD_CONTEXT, OTHER_CELL)
    assert neighbors_call.kwargs == {"history": history}


@pytest.mark.parametrize("with_map_selection", [True, False])
def test_implicit_comparison_uses_two_distinct_cells(with_map_selection):
    service, answer, db = backend([])
    question = "Наскільки оцінка цієї ділянки більша, ніж у попередньої?"
    history = [turn(f"Дай оцінку гекса {OTHER_CELL}", activeHexId=OTHER_CELL)]
    if with_map_selection:
        text = f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n{question}"
    else:
        history.append(turn(f"Дай оцінку гекса {CELL}", activeHexId=CELL))
        text = question

    asyncio.run(service.reply(text, history))

    answer.assert_awaited_once_with(
        db, service.client, question, AssistantIntent.COMPARE_HEXAGONS, CELL, history=history,
        comparison_h3_id=OTHER_CELL,
    )
    service.classifier.parse_query.assert_not_awaited()


def test_implicit_comparison_asks_for_a_missing_previous_cell():
    service, answer, _ = backend([])
    text = f"Наскільки оцінка гекса {CELL} більша за попередню?"
    history = [turn(f"Дай оцінку гекса {CELL}", activeHexId=CELL)]

    assert asyncio.run(service.reply(text, history)) == chat_service.NEED_COMPARISON_CELLS
    answer.assert_not_awaited()


def test_default_worst_rank_reaches_the_answer_handler():
    service, answer, db = backend([])

    asyncio.run(service.reply("Назви ділянки з найгіршим загальним балом на карті", []))

    answer.assert_awaited_once_with(
        db, service.client, "Покажи 5 найгірших гексів", AssistantIntent.TOP_HEXAGONS, None,
    )
    service.classifier.parse_query.assert_not_awaited()


def test_duplicate_comparison_ids_do_not_pick_an_unrelated_map_selection():
    service, answer, _ = backend([])
    text = (f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n"
            f"Порівняй гекси {CELL} та {CELL}")

    assert asyncio.run(service.reply(text, [])) == chat_service.NEED_COMPARISON_CELLS
    answer.assert_not_awaited()


def test_comparison_accepts_two_explicit_h3_ids():
    service, answer, db = backend([])
    question = f"Порівняй гекси {CELL} та {OTHER_CELL}"
    asyncio.run(service.reply(question, []))
    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.COMPARE_HEXAGONS, CELL,
                                  comparison_h3_id=OTHER_CELL)


def test_comparison_selected_by_embeddings_resolves_both_operands():
    question = f"Який варіант обрати: {CELL} чи {OTHER_CELL}?"
    service, answer, db = backend([part(question, AssistantIntent.COMPARE_HEXAGONS)])
    state = {}

    asyncio.run(service.reply(question, [], state=state))

    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.COMPARE_HEXAGONS, CELL,
                                  comparison_h3_id=OTHER_CELL)
    assert state["activeIntent"] == "compare_hexagons"


@pytest.mark.parametrize(("question", "expected"), [
    ("Покажи топ 10 гексів з пріоритетом на освіту", AssistantIntent.TOP_HEXAGONS),
    ("Покажи два гекси з найвищим балом", AssistantIntent.TOP_HEXAGONS),
    ("Дай повний огляд гекса", AssistantIntent.HEX_OVERVIEW),
    ("Чи кращий цей гекс за сусідні за індексом комфорту?", AssistantIntent.NEIGHBORHOOD_CONTEXT),
])
def test_comparison_classification_preserves_distinct_ranking_and_neighbor_requests(question, expected):
    service, _, _ = backend([])
    parsed = SimpleNamespace(relevant_parts=[part(question, AssistantIntent.COMPARE_HEXAGONS)], unrelated_parts=[])
    assert service._resolved_parts(parsed) == [(question, expected)]


def test_comparison_and_project_question_are_answered_in_order():
    comparison = "Порівняй Альфа і Бета"
    project = "Що таке OKIL"
    service, answer, _ = backend([part(comparison, AssistantIntent.HEX_SCORE), part(project, AssistantIntent.PROJECT_INFO)])
    answer.side_effect = ["Порівняння двох гексів", "Про проєкт"]
    history = [
        turn(f"{CELL} назви цей гекс Альфа", hexAlias="Альфа", hexAliasId=CELL),
        turn(f"{OTHER_CELL} назви цей гекс Бета", hexAlias="Бета", hexAliasId=OTHER_CELL),
    ]
    response = asyncio.run(service.reply(f"{comparison}. {project}?", history))

    assert response == "Порівняння двох гексів\n\nПро проєкт"
    first, second = answer.await_args_list
    assert first.args[3:5] == (AssistantIntent.COMPARE_HEXAGONS, CELL)
    assert first.kwargs["comparison_h3_id"] == OTHER_CELL
    assert second.args[3:5] == (AssistantIntent.PROJECT_INFO, None)


@pytest.mark.parametrize(("question", "expected"), [
    ("Яким автобусом мені доїхати звідси до вокзалу?", "транспортний навігатор"),
    ("До котрої працює найближча аптека?", "немає даних про години роботи"),
])
@pytest.mark.parametrize("history", [[], [turn(f"Ділянка {CELL}")]])
def test_unavailable_route_and_poi_details_are_explained_before_h3_lookup(question, expected, history):
    service, answer, _ = backend([])
    response = asyncio.run(service.reply(question, history))
    assert expected in response
    service.classifier.parse_query.assert_not_awaited()
    answer.assert_not_awaited()


def test_unavailable_poi_details_do_not_drop_another_question():
    opening = "До котрої працює найближча аптека"
    project = "Що таке OKIL"
    service, answer, _ = backend([part(opening, AssistantIntent.POI), part(project, AssistantIntent.PROJECT_INFO)])
    answer.return_value = "Про проєкт"
    response = asyncio.run(service.reply(f"{opening}? {project}?", []))
    assert "немає даних про години роботи" in response
    assert response.endswith("\n\nПро проєкт")
    assert answer.await_args.args[3] == AssistantIntent.PROJECT_INFO


def test_comparison_of_a_cell_and_its_neighbors_keeps_the_neighborhood_intent():
    question = f"Порівняй гекс {CELL} із сусідніми"
    service, answer, db = backend([])

    asyncio.run(service.reply(question, []))

    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.NEIGHBORHOOD_CONTEXT, CELL)


def test_qualified_hex_alias_does_not_match_a_poi_with_the_same_name():
    question = "Чи є заклад Альфа біля цього гекса?"
    service, answer, db = backend([part(question, Intent.POI)])
    history = [turn(f"{CELL} назви цей гекс Альфа", hexAlias="Альфа", hexAliasId=CELL)]
    text = f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\n{question}"
    asyncio.run(service.reply(text, history))
    answer.assert_awaited_once_with(db, service.client, question, Intent.POI, OTHER_CELL, history=history)


def test_confirmation_keeps_the_h3_attached_to_the_offer():
    service, answer, db = backend([])
    offered = "Які тут аптеки?"
    history = [turn(CELL, nextPrompt=offered, offerQuestion=offered, offerIntent="poi", offerHexId=CELL)]
    text = f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 1/100. Категорії: Спорт: 1/100.\n\nтак"
    asyncio.run(service.reply(text, history))
    answer.assert_awaited_once_with(db, service.client, offered, AssistantIntent.POI, CELL, history=history)


def test_recovered_intent_keeps_its_original_position():
    service, _, _ = backend([])
    service.score_intent = Intent.SCORE
    score = "Поясни оцінку цієї ділянки"
    project = "Що таке OKIL"
    parsed = SimpleNamespace(
        ordered_parts=[part(score, None), part(project, Intent.PROJECT)],
        relevant_parts=[part(project, Intent.PROJECT)], unrelated_parts=[score],
    )
    assert service._resolved_parts(parsed) == [(score, Intent.SCORE), (project, Intent.PROJECT)]


def test_dialogue_filter_cannot_reject_a_valid_map_question():
    question = "Які аптеки поруч?"
    service, answer, _ = backend([part(question, Intent.POI)])

    class Client:
        dialogue_choice = AsyncMock(return_value="unrelated")

    service.client = Client()
    assert asyncio.run(service.reply(question, [turn(CELL)])) == "Відповідь AI"
    answer.assert_awaited_once()


@pytest.mark.parametrize(("status", "provider_code", "expected"), [
    (429, None, "ai_rate_limited"), (413, None, "ai_context_too_large"),
    (400, "context_length_exceeded", "ai_context_too_large"), (None, "output_limit", "ai_output_limit"),
])
def test_reply_exposes_safe_groq_limit_errors(monkeypatch, status, provider_code, expected):
    from app.ai_assistant import GroqReplyError

    service = SimpleNamespace(reply=AsyncMock(side_effect=GroqReplyError("internal", status=status, code=provider_code)))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(chat_service.generate_reply("Які місця поруч?", []))
    assert error.value.code == expected
    assert "internal" not in str(error.value)


def test_project_question_uses_the_upstream_api_and_db_session():
    service, answer, db = backend([part("Що таке OKIL?", Intent.PROJECT)])
    assert asyncio.run(service.reply("Що таке OKIL?", [])) == "Відповідь AI"
    answer.assert_awaited_once_with(db, service.client, "Що таке OKIL?", Intent.PROJECT, None)


def test_map_header_is_context_not_extra_questions_and_scores_come_from_db():
    question = "Чому така оцінка?"
    service, answer, db = backend([part(question, Intent.SCORE)])
    message = f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 999/100. Категорії: Здоров'я: 999/100; Освіта: 1/100.\n\n{question}"
    assert asyncio.run(service.reply(message, [])) == "Відповідь AI"
    service.classifier.parse_query.assert_awaited_once_with(question)
    answer.assert_awaited_once_with(db, service.client, question, Intent.SCORE, CELL)


def test_plain_multiline_question_is_not_stripped_as_ui_context():
    service, _, _ = backend([part("OKIL", Intent.PROJECT)])
    question = "Що таке OKIL?\n\nПоясни коротко."
    asyncio.run(service.reply(question, []))
    service.classifier.parse_query.assert_awaited_once_with(question)


@pytest.mark.parametrize("question", ["Що таке проєкт OKIL?", "Що таке OKIL?", "Для чого потрібен Окіл?", "Як працює Окіл?"])
def test_explicit_project_faq_does_not_require_hex_context(question):
    service, answer, db = backend([part(question.rstrip("?"), Intent.POI)])
    service.project_intent = Intent.PROJECT
    asyncio.run(service.reply(question, []))
    answer.assert_awaited_once_with(db, service.client, question.rstrip("?"), Intent.PROJECT, None)


@pytest.mark.parametrize("question", [
    "розкажи як рахується мобільність?",
    "Від чого залежить оцінка мобільності?",
    "Що впливає на бал мобільності в Околі?",
    "Поясни, як розраховується бал мобільності в OKIL?",
    "Як Окіл розраховує мобільність?",
    "За якою формулою обчислюється оцінка мобільності?",
    "Поясни формулу оцінки мобільності.",
])
@pytest.mark.parametrize("attached", [False, True])
def test_general_mobility_method_uses_project_knowledge_without_a_cell(question, attached):
    service, answer, db = backend([part(question, AssistantIntent.MOBILITY_ROUTES)])
    service.project_intent = Intent.PROJECT
    text = (f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 72/100. Категорії: Мобільність: 81/100.\n\n"
            f"{question}") if attached else question
    state = {}
    assert asyncio.run(service.reply(text, [], state=state)) == "Відповідь AI"
    answer.assert_awaited_once_with(db, service.client, question, Intent.PROJECT, None)
    assert state["activeIntent"] == "project_info"
    assert "activeHexId" not in state


@pytest.mark.parametrize("question", [
    "Як рахується мобільність цієї ділянки?",
    "Від чого залежить оцінка мобільності цього гекса?",
    "Як TravelTime оцінює мобільність цього гекса?",
    "Чому в цієї ділянки така оцінка мобільності?",
])
def test_questions_about_a_specific_cells_mobility_still_use_that_cell(question):
    service, answer, db = backend([part(question, AssistantIntent.MOBILITY_ROUTES)])
    service.project_intent = Intent.PROJECT
    text = f"Ділянка Львова (H3: {CELL}). Оцінка комфорту: 72/100. Категорії: Мобільність: 81/100.\n\n{question}"
    assert asyncio.run(service.reply(text, [])) == "Відповідь AI"
    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.MOBILITY_ROUTES, CELL)


def test_project_faq_rule_does_not_override_other_questions_or_forward_unrelated_text():
    service, answer, db = backend([part("Які місця в OKIL?", Intent.POI)])
    service.project_intent = Intent.PROJECT
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(service.reply("Які місця в OKIL?", []))
    assert error.value.code == "context_required"
    answer.assert_not_awaited()


def test_low_similarity_explicit_project_faq_is_still_supported():
    service, answer, db = backend([])
    service.project_intent = Intent.PROJECT
    service.classifier.parse_query.return_value.unrelated_parts = ["Що таке OKIL", "дай рецепт"]
    asyncio.run(service.reply("Що таке OKIL? Дай рецепт", []))
    answer.assert_awaited_once_with(db, service.client, "Що таке OKIL", Intent.PROJECT, None)


@pytest.mark.parametrize("question", ["Поясни коротко оцінку цієї ділянки", "Чому така оцінка", "Яка оцінка цього гекса"])
@pytest.mark.parametrize("classified_intent", [Intent.POI, AssistantIntent.HEX_OVERVIEW])
def test_explicit_hex_score_question_uses_score_context(question, classified_intent):
    service, answer, db = backend([part(question, classified_intent)])
    service.score_intent = Intent.SCORE
    history = [turn(CELL)]
    asyncio.run(service.reply(question, history))
    answer.assert_awaited_once_with(db, service.client, question, Intent.SCORE, CELL, history=history)


@pytest.mark.parametrize("question", [
    "Поясни оцінку цієї ділянки разом зі списком місць поруч",
    "Чому тут такий бал за освіту і які школи є поруч",
])
def test_mixed_overview_keeps_scores_and_places(question):
    service, answer, db = backend([part(question, AssistantIntent.HEX_OVERVIEW)])
    service.score_intent = Intent.SCORE

    asyncio.run(service.reply(f"{question} {CELL}", []))

    answer.assert_awaited_once_with(db, service.client, question, AssistantIntent.HEX_OVERVIEW, CELL)


def test_explicit_score_rule_does_not_override_a_place_search():
    service, answer, db = backend([part("Назви клініку з оцінкою", Intent.POI)])
    service.score_intent = Intent.SCORE
    history = [turn(CELL)]
    asyncio.run(service.reply("Назви клініку з оцінкою", history))
    answer.assert_awaited_once_with(db, service.client, "Назви клініку з оцінкою", Intent.POI, CELL, history=history)


def test_only_relevant_parts_are_forwarded_with_supported_h3_context():
    parts = [part("Поясни оцінку", Intent.SCORE), part("Покажи місця", Intent.POI)]
    service, answer, db = backend(parts)
    answer.side_effect = ["Оцінка AI", "Місця AI"]
    result = asyncio.run(service.reply(f"Поясни оцінку {CELL} та покажи місця, а ще рецепт", []))
    assert result == "Оцінка AI\n\nМісця AI"
    assert [call.args for call in answer.await_args_list] == [
        (db, service.client, "Поясни оцінку", Intent.SCORE, CELL),
        (db, service.client, "Покажи місця", Intent.POI, CELL),
    ]


def test_missing_hex_returns_actionable_error_before_database_or_model():
    service, answer, _ = backend([part("Які тут місця?", Intent.POI)])
    service.session_factory = Mock(side_effect=AssertionError("No DB without context"))
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(service.reply("Які тут місця?", []))
    assert error.value.code == "context_required"
    answer.assert_not_awaited()


def test_unrelated_question_does_not_query_database_or_generate_content():
    service, answer, _ = backend([])
    service.session_factory = Mock(side_effect=AssertionError("No DB for unrelated requests"))
    assert "OKIL" in asyncio.run(service.reply("Рецепт пирога", []))
    answer.assert_not_awaited()


@pytest.mark.parametrize("text", [None, "", "  ", {"text": "unexpected"}])
def test_empty_or_malformed_answer_is_not_returned_as_success(text):
    service, _, _ = backend([part("OKIL", Intent.PROJECT)], text)
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(service.reply("OKIL", []))
    assert error.value.code == "ai_failed"


def test_provider_errors_are_sanitized(monkeypatch):
    service, answer, _ = backend([part("OKIL", Intent.PROJECT)])
    answer.side_effect = RuntimeError("Bearer SECRET; SQL connection password; raw provider body")
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(chat_service.generate_reply("OKIL", []))
    assert error.value.code == "ai_failed"
    assert "SECRET" not in str(error.value)
    assert "password" not in str(error.value)


def test_cancellation_propagates_to_provider(monkeypatch):
    cancelled = False

    class PendingService:
        async def reply(self, text, history):
            nonlocal cancelled
            try:
                await asyncio.Event().wait()
            finally:
                cancelled = True

    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=PendingService()))

    async def scenario():
        task = asyncio.create_task(chat_service.generate_reply("OKIL", []))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert cancelled


def test_service_initializes_once_for_concurrent_requests(monkeypatch):
    service = object()

    async def scenario():
        monkeypatch.setattr(chat_service, "_service", None)
        monkeypatch.setattr(chat_service, "_service_lock", asyncio.Lock())
        create = AsyncMock(return_value=service)
        monkeypatch.setattr(chat_service, "_create_service", create)
        assert await asyncio.gather(chat_service._get_service(), chat_service._get_service()) == [service, service]
        create.assert_awaited_once()

    asyncio.run(scenario())


def test_failed_initialization_can_be_retried(monkeypatch):
    service = object()

    async def scenario():
        monkeypatch.setattr(chat_service, "_service", None)
        monkeypatch.setattr(chat_service, "_service_lock", asyncio.Lock())
        monkeypatch.setattr(chat_service, "_create_service", AsyncMock(side_effect=[
            ChatReplyError("ai_unavailable", "AI unavailable"), service,
        ]))
        with pytest.raises(ChatReplyError):
            await chat_service._get_service()
        assert await chat_service._get_service() is service

    asyncio.run(scenario())


def test_missing_ai_dependency_returns_readable_unavailable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "app.ai_assistant", None)
    with pytest.raises(ChatReplyError) as error:
        asyncio.run(chat_service._create_service())
    assert error.value.code == "ai_unavailable"
    assert "Traceback" not in str(error.value)


def test_preload_initializes_the_same_cached_service(monkeypatch):
    get_service = AsyncMock(return_value=object())
    monkeypatch.setattr(chat_service, "_get_service", get_service)
    asyncio.run(chat_service.preload_ai())
    get_service.assert_awaited_once()


def test_preload_failure_keeps_non_chat_endpoints_available(monkeypatch):
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(side_effect=
        ChatReplyError("ai_unavailable", "AI unavailable")))
    asyncio.run(chat_service.preload_ai())


@pytest.mark.parametrize("failure_stage", ["enter", "probe"])
def test_dead_connection_reconnects_before_ai_call(failure_stage):
    service, answer, good_db = backend([part("OKIL", Intent.PROJECT)])
    attempts = []
    closed = InterfaceError("SELECT 1", {}, Exception("connection is closed"), connection_invalidated=True)
    bad_db = Mock(execute=AsyncMock(side_effect=closed))

    @asynccontextmanager
    async def sessions():
        attempts.append(len(attempts))
        if len(attempts) == 1:
            if failure_stage == "enter":
                raise closed
            yield bad_db
        else:
            yield good_db

    service.session_factory = sessions
    assert asyncio.run(service.reply("OKIL", [])) == "Відповідь AI"
    assert len(attempts) == 2
    answer.assert_awaited_once_with(good_db, service.client, "OKIL", Intent.PROJECT, None)


def test_database_probe_failure_is_bounded_and_does_not_call_ai():
    service, answer, db = backend([part("OKIL", Intent.PROJECT)])
    db.execute.side_effect = InterfaceError("SELECT 1", {}, Exception("closed"), connection_invalidated=True)
    with pytest.raises(InterfaceError):
        asyncio.run(service.reply("OKIL", []))
    assert db.execute.await_count == 2
    answer.assert_not_awaited()


def test_database_statement_errors_are_not_retried():
    service, answer, db = backend([part("OKIL", Intent.PROJECT)])
    db.execute.side_effect = InterfaceError("SELECT 1", {}, Exception("other error"), connection_invalidated=False)
    with pytest.raises(InterfaceError):
        asyncio.run(service.reply("OKIL", []))
    db.execute.assert_awaited_once()
    answer.assert_not_awaited()


def test_failure_after_generation_started_does_not_retry_provider():
    service, answer, db = backend([part("OKIL", Intent.PROJECT)])
    answer.side_effect = InterfaceError("provider-side work", {}, Exception("closed"), connection_invalidated=True)
    with pytest.raises(InterfaceError):
        asyncio.run(service.reply("OKIL", []))
    db.execute.assert_awaited_once()
    answer.assert_awaited_once()


@pytest.fixture
def next_prompt_client(monkeypatch):
    client = SimpleNamespace(next_prompt=AsyncMock(return_value="Які місця є в цій ділянці?"))
    service, _, _ = backend([part("Які місця є в цій ділянці?", Intent.POI)])
    service.client = client
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    return client


def test_next_prompt_uses_current_answer_and_explicit_context(next_prompt_client):
    history = [turn(f"Поясни оцінку {CELL}")]
    history[0]["nextPrompt"] = "Як працює OKIL?"
    question = "Чому така оцінка?"
    text = f"Ділянка Львова (H3: {OTHER_CELL}). Оцінка комфорту: 999/100. Категорії: Освіта: 999/100.\n\n{question}"
    assert asyncio.run(chat_service.generate_next_prompt(text, "Оцінка 79", history)) == "Які місця є в цій ділянці?"
    next_prompt_client.next_prompt.assert_awaited_once_with(
        question, "Оцінка 79", OTHER_CELL, [history[0]["question"]], ["Як працює OKIL?"],
    )


def test_next_prompt_can_use_previous_user_hex_but_never_model_hex(next_prompt_client):
    asyncio.run(chat_service.generate_next_prompt("Чому?", "Оцінка 79", [turn(CELL)]))
    assert next_prompt_client.next_prompt.await_args.args[2] == CELL
    asyncio.run(chat_service.generate_next_prompt("Що таке OKIL?", CELL, []))
    assert next_prompt_client.next_prompt.await_args.args[2] is None


@pytest.mark.parametrize("suggestion", [
    None, "", "  ", {"text": "Питання?"}, "а" * 241,
    "Перше питання?\nДруге питання?", "<b>Питання?</b>", "**Питання?**",
    "[Питання](https://example.com)", "Дивись https://example.com", "```json```",
    '{"next_prompt": "Питання?"}', "ЩО таке OKIL?!", "Як працює карта?",
    "Які категорії оцінює OKIL?",
])
def test_invalid_or_repeated_next_prompts_are_omitted(next_prompt_client, suggestion):
    next_prompt_client.next_prompt.return_value = suggestion
    previous = turn("Як працює карта?")
    previous["nextPrompt"] = "Які категорії оцінює OKIL?"
    assert asyncio.run(chat_service.generate_next_prompt("Що таке OKIL?", "Опис", [previous])) is None


def test_unrelated_answer_or_exhausted_deadline_does_not_call_ai(next_prompt_client):
    assert asyncio.run(chat_service.generate_next_prompt("Рецепт", chat_service.UNRELATED_REPLY, [])) is None
    assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", [], timeout_seconds=0)) is None
    next_prompt_client.next_prompt.assert_not_awaited()


def test_next_prompt_failure_is_optional_and_logs_no_provider_details(next_prompt_client, caplog):
    next_prompt_client.next_prompt.side_effect = RuntimeError("Bearer SECRET; raw provider body")
    with caplog.at_level("INFO", logger="app.chat_service"):
        assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", [])) is None
    assert "RuntimeError" in caplog.text
    assert "SECRET" not in caplog.text


def test_next_prompt_timeout_cancels_provider(next_prompt_client):
    cancelled = False

    async def pending(*args):
        nonlocal cancelled
        try:
            await asyncio.Event().wait()
        finally:
            cancelled = True

    next_prompt_client.next_prompt.side_effect = pending
    assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", [], timeout_seconds=0.01)) is None
    assert cancelled


def test_next_prompt_cancellation_is_not_swallowed(next_prompt_client):
    async def scenario():
        started = asyncio.Event()

        async def pending(*args):
            started.set()
            await asyncio.Event().wait()

        next_prompt_client.next_prompt.side_effect = pending
        task = asyncio.create_task(chat_service.generate_next_prompt("OKIL", "Опис", []))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


@pytest.mark.parametrize("question", [
    "Які категорії оцінює OKIL?",
    "Які саме категорії оцінювання доступності показує OKIL?",
    "Які критерії використовуються для оцінки категорії «Здоров’я» у проєкті OKIL?",
    "Поясни категорії оцінювання в Окіл",
])
def test_generated_project_category_question_can_be_answered_without_hex(question, monkeypatch):
    service, answer, db = backend([part(question.rstrip("?"), Intent.SCORE)])
    service.project_intent = Intent.PROJECT
    service.client = SimpleNamespace(next_prompt=AsyncMock(return_value=question))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))

    suggestion = asyncio.run(chat_service.generate_next_prompt("Що таке OKIL?", "Опис проєкту", []))
    assert suggestion == question
    history = [turn("Що таке OKIL?")]
    assert asyncio.run(service.reply(suggestion, history)) == "Відповідь AI"
    answer.assert_awaited_once_with(db, service.client, question.rstrip("?"), Intent.PROJECT, None, history=history)


@pytest.mark.parametrize("question", [
    "Які категорії знижують оцінку цієї ділянки в OKIL?",
    f"Які категорії найслабші в {CELL} у OKIL?",
    "Назви місця категорії Здоров’я в OKIL?",
])
def test_category_faq_correction_does_not_override_cell_or_place_questions(question):
    service, _, _ = backend([])
    service.project_intent = Intent.PROJECT
    assert service._explicit_intent(question) is None


@pytest.mark.parametrize("intent, cell, expected", [
    (Intent.POI, None, None),
    (Intent.SCORE, None, None),
    (AssistantIntent.TRANSIT_LINES, None, None),
    (Intent.POI, CELL, "Які місця є в цій ділянці?"),
])
def test_next_prompt_requiring_missing_context_is_omitted(monkeypatch, intent, cell, expected):
    suggestion = "Які місця є в цій ділянці?"
    service, _, _ = backend([part(suggestion, intent)])
    service.client = SimpleNamespace(next_prompt=AsyncMock(return_value=suggestion))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    history = [turn(cell)] if cell else []
    assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", history)) == expected


def test_unrelated_or_model_invented_hex_suggestion_is_omitted(monkeypatch):
    service, _, _ = backend([])
    service.classifier.parse_query.return_value.unrelated_parts = ["Дай рецепт"]
    service.client = SimpleNamespace(next_prompt=AsyncMock(return_value="Дай рецепт"))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", [])) is None
    service.client.next_prompt.return_value = f"Яка оцінка {OTHER_CELL}?"
    service.classifier.parse_query.reset_mock()
    assert asyncio.run(chat_service.generate_next_prompt("OKIL", "Опис", [turn(CELL)])) is None
    service.classifier.parse_query.assert_not_awaited()


def test_suggestion_classifier_failure_does_not_discard_main_answer(monkeypatch):
    service, _, _ = backend([])
    service.classifier.parse_query.side_effect = RuntimeError("classification failed")
    service.client = SimpleNamespace(next_prompt=AsyncMock(return_value="Які категорії оцінює OKIL?"))
    monkeypatch.setattr(chat_service, "_get_service", AsyncMock(return_value=service))
    assert asyncio.run(chat_service.generate_next_prompt("Що таке OKIL?", "Опис", [])) is None



def test_weight_simulation_is_not_overridden_by_score_faq():
    question = "Поясни оцінку цього гекса лише за освітою"
    intent = AssistantIntent.WEIGHTS_SIMULATION
    service, answer, db = backend([part(question, intent)])
    service.score_intent = Intent.SCORE

    history = [turn(CELL)]
    asyncio.run(service.reply(question, history))

    answer.assert_awaited_once_with(db, service.client, question, intent, CELL, history=history)
