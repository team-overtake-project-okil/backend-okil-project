import asyncio
import logging
import re
from collections.abc import Sequence
from contextlib import AsyncExitStack, asynccontextmanager

import h3
from sqlalchemy import text as sql_text
from sqlalchemy.exc import DBAPIError

from app.chat_sessions import ChatTurn
from app.hex_addresses import get_hex_addresses, hexagon_map_link
from app.chat_dialogue import (
    HEX_CONTENTS_QUESTION, NEED_CELL, NEAREST_PHARMACY_HOURS, Resolution,
    ranking, requested_nearby_types, resolve,
)
from app.intent_classifier import Intent, split_query

# Allow up to a minute for TravelTime and leave time to generate the reply.
REPLY_TIMEOUT_SECONDS = 90
NEXT_PROMPT_TIMEOUT_SECONDS = 3.0
MAX_NEXT_PROMPT_LENGTH = 240
UNRELATED_REPLY = "Я допомагаю з питаннями про OKIL, оцінки ділянок і місця в них. Уточніть запитання."
H3_ID_PATTERN = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{15}(?![0-9a-fA-F])")
HEX_CONTEXT_INTENTS = frozenset({
    "poi", "hex_score", "hex_overview", "mobility_routes",
    "weights_simulation", "transit_lines", "neighborhood_context", "infrastructure_gaps",
})
NEED_COMPARISON_CELLS = "Вкажіть два різні гекси за назвою або H3 ID, або виберіть один на карті й назвіть другий."
logger = logging.getLogger(__name__)
UI_CONTEXT_PREFIX = re.compile(
    r"\AДілянка Львова \(H3: [0-9a-fA-F]{15}\)\. Оцінка комфорту: [^\n]*"
    r"\. Категорії: [^\n]*\.\n\n(?P<question>.+)\Z", re.DOTALL
)
PROJECT_QUESTION = re.compile(
    r"(?:що таке|що це за|як працює|розкажи про|"
    r"для чого (?:потрібен|створений))\s+(?:про[єе]кт\s+)?(?:okil|окіл)[.?!]*",
    re.IGNORECASE,
)
PROJECT_CATEGORIES_QUESTION = re.compile(
    r"\A(?:які(?:\s+саме)?|що за|назви|перелічи|поясни|розкажи про)\s+"
    r"(?:категор\w*|критері\w*)\b[^?!.]*\b(?:okil|окіл)[.?!]*\Z",
    re.IGNORECASE,
)
MOBILITY_METHOD_QUESTION = re.compile(
    r"(?:(?:розкажи|поясни|підкажи|скажи)[,\s]+)?"
    r"(?:"
    r"(?:як|за якою формулою)\s+(?:(?:в\s+)?(?:okil|окіл[і]?)\s+)?"
    r"(?:раху\w*|розрахову\w*|обчислю\w*|оціню\w*)\s+"
    r"(?:(?:оцінк[ау]|бал|показник)\s+)?(?:мобільн(?:ість|ості)|транспорт)"
    r"|(?:від чого залеж(?:ить|ать)|що впливає на)\s+"
    r"(?:(?:оцінк[ау]|бал|показник)\s+)?мобільн(?:ість|ості)"
    r"|(?:методик[ау]|формул[ау])\s+(?:розрахунку\s+)?(?:оцінки\s+|бал[ау]\s+)?мобільності"
    r")"
    r"(?:\s+(?:у|в)\s+(?:okil|околі|окілі))?[.?!]*",
    re.IGNORECASE,
)
SCORE_QUESTION = re.compile(
    r"\A(?:поясни|поясніть|чому|яка|який|що означає|розкажи)\b.*"
    r"\b(?:оцінк\w*|рейтинг\w*|бал\w*)\b", re.IGNORECASE
)
SCORE_ONLY_QUESTION = re.compile(
    r"(?:поясни|поясніть|чому|яка|який) "
    r"(?:коротко |така )?(?:оцінк[ау]|рейтинг|бал)"
    r"(?: цієї ділянки| цього (?:гекса|району)| тут)?[.!?]*",
    re.IGNORECASE,
)
CATEGORY_WORD = r"(?:здоров[’']?я|освіта|безпека|спорт|дозвілля|мобільність|їжа|харчування|щоденні потреби)"
CENTER_CATEGORY_QUESTION = re.compile(
    rf"як(?:а|ий|е|і)\s+{CATEGORY_WORD}(?:\s+(?:і|й|та)\s+{CATEGORY_WORD})*"
    r"\s+(?:тут|[ув]\s+(?:цьому\s+гексі|цій\s+ділянці))[.!?]*",
    re.IGNORECASE,
)
HEX_SCOPE = re.compile(
    r"\b(?:гекс\w*|ділян\w*|район\w*|комфорт\w*|така|цей|цієї|цього|тут)\b",
    re.IGNORECASE,
)


HEX_NAME = re.compile(
    r"\b(?:(?:назви|назвіть)\s+(?:його|(?:цей\s+)?гекс|(?:цю\s+)?ділянку)"
    r"|(?:цей\s+гекс|цю\s+ділянку)\s+(?:назви|назвіть)"
    r"|(?P<overview_alias>(?:цей\s+гекс|ця\s+ділянка)\s+під\s+назвою))\s+"
    r"(?:[«\"“](?P<quoted>[\w’'-]+(?: [\w’'-]+){0,5})[»\"”]|(?P<single>[\w’'-]+))",
    re.IGNORECASE,
)
HEX_RECALL = re.compile(r"\A(?:пригадай|нагадай)(?:те)? (?:мені )?(?:гекс|ділянку)\b", re.IGNORECASE)
HEX_COMPARISON = re.compile(
    r"\b(?:порівняй(?:те)?|зістав(?:те)?|(?:можеш|хочу) порівняти|(?:дай|покажи|зроби|напиши) порівняння)\b",
    re.IGNORECASE,
)
COMPARATIVE_QUESTION = re.compile(
    r"\b(?:вищ\w*|нижч\w*|кращ\w*|гірш\w*|переваг\w*|відрізня\w*|різниц\w*|випереджа\w*|обрати)\b",
    re.IGNORECASE,
)
PREVIOUS_HEX_COMPARISON = re.compile(
    r"\b(?:вищ|нижч|кращ|гірш|більш|менш)\w*\b[^.!?]*"
    r"\b(?:ніж|аніж|за)\s+(?:(?:[ув]|на)\s+)?попередн\w*\b",
    re.IGNORECASE,
)
COMPARISON_ALTERNATIVES = re.compile(r"\S[ \t]+(?:чи|або)[ \t]+\S", re.IGNORECASE)
SELECTED_HEX_REFERENCE = re.compile(
    r"\b(?:(?:цей|цього|цьому|цим)\s+гекс\w*|(?:ця|цю|цій|цієї|цією)\s+ділян\w*"
    r"|поточн\w*|вибран\w*|обран\w*)\b", re.IGNORECASE,
)
NEIGHBOR_REFERENCE = re.compile(r"\bсусідн\w*\b", re.IGNORECASE)
NEIGHBORHOOD_REQUEST = re.compile(
    r"\b(?:сусідн\w*|суміжн\w*|прилегл\w*)\s+(?:гекс\w*|ділян\w*|комір\w*)\b"
    r"|\b(?:гекси|гексів|гексагони|гексагонів)\s+навколо\b",
    re.IGNORECASE,
)
WALKING_DIRECTIONS = re.compile(
    r"\A(?:як (?:дійти|пройти|дістатися)|покажи пішохідний маршрут)\b.*",
    re.IGNORECASE,
)
TRANSIT_DIRECTIONS = re.compile(
    r"\b(?:як(?:им|ою)?\s+[^.!?]*?(?:доїхати|дістатися|добратися)|"
    r"чи\s+(?:є|їде|ходить)\s+[^.!?]*?\b(?:прямий|пряма|маршрут|автобус|трамвай|тролейбус)\w*)"
    r"\b[^.!?]*?\b(?:до|на|із|зі|з|від)\s+\S",
    re.IGNORECASE,
)
OPENING_HOURS = re.compile(
    r"\b(?:графік\w*\s+роботи|годин\w*\s+роботи|(?:чи|коли|до\s+котрої|до\s+якої)\s+[^.!?]*?"
    r"\b(?:працю\w*|відчин\w*|відкри\w*|зачин\w*|закри\w*))\b",
    re.IGNORECASE,
)
PLACE_REFERENCE = re.compile(
    r"\b(?:аптек|магазин|супермаркет|кафе|ресторан|кав['’]ярн|заклад|лікарн|поліклінік|пекарн)\w*\b",
    re.IGNORECASE,
)
HEX_BRIEF = re.compile(r"\b(?:довідк\w*|огляд)\b", re.IGNORECASE)
HEX_OVERVIEW_REQUEST = re.compile(
    r"\A(?:дай|покажи|зроби|склади)\s+(?:повний\s+|короткий\s+|детальний\s+)?огляд\b",
    re.IGNORECASE,
)
NAMED_HEX_OVERVIEW = re.compile(r"\A(?:що (?:ти )?знаєш|розкажи) про (?:гекс|ділянку)\b", re.IGNORECASE)
NAMED_HEX_CATEGORY = re.compile(
    r"\bщо (?:по|з|із) (?:здоров[’']?[яїю]|освіт\w*|безпец\w*|безпек\w*|"
    r"спорт\w*|дозвілл\w*|мобільност\w*|харчуванн\w*|щоденних потреб)\b",
    re.IGNORECASE,
)


def _unavailable_data_answer(question: str) -> str | None:
    if TRANSIT_DIRECTIONS.search(question):
        return ("Для поїздки до конкретного пункту потрібен транспортний навігатор. "
                "Я можу перелічити лінії та зупинки поблизу вибраної ділянки.")
    if OPENING_HOURS.search(question) and PLACE_REFERENCE.search(question):
        return ("У мене немає даних про години роботи цього закладу. "
                "Перевірте його офіційний сайт або сторінку в картах.")
    return None


class ChatReplyError(Exception):
    """An error safe to return over the existing chat error envelope."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _hex_ids(text: str) -> list[str]:
    cells = list(dict.fromkeys(match.lower() for match in H3_ID_PATTERN.findall(text)))
    if any(not h3.is_valid_cell(cell) or h3.get_resolution(cell) != 9 for cell in cells):
        raise ChatReplyError("invalid_context", "Вкажіть коректний H3 ID ділянки рівня 9.")
    return cells


def hex_context(text: str, history: Sequence[ChatTurn]) -> str | None:
    """Use explicit user-supplied H3 context; never infer it from model output."""
    cells = _hex_ids(text)
    if len(cells) > 1:
        raise ChatReplyError("invalid_context", "Вкажіть один H3 ID ділянки в запитанні.")
    if cells:
        return cells[0]
    for turn in reversed(history):
        try:
            previous = _hex_ids(turn.get("activeHexId") or turn["question"])
        except ChatReplyError:
            continue
        if len(previous) == 1:
            return previous[0]
    return None


def _hex_alias(question: str) -> str | None:
    match = HEX_NAME.search(question)
    if not match:
        return None
    name = match["quoted"] or match["single"]
    return name if len(name) <= 64 else None


def _named_hexes(question: str, history: Sequence[ChatTurn], *, bare: bool = False) -> list[tuple[str, str]]:
    matches = {}
    qualifier = "" if bare else r'\b(?:гекс\w*|ділянк\w*|в|у|про|для|біля|поруч\s+(?:із|зі|з))\s+[«"“]?'
    for turn in reversed(history):
        name = turn.get("hexAlias") or _hex_alias(_question_text(turn["question"]))
        if not name or name.casefold() in matches:
            continue
        pattern = re.escape(name)
        if bare:
            # Match common Ukrainian case endings on a single-word alias.
            if re.fullmatch(r"[а-щьюяєіїґ]{3,}[ая]", name, re.IGNORECASE):
                pattern = re.escape(name[:-1]) + r"(?:а|я|и|і|ї|у|ю|ою|ею|єю)"
        match = re.search(rf"{qualifier}(?<!\w){pattern}(?!\w)", question, re.IGNORECASE)
        if match is None:
            continue
        try:
            cell = turn.get("hexAliasId") or hex_context(turn["question"], ())
        except ChatReplyError:
            continue
        if cell:
            start = match.start() if bare else match.end() - len(name)
            exact = question[start:match.end()].casefold() == name.casefold()
            matches[name.casefold()] = (start, match.end(), name, cell, exact)
    names = []
    end = 0
    for start, stop, name, cell, _ in sorted(
        matches.values(), key=lambda match: (match[0], -match[1], not match[4]),
    ):
        if start >= end:
            names.append((name, cell))
            end = stop
    return names


def _comparison_requested(question: str, history: Sequence[ChatTurn]) -> bool:
    if PREVIOUS_HEX_COMPARISON.search(question) and (HEX_SCOPE.search(question) or H3_ID_PATTERN.search(question)):
        return True
    explicit = HEX_COMPARISON.search(question)
    if not explicit and not COMPARATIVE_QUESTION.search(question):
        return False
    names = _named_hexes(question, history, bare=True)
    ids = H3_ID_PATTERN.findall(question)
    if explicit:
        return bool(names or ids or HEX_SCOPE.search(question))
    return (
        len(names) + len(ids) >= 2
        or bool((names or ids) and COMPARISON_ALTERNATIVES.search(question))
        or bool(re.search(r"\b(?:двох|двома|обох)\s+(?:гекс|ділянок)\w*", question, re.I))
    )


def _comparison_cells(
    text: str, question: str, named: Sequence[tuple[str, str]], history: Sequence[ChatTurn],
) -> list[str]:
    cells = list(dict.fromkeys([*_hex_ids(question), *(cell for _, cell in named)]))
    if len(cells) >= 2 or len(H3_ID_PATTERN.findall(question)) >= 2 or len(named) >= 2:
        return cells
    previous_requested = re.search(r"\bпопередн\w*\b", question, re.IGNORECASE)
    if cells and COMPARISON_ALTERNATIVES.search(question) and not (
        previous_requested or SELECTED_HEX_REFERENCE.search(question)
    ):
        return cells
    current = hex_context(text, history if previous_requested and not cells else ())
    if current is not None:
        cells = list(dict.fromkeys([current, *cells]))
    if len(cells) == 1 and previous_requested:
        for turn in reversed(history):
            try:
                previous = turn.get("activeHexId") or hex_context(turn["question"], ())
            except ChatReplyError:
                continue
            if previous and previous != cells[0]:
                cells.append(previous)
                break
    return cells


@asynccontextmanager
async def _connected_session(session_factory):
    """Reconnect once before generation if the pool returned a dead connection."""
    for attempt in range(2):
        async with AsyncExitStack() as stack:
            try:
                db = await stack.enter_async_context(session_factory())
                await db.execute(sql_text("SELECT 1"))
            except DBAPIError as exc:
                if attempt == 0 and exc.connection_invalidated:
                    logger.info("Reconnecting chat database before AI generation")
                    continue
                raise
            # Provider calls are outside the retry block: never generate twice.
            yield db
            return


class ChatAIService:
    """Connect chat history and the intent classifier to answer generation."""

    def __init__(self, classifier, client, answer_intent, session_factory, project_intent=None, score_intent=None):
        self.classifier = classifier
        self.client = client
        self.answer_intent = answer_intent
        self.session_factory = session_factory
        self.project_intent = project_intent
        self.score_intent = score_intent

    def _explicit_intent(self, question: str):
        question = question.strip()
        if self.project_intent is not None and (
            PROJECT_QUESTION.fullmatch(question)
            or MOBILITY_METHOD_QUESTION.fullmatch(question)
            or (
                PROJECT_CATEGORIES_QUESTION.fullmatch(question)
                and not HEX_SCOPE.search(question)
                and not H3_ID_PATTERN.search(question)
            )
        ):
            return self.project_intent
        if self.score_intent is not None and (
            CENTER_CATEGORY_QUESTION.fullmatch(question)
            or (SCORE_QUESTION.search(question) and HEX_SCOPE.search(question))
        ):
            return self.score_intent
        return None

    def _resolved_parts(self, parsed, history: Sequence[ChatTurn] = ()):
        # Explicit project and score questions can be misclassified by the embedding model.
        # Apply identical corrections to answers and candidate follow-up questions.
        ordered = getattr(parsed, "ordered_parts", ())
        parts = [(part.text, part.match) for part in ordered or parsed.relevant_parts]
        if not ordered:
            parts.extend((part, None) for part in parsed.unrelated_parts)
        resolved = []
        for text, match in parts:
            intent = match.intent if match is not None else None
            if _unavailable_data_answer(text):
                intent = Intent.TRANSIT_LINES if TRANSIT_DIRECTIONS.search(text) else Intent.POI
            elif requested_nearby_types(text) or NEAREST_PHARMACY_HOURS.fullmatch(text):
                intent = Intent.POI
            elif ranking(text):
                intent = Intent.TOP_HEXAGONS
            elif _comparison_requested(text, history):
                intent = Intent.COMPARE_HEXAGONS
            elif NEIGHBORHOOD_REQUEST.search(text):
                intent = Intent.NEIGHBORHOOD_CONTEXT
            elif HEX_OVERVIEW_REQUEST.search(text) and (HEX_SCOPE.search(text) or H3_ID_PATTERN.search(text)):
                intent = Intent.HEX_OVERVIEW
            elif intent == Intent.COMPARE_HEXAGONS:
                if NEIGHBOR_REFERENCE.search(text):
                    intent = Intent.NEIGHBORHOOD_CONTEXT
                else:
                    scores = getattr(match, "scores", {})
                    intent = self._explicit_intent(text) or max(
                        (candidate for candidate in scores if candidate != Intent.COMPARE_HEXAGONS),
                        key=scores.__getitem__, default=None,
                    )
            if (intent is None or MOBILITY_METHOD_QUESTION.fullmatch(text)
                    or intent.value in {"poi", "hex_score", "project_info"}
                    or (intent.value == "hex_overview" and SCORE_ONLY_QUESTION.fullmatch(text))
                    or (intent.value in {"hex_overview", "neighborhood_context"} and CENTER_CATEGORY_QUESTION.fullmatch(text))):
                intent = self._explicit_intent(text) or intent
            if intent is not None:
                resolved.append((text, intent))
        return resolved

    async def supports_next_prompt(self, question: str, cell: str | None) -> bool:
        if _unavailable_data_answer(question):
            return False
        suggested_cells = {match.lower() for match in H3_ID_PATTERN.findall(question)}
        if suggested_cells and suggested_cells != {cell}:
            return False
        parsed = await self.classifier.parse_query(question)
        if any(self._explicit_intent(part) is None for part in parsed.unrelated_parts):
            return False
        parts = self._resolved_parts(parsed)
        return bool(parts) and all(
            intent is not None
            and intent.value != "compare_hexagons"
            and (cell is not None or intent.value not in HEX_CONTEXT_INTENTS)
            for _, intent in parts
        )

    async def reply(self, text: str, history: Sequence[ChatTurn], *, state=None, on_part=None, user_weights=None, mobility=None) -> str:
        # The map adds a context header, not extra questions. Never trust its
        # supplied scores: answer_intent fetches the actual facts from the DB.
        question_text = _question_text(text)
        resolved = resolve(question_text, history)
        selected_cell = None
        overview_name = None
        name = _hex_alias(question_text)
        single_question = len(split_query(question_text)) == 1
        is_comparison = single_question and _comparison_requested(question_text, history)
        names = _named_hexes(question_text, history) if single_question and name is None else []
        named = names[0] if len(names) == 1 else None
        if name is not None:
            selected_cell = hex_context(text, history)
            if selected_cell is None:
                return NEED_CELL
            if state is not None:
                state.update(hexAlias=name, hexAliasId=selected_cell)
            declaration = HEX_NAME.fullmatch(question_text.rstrip(" .!?"))
            if declaration and declaration["overview_alias"]:
                overview_name = name
                resolved = Resolution(question_text, intent="neighborhood_context")
            elif declaration:
                address = (await get_hex_addresses([selected_cell])).get(selected_cell)
                link = hexagon_map_link(selected_cell, address)
                resolved = Resolution(answer=f"Запам’ятав гекс «{name}». {link}.")
            elif HEX_BRIEF.search(question_text):
                resolved = Resolution(question_text, intent="hex_overview")
        elif HEX_RECALL.search(question_text):
            if named:
                name, cell = named
                address = (await get_hex_addresses([cell])).get(cell)
                link = hexagon_map_link(cell, address)
                resolved = Resolution(answer=f"Гекс «{name}» — {link}.")
            else:
                resolved = Resolution(answer="Не знайшов цієї назви в історії чату. Вкажіть H3 ID або виберіть ділянку.")
        elif WALKING_DIRECTIONS.fullmatch(question_text) and re.search(r"піш", question_text, re.IGNORECASE):
            resolved = Resolution(answer="Для пішого маршруту скористайтеся навігатором. Можу підказати, які місця є поруч і яка відстань до них по прямій.")
        elif single_question and (availability := _unavailable_data_answer(question_text)):
            resolved = Resolution(answer=availability)
        elif HEX_CONTENTS_QUESTION.fullmatch(question_text):
            resolved = Resolution(question_text, intent="hex_overview")
        elif requested_nearby_types(question_text) or NEAREST_PHARMACY_HOURS.fullmatch(question_text):
            resolved = Resolution(question_text, intent="poi")
        elif is_comparison:
            resolved = Resolution(question_text, intent="compare_hexagons")
        elif named:
            _, selected_cell = named
            if SCORE_QUESTION.search(question_text) or NAMED_HEX_CATEGORY.search(question_text):
                resolved = Resolution(question_text, intent="hex_score")
            elif NAMED_HEX_OVERVIEW.search(question_text):
                resolved = Resolution(question_text, intent="hex_overview")
        elif len(names) > 1:
            resolved = Resolution(answer="Уточніть, про який із названих гексів ідеться.")

        if resolved.answer:
            if state is not None:
                state["social"] = True
            return resolved.answer
        question = resolved.question
        if (not resolved.intent and not self._explicit_intent(question)
                and hasattr(type(self.client), "dialogue_choice")
                and len(question.split()) <= 8 and not H3_ID_PATTERN.search(question)):
            previous = next((t for t in reversed(history) if not t.get("social")), {})
            choices = {"greet": "тільки привітання", "thanks": "тільки подяка"}
            if previous.get("offerIntent"):
                choices["confirm"] = "згода виконати щойно запропоновану дію"
            if previous.get("activeIntent") == "top_hexagons":
                choices.update(worst="ті самі гекси з найнижчими оцінками",
                               best="ті самі гекси з найвищими оцінками")
            try:
                choice = await self.client.dialogue_choice(question, choices)
            except Exception as exc:
                logger.info("Dialogue classification skipped (%s)", type(exc).__name__)
                choice = "other"
            equivalents = {"greet": "привіт", "thanks": "дякую", "confirm": "так",
                           "worst": "і найгірших", "best": "і найкращих"}
            if choice in choices:
                resolved = resolve(equivalents[choice], history)
                if resolved.answer:
                    if state is not None:
                        state["social"] = True
                    return resolved.answer
                question = resolved.question
        query_embeddings = {}
        if resolved.intent:
            parts = [(question, Intent(resolved.intent))]
        else:
            parsed = await self.classifier.parse_query(question)
            parts = self._resolved_parts(parsed, history)
            query_embeddings = {
                part.text: getattr(part.match, "embedding", None)
                for part in parsed.relevant_parts
            }
        if not parts:
            return UNRELATED_REPLY

        # Об'єднуємо фрагменти з однаковим інтентом в один запит до LLM
        merged_parts: list[tuple[str, object]] = []
        for part_text, intent in parts:
            if (merged_parts and merged_parts[-1][1] == intent and intent != Intent.COMPARE_HEXAGONS
                    and not (intent == Intent.POI and any(
                        requested_nearby_types(fragment) or NEAREST_PHARMACY_HOURS.fullmatch(fragment)
                        for fragment in (part_text, merged_parts[-1][0])
                    ))
                    and not _unavailable_data_answer(part_text) and not _unavailable_data_answer(merged_parts[-1][0])):
                prev_text, _ = merged_parts[-1]
                merged_parts[-1] = (f"{prev_text} {part_text}", intent)
            else:
                merged_parts.append((part_text, intent))
        parts = []
        comparisons = {}
        local_answers = {}
        map_header = text[:-len(question_text)] if text != question_text else ""
        for part_text, intent in merged_parts:
            availability = _unavailable_data_answer(part_text)
            if availability:
                local_answers[len(parts)] = availability
            elif intent == Intent.COMPARE_HEXAGONS:
                # An attached map cell is shared by the message. H3s typed in
                # another fragment are not operands of this comparison.
                part_names = _named_hexes(part_text, history, bare=True)
                cells = _comparison_cells(map_header + part_text, part_text, part_names, history)
                if len(cells) < 2 and NEIGHBOR_REFERENCE.search(part_text):
                    intent = Intent.NEIGHBORHOOD_CONTEXT
                    selected_cell = cells[0] if cells else selected_cell
                elif len(cells) != 2:
                    if state is not None:
                        state["social"] = True
                    return NEED_COMPARISON_CELLS
                else:
                    comparisons[len(parts)] = (cells[0], cells[1], {cell: name for name, cell in part_names})
            parts.append((part_text, intent))

        if state is not None and len(parts) == 1:
            state.update(activeQuestion=parts[0][0], activeIntent=parts[0][1].value)

        if len(local_answers) == len(parts):
            if state is not None:
                state["social"] = True
            return "\n\n".join(local_answers.values())

        needs_hex = any(
            index not in local_answers and intent.value in HEX_CONTEXT_INTENTS
            for index, (_, intent) in enumerate(parts)
        )
        cell = (selected_cell or resolved.h3_id or hex_context(text, history)) if needs_hex else None
        active_cell = comparisons[0][0] if len(parts) == 1 and comparisons else cell
        if state is not None and active_cell is not None:
            state["activeHexId"] = active_cell
        if needs_hex and cell is None:
            if state is not None and "activeQuestion" in state:
                return NEED_CELL
            raise ChatReplyError(
                "context_required",
                "Додайте H3 ID ділянки до запитання про її оцінку або місця.",
            )

        answers = []
        async with _connected_session(self.session_factory) as db:
            for index, (part_text, intent) in enumerate(parts):
                if index in local_answers:
                    answer = local_answers[index]
                else:
                    query_embedding = query_embeddings.get(part_text)
                    kwargs = {"history": history} if history else {}
                    part_cell = cell
                    if index in comparisons:
                        part_cell, kwargs["comparison_h3_id"], names_by_cell = comparisons[index]
                        if names_by_cell:
                            kwargs["comparison_names"] = names_by_cell
                    if overview_name is not None and intent == Intent.NEIGHBORHOOD_CONTEXT:
                        kwargs["overview_name"] = overview_name
                    if intent.value == "project_info" and query_embedding is not None:
                        kwargs["query_embedding"] = query_embedding
                    if intent.value in {
                        "hex_score", "hex_overview", "mobility_routes", "weights_simulation",
                        "neighborhood_context", "infrastructure_gaps", "top_hexagons", "compare_hexagons",
                    }:
                        if user_weights is not None:
                            kwargs["user_weights"] = user_weights
                        if mobility is not None:
                            kwargs["mobility"] = mobility
                    answer = await self.answer_intent(
                        db, self.client, part_text, intent, part_cell, **kwargs
                    )
                if not isinstance(answer, str) or not answer.strip():
                    raise ChatReplyError("ai_failed", "AI-сервіс не повернув текст відповіді. Спробуйте ще раз.")
                answers.append(answer.strip())
                if on_part is not None:
                    await on_part(("\n\n" if len(answers) > 1 else "") + answers[-1])
        return "\n\n".join(answers)


_service: ChatAIService | None = None
_service_lock = asyncio.Lock()


async def _create_service() -> ChatAIService:
    # Lazy imports keep non-chat endpoints available when chat setup is missing.
    try:
        from app.ai_assistant import GroqClient, answer_intent
        from app.database import async_session_maker
        from app.intent_classifier import Intent, create_default_intent_classifier

        client = GroqClient()
        classifier = await create_default_intent_classifier()
    except Exception as exc:
        logger.warning("Chat AI initialization failed (%s)", type(exc).__name__)
        raise ChatReplyError(
            "ai_unavailable", "AI-сервіс недоступний. Перевірте його налаштування або спробуйте пізніше."
        ) from None
    return ChatAIService(classifier, client, answer_intent, async_session_maker, Intent.PROJECT_INFO, Intent.HEX_SCORE)


async def _get_service() -> ChatAIService:
    global _service
    if _service is None:
        async with _service_lock:
            if _service is None:
                _service = await _create_service()
    return _service


async def preload_ai() -> None:
    """Optionally prepare intent vectors before accepting chat requests."""
    try:
        await _get_service()
    except ChatReplyError:
        # Initialization already logged a safe warning. Other endpoints can
        # still start, and the next chat request may retry initialization.
        pass


async def generate_reply(text: str, history: Sequence[ChatTurn], **options) -> str:
    """Return #69's answer using its supported question, intent and H3 context."""
    try:
        resolved = resolve(_question_text(text), history)
        if resolved.answer:
            if options.get("state") is not None:
                options["state"]["social"] = True
            return resolved.answer
        service = await _get_service()
        return await service.reply(text, history, **options)
    except ChatReplyError:
        raise
    except Exception as exc:
        from app.ai_assistant import GroqReplyError, InvalidSimulatedWeight

        if isinstance(exc, InvalidSimulatedWeight):
            raise ChatReplyError("invalid_weights", str(exc)) from None
        if isinstance(exc, GroqReplyError):
            logger.warning("Groq chat reply failed (%s)", exc.status or exc.code or "connection")
            if exc.status == 429:
                raise ChatReplyError("ai_rate_limited", "Вичерпано тимчасовий ліміт Groq. Спробуйте трохи пізніше.") from None
            if exc.status == 413 or exc.code == "context_length_exceeded":
                raise ChatReplyError("ai_context_too_large", "Запит разом з історією завеликий для Groq. Спробуйте коротший запит або новий чат.") from None
            if exc.code == "output_limit":
                raise ChatReplyError("ai_output_limit", "Відповідь перевищила ліміт. Спробуйте попросити коротший виклад.") from None
        logger.warning("Chat AI reply failed (%s)", type(exc).__name__)
        # Never expose provider response bodies, credentials, SQL or prompts.
        raise ChatReplyError(
            "ai_failed", "Не вдалося отримати відповідь AI-сервісу. Спробуйте ще раз."
        ) from None


def _question_text(text: str) -> str:
    match = UI_CONTEXT_PREFIX.fullmatch(text)
    return match.group("question") if match else text


def _normalized_prompt(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _validated_next_prompt(suggestion: str | None, previous_texts: Sequence[str]) -> str | None:
    if not isinstance(suggestion, str):
        return None
    suggestion = suggestion.strip()
    # Keep this an optional plain-text field, never provider JSON, markup or links.
    if (
        not suggestion
        or len(suggestion) > MAX_NEXT_PROMPT_LENGTH
        or any(not char.isprintable() for char in suggestion)
        or re.search(r"[<>{}\[\]`*_#]|https?://|www\.", suggestion, re.IGNORECASE)
    ):
        return None
    normalized = _normalized_prompt(suggestion)
    if not normalized or normalized in {_normalized_prompt(text) for text in previous_texts}:
        return None
    return suggestion


async def generate_next_prompt(
    text: str,
    answer: str,
    history: Sequence[ChatTurn],
    *,
    timeout_seconds: float = NEXT_PROMPT_TIMEOUT_SECONDS,
    state=None,
) -> str | None:
    """Best-effort enrichment; a provider failure must never discard a ready answer."""
    if timeout_seconds <= 0 or answer == UNRELATED_REPLY:
        return None
    try:
        async with asyncio.timeout(min(timeout_seconds, NEXT_PROMPT_TIMEOUT_SECONDS)):
            service = await _get_service()
            question = _question_text(text)
            previous_questions = [_question_text(turn["question"]) for turn in history]
            previous_suggestions = [turn["nextPrompt"] for turn in history if "nextPrompt" in turn]
            matches = _named_hexes(question, history)
            cell = (state or {}).get("activeHexId") or (matches[0][1] if len(matches) == 1 else None)
            if cell is None:
                cell = hex_context(text, history)
            suggestion = await service.client.next_prompt(
                question, answer, cell, previous_questions, previous_suggestions
            )
            suggestion = _validated_next_prompt(
                suggestion, [question, *previous_questions, *previous_suggestions]
            )
            if suggestion is None or _unavailable_data_answer(suggestion):
                return None
            if state is not None:
                candidate = resolve(suggestion, history)
                if candidate.answer:
                    return None
                if candidate.intent:
                    if candidate.intent in HEX_CONTEXT_INTENTS and not cell:
                        return None
                    state.update(offerQuestion=candidate.question, offerIntent=candidate.intent)
                    if candidate.intent in HEX_CONTEXT_INTENTS:
                        state["offerHexId"] = cell
                else:
                    parsed = await service.classifier.parse_query(suggestion)
                    parts = service._resolved_parts(parsed)
                    if parsed.unrelated_parts or len(parts) != 1:
                        return None
                    part, intent = parts[0]
                    if intent.value == "compare_hexagons" or (intent.value in HEX_CONTEXT_INTENTS and not cell):
                        return None
                    if any(h.lower() != cell for h in H3_ID_PATTERN.findall(part)):
                        return None
                    state.update(offerQuestion=part, offerIntent=intent.value)
                    if intent.value in HEX_CONTEXT_INTENTS:
                        state["offerHexId"] = cell
            elif not await service.supports_next_prompt(suggestion, cell):
                return None
            return suggestion
    except Exception as exc:
        # Cancellation still propagates, including when the socket disconnects.
        logger.info("Chat next-prompt generation skipped (%s)", type(exc).__name__)
        return None
