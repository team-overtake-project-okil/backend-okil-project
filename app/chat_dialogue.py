"""Resolve short turns before embedding classification, using server-saved context."""

import operator
import re
from dataclasses import dataclass
from decimal import Decimal

from app.category_narratives.config import CATEGORY_NAMES, TYPE_LANGUAGE, TYPE_NAMES


NEARBY_TYPE_FORMS = {
    form.casefold(): code
    for code, label in TYPE_NAMES.items()
    for form in (label, *TYPE_LANGUAGE.get(label, ())[:3])
}
NEAREST_PHARMACY_HOURS = re.compile(
    r"(?:о|у)\s+(?:котрій|якій)\s+(?:годині\s+)?"
    r"(?:зачиняється|закривається|відчиняється|відкривається)\s+найближча\s+аптека[.!?]*",
    re.IGNORECASE,
)


# Each offered question maps to the handler that can answer it.
FOLLOW_UP_INTENTS = {
    "Що таке OKIL?": "project_info",
    "Які категорії оцінює OKIL?": "project_info",
    **{
        f"Які критерії оцінювання категорії «{name}» в OKIL?": "project_info"
        for name in CATEGORY_NAMES.values()
    },
    "Як пріоритети категорій впливають на загальну оцінку в OKIL?": "project_info",
    "Які місця є поблизу цієї ділянки?": "poi",
    "Чи є аптеки поблизу цієї ділянки?": "poi",
    "Які категорії мають найнижчі бали на цій ділянці?": "hex_score",
    "Як пояснити загальну оцінку цієї ділянки?": "hex_score",
    "Які маршрути проходять через зупинки поблизу цієї ділянки?": "transit_lines",
    "Яких типів закладів бракує поблизу цієї ділянки?": "infrastructure_gaps",
}

GREETING = re.compile(
    r"(?:ку+|куку|ку-ку|привіт(?:ик)?|вітаю|здоров(?:енькі були|еньки|а)|"
    r"добр(?:ий (?:день|вечір|ранок)|ого (?:дня|вечора|ранку))|салам(?: алейкум)?|"
    r"вечір (?:в|у) хату|хай|йо|hello|hi|hey|дякую(?: дуже)?|дуже дякую|спасибі|thanks)\b",
    re.I,
)
CONFIRM = re.compile(r"(?:(?:так|ага|ок(?:ей)?)(?: (?:зроби|покажи|давай))?|давай|зроби|покажи)")
ORDER = r"най(?:кращ|гірш)(?:і|их|ий|ого|у|а|е)"
RANK_COUNTS = {
    "один": 1, "одну": 1, "два": 2, "дві": 2, "три": 3, "чотири": 4,
    "п'ять": 5, "шість": 6, "сім": 7, "вісім": 8, "дев'ять": 9, "десять": 10,
}
RANK_COUNT = rf"(?:\d{{1,3}}|{'|'.join(RANK_COUNTS)})"
RANK = re.compile(
    rf"(?:(?:покажи|назви|дай|знайди|які|у яких|в яких) )?(топ[- ]?)?(?:({RANK_COUNT})(?: |$))?(?:({ORDER})\b ?)?"
    r"(?P<list>рейтинг )?(?P<target>гекс\w*|ділян\w*)?"
)
OVERALL_RANK_ORDER = re.compile(
    r"(?:з|зі|із) най(?:вищ|більш|кращ|нижч|менш|гірш)\w* "
    r"(?:загальн\w+ (?:бал|оцінк|рейтинг|індекс)\w*\b|"
    r"(?:бал|оцінк|рейтинг|індекс)\w*(?: комфорт\w*)?(?:$| (?:на (?:карті|мапі)|[ув] (?:місті|львові))\b))"
)
NONZERO_RANK_SUFFIX = "без нульових оцінок"
NONZERO_RANK_FILTER = re.compile(
    r"\b(?:без\s+(?:нулів|нуля|нульових\s+(?:оцінок|балів|рейтингів))\b"
    r"|(?:з|зі|із)\s+(?:ненульов\w+\s+(?:загальн\w+\s+)?(?:бал|оцінк|рейтинг|індекс)\w*\b"
    r"|(?:загальн\w+\s+)?(?:бал|оцінк|рейтинг|індекс)\w*(?:\s+комфорту)?\s*"
    r"(?:не(?:\s+дорівнює)?\s+|(?:вище|більше)\s+(?:за\s+)?|>\s*)"
    r"(?:0(?!\w|[.,]\d)|нул[ья]\b)))",
    re.IGNORECASE,
)
RANK_CATEGORY_FORMS = {
    "health": (r"здоров['’ʼ]?[яюї]\w*|медицин\w*", "за здоров’ям"),
    "study": (r"освіт\w*|навчанн\w*", "за освітою"),
    "daily": (r"щоденн\w+\s+потреб\w*", "за щоденними потребами"),
    "sport": (r"спорт\w*", "за спортом"),
    "enjoyment": (r"дозвілл\w*|розваг\w*", "за дозвіллям"),
    "food": (r"їж\w*|харчуванн\w*", "за харчуванням"),
    "security": (r"безпе[кц]\w*", "за безпекою"),
    "mobility": (r"мобільн\w*|транспорт\w*", "за мобільністю"),
}
RANK_CATEGORY_WORD = rf"(?:{'|'.join(pattern for pattern, _ in RANK_CATEGORY_FORMS.values())})"
RANK_METRIC = r"(?:бал|оцінк|рейтинг|індекс)\w*"
RANK_CATEGORY_SCOPE = re.compile(
    rf"\b(?:(?:за|по)\s+(?:категорі\w+\s+)?|{RANK_METRIC}\s+(?:(?:за|по)\s+)?|най(?:кращ|гірш|вищ|нижч)\w+\s+)"
    rf"[«\"']?(?P<category>{RANK_CATEGORY_WORD})\b"
    rf"(?:[»\"']?\s+(?:і|й|та|або)\s+(?P<other>{RANK_CATEGORY_WORD})\b)?",
    re.IGNORECASE,
)
CLARIFY_RANK_CATEGORY = "Оберіть одну категорію для сортування або вкажіть пріоритети для загального рейтингу."
RANK_PRIORITY_SCOPE = re.compile(r"\s+(?:лише|тільки|без|з пріоритетом|з акцентом)\s+", re.IGNORECASE)
RANK_SCORE_COMPARISONS = {
    "at_least": (operator.ge, "щонайменше"),
    "at_most": (operator.le, "щонайбільше"),
    "above": (operator.gt, "понад"),
    "below": (operator.lt, "менше за"),
    "equal": (operator.eq, "рівно"),
    "not_equal": (operator.ne, "не дорівнює"),
}
RANK_SCORE_VALUE = r"-?\d+(?:[.,]\d+)?(?!\w|[.,]\d|/(?!100\b))"
RANK_SCORE_FILTER = re.compile(
    rf"\b(?:(?:(?:з|зі|із)\s+)?(?:загальн\w+\s+)?{RANK_METRIC}(?:\s+комфорту)?"
    rf"(?:\s+(?:(?:за|по)\s+)?{RANK_CATEGORY_WORD}\b|\s+яких\b)?"
    rf"|(?:за|по)\s+{RANK_CATEGORY_WORD}\b)\s*"
    r"(?:(?P<at_least>>=|≥|щонайменше\b|не\s+(?:менше|нижче)(?:\s+(?:за|ніж))?)"
    r"|(?P<at_most><=|≤|щонайбільше\b|не\s+(?:більше|вище)(?:\s+(?:за|ніж))?)"
    r"|(?P<above>>|понад\b|(?:більш\w*|вищ\w*|вище)\s+(?:(?:за|ніж)\s+)?)"
    r"|(?P<below><|(?:менш\w*|нижч\w*|нижче)\s+(?:(?:за|ніж)\s+)?)"
    r"|(?P<not_equal>!=|≠|не(?:\s+дорівнює)?\s+)"
    r"|(?P<equal>=|рівно\b|дорівнює\b)|(?P<between>від\b|між\b)|(?=\s))"
    rf"\s*(?P<score>{RANK_SCORE_VALUE})(?P<plus>\+)?(?:\s*(?:/100|бал(?:и|ів)?\b))?"
    rf"(?(between)\s+(?:до|і|та)\s+(?P<end>{RANK_SCORE_VALUE}))",
    re.IGNORECASE,
)
RANK_EDIT = re.compile(rf"(?:(?:і|й|а|тепер|ще) )*(?:(\d{{1,3}})(?: ({ORDER}))?|({ORDER}))")
PLACES = {"аптек": "аптеки", "парк": "парки", "школ": "школи", "магазин": "магазини", "кафе": "кафе"}
PLACE = r"(?:аптек|парк|школ|магазин)\w*|кафе"
PLACE_EDIT = re.compile(rf"(?:(?:і|й|а) )?(ще|також|замість (?:{PLACE})) ({PLACE})")
ECOLOGY_CRITERIA = re.compile(
    r"(?:які (?:саме )?(?:критерії екології|екологічні критерії)|чи є (?:окрема )?категорія екології)"
    r"(?: [ву] (?:про[єе]кті )?(?:okil|окіл|околі))?"
)
RANK_PREFERENCE = re.compile(
    r"(.+?)[, ]+(лише(?: за)?|тільки(?: за)?|без|з пріоритетом(?: на)?|з акцентом на) "
    r"(здоров[’']?я|освіт[ауи]|безпек[ауи]|спорт[у]?|мобільн(?:ість|ості)|"
    r"транспорт[у]?|харчування|їж[ауі]|дозвілля|щоденн(?:і потреби|их потреб))", re.I
)
NEED_CELL = "Оберіть ділянку на карті або надішліть її H3 ID."
NO_OFFER = "Що саме показати?"


@dataclass(frozen=True)
class RankScoreFilter:
    comparison: str
    score: Decimal
    end: Decimal | None = None

    def matches(self, rating: int) -> bool:
        if self.end is not None:
            return self.score <= rating <= self.end
        return RANK_SCORE_COMPARISONS[self.comparison][0](rating, self.score)

    @property
    def phrase(self) -> str:
        if self.end is not None:
            return f"з оцінкою від {self.score:f} до {self.end:f}".replace(".", ",")
        if self.score == 0 and self.comparison in {"above", "not_equal"}:
            return NONZERO_RANK_SUFFIX
        operator_phrase = RANK_SCORE_COMPARISONS[self.comparison][1]
        return f"з оцінкою {operator_phrase} {self.score:f}".replace(".", ",")


@dataclass
class Resolution:
    question: str = ""
    answer: str = ""
    intent: str = ""
    h3_id: str | None = None


def words(text):
    return " ".join(re.findall(r"[\w-]+", text.casefold()))


def ranking(question):
    score_filter = rank_score_filter(question)
    base = _without_rank_score_filter(question) if score_filter else question
    prefix = re.split(r"[,;]|\s+(?=лише|тільки|без|з пріоритетом|з акцентом)", base, maxsplit=1, flags=re.I)[0]
    text = " ".join(re.findall(r"[\w'-]+", prefix.casefold().replace("’", "'")))
    match = RANK.match(text)
    tail = text[match.end():].strip()
    categories = rank_categories(question)
    if not match["target"] and (
        not (match[1] or match[3]) or not (score_filter or categories)
        or RANK_CATEGORY_SCOPE.sub("", tail).strip()
    ):
        return None
    higher = re.search(r"\b(?:найвищ|найбільш|найкращ)\w*\b", tail)
    lower = re.search(r"\b(?:найнижч|найменш|найгірш)\w*\b", tail)
    plural_target = match["target"] in {"гекси", "гексагони", "ділянки", "гексів", "гексагонів", "ділянок"}
    explicit_overall_order = plural_target and OVERALL_RANK_ORDER.match(tail)
    explicit_list = plural_target and match["list"]
    explicit_category_or_count_order = (match[2] or categories) and (higher or lower)
    if any((match[1], match[3], explicit_category_or_count_order, explicit_overall_order, explicit_list, score_filter)):
        count = match[2] or "5"
        return (int(count) if count.isdecimal() else RANK_COUNTS[count]), (
            bool(lower) or (match[3] or "").startswith("найгірш")
        )


def rank_score_filter(question: str) -> RankScoreFilter | None:
    match = RANK_SCORE_FILTER.search(question)
    if match:
        score = Decimal(match["score"].replace(",", "."))
        if match["end"]:
            return RankScoreFilter("between", score, Decimal(match["end"].replace(",", ".")))
        default_comparison = "at_least" if match["plus"] else "equal"
        comparison = next((name for name in RANK_SCORE_COMPARISONS if match[name] is not None), default_comparison)
        return RankScoreFilter(comparison, score)
    if NONZERO_RANK_FILTER.search(question):
        return RankScoreFilter("above", Decimal(0))
    return None


def _without_rank_score_filter(question: str) -> str:
    return NONZERO_RANK_FILTER.sub("", RANK_SCORE_FILTER.sub("", question))


def rank_categories(question: str) -> tuple[str, ...]:
    # A textual priority changes the weighting of the overall score.
    scope = RANK_PRIORITY_SCOPE.split(question, maxsplit=1)[0] if rank_preference(question) else question
    mentions = [word for match in RANK_CATEGORY_SCOPE.finditer(scope) for word in match.groups() if word]
    return tuple(
        name for name, (pattern, _) in RANK_CATEGORY_FORMS.items()
        if any(re.fullmatch(pattern, word, re.IGNORECASE) for word in mentions)
    )


def rank_preference(question: str) -> str:
    preference = RANK_PREFERENCE.fullmatch(_without_rank_score_filter(question).rstrip(" ,.!?"))
    return " ".join(preference.groups()[1:]) if preference else ""


HEX_CONTENTS_QUESTION = re.compile(
    r"\Aщо є (?:в|у) (?:цьому гексі|цій ділянці)"
    r"(?:\s+(?:і|й|та)\s+який (?:у нього |у неї )?(?:індекс комфорту|загальний бал))?[.!?]*\Z",
    re.IGNORECASE,
)


def requested_nearby_types(question: str) -> tuple[str, ...]:
    """Recognize a list request that names only specific types of nearby places."""
    match = re.fullmatch(
        r"(?:покажи(?:те)?|назви(?:ть)?|перелічи(?:ть)?|які)\s+(.+?)"
        r"(?:\s+(?:є\s+)?(?:поруч|поблизу|тут))?[.!?]*",
        question.strip(), re.IGNORECASE,
    )
    if not match:
        return ()
    names = re.split(r"\s*,\s*|\s+(?:і|й|та|або)\s+", match[1].casefold())
    if any(name not in NEARBY_TYPE_FORMS for name in names):
        return ()
    return tuple(dict.fromkeys(NEARBY_TYPE_FORMS[name] for name in names))


def resolve(question, history):
    question = question.strip()
    social = GREETING.match(question)
    if social:
        rest = question[social.end():].lstrip(" ,.!?:;—-\n")
        if not rest:
            thanks = any(word in social[0].lower() for word in ("дякую", "спасибі", "thanks"))
            return Resolution(answer="Будь ласка!" if thanks else "Привіт! Чим допомогти?")
        question = rest
    elif re.search(r"[,!;]\s*(?:дякую|спасибі|thanks)[.!?]*$", question, re.I):
        question = re.sub(r"[,!;]\s*(?:дякую|спасибі|thanks)[.!?]*$", "", question, flags=re.I).strip()
    normalized = words(question)
    previous = next((turn for turn in reversed(history) if not turn.get("social")), {})
    active = previous.get("activeQuestion", "")
    offer = previous.get("nextPrompt")
    offer_intent = None
    if CONFIRM.fullmatch(normalized) or (offer and normalized == words(offer)):
        if not offer:
            return Resolution(answer=NO_OFFER)
        offer_intent = FOLLOW_UP_INTENTS.get(offer) or previous.get("offerIntent")
        question = previous.get("offerQuestion", offer) if offer_intent else offer
        normalized = words(question)
    if ECOLOGY_CRITERIA.fullmatch(normalized):
        return Resolution(
            question=question, intent="project_info",
            answer=(
                "В Околі немає окремої категорії «Екологія». "
                "Якість повітря й рівень шуму не входять до індексу комфорту."
            ),
        )
    if offer_intent:
        return Resolution(question, intent=offer_intent, h3_id=previous.get("offerHexId"))
    if (active and previous.get("activeIntent") and previous.get("answer") == NEED_CELL
            and re.fullmatch(r"[0-9a-f]{15}|цей|ця|ось|тут", normalized)):
        return Resolution(active, intent=previous["activeIntent"])
    if normalized in {"а цей", "а ця", "а тут"} and previous.get("activeIntent") in {
        "poi", "hex_score", "hex_overview", "transit_lines", "mobility_routes",
    }:
        # H3 is supplied separately by the map. Keep only the earlier question.
        return Resolution(re.sub(r"\b[0-9a-fA-F]{15}\b", "", active), intent=previous["activeIntent"])
    # A mixed request must still go through the regular per-fragment classifier.
    preference = rank_preference(question)
    score_filter = rank_score_filter(question)
    categories = rank_categories(question)
    rank = ranking(question)
    if rank and not preference and re.search(
        r"[.!?;]\s+\S|\b(?:і|й|та)\s+(?:дай|покажи|поясни|знайди|розкажи|назви|які|що)\b",
        question, re.IGNORECASE,
    ):
        rank = None
    edit = RANK_EDIT.fullmatch(normalized)
    if edit and not rank:
        old = ranking(active) if previous.get("activeIntent") == "top_hexagons" else None
        if not old:
            return Resolution(answer="Рейтинг яких об’єктів показати?")
        order = edit[2] or edit[3]
        rank = int(edit[1] or old[0]), order.startswith("найгірш") if order else old[1]
        preference = rank_preference(active)
        score_filter = rank_score_filter(active)
        categories = rank_categories(active)
    if rank:
        if len(categories) > 1:
            return Resolution(answer=CLARIFY_RANK_CATEGORY)
        count, worst = rank
        if not 1 <= count <= 100:
            return Resolution(answer="Оберіть кількість гексів від 1 до 100.")
        order = "найгірших" if worst else "найкращих"
        question = f"Покажи {count} {order} гексів"
        if categories:
            question += f" {RANK_CATEGORY_FORMS[categories[0]][1]}"
        elif preference:
            question += f" {preference}"
        if score_filter:
            question += f" {score_filter.phrase}"
        return Resolution(question, intent="top_hexagons")
    edit = PLACE_EDIT.fullmatch(normalized)
    if edit:
        categories = []
        if not edit[1].startswith("замість") and previous.get("activeIntent") == "poi":
            categories = [place for stem, place in PLACES.items() if re.search(rf"\b{stem}", active, re.I)]
        categories.extend(place for stem, place in PLACES.items() if edit[2].startswith(stem))
        return Resolution("Покажи " + " і ".join(dict.fromkeys(categories)), intent="poi")
    return Resolution(question)
