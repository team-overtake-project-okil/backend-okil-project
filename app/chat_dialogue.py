"""Resolve short turns before embedding classification, using server-saved context."""

import operator
import re
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal

from app.category_narratives.config import CATEGORY_NAMES, TYPE_LANGUAGE, TYPE_NAMES


EN_TYPE_NAMES = dict(zip(TYPE_NAMES, (
    "Banks and ATMs", "Grocery stores", "Pharmacies", "Post offices and lockers",
    "Supermarkets", "Cinemas", "Shopping centres", "Museums", "Playgrounds", "Bakeries",
    "Cafés", "Coffee shops", "Fast food", "Pubs and bars", "Restaurants", "Dentists",
    "Hospitals", "Clinics", "Public transport stops", "Shelters", "Gyms", "Sports grounds",
    "Stadiums", "Preschools", "Schools", "Parks", "Theatres", "Entertainment venues",
), strict=True))

NEARBY_TYPE_FORMS = {
    form.casefold(): code
    for code, label in TYPE_NAMES.items()
    for form in (label, *TYPE_LANGUAGE.get(label, ())[:3])
}
NEARBY_TYPE_FORMS.update(dict.fromkeys(
    ("розважальний центр", "розважальні центри", "розважальних центрів"), "entertainment",
))
NEAREST_PHARMACY_HOURS = re.compile(
    r"(?:о|у)\s+(?:котрій|якій)\s+(?:годині\s+)?"
    r"(?:зачиняється|закривається|відчиняється|відкривається)\s+найближча\s+аптека[.!?]*",
    re.IGNORECASE,
)


language = ContextVar("chat_language", default="uk")


def localize(uk: str, en: str) -> str:
    return en if language.get() == "en" else uk


# Each offered question maps to the handler that can answer it.
ENGLISH_FOLLOW_UPS = {
    "What categories does Okil assess?": "project_info",
    "How do priorities affect the overall score?": "project_info",
    "What places are nearby?": "poi",
    "Which categories have the lowest scores here?": "hex_score",
    "Which routes serve the nearby stops?": "transit_lines",
    "What infrastructure is missing nearby?": "infrastructure_gaps",
}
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
CONFIRM = re.compile(r"(?:(?:так|ага|ок(?:ей)?)(?: (?:зроби|покажи|давай))?|давай|зроби|покажи|yes(?: please)?|ok|sure)")
ORDER = r"най(?:кращ|гірш)(?:і|их|ий|ого|у|а|е)"
RANK_COUNTS = {
    "один": 1, "одну": 1, "два": 2, "дві": 2, "три": 3, "чотири": 4,
    "п'ять": 5, "шість": 6, "сім": 7, "вісім": 8, "дев'ять": 9, "десять": 10,
}
RANK_COUNT = rf"(?:\d{{1,3}}|{'|'.join(RANK_COUNTS)})"
RANK = re.compile(
    rf"(?:(?:покажи|назви|дай|знайди|які|у яких|в яких) )?(топ[- ]?)?(?:({RANK_COUNT})(?: |$))?(?:({ORDER})\b ?)?"
    r"(?P<list>рейтинг )?(?P<target>гекс\w*|ділян\w*|комір\w*|район\w*)?"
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


def clarify_rank_category() -> str:
    return localize(CLARIFY_RANK_CATEGORY, "Choose one category to rank areas by, or set priorities for an overall ranking.")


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
NEED_CELL = (
    "Напишіть адресу у Львові (вулицю й номер будинку) або виберіть ділянку на карті "
    "й натисніть «Додати в чат»."
)
ADDRESS_NOT_FOUND = "Точного збігу не знайдено. " + NEED_CELL
NEED_CELL_EN = "Enter a Lviv street and house number or select an area on the map and tap “Add to chat”."
ADDRESS_NOT_FOUND_EN = "No exact match found. " + NEED_CELL_EN
LOCATION_PROMPTS = (NEED_CELL, ADDRESS_NOT_FOUND, NEED_CELL_EN, ADDRESS_NOT_FOUND_EN)
SELECT_ADDRESS = re.compile(
    r"(?:(?:обери|вибери|відкрий|знайди|покажи)(?:\s+мені)?\s+"
    r"(?:(?:гекс(?:агон)?|ділянку|комірку)\b(?:\s+на\s+(?:карті|мапі))?"
    r"(?:\s+(?:за|з|із)\s+адресою)?|на\s+(?:карті|мапі)(?:\s+за\s+адресою)?|за\s+адресою|адресу"
    r"|(?=(?:вул(?:ицю|иця)?|просп(?:ект)?|площу|площа|провулок|бульвар)\b))"
    r"|(?:select|choose|open|show)(?: the)? (?:area|hexagon|hex|address)(?: at)?)"
    r"[\s:,-]*(?P<location>.*)", re.IGNORECASE,
)
HOUSE_PART = r"\d{1,4}(?:\s*[-‐‑–—]?\s*[а-яіїєґa-z]{1,2})?"
STREET_ADDRESS = re.compile(
    r"(?:(?:Львів|Lviv)[ ,]+)?(?P<street>(?:\d{1,2}[- ]+)?[^\W\d_][\w.'’ʼ\x60 -]{1,90}?)"
    rf"[ ,]+(?P<house>{HOUSE_PART}(?:[/‐‑–—-]{HOUSE_PART})?)(?:[ ,]+(?:Львів|Lviv))?[.]?",
    re.IGNORECASE,
)
BARE_STREET = re.compile(
    r"(?i:(?:вул(?:иця)?|просп(?:ект)?|пр|пл(?:оща)?|пров(?:улок)?|бульвар)\.?\s+.+)"
    r"|[А-ЯІЇЄҐA-Z][^\W\d_’'ʼ-]+(?: [А-ЯІЇЄҐA-Z][^\W\d_’'ʼ-]+){0,3}"
)


def house_number_key(value: str) -> str:
    """Match map search spelling variants, retaining numeric ranges and fractions."""
    compact = re.sub(r"[‐‑–—]", "-", "".join(value.split()))
    return re.sub(r"-(?=[^\W\d_])", "", compact).casefold()


NO_OFFER = "Що саме показати?"
INSIDE_CELL = re.compile(
    r"\b[ву]\s+(?:(?:межах|середині)\s+(?:цього |цієї )?(?:гекс\w*|ділян\w*|комір\w*)|"
    r"(?:(?:цьому|обраному|вибраному) )?гекс(?:агон)?і|(?:(?:цій|вибраній|обраній) )?(?:ділянці|комірці))\b|"
    r"\b(?:inside|within) (?:this |the )?(?:area|hexagon)\b", re.I,
)
RANK_DIFFERENCE = re.compile(r"\bдруге місце\b.*\bперш\w*|\bперш\w* місц\w*\b.*\bдруг\w*", re.I)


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
    address: tuple[str, str] | None = None
    second_address: tuple[str, str] | None = None


def words(text):
    return " ".join(re.findall(r"[\w-]+", text.casefold()))


def ranking(question):
    english = re.fullmatch(r"(?:show (?:me )?)?(?:the )?(top|best|worst|bottom)(?: (\d+))? (?:areas|hexagons)[.!?]*", question, re.I)
    if english:
        return int(english[2] or 5), english[1].casefold() in {"worst", "bottom"}
    if RANK_DIFFERENCE.search(question):
        return 2, False
    if re.search(r"\b(?:гекс\w*|ділян\w*|комір\w*)\b.*\b(?:перше місце|на першому місці|номер один)\b", question, re.I):
        return 1, False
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
    plural_target = match["target"] in {
        "гекси", "гексагони", "ділянки", "гексів", "гексагонів", "ділянок",
        "комірки", "комірок", "райони", "районів",
    }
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
    r"\Aщо є (?:тут|[ву] (?:цьому гексі|цій ділянці))"
    r"(?:\s+(?:і|й|та)\s+який (?:у нього |у неї )?(?:індекс комфорту|загальний бал))?[.!?]*\Z",
    re.IGNORECASE,
)
ADDRESS_SCORE_QUESTION = re.compile(
    r"(?:яка (?:загальна )?оцінка|який (?:загальний )?бал|який індекс комфорту)"
    r"(?: (?:у |в )?(?:гекса(?:гона)?|ділянки|комірки))? тут[.!?]*", re.I,
)


def requested_nearby_types(question: str) -> tuple[str, ...]:
    """Recognize a list request that names only specific types of nearby places."""
    question = INSIDE_CELL.sub("", question).strip(" \t.?!")
    english = re.fullmatch(
        r"(?:show (?:me )?|what |which |are there any )?(parks|pharmacies|schools|caf[eé]s)"
        r"(?: are there| are)?(?: nearby| here)?", question, re.I,
    )
    if english:
        return ({"parks": "park", "pharmacies": "pharmacy", "schools": "school",
                 "cafes": "cafe", "cafés": "cafe"}[english[1].casefold()],)
    question = re.sub(r"\s+є(?=[?!.]*$)", "", question, flags=re.I)
    if re.fullmatch(
        r"(?:(?:які|покажи(?:те)?|назви(?:ть)?|перелічи(?:ть)?)\s+)?"
        r"(?:(?:тут|поблизу|поруч) )?(?:є )?парки(?: (?:та|і|й) сквери)?"
        r"(?: (?:є )?(?:поруч|поблизу|тут))?", question, re.I,
    ):
        return ("park",)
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


def is_project_starter(question: str) -> bool:
    return words(question) in {
        "how do i choose an area to live in", "what do the category scores mean",
        "як обрати ділянку для життя", "як вибрати ділянку для життя",
        "що означають оцінки категорій",
    }


def project_help(question):
    """Clarify unsupported category names without requiring a selected cell."""
    q = words(question)
    match = re.fullmatch(
        r"(?:(?:де|чому немає|чому нема|чи є|як знайти|чому відсутня)(?: в околі| в okil)? "
        r"(?:окрема )?категорі[яїю]|що таке категорія) (.+)", q,
    )
    if not match:
        return None
    label = re.sub(r" (?:у|в) (?:околі|okil)$", "", match[1])
    if any(re.fullmatch(pattern, label.replace("здоров я", "здоров'я")) for pattern, _ in RANK_CATEGORY_FORMS.values()):
        return None
    if label in NEARBY_TYPE_FORMS:
        if language.get() == "en":
            places = EN_TYPE_NAMES[NEARBY_TYPE_FORMS[label]]
            return f"“{places}” is a place type on the map. It has no separate score. I can show nearby locations."
        return (f"«{TYPE_NAMES[NEARBY_TYPE_FORMS[label]]}» — тип об’єктів на карті. "
                "Окремого бала категорії для нього немає. Можу показати такі місця поруч із ділянкою.")
    return localize("Такої категорії в Околі немає. На карті є вісім категорій — здоров’я, освіта, щоденні потреби, "
            "спорт, дозвілля, їжа, безпека й мобільність.",
            "Okil has no such category. The eight categories are Health, Education, Daily needs, Sport, "
            "Leisure, Food, Safety and Mobility.")


def _address(text):
    clean = " ".join(text.split()).strip("«»\" .!?")
    if re.search(r"\b(?:ваг[аиу]|оцінк\w*|балів|рейтинг\w*|пріоритет\w*|топ|weight|rating|"
                 r"маршрут\w*|трамва[йяїю]|автобус\w*|тролейбус\w*|зупин\w*|гекс\w*|якій|якому|"
                 r"stop|route|bus|tram|score|points?)\b", clean, re.I):
        return None
    match = STREET_ADDRESS.fullmatch(clean)
    if not match:
        return None
    street = re.sub(r"^вулицю\s+", "вулиця ", match["street"], flags=re.I)
    street = re.sub(r"^площу\s+", "площа ", street, flags=re.I)
    return street, house_number_key(match["house"])


def _address_request(question, history):
    """Extract only a street and building. Never geocode a whole question."""
    if ranking(question):
        return None
    compare = re.fullmatch(
        r"(?:(?:порівняй(?:те)?|зістав|compare)\s+(?:(?:дві )?адреси\s+)?)?(.+?)\s+(?:і|й|та|з|із|and|with)\s+"
        r"(.+?)(\s+(?:за|по|by)\s+\D+)?[.!?]*", question, re.I,
    )
    if compare:
        first, second = _address(compare[1]), _address(compare[2])
        if first and second and not SELECT_ADDRESS.fullmatch(compare[1]):
            return Resolution("Порівняй дві ділянки" + (compare[3] or ""), intent="compare_hexagons",
                              address=first, second_address=second)
    command = SELECT_ADDRESS.fullmatch(question)
    if command:
        location = command["location"].strip("«»\" .!?")
        for turn in reversed(history):
            if location and (turn.get("hexAlias") or "").casefold() == location.casefold() and turn.get("hexAliasId"):
                return Resolution(question, intent="select_address", h3_id=turn["hexAliasId"])
        if address := _address(location):
            return Resolution(question, intent="select_address", address=address)
        target = location
    else:
        target = question
    pieces = re.split(r"(?:\s+(?:і|й|та|and)\s+|[;?!]\s*|(?<=\d)\.\s+|,\s*(?=(?:покажи|які|що|поясни|знайди)))", target,
                      maxsplit=1, flags=re.I)
    if len(pieces) == 2 and pieces[1] and (command or re.match(
            r"^(?:вул\.?|вулиця|[А-ЯІЇЄҐA-Z][^\W\d_.'’ʼ-]+[ ,]+\d)", pieces[0]
    )) and (address := _address(pieces[0])):
        return Resolution(pieces[1], address=address)
    match = re.search(
        r"\b(?:(?:за|з|із) адресою|по адресі|біля|коло|поблизу|поруч (?:із|зі|з)|"
        r"на(?: вулиці)?|near|around|at)\s*:?\s+"
        r"(?P<place>.+?)(?:\s+(?:і|й|та|and)\s+(?P<rest>.+))?[?!.]*$", target, re.I,
    )
    if match and (address := _address(match["place"])):
        prefix = target[:match.start()].strip()
        english = bool(re.match(r"[a-z]", match[0], re.I))
        query = (prefix + (" here" if english else " тут") if prefix else "")
        if match["rest"]:
            query += (" and " if english else " і ") + match["rest"]
        return Resolution(query.strip() or question, intent="" if query.strip() else "select_address", address=address)
    if not command and (direct := re.fullmatch(r"(?:вибери|обери|відкрий)(?: мені)? (.+)", question, re.I)):
        if address := _address(direct[1]):
            return Resolution(question, intent="select_address", address=address)
    if command and (not location or (question.casefold().startswith(("обери", "вибери", "відкрий", "select", "choose"))
                                     and not re.fullmatch(r"[0-9a-f]{15}", location, re.I))):
        return Resolution(question, intent="select_address", answer=NEED_CELL)
    return None


def resolve(question, history):
    question = question.strip().rstrip("\\").rstrip()
    social = GREETING.match(question)
    if social:
        rest = question[social.end():].lstrip(" ,.!?:;—-\n")
        if not rest:
            thanks = any(word in social[0].lower() for word in ("дякую", "спасибі", "thanks"))
            return Resolution(answer=localize("Будь ласка!", "You're welcome!") if thanks else
                              localize("Привіт! Чим допомогти?", "Hi! How can I help?"))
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
            return Resolution(answer=localize(NO_OFFER, "What would you like to see?"))
        offer_intent = FOLLOW_UP_INTENTS.get(offer) or ENGLISH_FOLLOW_UPS.get(offer) or previous.get("offerIntent")
        question = previous.get("offerQuestion", offer) if offer_intent else offer
        normalized = words(question)
    if ECOLOGY_CRITERIA.fullmatch(normalized):
        return Resolution(
            question=question, intent="project_info",
            answer=localize(
                "В Околі немає окремої категорії «Екологія». "
                "Якість повітря й рівень шуму не входять до індексу комфорту.",
                "Okil has no separate Ecology category. Air quality and noise levels are excluded from the comfort score.",
            ),
        )
    if offer_intent:
        return Resolution(question, intent=offer_intent, h3_id=previous.get("offerHexId"))
    if is_project_starter(question):
        return Resolution(question, intent="project_info")
    if help_text := project_help(question):
        return Resolution(question, intent="project_info", answer=help_text)
    if re.search(r"\bрайон(?:и|ів|у|ом)?\b", normalized) and re.search(
        r"\b(?:топ|найкращ\w*|найгірш\w*|рейтинг\w*|порівняй\w*|зістав\w*)\b", normalized,
    ) and not re.search(r"\b(?:гекс|ділян|комір)\w*", normalized):
        return Resolution(answer=localize("Окіл оцінює окремі ділянки. Рейтингу адміністративних районів немає. "
                                 "Можу показати найкращі ділянки за вибраною категорією.",
                                 "Okil scores individual areas. District rankings are unavailable. "
                                 "I can show the top areas in a category you choose."))
    if RANK_DIFFERENCE.search(question):
        return Resolution(question, intent="top_hexagons")
    located = _address_request(question, history)
    awaiting = active and previous.get("activeIntent") and previous.get("answer") in LOCATION_PROMPTS
    if awaiting and located and located.intent == "select_address" and located.address and not SELECT_ADDRESS.fullmatch(question):
        return Resolution(active, intent=previous["activeIntent"], address=located.address)
    if located:
        return located
    if awaiting:
        if re.fullmatch(r"[0-9a-f]{15}|цей|ця|ось|тут|ось тут|ця ділянка|(?:прикріпи|дода)(?:в|ла)|here|this one|attached", normalized):
            return Resolution(active, intent=previous["activeIntent"])
        if (address := _address(question)) and not ranking(question):
            return Resolution(active, intent=previous["activeIntent"], address=address)
    if (address := _address(question)) and BARE_STREET.fullmatch(address[0]):
        if not re.search(
            r"\b(?:покажи|знайди|назви|збільш\w*|зменш\w*|ваг\w*|оцін\w*|бал\w*|топ|рейтинг\w*|маршрут\w*|"
            r"да[йт]\w*|які?\w*|що|де|встанов\w*|гекс\w*|ділян\w*|top|show|weight|score)\b", question, re.I,
        ) and not ranking(question):
            return Resolution(question, intent="select_address", address=address)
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
            return Resolution(answer=localize("Рейтинг яких об’єктів показати?", "Which places would you like to rank?"))
        order = edit[2] or edit[3]
        rank = int(edit[1] or old[0]), order.startswith("найгірш") if order else old[1]
        preference = rank_preference(active)
        score_filter = rank_score_filter(active)
        categories = rank_categories(active)
    if rank:
        if len(categories) > 1:
            return Resolution(answer=clarify_rank_category())
        count, worst = rank
        if not 1 <= count <= 100:
            return Resolution(answer=localize("Оберіть кількість гексів від 1 до 100.", "Choose between 1 and 100 areas."))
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
