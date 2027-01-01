"""Readable labels for municipal parks. Keep the source location intact for IDs and geocoding."""

import re
from collections.abc import Iterable, Mapping
from itertools import groupby
from typing import Any


_LABEL = re.compile(r"\b(?:Сквер|Парк) \((?:[^()\n]|\([^()\n]*\))*\)", re.I)
_STREET = r"(?:вул|пл|просп|пров|бульв)\."
_INITIAL = re.compile(
    rf"\b({_STREET})\s*([А-ЯІЇЄҐ][а-яіїєґʼ’'-]+)\s*(Дж|[А-ЯІЇЄҐ])(?:\.|(?=\s*,?\s*\d))"
)
_HOUSE = r"\d{1,4}[а-яіїєґА-ЯІЇЄҐa-zA-Z]{0,2}(?:[-–/]\d{1,4}[а-яіїєґА-ЯІЇЄҐa-zA-Z]{0,2})?"
_HOUSE_LIST = re.compile(rf"(?<![\w/–-]){_HOUSE}(?:\s*;\s*{_HOUSE})+(?![\w/–-])")


def _houses(match: re.Match) -> str:
    """Compress only runs of at least three consecutive, plain house numbers."""
    houses = re.split(r"\s*;\s*", match[0])
    result = []
    # Consecutive numbers have a constant difference from their list index.
    def run(pair):
        index, house = pair
        return int(house) - index if house.isdecimal() and not house.startswith("0") else None

    for key, group in groupby(enumerate(houses), run):
        values = [value for _, value in group]
        if key is not None and len(values) >= 3:
            result.append(f"{values[0]}–{values[-1]}")
        else:
            result.extend(values)
    return ", ".join(result)


def _location(text: str) -> str:
    text = " ".join(text.split())
    # The register puts the initial after the surname. Older chat answers can
    # even omit all separators between the initial and the house number.
    text = _INITIAL.sub(r"\1 \3. \2", text)
    text = re.sub(rf"({_STREET}) ([А-ЯІЇЄҐ]\. [^,()]+), (ген|гет|акад)\.", r"\1 \3. \2", text)
    text = re.sub(rf"({_STREET} (?:[А-ЯІЇЄҐ]\. )?[А-ЯІЇЄҐ][а-яіїєґʼ’'-]+)\s*(?=\d)", r"\1, ", text)
    text = re.sub(r"\s*,\s*(?=\d)", ", ", text)
    return _HOUSE_LIST.sub(_houses, text)


def import_park_name(name: str, location: str) -> str:
    if len(name) > 8 or not location.strip():
        return name
    detail = _location(location)
    room = 255 - len(name) - 3  # Space and enclosing parentheses in points.name.
    if len(detail) > room:
        detail = detail[:room - 1].rpartition(" ")[0].rstrip(" ,;-")
        detail = detail.split(" (")[0] if detail.count("(") > detail.count(")") else detail
        if not detail:
            return name
        detail += "…"
    return f"{name} ({detail})"


def park_name(name: str) -> str:
    """Also handle records saved before the importer stopped slicing at 60 characters."""
    match = re.fullmatch(r"(Сквер|Парк) \((.*)\)", name, re.I | re.S)
    if not match:
        return name
    kind, detail = match.groups()
    if len(detail) == 60 and not re.search(r"\d[а-яіїєґ]?$|[)…]$", detail, re.I):
        if detail.count("(") > detail.count(")"):
            detail = detail.rsplit("(", 1)[0].rstrip()
        else:
            # Drop the broken final word, without guessing a street or house.
            if not detail.rstrip().endswith(","):
                detail = detail.rpartition(" ")[0]
                detail = re.sub(r"\s+(?:та|на(?: просп\. [^,]+)?)$", "", detail)
            detail = detail.rstrip(" ,;-") + "…"
    return f"{kind} ({_location(detail)})"


def format_park_references(answer: str) -> str:
    """Repair compacted labels in generated replies and previously saved chat turns."""
    return _LABEL.sub(lambda match: park_name(match[0]), answer)


_PARK_POINT = re.compile(r"(park_[0-9a-f]{12}(?:_\d+)?)_\d+")
_SECTION = re.compile(r"\s*(?:\(ділянка\s*№?\s*\d+\)|№\s*\d+)\s*(?=\)?$)", re.I)
_QUOTES = str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "’": "'", "ʼ": "'"})
_NAMED_PARK = re.compile(r'(?:парк|сквер) [^"()]*"[^"]+"')


def _label_key(label: str) -> str:
    return " ".join(label.translate(_QUOTES).casefold().split())


def chat_places(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse municipal park points in distance order, within each requested area."""
    places = []
    seen = set()
    named = set()
    sections = {}
    for row in rows:
        item = dict(row)
        external_id = item.pop("park_external_id", None)
        position = item.pop("park_position", None)
        if item["type"] == "park" and item.get("name"):
            item["name"] = park_name(item["name"])
            match = _PARK_POINT.fullmatch(external_id or "")
            if match:
                area = item.get("h3_id")
                identity = (area, match[1])
                if identity in seen:
                    continue
                seen.add(identity)
                base, numbered = _SECTION.subn("", item["name"].strip())
                normalized = _label_key(base)
                # Show the nearest occurrence of a complete quoted name. Keep
                # street descriptions, shortened labels and numbered sites distinct.
                if not numbered and _NAMED_PARK.fullmatch(normalized) and "…" not in normalized:
                    if (area, normalized) in named:
                        continue
                    named.add((area, normalized))
                if numbered and position is not None and normalized not in {"", "сквер", "парк"}:
                    key = (area, position, normalized)
                    if key in sections:
                        first, label = sections[key]
                        first["name"] = label
                        continue
                    label = re.sub(r"^(Сквер|Парк) \((на вул\. [^()]+)\)$", r"\1 \2", base)
                    sections[key] = (item, label)
        places.append(item)
    return places
