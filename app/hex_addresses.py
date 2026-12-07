"""Resolve map links and addresses for H3 cells mentioned in chat."""

import asyncio
import re
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping

import h3
import httpx

from app.config import settings


GEOCODING_URL = "https://api.geoapify.com/v1/geocode/reverse"
LOOKUP_BUDGET_SECONDS = 6.0
REQUEST_TIMEOUT_SECONDS = 3.0
REQUEST_INTERVAL_SECONDS = 0.25
CACHE_TTL_SECONDS = 3600
CACHE_MAX_SIZE = 4096
H3_TOKEN = r"(?<![0-9a-f])8[0-9a-f]{14}(?![0-9a-f])"
ID_LABEL = (
    r"(?:(?:\*\*|__|\x60)?\b(?:H3(?:[_ \t-]*ID)?|ID)(?:[ \t]*[:=])?"
    r"(?:\*\*|__|\x60)?(?:[ \t]*[:=][ \t]*|[ \t]+))?"
)
HEX_MENTION = re.compile(
    rf"{ID_LABEL}\[[^\]\n]+\]\\?\(/\?hex=(?P<link>{H3_TOKEN})(?:#map)?\)"
    r"|\[[^\]\n]+\]\([^\s)\n]+\)|https?://[^\s<>]+"
    rf"|\([ \t]*{ID_LABEL}\x60?(?P<parenthesized>{H3_TOKEN})\x60?[ \t]*\)"
    rf"|{ID_LABEL}\x60?(?P<bare>{H3_TOKEN})\x60?",
    re.IGNORECASE,
)
REPEATED_MAP_LINK = re.compile(
    rf"(?P<map_link>\[[^\]\n]+\]\(/\?hex={H3_TOKEN}#map\))[ \t]+\((?P=map_link)\)",
    re.IGNORECASE,
)


_cache: OrderedDict[str, tuple[float, str | None]] = OrderedDict()
_next_request_at = 0.0


def hexagon_map_link(cell: str, address: str | None = None, name: str | None = None) -> str:
    label = " · ".join(part for part in (f"«{name}»" if name else None, address) if part)
    return f"[{label or 'Показати ділянку в Околі'}](/?hex={cell}#map)"


def _context_cells(value: object) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"h3_id", "center_h3_id"} and isinstance(item, str):
                yield item
            elif isinstance(item, (Mapping, list)):
                yield from _context_cells(item)
    elif isinstance(value, list):
        for item in value:
            yield from _context_cells(item)


async def link_hexagon_mentions(
    answer: str, facts: Mapping, *, primary_cells: Iterable[str] = (), names: Mapping[str, str] | None = None,
) -> str:
    if not isinstance(answer, str) or not answer.strip():
        return answer
    # Model output may contain invented IDs. Only facts may supply a link target.
    allowed = {
        cell.lower() for cell in _context_cells(facts)
        if h3.is_valid_cell(cell) and h3.get_resolution(cell) == 9
    }
    primary = tuple(dict.fromkeys(cell.lower() for cell in primary_cells if cell.lower() in allowed))
    names = names or {}
    aliases = {name.casefold(): cell for cell, name in names.items() if cell in allowed}
    mentions = HEX_MENTION
    if aliases:
        choices = "|".join(re.escape(name) for name in sorted(aliases, key=len, reverse=True))
        mentions = re.compile(rf"{HEX_MENTION.pattern}|[«\"“](?P<alias>{choices})[»\"”]", re.IGNORECASE)

    def cell_for(match: re.Match[str]) -> str | None:
        group = match.lastgroup
        if group == "alias":
            return aliases.get(match[group].casefold())
        return match[group].lower() if group else None

    mentioned = {cell for match in mentions.finditer(answer) if (cell := cell_for(match)) is not None}

    cells = sorted(mentioned & allowed)
    targets = list(dict.fromkeys([*primary, *cells]))
    addresses = await get_hex_addresses(targets) if targets else {}

    def replace(match: re.Match[str]) -> str:
        cell = cell_for(match)
        if cell is None:
            return match[0]
        link = hexagon_map_link(cell, addresses.get(cell), names.get(cell)) if cell in allowed else "непідтверджена ділянка"
        return f"({link})" if match.lastgroup == "parenthesized" else link

    result = mentions.sub(replace, answer)
    if aliases:
        result = REPEATED_MAP_LINK.sub(r"\g<map_link>", result)
    missing = [hexagon_map_link(cell, addresses.get(cell), names.get(cell)) for cell in primary if cell not in mentioned]
    if missing:
        result += "\n\nНа мапі Околу — " + " · ".join(missing)
    return result


def _address_in_cell(results: list, cell: str) -> str | None:
    for row in results:
        if not isinstance(row, dict):
            continue
        street, house = row.get("street"), row.get("housenumber")
        lat, lon = row.get("lat"), row.get("lon")
        if not isinstance(street, str) or not isinstance(house, str):
            continue
        street = " ".join(street.split())
        house = "".join(house.split()).replace("–", "-")
        if (
            not street or len(street) > 160 or re.search(r"[\[\]<>\x60*]", street)
            or not re.fullmatch(r"\d+[^\W\d_]*(?:[-/]\d+[^\W\d_]*)?", house)
        ):
            continue
        if not (
            type(lat) in (int, float) and type(lon) in (int, float)
            and -90 <= lat <= 90 and -180 <= lon <= 180
        ):
            continue
        if h3.latlng_to_cell(lat, lon, h3.get_resolution(cell)) == cell:
            return f"{street}, {house}"
    return None


async def _wait_for_request_slot() -> None:
    global _next_request_at
    while (remaining := _next_request_at - time.monotonic()) > 0:
        await asyncio.sleep(remaining)
    _next_request_at = time.monotonic() + REQUEST_INTERVAL_SECONDS


async def get_hex_addresses(cells: Iterable[str]) -> dict[str, str]:
    key = settings.GEOAPIFY_API_KEY.get_secret_value().strip()
    if not key:
        return {}

    result = {}
    pending = []
    now = time.monotonic()
    for cell in dict.fromkeys(cells):
        if not h3.is_valid_cell(cell):
            continue
        cached = _cache.get(cell)
        if cached and cached[0] > now:
            _cache.move_to_end(cell)
            if cached[1] is not None:
                result[cell] = cached[1]
        else:
            pending.append(cell)
    if not pending:
        return result

    async def resolve(client: httpx.AsyncClient, cell: str) -> None:
        lat, lon = h3.cell_to_latlng(cell)
        await _wait_for_request_slot()
        try:
            response = await client.get(GEOCODING_URL, params={
                "lat": lat, "lon": lon, "limit": 5, "lang": "uk", "format": "json", "apiKey": key,
            })
            if not response.is_success:
                return
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            return
        address = _address_in_cell(payload["results"], cell)
        _cache[cell] = (time.monotonic() + CACHE_TTL_SECONDS, address)
        _cache.move_to_end(cell)
        if len(_cache) > CACHE_MAX_SIZE:
            _cache.popitem(last=False)
        if address is not None:
            result[cell] = address

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False) as client:
        try:
            async with asyncio.timeout(LOOKUP_BUDGET_SECONDS):
                await asyncio.gather(*(resolve(client, cell) for cell in pending))
        except TimeoutError:
            pass
    return result
