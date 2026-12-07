import asyncio
from collections import OrderedDict
from unittest.mock import AsyncMock

import h3
import httpx
from pydantic import SecretStr

from app import hex_addresses


CELL = "891e7689dd7ffff"
OTHER_CELL = "891e7689dd3ffff"


def building(cell, street, house):
    lat, lon = h3.cell_to_latlng(cell)
    return {"street": street, "housenumber": house, "lat": lat, "lon": lon}


def mock_geocoder(monkeypatch, handler):
    client_class = httpx.AsyncClient
    monkeypatch.setattr(hex_addresses.settings, "GEOAPIFY_API_KEY", SecretStr("test-key"))
    monkeypatch.setattr(hex_addresses, "_cache", OrderedDict())
    monkeypatch.setattr(hex_addresses, "_wait_for_request_slot", AsyncMock())
    monkeypatch.setattr(hex_addresses.httpx, "AsyncClient", lambda **options: client_class(
        transport=httpx.MockTransport(handler), **options,
    ))


def test_reverse_geocoding_requires_a_full_address_in_the_requested_cell(monkeypatch):
    calls = []

    def geocode(request):
        calls.append(request)
        assert request.url.path == "/v1/geocode/reverse"
        assert request.url.params["lang"] == "uk"
        return httpx.Response(200, json={"results": [
            building(OTHER_CELL, "Сусідня вулиця", "7"),
            building(CELL, "Адреса без будинку", ""),
            building(CELL, "вулиця Івана Франка", "33"),
        ]})

    mock_geocoder(monkeypatch, geocode)
    addresses = asyncio.run(hex_addresses.get_hex_addresses([CELL, CELL, "invalid"]))
    assert addresses == {CELL: "вулиця Івана Франка, 33"}
    assert asyncio.run(hex_addresses.get_hex_addresses([CELL])) == addresses
    assert len(calls) == 1


def test_address_lookup_falls_back_on_failure_or_when_only_a_nearby_address_exists(monkeypatch):
    responses = iter((
        httpx.Response(429),
        httpx.Response(200, json={"results": [building(OTHER_CELL, "Сусідня вулиця", "7")]}),
    ))
    mock_geocoder(monkeypatch, lambda request: next(responses))

    assert asyncio.run(hex_addresses.get_hex_addresses([CELL])) == {}
    assert asyncio.run(hex_addresses.get_hex_addresses([CELL])) == {}
    assert hex_addresses._cache[CELL][1] is None


def test_link_hex_mentions_formats_only_confirmed_cells_and_keeps_other_links(monkeypatch):
    lookup = AsyncMock(return_value={CELL: "вулиця Івана Франка, 33"})
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", lookup)
    invented = "891e7689dcfffff"
    context = {"center_hexagon": {"h3_id": CELL}, "neighbor_hexagons": [{"h3_id": OTHER_CELL}]}
    answer = (
        f"Гекс «Театр» (h3_id = {CELL}).\n"
        f"- {chr(96)}{OTHER_CELL}{chr(96)} — 93\n"
        f"- **h3_id:** [Неправильна адреса](/?hex={OTHER_CELL}#map)\n"
        f"- {invented} — 91\n"
        "Дивіться [джерело](https://example.org/source)."
    )

    result = asyncio.run(hex_addresses.link_hexagon_mentions(answer, context, primary_cells=[CELL]))

    lines = result.splitlines()
    assert lines == [
        f"Гекс «Театр» ([вулиця Івана Франка, 33](/?hex={CELL}#map)).",
        f"- [Показати ділянку в Околі](/?hex={OTHER_CELL}#map) — 93",
        f"- [Показати ділянку в Околі](/?hex={OTHER_CELL}#map)",
        "- непідтверджена ділянка — 91",
        "Дивіться [джерело](https://example.org/source).",
    ]
    lookup.assert_awaited_once_with([CELL, OTHER_CELL])


def test_link_hex_mentions_adds_links_for_comparison_without_printed_ids(monkeypatch):
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", AsyncMock(return_value={
        CELL: "вулиця Івана Франка, 33",
        OTHER_CELL: "вулиця Леоніда Глібова, 4",
    }))
    context = {"current_hex": {"h3_id": CELL}, "previous_hex": {"h3_id": OTHER_CELL}}

    result = asyncio.run(hex_addresses.link_hexagon_mentions(
        "Поточна ділянка має на 2 бали більше.", context, primary_cells=[CELL, OTHER_CELL],
    ))

    assert result == (
        "Поточна ділянка має на 2 бали більше.\n\n"
        f"На мапі Околу — [вулиця Івана Франка, 33](/?hex={CELL}#map) · "
        f"[вулиця Леоніда Глібова, 4](/?hex={OTHER_CELL}#map)"
    )


def test_comparison_links_use_saved_names_and_keep_clickable_labels_when_an_address_is_missing(monkeypatch):
    lookup = AsyncMock(return_value={CELL: "Городоцька вулиця, 55"})
    monkeypatch.setattr(hex_addresses, "get_hex_addresses", lookup)
    facts = {"current_hex": {"h3_id": CELL}, "previous_hex": {"h3_id": OTHER_CELL}}

    result = asyncio.run(hex_addresses.link_hexagon_mentions(
        f'У «церква» ({CELL}) бал вищий за "Театр".', facts,
        primary_cells=[CELL, OTHER_CELL], names={CELL: "Церква", OTHER_CELL: "Театр"},
    ))

    assert result == (
        f"У [«Церква» · Городоцька вулиця, 55](/?hex={CELL}#map) "
        f"бал вищий за [«Театр»](/?hex={OTHER_CELL}#map)."
    )
    lookup.assert_awaited_once_with([CELL, OTHER_CELL])


def test_unconfigured_geocoder_does_not_send_requests(monkeypatch):
    monkeypatch.setattr(hex_addresses.settings, "GEOAPIFY_API_KEY", SecretStr(""))
    def unexpected_client(**options):
        raise AssertionError("Request without a configured key")

    monkeypatch.setattr(hex_addresses.httpx, "AsyncClient", unexpected_client)

    assert asyncio.run(hex_addresses.get_hex_addresses([CELL])) == {}
