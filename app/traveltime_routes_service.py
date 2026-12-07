from datetime import datetime, time, timedelta
import json
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.mobility_transport import LVIV_CENTER, LVIV_VALID_TRANSIT_ROUTE_NUMBERS, mobility_modes
from app.route_geojson import build_traveltime_routes_geojson, route_number_key, transit_mode, transit_route_number

TRAVELTIME_ROUTES_URL = "https://api.traveltimeapp.com/v4/routes"


def _transit_mode(mode: str) -> str:
    if "trolley" in mode:
        return "trolleybus"
    if "tram" in mode:
        return "tram"
    if "minibus" in mode or "marshrutka" in mode:
        return "minibus"
    return "bus"


def _is_valid_transit_route(route: dict[str, Any]) -> bool:
    transit_parts = []
    for part in route.get("parts", []):
        mode = transit_mode(part)
        if mode in {"walk", "walking"} or part.get("type") == "start_end":
            continue
        transit_parts.append(part)
    if not transit_parts:
        return False
    for part in transit_parts:
        number = transit_route_number(part)
        if number is None:
            return False
        mode = transit_mode(part)
        allowed = LVIV_VALID_TRANSIT_ROUTE_NUMBERS[_transit_mode(mode)]
        if mode == "bus":
            allowed = allowed | LVIV_VALID_TRANSIT_ROUTE_NUMBERS["trolleybus"]
        if route_number_key(number) not in allowed:
            return False
    return True


class TravelTimeRouteFormatError(RuntimeError):
    """Raised when TravelTime returns invalid route geometry."""


_BUS_GEOMETRY_SQL = text("""
    WITH requests AS (
        SELECT * FROM jsonb_to_recordset(CAST(:rides AS jsonb)) AS input(
            feature_id integer, number text, mode text, lon1 float8, lat1 float8,
            lon2 float8, lat2 float8
        )
    ), candidates AS (
        SELECT q.*, r.id AS route_id,
               (mode = 'bus' AND upper(left(trim(r.name), 2)) = 'ТР') AS alternate_mode,
               ST_SetSRID(ST_MakePoint(lon1, lat1), 4326)::geography AS boarding,
               ST_SetSRID(ST_MakePoint(lon2, lat2), 4326)::geography AS alighting
        FROM requests q
        JOIN routes r ON r.source = 'easyway'
        CROSS JOIN LATERAL (
            SELECT translate(upper(trim(split_part(r.name, ':', 1))), 'А', 'A') AS label
        ) n
        WHERE n.label
              ~ (CASE mode WHEN 'tram' THEN '^Т' WHEN 'trolleybus' THEN '^ТР'
                     WHEN 'bus' THEN '^(A|ТР)' ELSE '^A' END || '0*' || number || '$')
           OR (mode = 'bus' AND number IN ('1A', '3A', '6A')
               AND n.label ~ ('^A0*' || rtrim(number, 'A') || '$')
               AND NOT EXISTS (
                   SELECT 1 FROM routes exact
                   WHERE exact.source = r.source
                     AND translate(upper(trim(split_part(exact.name, ':', 1))), 'А', 'A')
                         ~ ('^A0*' || number || '$')
               ))
    ), ordered AS (
        SELECT g.*, lag(end_stop_id) OVER w AS previous_end,
               lag(sequence_order) OVER w AS previous_order
        FROM route_segment_geometries g
        WHERE route_id IN (SELECT route_id FROM candidates)
        WINDOW w AS (PARTITION BY route_id ORDER BY sequence_order)
    ), segments AS MATERIALIZED (
        SELECT ordered.*, count(*) FILTER (
            WHERE start_stop_id IS DISTINCT FROM previous_end
               OR sequence_order <> previous_order + 1
        ) OVER (PARTITION BY route_id ORDER BY sequence_order) AS connected_part
        FROM ordered
    ), spans AS (
        SELECT DISTINCT ON (c.feature_id) c.feature_id, c.route_id,
               a.sequence_order AS first_segment, b.sequence_order AS last_segment
        FROM candidates c
        JOIN segments a ON a.route_id = c.route_id
        JOIN stops origin ON origin.id = a.start_stop_id
        JOIN segments b ON b.route_id = c.route_id AND b.connected_part = a.connected_part
                       AND b.sequence_order >= a.sequence_order
        JOIN stops dest ON dest.id = b.end_stop_id
        WHERE ST_DWithin(origin.geom, c.boarding, 80)
          AND ST_DWithin(dest.geom, c.alighting, 80)
        ORDER BY c.feature_id,
                 ST_Distance(origin.geom, c.boarding) + ST_Distance(dest.geom, c.alighting),
                 c.alternate_mode, b.sequence_order - a.sequence_order, c.route_id, a.sequence_order
    )
    SELECT spans.feature_id, ST_AsGeoJSON(s.geom::geometry, 6) AS geojson
    FROM spans JOIN segments s ON s.route_id = spans.route_id
      AND s.sequence_order BETWEEN first_segment AND last_segment
    ORDER BY spans.feature_id, s.sequence_order
""")


async def use_route_specific_bus_geometry(
    collections: list[dict[str, Any]], db: AsyncSession,
) -> None:
    transit_features = set()
    geometries = []
    rides = []
    for collection in collections:
        for feature in collection.get("features", []):
            props = feature["properties"]
            number = props.get("route_number")
            mode = str(props.get("mode", "")).lower()
            if props.get("transport_mode") != "bus" or props.get("line_style") == "dashed":
                continue
            transit_features.add(id(feature))
            if not number:
                continue
            mode = _transit_mode(mode)
            # A fallback itinerary may contain a line outside the scheduling allowlist.
            # Match its actual segments too, using the same direction and stop checks.
            number = route_number_key(number)
            if not number:
                continue
            geometry = feature["geometry"]
            coords = geometry["coordinates"]
            if len(coords) < 2:
                continue
            rides.append(dict(feature_id=len(geometries), number=number, mode=mode,
                              lon1=coords[0][0], lat1=coords[0][1],
                              lon2=coords[-1][0], lat2=coords[-1][1]))
            geometries.append(feature)
    rows = ()
    if rides:
        result = await db.execute(_BUS_GEOMETRY_SQL, {"rides": json.dumps(rides)})
        rows = result.mappings()
    paths = {}
    for row in rows:
        points = json.loads(row["geojson"])["coordinates"]
        path = paths.setdefault(row["feature_id"], [])
        for point in points:
            if not path or point != path[-1]:
                path.append(point)
    for feature_id, path in paths.items():
        if len(path) >= 2:
            feature = geometries[feature_id]
            feature["geometry"]["coordinates"] = path
            feature["properties"]["geometry_source"] = "gtfs"
            transit_features.discard(id(feature))
    for collection in collections:
        collection["features"] = [f for f in collection["features"] if id(f) not in transit_features]


def _route_departure_times() -> list[datetime]:
    zone = ZoneInfo("Europe/Kyiv")
    now = datetime.now(zone)
    departures = []
    for hour in (9, 14, 18):
        departure = datetime.combine(now.date(), time(hour), zone)
        if departure <= now:
            departure += timedelta(days=1)
        departures.append(departure)
    return departures


def _routes_from_response(payload: dict[str, Any]) -> list[tuple[dict[str, Any], float]]:
    found = []
    for result in payload.get("results", []):
        for location in result.get("locations", []):
            if location.get("id") != "destination":
                continue
            for prop in location.get("properties", []):
                route = prop.get("route")
                if isinstance(route, dict) and route.get("parts"):
                    seconds = prop.get("travel_time", route.get("travel_time"))
                    if not isinstance(seconds, (int, float)):
                        seconds = float("inf")
                    found.append((route, float(seconds)))
    return found


async def get_traveltime_routes(
    h3_id: str,
    origin: tuple[float, float],
    transportation: str = "bus",
    destination: tuple[float, float] = LVIV_CENTER,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    if not settings.TRAVELTIME_API_KEY or not settings.TRAVELTIME_APP_ID:
        raise RuntimeError("TravelTime API credentials are not configured")

    headers = {
        "Content-Type": "application/json",
        "X-Application-Id": settings.TRAVELTIME_APP_ID,
        "X-Api-Key": settings.TRAVELTIME_API_KEY,
    }
    routes: list[dict[str, Any]] = []
    scheduled_departures = _route_departure_times()
    async with httpx.AsyncClient(timeout=60.0) as client:
        for mode in mobility_modes(transportation):
            transport_type = "public_transport" if mode == "bus" else "driving"
            choices_for_schedule = []
            for scheduled_departure in scheduled_departures:
                first_route = None
                chosen_route = None
                retry_count = 5 if mode == "bus" else 0
                for retry in range(retry_count + 1):
                    departure_time = scheduled_departure + timedelta(minutes=15 * retry)
                    departure_search = {
                        "id": f"route-{mode}-{scheduled_departure.hour}-{retry}",
                        "departure_location_id": "origin",
                        "arrival_location_ids": ["destination"],
                        "departure_time": departure_time.isoformat(timespec="seconds"),
                        "transportation": {"type": transport_type},
                        "properties": ["route", "travel_time"],
                    }
                    payload = {
                        "locations": [
                            {"id": "origin", "coords": {"lat": origin[0], "lng": origin[1]}},
                            {"id": "destination", "coords": {"lat": destination[0], "lng": destination[1]}},
                        ],
                        "departure_searches": [departure_search],
                    }
                    response = await client.post(
                        TRAVELTIME_ROUTES_URL, headers=headers, json=payload
                    )
                    response.raise_for_status()
                    try:
                        candidates = _routes_from_response(response.json())
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise TravelTimeRouteFormatError("TravelTime returned invalid route data") from exc
                    if candidates and first_route is None:
                        first_route = candidates[0]
                    valid_candidates = [
                        candidate for candidate in candidates
                        if mode != "bus" or _is_valid_transit_route(candidate[0])
                    ]
                    if valid_candidates:
                        chosen_route = min(valid_candidates, key=lambda candidate: candidate[1])
                        break
                chosen_route = chosen_route or first_route
                if chosen_route is not None:
                    choices_for_schedule.append(chosen_route)

            if choices_for_schedule:
                route, seconds = min(choices_for_schedule, key=lambda candidate: candidate[1])
                routes.append({"transport_mode": mode, "travel_time": seconds, **route})

    try:
        geojson = build_traveltime_routes_geojson(routes)
    except (KeyError, TypeError, ValueError) as exc:
        raise TravelTimeRouteFormatError("TravelTime API returned invalid route geometry") from exc
    if db is not None:
        await use_route_specific_bus_geometry([geojson], db)
    return {"h3_id": h3_id, "routes": geojson}
