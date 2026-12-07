"""
Збірка GeoJSON маршрутів для вибраного гексагона.
Тут лише чисті функції: без БД і без FastAPI, тому їх легко перевірити окремо.
"""
import json
import re
from collections import defaultdict

TRAVELTIME_TRANSIT_COLORS = (
    "#2563EB",
    "#DB2777",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
)
# EasyWay uses prefixes such as А, Т and Тр and a Cyrillic а suffix.
_NUMBER_TOKEN = r"(?:[АAТT]|[ТT][Рr])?\s*(\d{1,3}[A-ZА]?)"
_ROUTE_NUMBER = re.compile(r"(?<!\w)" + _NUMBER_TOKEN + r"(?!\w)", re.IGNORECASE)
_TRANSIT_NUMBER_IN_DIRECTIONS = re.compile(
    r"\b(?:bus|tram|trolleybus|minibus|marshrutka)\s+(?:№\s*)?" + _NUMBER_TOKEN + r"(?!\w)",
    re.IGNORECASE,
)


def transit_mode(part: dict) -> str:
    mode = str(part.get("mode") or part.get("type") or "").lower()
    if mode in {"walk", "walking", "pedestrian", "car"}:
        return mode
    line = str(part.get("line") or part.get("route_number") or "").strip().lower()
    if re.fullmatch(r"(?:[аa]\s*\d{1,3}[аa]?|\d{1,3}[аa])", line):
        return "bus"
    description = " ".join((mode, line, str(part.get("directions") or "").lower()))
    if "trolley" in description or "тролейбус" in description or re.match(r"^(?:тр|tr)\s*\d", line):
        return "trolleybus"
    if any(word in description for word in ("tram", "трамвай", "light_rail", "light rail")) or re.match(r"^[тt]\s*\d", line):
        return "tram"
    return mode


def route_number_key(number: str) -> str:
    return number.upper().replace("А", "A").lstrip("0")


def transit_route_number(part: dict) -> str | None:
    for key in ("line", "route_number", "route", "name"):
        value = part.get(key)
        if value is not None:
            match = _ROUTE_NUMBER.search(str(value))
            if match:
                return match.group(1).upper()
    directions = part.get("directions")
    if isinstance(directions, str):
        match = _TRANSIT_NUMBER_IN_DIRECTIONS.search(directions)
        if match:
            return match.group(1).upper()
    return None


def hex_boundary_to_wkt(boundary) -> str:
    """
    boundary: [(lat, lng), ...], як повертає h3.cell_to_boundary().
    Повертає WKT-полігон у порядку (lng lat) із замкненим кільцем.
    """
    ring = [(lng, lat) for lat, lng in boundary]
    if len(ring) < 3:
        raise ValueError("hex boundary must have at least 3 points")
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return "POLYGON((" + ", ".join(f"{lng} {lat}" for lng, lat in ring) + "))"


def _line_coords(geojson) -> list:
    """Координати з ST_AsGeoJSON (рядок або dict). Порожній список, якщо геометрії немає."""
    if not geojson:
        return []
    geom = json.loads(geojson) if isinstance(geojson, str) else geojson
    kind, coords = geom.get("type"), geom.get("coordinates")
    if kind == "LineString":
        return coords or []
    if kind == "MultiLineString":
        return [p for part in (coords or []) for p in part]
    return []


def _extend(target: list, points, precision: int = 6) -> None:
    """Додає точки в лінію, пропускаючи дубль на стику двох сегментів."""
    for p in points:
        pt = [round(p[0], precision), round(p[1], precision)]
        if not target or target[-1] != pt:
            target.append(pt)


def build_hex_routes_geojson(routes: list, segment_rows: list, fallback_points: list) -> dict:
    """
    routes:          [{"id", "name", "external_id"}]
    segment_rows:    [{"route_id", "sequence_order", "geojson"}]  сегменти маршрутів (geojson може бути None)
    fallback_points: [{"route_id", "stop_order", "lat", "lng"}]   зупинки, якщо в маршруту немає сегментів

    Повертає FeatureCollection: один LineString на маршрут (довжиною менше 2 точок пропускаємо).
    """
    segs = defaultdict(list)
    for r in segment_rows:
        if r.get("geojson"):
            segs[r["route_id"]].append((r["sequence_order"], r["geojson"]))

    stops = defaultdict(list)
    for p in fallback_points:
        if p["lat"] is not None and p["lng"] is not None:
            stops[p["route_id"]].append((p["stop_order"], p["lng"], p["lat"]))

    features = []
    for r in sorted(routes, key=lambda x: x["id"]):
        coords, source = [], "segments"
        for _, geojson in sorted(segs.get(r["id"], []), key=lambda x: x[0]):
            _extend(coords, _line_coords(geojson))

        if len(coords) < 2:
            coords, source = [], "stops"
            _extend(coords, [[lng, lat] for _, lng, lat in sorted(stops.get(r["id"], []))])
        if len(coords) < 2:
            continue

        # name має вигляд "А01: Початкова → Кінцева", external_id: "<route_id>_<напрямок>"
        number = r["name"].split(":", 1)[0].strip()
        ext = r["external_id"]
        direction = ext.rsplit("_", 1)[-1] if "_" in ext else None

        features.append({
            "type": "Feature",
            "properties": {
                "id": r["id"],
                "name": r["name"],
                "number": number,
                "direction": direction,
                "geometry_source": source,
            },
            "geometry": {"type": "LineString", "coordinates": coords},
        })

    return {"type": "FeatureCollection", "features": features}


def build_traveltime_routes_geojson(routes: list[dict]) -> dict:
    """Convert TravelTime route parts into separately styled GeoJSON features."""
    features = []
    transit_section_index = 0
    for route_index, route in enumerate(routes):
        for section_index, section in enumerate(route.get("parts", [])):
            points = section.get("coords") or []
            if not points:
                continue
            coordinates = []
            _extend(coordinates, [[point["lng"], point["lat"]] for point in points], precision=8)
            if len(coordinates) < 2:
                continue

            section_type = section.get("type", "unknown")
            mode = transit_mode(section) or section_type
            is_transit = route.get("transport_mode") == "bus" and mode not in {
                "walk", "walking", "unknown", "pedestrian"
            }
            route_number = transit_route_number(section) if is_transit else None

            color = section.get("color")
            if not (
                isinstance(color, str)
                and len(color) == 7
                and color.startswith("#")
                and all(char in "0123456789abcdefABCDEF" for char in color[1:])
            ):
                if mode in {"walk", "walking", "pedestrian"}:
                    color = "#6B7280"
                elif is_transit:
                    color = TRAVELTIME_TRANSIT_COLORS[
                        transit_section_index % len(TRAVELTIME_TRANSIT_COLORS)
                    ]
                else:
                    color = "#2563EB"

            properties = {
                "transport_mode": route.get("transport_mode"),
                "travel_time_seconds": route.get("travel_time"),
                "mode": mode,
                "section_type": section_type,
                "route_index": route_index,
                "section_index": section_index,
                "color": color,
                "line_style": "dashed" if mode in {"walk", "walking", "pedestrian"} else "solid",
            }
            if is_transit:
                transit_section_index += 1
                if route_number:
                    properties["route_number"] = route_number
                    properties["label"] = route_number
                headsign = section.get("directions")
                if isinstance(headsign, str) and headsign.strip():
                    properties["headsign"] = headsign.strip()

            features.append({
                "type": "Feature",
                "properties": properties,
                "geometry": {"type": "LineString", "coordinates": coordinates},
            })

    return {"type": "FeatureCollection", "features": features}


def route_number_and_direction(name: str, external_id: str) -> tuple[str, str | None]:
    """Той самий розбір, що й у лінії маршруту: номер до двокрапки, напрямок після '_'."""
    number = name.split(":", 1)[0].strip()
    direction = external_id.rsplit("_", 1)[-1] if "_" in external_id else None
    return number, direction


def build_hex_stops_geojson(rows: list) -> dict:
    """
    rows: по рядку на зв'язок зупинка–маршрут
      id, name, lng, lat, in_hex, route_id, route_name, route_external_id

    Одна Point-фіча на фізичну зупинку. routes — лише передані маршрути
    (ті, що гексагон уже показує), без повторів.
    """
    grouped: dict = {}
    for row in rows:
        stop = grouped.get(row["id"])
        if stop is None:
            stop = {
                "id": row["id"],
                "name": row["name"],
                "lng": row["lng"],
                "lat": row["lat"],
                "in_hex": bool(row["in_hex"]),
                "routes": {},
            }
            grouped[row["id"]] = stop
        route_id = row["route_id"]
        if route_id not in stop["routes"]:
            number, direction = route_number_and_direction(
                row["route_name"], row["route_external_id"]
            )
            stop["routes"][route_id] = {
                "id": route_id,
                "number": number,
                "direction": direction,
            }

    features = []
    for stop in sorted(grouped.values(), key=lambda item: item["id"]):
        if stop["lng"] is None or stop["lat"] is None:
            continue
        features.append({
            "type": "Feature",
            "properties": {
                "id": stop["id"],
                "name": stop["name"],
                "in_hex": stop["in_hex"],
                "routes": [stop["routes"][route_id] for route_id in sorted(stop["routes"])],
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(stop["lng"]), 6), round(float(stop["lat"]), 6)],
            },
        })

    return {"type": "FeatureCollection", "features": features}
