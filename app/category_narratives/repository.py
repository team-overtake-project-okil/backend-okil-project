"""Read counts and nearest distances in one query, without computing scores."""
import math

from sqlalchemy import text

# Same local straight-line approximation as the existing Lviv scoring job.
METERS_PER_LAT = 111139.0
METERS_PER_LON = METERS_PER_LAT * math.cos(math.radians(49.84))
DISTANCE = """sqrt(
    power((ST_Y(o.geom::geometry) - h.lat) * :meters_lat, 2) +
    power((ST_X(o.geom::geometry) - h.lon) * :meters_lon, 2)
)"""
ORIGIN = """SELECT h3_id::text AS h3_id, ST_Y(geom::geometry) lat, ST_X(geom::geometry) lon
             FROM hex_table WHERE h3_id::text = ANY(:hex_ids)"""


async def fetch_type_accessibility(db, h3_id):
    return await fetch_type_accessibility_many(db, [h3_id])


async def fetch_type_accessibility_many(db, hex_ids):
    # Count within r1, not within an unrelated larger search radius.
    # For parks, strip the final grid-point index from the park importer ID.
    statement = text(f"""
        WITH origin AS ({ORIGIN}), configs AS (
            SELECT type, category, radius_of_influence_1 AS r1
            FROM point_types
        ), objects AS (
            SELECT type, geom,
                   CASE
                       WHEN type = 'park'
                            AND source = 'lviv_city_council_parks'
                            AND external_id ~ '^park_[0-9a-f]{{12}}(_[0-9]+)?_[0-9]+$'
                       THEN regexp_replace(external_id, '_[0-9]+$', '')
                       ELSE CAST(id AS text)
                   END AS entity_key
            FROM points WHERE type <> 'gtfs_stop'
            UNION ALL
            SELECT 'gtfs_stop' AS type, geom, CAST(id AS text) AS entity_key
            FROM stops
        )
        SELECT h.h3_id, pt.type, pt.category, pt.r1,
               stats.nearest_point_dist_m, stats.num_objects_in_radius
        FROM configs pt CROSS JOIN origin h
        LEFT JOIN LATERAL (
            SELECT min(d.distance_m) nearest_point_dist_m,
                   count(DISTINCT d.entity_key) FILTER (WHERE d.distance_m <= pt.r1) num_objects_in_radius
            FROM (
                SELECT {DISTANCE} distance_m, o.entity_key
                FROM objects o WHERE o.type = pt.type
            ) d
        ) stats ON TRUE
        ORDER BY pt.category, pt.type
    """)
    result = await db.execute(statement, {
        "hex_ids": hex_ids, "meters_lat": METERS_PER_LAT, "meters_lon": METERS_PER_LON,
    })
    return [dict(row) for row in result.mappings().all()]
