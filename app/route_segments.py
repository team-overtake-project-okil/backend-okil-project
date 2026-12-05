"""Ordered route geometry shared by the full-line and journey map layers."""

# Older imports only have geometry shared by stop pair. Prefer the shape
# for this particular direction and sequence whenever it is available.
ORDERED_ROUTE_SEGMENTS = """
    SELECT route_id, sequence_order, start_stop_id, end_stop_id, geom
    FROM route_segment_geometries
    UNION ALL
    SELECT l.route_id, l.sequence_order, s.start_stop_id, s.end_stop_id, s.geom
    FROM route_segment_links l
    JOIN route_segments s ON s.id = l.segment_id
    WHERE NOT EXISTS (
        SELECT 1 FROM route_segment_geometries g
        WHERE g.route_id = l.route_id AND g.sequence_order = l.sequence_order
    )
"""
