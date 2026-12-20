"""What the day's candidate budget counts: the papers admitted since a moment, by the route that found them."""

from __future__ import annotations

import sqlite3


def list_origin_routes_of_papers_discovered_since(connection: sqlite3.Connection, since_timestamp: str) -> list[str]:
    """The discovery route of every paper first seen at or after the timestamp (one entry per paper)."""
    return [
        row["origin_route"]
        for row in connection.execute("SELECT origin_route FROM papers WHERE discovered_at >= ?", (since_timestamp,))
    ]
