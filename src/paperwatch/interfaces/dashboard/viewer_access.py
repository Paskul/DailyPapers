"""Which answers a visitor who is not signed in as the operator may read, at each `[dashboard] viewer_access` level.

Every JSON answer of the dashboard passes `refuse_unless_readable` before its view runs (dashboard_api.py: the
/api/v1/ routes and the older /api/snapshot). The table names the lowest level at which a viewer may read a route;
a route missing from it is for an operator only, so a new endpoint is private until someone decides otherwise.
The page itself (index.html, scripts, style sheet) and /healthz carry no data and are served at every level.
"""

from __future__ import annotations

from http import HTTPStatus

from paperwatch.config.sections.dashboard import ViewerAccess
from paperwatch.interfaces.dashboard.api_values import ApiRefusal, Viewer

SNAPSHOT_ROUTE = "snapshot"  # /api/snapshot
LEVEL_ORDER = {ViewerAccess.NONE: 0, ViewerAccess.STATUS: 1, ViewerAccess.RESULTS: 2}
# route (an /api/v1/ path, or "<collection>/*" for one item) -> the lowest viewer access that may read it
LOWEST_LEVEL_BY_ROUTE: dict[str, ViewerAccess] = {
    "session": ViewerAccess.NONE,
    "status": ViewerAccess.STATUS,
    "overview": ViewerAccess.RESULTS,
    "reports": ViewerAccess.RESULTS,
    "reports/*": ViewerAccess.RESULTS,
    "papers": ViewerAccess.RESULTS,
    "papers/*": ViewerAccess.RESULTS,
    "topics": ViewerAccess.RESULTS,
    "topics/*": ViewerAccess.RESULTS,
    "activity": ViewerAccess.RESULTS,
    "activity/log": ViewerAccess.RESULTS,
    "activity/jobs": ViewerAccess.RESULTS,
    "activity/providers": ViewerAccess.RESULTS,
    "models": ViewerAccess.RESULTS,
    "quality": ViewerAccess.RESULTS,
    "requests": ViewerAccess.RESULTS,
    "requests/*": ViewerAccess.RESULTS,
    SNAPSHOT_ROUTE: ViewerAccess.RESULTS,
}


def viewer_may_read(route: str, viewer: Viewer, viewer_access: ViewerAccess) -> bool:
    if viewer.is_operator:
        return True
    lowest = LOWEST_LEVEL_BY_ROUTE.get(route)
    return lowest is not None and LEVEL_ORDER[viewer_access] >= LEVEL_ORDER[lowest]


def refuse_unless_readable(route: str, viewer: Viewer, viewer_access: ViewerAccess) -> None:
    """401 `sign_in_required` unless this viewer may read `route` at this level."""
    if not viewer_may_read(route, viewer, viewer_access):
        raise ApiRefusal(
            HTTPStatus.UNAUTHORIZED,
            "sign_in_required",
            "sign in as the operator to see this (this dashboard shows visitors "
            + {
                ViewerAccess.NONE: "nothing",
                ViewerAccess.STATUS: "only its status",
                ViewerAccess.RESULTS: "its results",
            }[viewer_access]
            + ")",
        )
