"""`paperwatch requests list|apply`: the requests made from the dashboard page.

    paperwatch requests list [--status pending] [--limit 20]   # newest first, with their outcome
    paperwatch requests apply                                  # apply the pending ones now, in order

The scheduler, the worker, and `collect`, `work` and `report` apply pending requests on their own; `apply` is for
doing it by hand. Runs under the no-network egress policy. Payloads are not printed (one may hold a private topic
question); control characters are removed from every printed value.
"""

from __future__ import annotations

import argparse

from paperwatch.app.context import AppContext
from paperwatch.app.operator_requests import apply_pending_operator_requests, operator_request_settings
from paperwatch.interfaces.cli.commands.feedback_command import printable_text
from paperwatch.storage.request_inbox import (
    OperatorRequestStatus,
    load_operator_request_page,
    open_request_inbox_read_only,
)

MAXIMUM_LISTED_REQUESTS = 500


def run_requests_command(app: AppContext, arguments: argparse.Namespace) -> int:
    settings = operator_request_settings(app)
    if arguments.requests_action == "apply":
        applied = apply_pending_operator_requests(app.connection, settings)
        if not applied:
            print("no pending requests (or another process is applying them right now)")
        for applied_request in applied:
            print(
                f"#{applied_request.request_id} {applied_request.kind}: {applied_request.status.value}: "
                f"{printable_text(applied_request.result_message, 300)}"
            )
        return 0
    inbox = open_request_inbox_read_only(settings.inbox_path)
    if inbox is None:
        print("no requests: nobody has asked for anything from the dashboard yet")
        return 0
    try:
        requests = load_operator_request_page(
            inbox,
            status=OperatorRequestStatus(arguments.status) if arguments.status else None,
            before_request_id=None,
            limit=max(1, min(arguments.limit, MAXIMUM_LISTED_REQUESTS)),
        )
    finally:
        inbox.close()
    if not requests:
        print("no requests")
    for request in requests:
        outcome = f" -> {printable_text(request.result_message, 200)}" if request.result_message else ""
        print(
            f"#{request.request_id} {request.requested_at} {printable_text(request.requested_by, 80)} "
            f"{request.kind} [{request.status.value}]{outcome}"
        )
    return 0
