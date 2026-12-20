"""`paperwatch doctor`'s dashboard lines: what visitors may read, and how the dashboard recognizes the operator."""

from __future__ import annotations

from paperwatch.app.context import AppContext
from paperwatch.config.dashboard_defaults import DEFAULT_LISTEN_ADDRESS
from paperwatch.config.sections.dashboard import operator_token_path
from paperwatch.core.clock import utc_now
from paperwatch.interfaces.cli.commands.check_results import PASS, WARN, CheckResult
from paperwatch.interfaces.dashboard.operator_identity import IdentityMethod, OperatorAuthenticator, describe_sign_in


def check_dashboard_sign_in(app: AppContext) -> list[CheckResult]:
    """Described for a dashboard on loopback (the default listen address); on a Tailscale address the identity header
    is always ignored."""
    authenticator = OperatorAuthenticator(
        app.config.dashboard,
        token_path=operator_token_path(app.config.state_dir),
        listens_on_loopback_only=True,
        clock=utc_now,
    )
    viewers_line, identity_line, token_line = describe_sign_in(authenticator)
    identity_verdict = (
        WARN if authenticator.identity.method in (IdentityMethod.UNCHECKED, IdentityMethod.IGNORED) else PASS
    )
    return [
        CheckResult("dashboard", "viewers", PASS, viewers_line.removeprefix("viewers: ")),
        CheckResult(
            "dashboard",
            "tailscale identity",
            identity_verdict,
            identity_line.removeprefix("operator by Tailscale identity: ")
            + f" (as for a dashboard on {DEFAULT_LISTEN_ADDRESS})",
        ),
        CheckResult("dashboard", "token", PASS, token_line.removeprefix("operator by token: ")),
    ]
