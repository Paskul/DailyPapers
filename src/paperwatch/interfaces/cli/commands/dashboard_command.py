"""`paperwatch dashboard [ACTION]`: the web dashboard of what paperwatch is doing, has found, and plans to do.

    paperwatch --home /srv/paperwatch dashboard                 # serve it on http://127.0.0.1:8765
    paperwatch --home /srv/paperwatch dashboard --json          # one snapshot on stdout, then exit
    paperwatch --home /srv/paperwatch dashboard token           # print a new operator token (ends every session)
    paperwatch --home /srv/paperwatch dashboard sign-out-everywhere
    paperwatch --home /srv/paperwatch dashboard token-off       # nobody can sign in with a token any more

`monitor` is the old name of this command and still works.

Run it as the operator (a member of the shared state group). It opens the main database read-only, reads the
installed timer files and `systemctl show`, and writes only the request inbox (state/inbox/requests.sqlite3) when a
signed-in operator asks for a change. It accepts a database of an older or newer paperwatch schema. To view it from
another machine, tunnel the port over SSH (`ssh -L 8765:127.0.0.1:8765 <host>`), serve it on this machine's
Tailscale address (`--listen-address $(tailscale ip -4)`), or put `tailscale serve` in front of it; it refuses every
other address. Under a name other than localhost or the listen address (a MagicDNS or host name), the page opens
only when that name is allowed: `--allow-host NAME` or `[dashboard] allowed_host_names`. Run the token actions as the
same account as the dashboard: the token file is readable by it only. At start it prints what visitors may read and
how an operator is recognized ([dashboard] in config.toml).
"""

from __future__ import annotations

import argparse
import json
import sys

from paperwatch.config import AppConfig
from paperwatch.config.sections.dashboard import operator_token_path
from paperwatch.interfaces.cli.commands.stop_signals import end_like_ctrl_c_on_sigterm
from paperwatch.interfaces.dashboard.dashboard_server import SnapshotProvider, create_dashboard_server
from paperwatch.interfaces.dashboard.operator_identity import IdentityMethod, OperatorAuthenticator, describe_sign_in
from paperwatch.interfaces.dashboard.operator_token_file import (
    create_operator_token,
    end_every_session,
    remove_operator_token,
)


def run_dashboard_command(app_config: AppConfig, arguments: argparse.Namespace) -> int:
    action = getattr(arguments, "dashboard_action", "serve")
    if action != "serve":
        return _run_token_action(app_config, action)
    snapshot_provider = SnapshotProvider(app_config, default_history_hours=arguments.history_hours)
    if arguments.print_json:
        json.dump(
            snapshot_provider.build(arguments.history_hours), sys.stdout, indent=1, ensure_ascii=False, default=str
        )
        print()
        return 0
    server = create_dashboard_server(
        app_config,
        listen_address=arguments.listen_address,
        port=arguments.port,
        extra_host_names=tuple(arguments.extra_host_names),
        snapshot_provider=snapshot_provider,
    )
    host_text = f"[{server.server_name}]" if ":" in server.server_name else server.server_name
    print(f"paperwatch dashboard: http://{host_text}:{server.server_port}/  (Ctrl+C stops it)", flush=True)
    authenticator: OperatorAuthenticator = server.authenticator  # type: ignore[attr-defined]
    for line in describe_sign_in(authenticator):
        print(f"  {line}", flush=True)
    if server.server_name.startswith("127.") or server.server_name == "::1":
        tunnel_warning = (
            " (with the Tailscale header believed from any local connection, everyone who can use that tunnel is the "
            "operator)"
            if authenticator.identity.method is IdentityMethod.UNCHECKED
            else ""
        )
        print(
            f"  from another machine: ssh -L {server.server_port}:127.0.0.1:{server.server_port} <this host>, "
            f"then open http://localhost:{server.server_port}/{tunnel_warning}",
            flush=True,
        )
    end_like_ctrl_c_on_sigterm()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _run_token_action(app_config: AppConfig, action: str) -> int:
    token_path = operator_token_path(app_config.state_dir)
    if action == "token":
        token = create_operator_token(token_path)
        print("New operator token (shown once; every earlier sign-in has ended):")
        print(token)
        print(f"Only its salted hash is stored, in {token_path}. Paste the token into the dashboard's sign-in field.")
        return 0
    if action == "sign-out-everywhere":
        if not end_every_session(token_path):
            print("token sign-in is off (no operator token); nothing to end")
            return 1
        print("every dashboard session has ended; the token stays valid for signing in again")
        return 0
    if remove_operator_token(token_path):
        print("token sign-in is off; every token session has ended")
    else:
        print("token sign-in was already off")
    return 0
