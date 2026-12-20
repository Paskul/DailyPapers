"""The dashboard's defaults and the rule for its listen address, apart from the server: the CLI's argument parser shows
them in `--help`, the settings file checks the address, and neither may import the server and its snapshot code (that
takes a large share of a second)."""

from __future__ import annotations

import ipaddress

from paperwatch.core.errors import ConfigurationError

DEFAULT_PORT = 8765
DEFAULT_LISTEN_ADDRESS = "127.0.0.1"
DEFAULT_HISTORY_HOURS = 24.0  # how far back the page looks unless it asks for another window
TAILSCALE_NETWORKS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def validate_listen_address(listen_address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Loopback, or a Tailscale address (100.64.0.0/10, fd7a:115c:a1e0::/48). Everything else is refused."""
    try:
        address = ipaddress.ip_address(listen_address)
    except ValueError:
        raise ConfigurationError(
            f"dashboard listen address '{listen_address}' is not an IP address",
            operator_hint="use 127.0.0.1 (default) or this machine's Tailscale address (`tailscale ip -4`)",
        ) from None
    if address.is_loopback or any(address in network for network in TAILSCALE_NETWORKS):
        return address
    raise ConfigurationError(
        f"the dashboard serves only on loopback or a Tailscale address, not {listen_address}",
        operator_hint="to view it from another machine, use an SSH tunnel "
        "(ssh -L 8765:127.0.0.1:8765 <this host>) or this machine's Tailscale "
        "address",
    )
