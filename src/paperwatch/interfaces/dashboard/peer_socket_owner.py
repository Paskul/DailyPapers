"""Which local account owns the other end of a loopback TCP connection (Linux only).

`tailscale serve` proxies the tailnet to the dashboard on loopback and adds the visitor's login in a header. Any
other local process could open a loopback connection and send that header itself, and Tailscale documents no way for
a backend to tell its requests apart. The one local proof is the owner of the connecting socket: the kernel lists
every TCP socket with its owner's uid in /proc/net/tcp and /proc/net/tcp6. For a connection from peer P to our
socket S there are two rows; the peer's row has P as its local address and S as its remote address.

Only an established socket that a process still holds counts: a socket its process has closed stays in the table
for a while (FIN_WAIT, TIME_WAIT) with uid 0 and inode 0, and must not pass for one of root's.

The tables are kernel output, but their absence (another platform, a sandbox that hides /proc) or an unexpected shape
must never raise: every failure answers None, which the caller treats as "not proved".
"""

from __future__ import annotations

import ipaddress
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PROC_NET_TCP_TABLES = (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))
MAXIMUM_TABLE_BYTES = 64 * 1024 * 1024  # a machine with a million sockets; more is not a table we should parse
ESTABLISHED_STATE = "01"  # include/net/tcp_states.h


@dataclass(frozen=True)
class ConnectionEnds:
    """One TCP connection as the server sees it: the peer's address and port, and the server socket's own."""

    peer_address: str
    peer_port: int
    local_address: str
    local_port: int


def tcp_tables_are_readable(tables: Iterable[Path] = PROC_NET_TCP_TABLES) -> bool:
    """Whether this platform lists TCP sockets with their owners where this process can read them."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        return any(table.is_file() and table.open("rb").read(1) != b"" for table in tables)
    except OSError:
        return False


def peer_socket_owner_uid(
    connection: ConnectionEnds, tables: Iterable[Path] = PROC_NET_TCP_TABLES, *, byte_order: str = sys.byteorder
) -> int | None:
    """The uid owning the peer's end of `connection`, or None when it cannot be established."""
    try:
        peer = (_canonical_address(connection.peer_address), connection.peer_port)
        local = (_canonical_address(connection.local_address), connection.local_port)
    except ValueError:
        return None
    for table in tables:
        try:
            with table.open("rb") as table_file:
                content = table_file.read(MAXIMUM_TABLE_BYTES + 1)
        except OSError:
            continue
        if len(content) > MAXIMUM_TABLE_BYTES:
            continue
        owner = _find_owner(content.decode("ascii", "replace"), peer, local, byte_order)
        if owner is not None:
            return owner
    return None


def _canonical_address(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """The address, with an IPv4-mapped IPv6 address as the IPv4 address it maps (both tables may list one)."""
    parsed = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def _decode_endpoint(text: str, byte_order: str) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int]:
    """'0100007F:1F90' or a 32-digit IPv6 form: the kernel prints each 32-bit word of the address in host order."""
    address_hex, port_hex = text.split(":")
    raw = bytes.fromhex(address_hex)
    if len(raw) not in (4, 16):
        raise ValueError("not an address")
    if byte_order == "little":
        raw = b"".join(raw[index : index + 4][::-1] for index in range(0, len(raw), 4))
    address = ipaddress.ip_address(raw)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address, int(port_hex, 16)


def _find_owner(
    table_text: str,
    peer: tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int],
    local: tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int],
    byte_order: str,
) -> int | None:
    for line in table_text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 10 or fields[3] != ESTABLISHED_STATE or fields[9] == "0":
            continue
        try:
            row_local = _decode_endpoint(fields[1], byte_order)
            row_remote = _decode_endpoint(fields[2], byte_order)
            if row_local == peer and row_remote == local:
                return int(fields[7])
        except ValueError:
            continue
    return None
