"""The offline guard: the lab may talk only to the local machine.

An audit hook vets every socket connect, send-to and name lookup made through Python, whatever
library makes it. Anything that is not loopback (or a Unix-domain socket) is refused with
``NetworkBlockedError`` before a packet leaves, and recorded. Audit hooks cannot be removed, so
once installed the guard stays on for the life of the process.
"""

from __future__ import annotations

import ipaddress
import socket
import sys
import threading
from typing import Any

from ai_goblin_gamer.core.errors import NetworkBlockedError

_LOCAL_NAMES = frozenset({"localhost"})
_INET_FAMILIES = frozenset({socket.AF_INET, socket.AF_INET6})
_LOCAL_FAMILIES = frozenset(f for f in (getattr(socket, "AF_UNIX", None),) if f is not None)

_lock = threading.Lock()
_state = {"installed": False}
_violations: list[str] = []


def is_local_address(host: object) -> bool:
    """True only for loopback addresses and the name ``localhost``."""
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except UnicodeDecodeError:
            return False
    if not isinstance(host, str) or not host:
        return False
    if host.lower() in _LOCAL_NAMES:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def violations() -> tuple[str, ...]:
    """Every outside connection attempt refused so far in this process."""
    with _lock:
        return tuple(_violations)


def is_installed() -> bool:
    return _state["installed"]


def _refuse(what: str) -> None:
    with _lock:
        _violations.append(what)
    raise NetworkBlockedError(
        f"blocked {what}: AI Goblin Gamer works offline and may only connect to this computer"
    )


def _check_socket_address(event: str, sock: Any, address: Any) -> None:
    family = getattr(sock, "family", None)
    if family in _LOCAL_FAMILIES:
        return
    if family not in _INET_FAMILIES:
        _refuse(f"{event} on unsupported socket family {family!r}")
    host = address[0] if isinstance(address, tuple) and address else address
    if not is_local_address(host):
        _refuse(f"{event} to {host!r}")


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if not event.startswith("socket."):
        return
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        _check_socket_address(event, args[0], args[1])
    elif event == "socket.getaddrinfo":
        host = args[0]
        if host is not None and not is_local_address(host):
            _refuse(f"name lookup of {host!r}")
    elif event in ("socket.gethostbyname", "socket.gethostbyaddr"):
        if not is_local_address(args[0]):
            _refuse(f"name lookup of {args[0]!r}")
    elif event == "socket.getnameinfo":
        sockaddr = args[0]
        host = sockaddr[0] if isinstance(sockaddr, tuple) and sockaddr else sockaddr
        if not is_local_address(host):
            _refuse(f"name lookup of {host!r}")


def install() -> None:
    """Install the guard for this process. Safe to call more than once."""
    with _lock:
        if _state["installed"]:
            return
        sys.addaudithook(_hook)
        _state["installed"] = True
