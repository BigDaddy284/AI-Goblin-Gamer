"""Proof that the lab cannot reach anything but this computer."""

from __future__ import annotations

import ast
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

import ai_goblin_gamer  # noqa: F401 - importing installs the guard
from ai_goblin_gamer.core import NetworkBlockedError, offline

OUTSIDE_IP = "203.0.113.7"  # documentation range: never routable
OUTSIDE_NAME = "example.com"
SRC = Path(__file__).resolve().parents[3] / "src" / "ai_goblin_gamer"


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.5.6.7", "::1", "::ffff:127.0.0.1", "localhost", "LocalHost", b"127.0.0.1"],
)
def test_local_addresses(host: object) -> None:
    assert offline.is_local_address(host)


@pytest.mark.parametrize(
    "host",
    [
        OUTSIDE_IP,
        "8.8.8.8",
        "10.0.0.1",
        "192.168.1.10",
        "0.0.0.0",
        "",
        OUTSIDE_NAME,
        "localhost.example.com",
        "fe80::1%eth0",
        "2001:db8::1",
        None,
        127,
        b"\xff",
    ],
)
def test_outside_addresses(host: object) -> None:
    assert not offline.is_local_address(host)


def test_installed_on_import_and_idempotent() -> None:
    assert offline.is_installed()
    offline.install()
    offline.install()
    assert offline.is_installed()


def test_local_tcp_works() -> None:
    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    received: list[bytes] = []

    def serve() -> None:
        conn, _ = server.accept()
        with conn:
            received.append(conn.recv(16))

    thread = threading.Thread(target=serve)
    thread.start()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
        client.sendall(b"hello")
    thread.join(5)
    server.close()
    assert received == [b"hello"]


def test_localhost_by_name_allowed() -> None:
    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    with socket.create_connection(("localhost", port), timeout=5):
        pass
    server.close()


def test_outside_tcp_blocked_immediately_and_recorded() -> None:
    before = len(offline.violations())
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    started = time.monotonic()
    with sock, pytest.raises(NetworkBlockedError, match=OUTSIDE_IP):
        sock.connect((OUTSIDE_IP, 80))
    assert time.monotonic() - started < 1.0
    assert len(offline.violations()) == before + 1
    assert OUTSIDE_IP in offline.violations()[-1]


def test_outside_connect_ex_blocked() -> None:
    with socket.socket() as sock, pytest.raises(NetworkBlockedError):
        sock.connect_ex((OUTSIDE_IP, 443))


def test_outside_name_connect_blocked() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection((OUTSIDE_NAME, 80), timeout=1)


def test_udp() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        with pytest.raises(NetworkBlockedError):
            sock.sendto(b"x", ("8.8.8.8", 53))
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        sock.sendto(b"x", receiver.getsockname())
        receiver.settimeout(5)
        assert receiver.recv(4) == b"x"
        receiver.close()


def test_name_lookups() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo(OUTSIDE_NAME, 80)
    with pytest.raises(NetworkBlockedError):
        socket.gethostbyname(OUTSIDE_NAME)
    with pytest.raises(NetworkBlockedError):
        socket.gethostbyaddr("8.8.8.8")
    assert socket.getaddrinfo("localhost", 80)
    assert socket.getaddrinfo(None, 80)


def test_urllib_blocked() -> None:
    with pytest.raises(Exception) as exc:  # noqa: PT011 - checked below
        urllib.request.urlopen(f"http://{OUTSIDE_NAME}/", timeout=1)
    chain: list[BaseException] = []
    error: BaseException | None = exc.value
    while error is not None:
        chain.append(error)
        error = error.__cause__ or error.__context__ or getattr(error, "reason", None)
        if not isinstance(error, BaseException):
            error = None
    assert any(isinstance(e, NetworkBlockedError) for e in chain), chain


def test_fresh_process_is_guarded() -> None:
    code = (
        "import socket, ai_goblin_gamer\n"
        f"socket.create_connection(('{OUTSIDE_IP}', 80), timeout=5)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode != 0
    assert "NetworkBlockedError" in result.stderr


FORBIDDEN = {
    "urllib.request",
    "urllib3",
    "http.client",
    "requests",
    "httpx",
    "aiohttp",
    "ftplib",
    "smtplib",
    "poplib",
    "imaplib",
    "telnetlib",
    "xmlrpc.client",
    "webbrowser",
    "PySide6.QtNetwork",
    "PySide6.QtNetworkAuth",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtWebChannel",
}


def test_lab_imports_no_internet_clients() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert files
    found: list[str] = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                if any(name == f or name.startswith(f + ".") for f in FORBIDDEN):
                    found.append(f"{path.name}: {name}")
    assert found == []
