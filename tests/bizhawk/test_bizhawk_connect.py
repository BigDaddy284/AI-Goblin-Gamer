from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import (
    GREETING,
    BizHawkAdapter,
    FrameReader,
    bridge_script,
    frame_command,
)
from ai_goblin_gamer.core import AdapterError, Frame, InvalidValueError

Pair = tuple[BizHawkAdapter, FakeBridge]
MakePair = Callable[..., Pair]

# --- construction -------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_hosts_accepted(host: str) -> None:
    BizHawkAdapter(host, 0)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com", ""])
def test_other_hosts_refused(host: str) -> None:
    with pytest.raises(InvalidValueError, match="this computer"):
        BizHawkAdapter(host, 0)


@pytest.mark.parametrize(
    "kwargs",
    [{"port": -1}, {"port": 70000}, {"port": True}, {"accept_timeout": 0}, {"reply_timeout": -1}],
)
def test_bad_settings_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidValueError):
        BizHawkAdapter(**kwargs)  # type: ignore[arg-type]


def test_start_listening_gives_real_port() -> None:
    adapter = BizHawkAdapter(port=0)
    port = adapter.start_listening()
    assert 0 < port < 65536
    assert adapter.start_listening() == port
    adapter._close_sockets()


def test_no_bridge_times_out_quickly() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=0.3)
    started = time.monotonic()
    with pytest.raises(AdapterError, match="EmuHawk did not connect"):
        adapter.connect()
    assert time.monotonic() - started < 3
    assert not adapter.is_connected
    assert adapter.poll_bridge() is False  # still listening on the same port
    adapter.close()


# --- framing ------------------------------------------------------------------------------


def test_frame_command() -> None:
    # The message ends with its check (the bytes before it, counted); EmuHawk's own length
    # prefix counts the whole message, check included.
    assert frame_command("1 GAME") == b"9 1 GAME #6"
    assert frame_command("12 BUTTONS 5031204c656674") == b"29 12 BUTTONS 5031204c656674 #25"


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        (b"R1 OK 5\n", ["R1 OK 5"]),
        (b"8 R1 OK 5\n", ["R1 OK 5"]),
        (b"7 R1 OK 5\n", ["R1 OK 5"]),
        (b"R1 OK\nR2 OK 9\n", ["R1 OK", "R2 OK 9"]),
        (b"99 R1 OK 5\n", ["99 R1 OK 5"]),
        (b"R1 OK 5\r\n", ["R1 OK 5"]),
        (b"R1 OK", []),
    ],
)
def test_frame_reader(stream: bytes, expected: list[str]) -> None:
    reader = FrameReader()
    reader.feed(stream)
    got = []
    while (message := reader.next_message()) is not None:
        got.append(message)
    assert got == expected


def test_frame_reader_byte_by_byte() -> None:
    reader = FrameReader()
    out = []
    for byte in b"8 R1 OK 5\nR2 OK\n":
        reader.feed(bytes([byte]))
        message = reader.next_message()
        if message is not None:
            out.append(message)
    assert out == ["R1 OK 5", "R2 OK"]


def test_frame_reader_rejects_binary() -> None:
    reader = FrameReader()
    reader.feed(b"\xff\xfe\n")
    with pytest.raises(AdapterError):
        reader.next_message()


# --- handshake ----------------------------------------------------------------------------


@pytest.mark.parametrize("prefixed", [True, False])
@pytest.mark.parametrize("dribble", [True, False])
def test_handshake_and_requests(make_pair: MakePair, prefixed: bool, dribble: bool) -> None:
    adapter, bridge = make_pair(Behaviour(prefixed=prefixed, dribble=dribble))
    assert adapter.is_connected
    assert adapter.current_frame() == Frame(0)
    game = adapter.game_id()
    assert (game.system, game.algorithm) == ("PRACTICE", "sha1")
    assert game.digest == bridge.game.rom_sha1()


@pytest.mark.parametrize(
    "behaviour",
    [
        Behaviour(greeting="HELLO someone-else 1"),
        Behaviour(greeting="HELLO goblin-bridge 1"),  # a script from before T-622a
        Behaviour(greeting="HELLO goblin-bridge 5"),  # a script from before T-632
        # was: Behaviour(greeting="HELLO goblin-bridge 8"),  (8 is the current protocol, T-760)
        Behaviour(greeting="HELLO goblin-bridge 9"),
        Behaviour(greeting=None),
        Behaviour(raw_greeting=b"\x00\x01garbage\n"),
    ],
    ids=["wrong-greeting", "old-version", "last-version", "newer-version", "hang-up", "garbage"],
)
def test_bad_handshake(make_pair: MakePair, behaviour: Behaviour) -> None:
    adapter, _bridge = make_pair(behaviour, connect=False, reconnect=False)
    with pytest.raises(AdapterError):
        adapter.connect()
    assert not adapter.is_connected


def test_a_late_greeting_still_connects(make_pair: MakePair) -> None:
    # EmuHawk dials in at start; the script greets once the person has opened a game.
    adapter, _bridge = make_pair(Behaviour(greeting_delay=1.2))  # longer than a reply wait
    assert adapter.is_connected
    assert adapter.current_frame() == Frame(0)


def test_a_script_that_never_greets_is_reported() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=0.5, reply_timeout=0.2)
    bridge = FakeBridge(adapter.start_listening(), Behaviour(greeting_delay=30), reconnect=False)
    bridge.start()
    try:
        with pytest.raises(AdapterError, match=r"goblin_bridge\.lua didn't start"):
            adapter.connect()
        assert not adapter.is_connected
    finally:
        adapter.close()
        bridge.stop()


def test_greeting_names_expected_version() -> None:
    # Protocol 2 (T-622a): CAPS names unreadable domains and ADVANCE runs paused EmuHawk.
    # Protocol 3 (T-623d): a READ may ask for up to 65536 bytes.
    # Protocol 4 (T-624b): HASH, so only memory that changed is fetched.
    # Protocol 5 (T-631): every request carries a check and is asked for again.
    # Protocol 6 (T-632): what changed comes back with the reply to what changed it.
    # Protocol 7 (T-751a): PAUSE, the user's hand-over.
    # Protocol 8 (T-760): PRACTICE, the play step in one request.
    # was: assert GREETING == "HELLO goblin-bridge 7"
    assert GREETING == "HELLO goblin-bridge 8"


# --- request failures ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        (Behaviour(error={"FRAME"}), "core is busy"),
        (Behaviour(wrong_id={"FRAME"}), "protocol error"),
        (Behaviour(malformed={"FRAME"}), "protocol error"),
        (Behaviour(silent={"FRAME"}), "stopped answering"),
        (Behaviour(hang_up={"FRAME"}), "closed the connection"),
    ],
    ids=["err", "wrong-id", "malformed", "silent", "hang-up"],
)
def test_request_failures(make_pair: MakePair, behaviour: Behaviour, message: str) -> None:
    adapter, _bridge = make_pair(behaviour)
    with pytest.raises(AdapterError, match=message):
        adapter.current_frame()
    adapter.disconnect()
    assert not adapter.is_connected


@pytest.mark.parametrize(
    ("digest", "algorithm"),
    [("a" * 40, "sha1"), ("B" * 32, "md5"), ("0123abcd", "crc32"), ("c" * 64, "sha256")],
)
def test_hash_kinds(make_pair: MakePair, digest: str, algorithm: str) -> None:
    adapter, _bridge = make_pair(Behaviour(game_hash=digest))
    game = adapter.game_id()
    assert game.algorithm == algorithm
    assert game.digest == digest.lower()


def test_unknown_hash_kind_refused(make_pair: MakePair) -> None:
    adapter, _bridge = make_pair(Behaviour(game_hash="abc123"))
    with pytest.raises(AdapterError, match="unknown kind"):
        adapter.game_id()


# --- disconnect and reconnect -------------------------------------------------------------


def test_disconnect_sends_bye_and_reconnects(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.current_frame()
    adapter.disconnect()
    deadline = time.monotonic() + 3
    while not any(m.endswith(" BYE") for m in bridge.received) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert any(re.fullmatch(r"\d+ BYE", m) for m in bridge.received)
    adapter.connect()
    assert adapter.current_frame() == Frame(0)
    # The fake redials as soon as it gets BYE, so it may land one extra connection on the
    # closing port before the adapter listens again; what matters is that a fresh session works.
    assert bridge.sessions >= 2


# --- the Lua script -----------------------------------------------------------------------


def test_bridge_script_ships_with_the_package() -> None:
    script = bridge_script()
    assert "HELLO goblin-bridge" in script
    for command in ("GAME", "FRAME", "BYE"):
        assert command in script
    # was: no savestate.save at all. Since T-761 EmuHawk saves the starting point to a file
    # the lab names (the user's decision of 19 December 2026: every practice copy starts from
    # it), in SAVEFILE and nowhere else; the script itself still opens no file.
    on_disk_states = script.replace("memorysavestate.", "")
    assert on_disk_states.count("savestate.save") == 1
    assert on_disk_states.count("savestate.load") == 1
    savefile = script[script.index("handlers.SAVEFILE") : script.index("handlers.LOADFILE")]
    loadfile = script[script.index("handlers.LOADFILE") : script.index("handlers.DROP")]
    assert "savestate.save(path, true)" in savefile
    assert "savestate.load(path, true)" in loadfile
    for forbidden in ("io.open", "os.execute", "os.remove", "client.openrom"):
        assert forbidden not in script


# --- the app's log (T-623a) -----------------------------------------------------------------


def adapter_log(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "ai_goblin_gamer.adapters.bizhawk"]


def test_connecting_logs_the_domains(make_pair: MakePair, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    adapter, bridge = make_pair()
    (record,) = adapter_log(caplog)
    rom = len(bridge.game.rom())
    caps = adapter.capabilities
    buttons = ", ".join(b.name for b in caps.buttons)
    assert record.getMessage() == (
        f"Connected to EmuHawk: domains RAM {caps.region('RAM').size} bytes, Cartridge ROM "
        f"{rom} bytes read-only; {len(caps.buttons)} buttons ({buttons})"
    )


def test_a_lost_link_is_logged_with_why(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    adapter, _ = make_pair(Behaviour(hang_up={"FRAME"}), reconnect=False)
    with pytest.raises(AdapterError):
        adapter.current_frame()
    lost = [r for r in adapter_log(caplog) if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in lost] == [
        "Lost the link to EmuHawk: EmuHawk closed the connection"
    ]


def test_requests_are_counted_and_summed_up_when_the_connection_ends(
    make_pair: MakePair, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    adapter, _ = make_pair(Behaviour(error={"GAME"}))
    adapter.save_state()
    with pytest.raises(AdapterError):
        adapter.game_id()
    adapter.disconnect()
    summary = adapter_log(caplog)[-1].getMessage()
    assert summary.startswith("EmuHawk answered 3 requests in "), summary
    for part in ("CAPS 1 (", "SAVE 1 (", "GAME 1 (", "; 1 failed"):
        assert part in summary, summary
    received = re.search(r"CAPS 1 \(average \d+ ms, longest \d+ ms, (\d+) B\)", summary)
    assert received is not None
    assert int(received.group(1)) > 20  # the reply's bytes are counted
    assert re.search(r"GAME 1 \(average \d+ ms, longest \d+ ms, 0 B\)", summary)  # failed


# --- T-625a: waiting for the greeting never blocks -----------------------------------------


def polled_until(adapter: BizHawkAdapter, seconds: float) -> tuple[int, float]:
    """Poll until true or ``seconds`` pass: how many polls were false, and the slowest."""
    false, slowest = 0, 0.0
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        began = time.monotonic()
        ready = adapter.poll_bridge()
        slowest = max(slowest, time.monotonic() - began)
        if ready:
            break
        false += 1
        time.sleep(0.01)
    return false, slowest


def test_until_the_script_greets_polling_is_false_and_never_waits(make_pair: MakePair) -> None:
    adapter, _bridge = make_pair(Behaviour(greeting_delay=0.6), connect=False)
    assert not adapter.dialled_in
    false, slowest = polled_until(adapter, 5)
    assert false > 20  # asked many times while EmuHawk was there without a game
    assert slowest < 0.2
    assert adapter.dialled_in  # EmuHawk is there; its script has now greeted
    assert adapter.poll_bridge() is True
    began = time.monotonic()
    adapter.connect()
    assert time.monotonic() - began < 0.4  # nothing left to wait for
    assert not adapter.dialled_in
    assert adapter.current_frame() == Frame(0)


def test_emuhawk_is_known_to_be_there_before_it_greets(make_pair: MakePair) -> None:
    adapter, _bridge = make_pair(Behaviour(greeting_delay=1.0), connect=False)
    deadline = time.monotonic() + 5
    while not adapter.dialled_in and time.monotonic() < deadline:
        assert adapter.poll_bridge() is False
        time.sleep(0.01)
    assert adapter.dialled_in
    assert adapter.poll_bridge() is False  # no greeting yet
    assert not adapter.is_connected


def test_emuhawk_going_away_before_greeting_is_reported_and_listening_can_start_again(
    make_pair: MakePair,
) -> None:
    adapter, bridge = make_pair(Behaviour(greeting=None), connect=False, reconnect=False)
    _false, _slowest = polled_until(adapter, 5)
    assert adapter.poll_bridge() is True  # there is news: it hung up
    with pytest.raises(AdapterError, match="didn't start"):
        adapter.connect()
    assert not adapter.is_connected
    assert not adapter.dialled_in
    port = adapter.port
    adapter.close()
    assert adapter.start_listening() == port
    assert adapter.poll_bridge() is False
    bridge.stop()


def test_closing_while_emuhawk_waits_lets_go_of_it(make_pair: MakePair) -> None:
    adapter, _bridge = make_pair(Behaviour(greeting_delay=2.0), connect=False, reconnect=False)
    deadline = time.monotonic() + 5
    while not adapter.dialled_in and time.monotonic() < deadline:
        adapter.poll_bridge()
        time.sleep(0.01)
    pending = adapter._pending
    assert pending is not None
    adapter.close()
    assert not adapter.dialled_in
    assert pending.fileno() == -1  # closed
    assert adapter.poll_bridge() is False
