"""The real goblin_bridge.lua, run under a mock EmuHawk, driven by the real adapter."""

from __future__ import annotations

import hashlib
import random
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from adapter_contract import AdapterContract
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.adapters.bizhawk import (
    GREETING,
    PROTOCOL_VERSION,
    BizHawkAdapter,
    FrameReader,
    bridge_script,
    frame_command,
)
from ai_goblin_gamer.core import AdapterError, Button, Capability, Frame, InvalidValueError
from practice_game import BUTTONS, PracticeGame

Pair = tuple[BizHawkAdapter, MockEmuHawk]


@pytest.fixture
def lua_pair() -> Iterator[Callable[..., Pair]]:
    made: list[Pair] = []

    def make(seed: int = 0, **options: Any) -> Pair:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        emuhawk = MockEmuHawk(adapter.start_listening(), seed=seed, **options).start()
        made.append((adapter, emuhawk))
        adapter.connect()
        return adapter, emuhawk

    yield make
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


class TestLuaBridgeContract(AdapterContract):
    @pytest.fixture(autouse=True)
    def _emuhawks(self) -> Iterator[None]:
        self._made: list[Pair] = []
        yield
        for adapter, emuhawk in self._made:
            adapter.close()
            emuhawk.stop()
            assert emuhawk.errors == []

    def make_adapter(self) -> EmulatorAdapter:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        self._made.append((adapter, MockEmuHawk(adapter.start_listening()).start()))
        return adapter


def ram(adapter: BizHawkAdapter) -> bytes:
    return adapter.read_memory("RAM", 0, adapter.capabilities.region("RAM").size)


def test_pauses_before_greeting_and_reports_everything(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    assert emuhawk.calls.index("client.pause") < emuhawk.calls.index("comm.socketServerSend")
    caps = adapter.capabilities
    assert caps.supported == frozenset(Capability)
    assert [r.name for r in caps.regions] == ["RAM", "Cartridge ROM"]
    assert sorted(b.name for b in caps.buttons) == sorted(BUTTONS)
    game = adapter.game_id()
    assert (game.system, game.digest) == ("PRACTICE", emuhawk.game.rom_sha1())


def test_play_matches_the_game_stepped_directly(lua_pair: Callable[..., Pair]) -> None:
    adapter, _emuhawk = lua_pair(seed=6)
    reference = PracticeGame(6)
    plan = [(("Start",), 1), ((), 1), (("Right",), 30), (("Right", "Jump"), 2), (("Right",), 40)]
    for buttons, frames in plan:
        adapter.set_buttons([Button(b) for b in buttons])
        assert adapter.advance_frames(frames).number == reference.frame + frames
        for _ in range(frames):
            reference.step(buttons)
    assert ram(adapter) == bytes(reference.ram)
    assert adapter.screen().pixels == reference.render()


def test_write_and_states(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    handle = adapter.save_state()
    adapter.write_memory("RAM", 5, b"\x77\x66", source="cheat-1")
    assert adapter.read_memory("RAM", 5, 2) == b"\x77\x66"
    adapter.load_state(handle)
    assert adapter.read_memory("RAM", 5, 2) == bytes(PracticeGame(0).ram[5:7])
    assert len(adapter.write_log) == 1
    assert emuhawk.calls.count("memory.write_bytes_as_array") == 1


def test_drop_removes_the_state_in_emuhawk(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    kept = adapter.save_state()
    adapter.advance_frames(3)
    dropped = adapter.save_state()
    assert len(emuhawk.states) == 2
    adapter.release_state(dropped)
    assert list(emuhawk.states) == [kept.id]
    adapter.load_state(kept)
    assert adapter.current_frame() == Frame(0)
    with pytest.raises(AdapterError, match="no such state"):
        adapter._request("DROP", dropped.id.encode().hex())


def test_started_before_a_game_the_bridge_waits_for_one() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=0.3)
    emuhawk = MockEmuHawk(adapter.start_listening())
    emuhawk.system = "NULL"  # EmuHawk started with --lua= and no game open yet
    emuhawk.start()
    try:
        timer = threading.Timer(1.0, lambda: setattr(emuhawk, "system", "PRACTICE"))
        timer.start()
        started = time.monotonic()
        adapter.connect()
        assert time.monotonic() - started >= 0.9  # it only greeted once a game was open
        assert adapter.game_id().system == "PRACTICE"
        # The controller only exists once the game is open; the bridge must learn it then.
        assert {b.name for b in adapter.capabilities.buttons} == set(BUTTONS)
        adapter.set_buttons([Button("Right")])
        adapter.advance_frames(1)
        assert emuhawk.pressed["Right"] is True
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_a_movie_the_user_plays_is_left_alone_until_they_stop_it() -> None:
    """T-858: EmuHawk starts the script again with a movie, and the script paused it there: the
    user's movies never played in the EmuHawk that the app had opened (2 January 2027)."""
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=0.3)
    emuhawk = MockEmuHawk(adapter.start_listening())
    emuhawk.movie = "PLAY"
    emuhawk.start()
    try:
        deadline = time.monotonic() + 5
        while emuhawk.free_frames < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert emuhawk.free_frames >= 5  # it plays
        emuhawk.movie = "FINISHED"  # it came to its end, and is still loaded
        ran = emuhawk.free_frames
        while emuhawk.free_frames < ran + 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert emuhawk.free_frames >= ran + 5
        assert not emuhawk.paused
        emuhawk.movie = "INACTIVE"
        adapter.connect()
        assert emuhawk.paused
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_the_adapter_says_when_emuhawk_has_gone() -> None:
    """T-858: a movie, a restart or a closed EmuHawk ends the link; the app says what to do."""
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=0.3)
    emuhawk = MockEmuHawk(adapter.start_listening(), reconnect=False).start()
    try:
        assert not adapter.link_lost  # there was none yet
        adapter.connect()
        assert not adapter.link_lost
        emuhawk.stop()
        with pytest.raises(AdapterError):
            adapter.advance_frames(1)
        assert adapter.link_lost
        adapter.disconnect()
        assert not adapter.link_lost  # let go of by the app
    finally:
        adapter.close()
        emuhawk.stop()


def test_analog_controls_are_not_reported_as_buttons() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=1)
    emuhawk = MockEmuHawk(adapter.start_listening())
    emuhawk.axes = {"P1 X Axis": 0, "P1 Y Axis": 0}  # joypad.get gives numbers for these
    emuhawk.start()
    try:
        adapter.connect()
        assert {b.name for b in adapter.capabilities.buttons} == set(BUTTONS)
        with pytest.raises(AdapterError, match="unknown button"):
            adapter._request("BUTTONS", b"P1 X Axis".hex())
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_power_on_reboots_the_core(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    adapter.advance_frames(4)
    adapter.write_memory("RAM", 5, b"\x77", source="cheat-1")
    adapter.power_on()
    assert emuhawk.calls.count("client.reboot_core") == 1
    assert adapter.current_frame() == Frame(0)
    assert adapter.read_memory("RAM", 0, 16) == bytes(PracticeGame(0).ram[:16])
    assert adapter.history.clean_start


def test_unknown_command_and_button_are_errors(lua_pair: Callable[..., Pair]) -> None:
    adapter, _ = lua_pair()
    with pytest.raises(AdapterError, match="unknown command"):
        adapter._request("DANCE")
    with pytest.raises(AdapterError, match="unknown button"):
        adapter._request("BUTTONS", b"Turbo".hex())


def test_bye_frees_states_and_unpauses(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    adapter.save_state()
    adapter.save_state()
    assert len(emuhawk.states) == 2
    emuhawk.reconnect = False
    adapter.disconnect()
    deadline = time.monotonic() + 3
    while emuhawk.paused and time.monotonic() < deadline:
        time.sleep(0.01)
    assert emuhawk.states == {}
    assert not emuhawk.paused


def test_advance_counts_exactly(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    assert adapter.advance_frames(17) == Frame(17)
    assert emuhawk.calls.count("emu.frameadvance") == 17
    assert emuhawk.calls.count("joypad.set") == 17


def test_mock_treats_lab_hang_up_during_send_as_lost_connection() -> None:
    """Regression: a reset from the lab while EmuHawk replies is a lost connection, not an error."""
    listener = socket.create_server(("127.0.0.1", 0))
    emuhawk = MockEmuHawk(listener.getsockname()[1])
    client = socket.create_connection(("127.0.0.1", listener.getsockname()[1]))
    lab, _ = listener.accept()
    linger = "HH" if sys.platform == "win32" else "ii"  # struct linger differs on Windows
    lab.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger, 1, 0))
    lab.close()  # abortive close: the peer sees a reset
    listener.close()
    emuhawk._sock = client
    try:
        for _ in range(50):  # the reset may take a moment to arrive
            emuhawk._send("R1 OK " + "x" * 65536)
            if emuhawk._lost:
                break
            time.sleep(0.01)
        assert emuhawk._lost
        assert emuhawk._response() == "0 BYE #5"
        emuhawk._screenshot()  # also quiet once the lab has gone
        assert emuhawk.errors == []
    finally:
        client.close()


# --- EmuHawk runs frames only while unpaused (T-622a) ----------------------------------------

OLD_ADVANCE = """handlers.ADVANCE = function(args)
  local count = tonumber(args[1])
  for _ = 1, count do
    apply_held()
    emu.frameadvance()
  end
  return tostring(emu.framecount())
end
"""


def old_script() -> str:
    """This version's script with the frame advance it had before T-622a."""
    script = bridge_script()
    start = script.index("handlers.ADVANCE")
    end = script.index("handlers.SPEED")
    return script[:start] + OLD_ADVANCE + "\n" + script[end:]


def test_the_old_frame_advance_fails_as_it_did_on_a_real_emuhawk(
    lua_pair: Callable[..., Pair],
) -> None:
    adapter, emuhawk = lua_pair(script=old_script())
    with pytest.raises(AdapterError, match="while paused never returns"):
        adapter.advance_frames(1)
    assert emuhawk.game.frame == 0


@pytest.mark.parametrize("frames", [1, 2, 7, 60])
def test_advance_runs_exactly_the_frames_asked_for_then_pauses(
    lua_pair: Callable[..., Pair], frames: int
) -> None:
    adapter, emuhawk = lua_pair(seed=3)
    reference = PracticeGame(3)
    adapter.set_buttons([Button("Start")])
    assert adapter.advance_frames(frames) == Frame(frames)
    for _ in range(frames):
        reference.step(("Start",))
    assert emuhawk.paused
    assert ram(adapter) == bytes(reference.ram)  # the held button acted on every frame
    time.sleep(0.2)  # the lab is idle: the bridge yields to EmuHawk, which must not run frames
    assert adapter.current_frame() == Frame(frames)
    assert emuhawk.free_frames == 0
    assert emuhawk.calls.count("client.unpause") >= 1


def test_a_frame_that_fails_still_leaves_emuhawk_paused(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    emuhawk.fail_frame = 2
    with pytest.raises(AdapterError, match="the core failed on this frame"):
        adapter.advance_frames(5)
    assert emuhawk.paused
    assert adapter.is_connected
    assert adapter.current_frame() == Frame(2)  # the two frames before the failure ran
    time.sleep(0.1)
    assert emuhawk.free_frames == 0
    emuhawk.fail_frame = None
    assert adapter.advance_frames(3) == Frame(5)


# --- domains EmuHawk lists but can't read (T-622a) -------------------------------------------

BROKEN = {
    "Bus": (64, range(64)),  # can't be read at all
    "Work Bus": (0x2000, range(0x1800, 0x1810)),  # fails part-way only
}


def test_a_domain_that_cant_be_read_is_not_offered_and_is_named(
    lua_pair: Callable[..., Pair],
) -> None:
    adapter, _emuhawk = lua_pair(broken=BROKEN)
    assert [r.name for r in adapter.capabilities.regions] == ["Work Bus", "RAM", "Cartridge ROM"]
    assert adapter.unreadable == ("Bus",)


@pytest.mark.parametrize(
    ("size", "bad", "offered"),
    [
        (0x100, range(0xFF, 0x100), False),  # only the last byte fails
        (0x100, range(1), False),  # only the first byte fails
        (0x100, range(0x80, 0x81), True),  # the middle fails: found by reading it all
        (0, range(0), False),  # an empty domain: nothing to read
    ],
)
def test_a_domain_is_offered_only_if_both_ends_can_be_read(
    lua_pair: Callable[..., Pair], size: int, bad: range, offered: bool
) -> None:
    adapter, _emuhawk = lua_pair(broken={"Odd": (size, bad)})
    names = [r.name for r in adapter.capabilities.regions]
    assert ("Odd" in names) is offered
    assert adapter.unreadable == (() if offered else ("Odd",))


def test_a_read_that_fails_part_way_names_the_domain_and_place(
    lua_pair: Callable[..., Pair],
) -> None:
    adapter, _emuhawk = lua_pair(broken=BROKEN)
    assert adapter.read_memory("Work Bus", 0, 0x1000) == bytes(0x1000)
    with pytest.raises(AdapterError) as failed:
        adapter.read_memory("Work Bus", 0, 0x2000)
    message = str(failed.value)
    # T-623d: one request for the 8192 bytes; the piece that failed is named inside it.
    assert message.startswith("reading Work Bus at 0x0 (8192 bytes): ")
    assert "the piece at 0x1000 (4096 bytes) failed: " in message
    assert "AccessViolationException" in message
    assert adapter.is_connected
    assert adapter.read_memory("Work Bus", 0x1FFF, 1) == b"\x00"
    assert adapter.current_frame() == Frame(0)


def test_without_broken_domains_none_are_named(lua_pair: Callable[..., Pair]) -> None:
    adapter, _emuhawk = lua_pair()
    assert adapter.unreadable == ()


def test_an_old_script_is_refused_saying_why() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    old = bridge_script().replace(
        f"local PROTOCOL = {PROTOCOL_VERSION}\n", f"local PROTOCOL = {PROTOCOL_VERSION - 1}\n"
    )
    emuhawk = MockEmuHawk(adapter.start_listening(), script=old, reconnect=False).start()
    try:
        with pytest.raises(AdapterError, match=r"the version that came with this app"):
            adapter.connect()
        assert not adapter.is_connected
    finally:
        adapter.close()
        emuhawk.stop()


# --- T-623d: one READ for up to 65536 bytes, read from EmuHawk 4096 at a time --------------


def counting_reads(adapter: BizHawkAdapter) -> list[str]:
    commands: list[str] = []
    original = adapter._request

    def request(command: str, *args: str, timeout: float | None = None) -> str:
        commands.append(command)
        return original(command, *args, timeout=timeout)

    adapter._request = request  # type: ignore[method-assign]
    return commands


def test_a_64_kb_domain_is_read_in_one_request(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair(broken={"Big": (0x10000, range(0))})
    content = bytes(random.Random(3).randrange(256) for _ in range(0x10000))
    emuhawk.broken_memory["Big"] = bytearray(content)
    commands = counting_reads(adapter)
    emuhawk.read_sizes.clear()
    assert adapter.read_memory("Big", 0, 0x10000) == content
    assert commands == ["HASH", "READ"]  # T-624b: the hashes first, then all of it once
    assert emuhawk.read_sizes == [4096] * 16


def test_a_read_from_an_odd_place_is_read_in_pieces(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair(broken={"Big": (0x10000, range(0))})
    content = bytes(random.Random(4).randrange(256) for _ in range(0x10000))
    emuhawk.broken_memory["Big"] = bytearray(content)
    emuhawk.read_sizes.clear()
    assert adapter.read_memory("Big", 0x123, 5000) == content[0x123 : 0x123 + 5000]
    assert emuhawk.read_sizes == [4096, 904]


def test_the_mock_refuses_more_than_4096_bytes_in_one_call(
    lua_pair: Callable[..., Pair],
) -> None:
    # The script before T-623d asked EmuHawk for the whole request at once.
    old = bridge_script().replace("local READ_PIECE = 4096\n", "local READ_PIECE = 8192\n")
    assert old != bridge_script()
    adapter, _emuhawk = lua_pair(script=old, broken={"Big": (0x10000, range(0))})
    with pytest.raises(AdapterError, match="more than 4096"):
        adapter.read_memory("Big", 0, 4097)
    assert adapter.read_memory("Big", 0, 4096) == bytes(4096)


# --- T-624a: Power and Reset are the console's, not the game's -------------------------------


def test_console_controls_are_not_offered_and_cant_be_pressed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    emuhawk = MockEmuHawk(adapter.start_listening())
    emuhawk.console_controls = ("Power", "Reset")
    emuhawk.start()
    try:
        with caplog.at_level("INFO", logger="ai_goblin_gamer"):
            adapter.connect()
        assert adapter.console_controls == ("Power", "Reset")
        assert [b.name for b in adapter.capabilities.buttons] == sorted(BUTTONS)
        with pytest.raises(InvalidValueError):
            adapter.set_buttons([Button("Reset")])
        adapter.advance_frames(3)
        assert emuhawk.pressed.get("Reset") is not True
        assert emuhawk.pressed.get("Power") is not True
        (line,) = [r.getMessage() for r in caplog.records if "Connected to EmuHawk" in r.message]
        assert line.endswith("; console controls left alone: Power, Reset")
        assert f"{len(BUTTONS)} buttons" in line
    finally:
        adapter.close()
        emuhawk.stop()
    assert emuhawk.errors == []


def test_without_console_controls_the_log_doesnt_mention_them(
    lua_pair: Callable[..., Pair], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="ai_goblin_gamer"):
        adapter, _emuhawk = lua_pair()
    assert adapter.console_controls == ()
    (line,) = [r.getMessage() for r in caplog.records if "Connected to EmuHawk" in r.message]
    assert "console controls" not in line


# --- T-631: a byte lost on EmuHawk's side, and requests asked for again ----------------------
#
# The user's run of 0.1.0rc5: EmuHawk lost the first digit of one request's length after about
# three million requests, acted on the cut-off piece ("unknown command B"), read every later
# message from the wrong place and sat paused. The mock reads as EmuHawk does and can lose a
# chosen byte; the script is the real one.


@pytest.fixture
def quick_pair() -> Iterator[Callable[..., Pair]]:
    """As ``lua_pair``, with a short usual wait and patience, so a lost request costs little."""
    made: list[Pair] = []

    def make(seed: int = 0, **options: Any) -> Pair:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=0.25)
        adapter.seconds_per_frame = 0.0  # an advance waits the usual wait too
        emuhawk = MockEmuHawk(adapter.start_listening(), seed=seed, **options).start()
        made.append((adapter, emuhawk))
        adapter.connect()
        adapter.patience = 5
        return adapter, emuhawk

    yield make
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


def next_request(adapter: BizHawkAdapter, command: str) -> bytes:
    """The next request as it will go to EmuHawk (the id is the adapter's next)."""
    return frame_command(f"{adapter._next_id + 1} {command}")


def checked(message: bytes) -> bool:
    """Whether a message EmuHawk handed the script arrived whole (its check is right)."""
    body, _, count = message.rpartition(b" #")
    return count.isdigit() and int(count) == len(body)


def asked_again(caplog: pytest.LogCaptureFixture) -> int:
    return sum("has been sent again" in r.getMessage() for r in caplog.records)


def test_losing_any_one_byte_of_a_buttons_request_costs_one_repeat(
    quick_pair: Callable[..., Pair], caplog: pytest.LogCaptureFixture
) -> None:
    adapter, emuhawk = quick_pair()
    pair = sorted(adapter.capabilities.buttons, key=lambda b: b.name)[:2]
    names = ",".join(sorted(b.name.encode().hex() for b in pair))
    tried = 0
    for position in range(80):
        adapter.set_buttons([])  # arrives whole
        request = next_request(adapter, f"BUTTONS {names}")
        if position >= len(request):
            break
        emuhawk.lose = {emuhawk.arrived + position}
        adapter.set_buttons(pair)  # one byte of this never arrives
        tried += 1
        assert len(emuhawk.lost_bytes) == tried, position
        assert emuhawk.lost_bytes[-1] == request[position : position + 1]
        assert asked_again(caplog) == tried, position  # once for each, no more
        adapter.advance_frames(1)  # the buttons are the ones asked for
        assert {n for n, down in emuhawk.pressed.items() if down} == {b.name for b in pair}
    assert tried == len(next_request(adapter, f"BUTTONS {names}"))  # every position
    assert adapter.current_frame() == Frame(tried)
    assert ram(adapter) == bytes(emuhawk.game.ram)  # and the link is whole


def test_losing_any_one_byte_of_an_advance_still_advances_exactly_once(
    quick_pair: Callable[..., Pair], caplog: pytest.LogCaptureFixture
) -> None:
    adapter, emuhawk = quick_pair()
    ram(adapter)  # from here on what each advance changed comes back with it (T-632)
    tried = 0
    for position in range(40):
        request = next_request(adapter, "ADVANCE 3")
        if position >= len(request):
            break
        emuhawk.lose = {emuhawk.arrived + position}
        assert adapter.advance_frames(3) == Frame(3 * (tried + 1)), position
        tried += 1
        assert emuhawk.game.frame == 3 * tried, position  # three frames, not six
        assert asked_again(caplog) == tried, position
        assert ram(adapter) == bytes(emuhawk.game.ram), position  # the changes, applied once
    assert tried > 15
    assert emuhawk.free_frames == 0
    asked = [m.split()[1] for m in emuhawk.messages if checked(m)]
    assert asked.count(b"HASH") == asked.count(b"READ") == 1  # the first look, none since
    assert asked.count(b"FRAME") == 0


@pytest.mark.parametrize("position", [0, 1, 2, 5, -1])
def test_losing_a_byte_of_a_screenshot_request(
    position: int, quick_pair: Callable[..., Pair], caplog: pytest.LogCaptureFixture
) -> None:
    adapter, emuhawk = quick_pair()
    adapter.advance_frames(2)
    whole = adapter.screen()
    request = next_request(adapter, "SCREEN")
    emuhawk.lose = {emuhawk.arrived + position % len(request)}
    again = adapter.screen()
    assert (again.width, again.height, again.pixels) == (whole.width, whole.height, whole.pixels)
    assert asked_again(caplog) == 1
    assert adapter.current_frame() == Frame(2)


def test_the_users_case_the_first_digit_of_the_length_is_lost(
    quick_pair: Callable[..., Pair], caplog: pytest.LogCaptureFixture
) -> None:
    adapter, emuhawk = quick_pair()
    adapter._next_id = 1234566  # about three million requests in, the ids have seven digits
    pair = sorted(adapter.capabilities.buttons, key=lambda b: b.name)[:2]
    names = ",".join(sorted(b.name.encode().hex() for b in pair))
    request = next_request(adapter, f"BUTTONS {names}")
    length, _, body = request.partition(b" ")
    assert len(length) == 2  # as the user's: a two-digit length
    emuhawk.lose = {emuhawk.arrived}
    handed = len(emuhawk.messages)
    adapter.set_buttons(pair)  # before T-631: "EmuHawk reported an error in BUTTONS: unknown ..."
    pieces = emuhawk.messages[handed:]
    # EmuHawk handed the script the first bytes only (the length it read was its last digit),
    # the script said nothing to that, and the whole request came again.
    assert pieces[0] == body[: int(length[1:])]
    assert pieces[-1] == body
    assert body not in pieces[:-1]
    assert asked_again(caplog) == 1
    adapter.advance_frames(1)
    assert {n for n, down in emuhawk.pressed.items() if down} == {b.name for b in pair}


def test_a_slow_advance_is_asked_for_again_and_runs_once(quick_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = quick_pair()
    ram(adapter)
    emuhawk.frame_delay = 0.2  # four frames take 0.8 s; the usual wait is 0.25 s
    assert adapter.advance_frames(4) == Frame(4)
    emuhawk.frame_delay = 0.0
    assert ram(adapter) == bytes(emuhawk.game.ram)  # what came with the reply (T-632)
    assert [m.split()[1] for m in emuhawk.messages].count(b"HASH") == 1  # the first look only
    adapter.game_id()  # answered only once the script has read everything sent before it
    whole = [m for m in emuhawk.messages if b" ADVANCE 4 " in m]
    assert len(whole) >= 2  # asked again at least once, the same request
    assert len(set(whole)) == 1
    assert emuhawk.game.frame == 4  # run once
    assert adapter.advance_frames(1) == Frame(5)  # the repeated replies are passed over
    assert emuhawk.game.frame == 5


class RawLab:
    """The lab's end of the link by hand, to send the bridge anything at all."""

    def __init__(self) -> None:
        listener = socket.create_server(("127.0.0.1", 0))
        self.emuhawk = MockEmuHawk(listener.getsockname()[1]).start()
        listener.settimeout(5)
        self.sock, _ = listener.accept()
        listener.close()
        self.reader = FrameReader()
        self.pictures: list[bytes] = []

    def send(self, message: str) -> None:
        data = message.encode()
        self.sock.sendall(str(len(data)).encode() + b" " + data)

    def replies(self, wait: float = 0.3) -> list[str]:
        """Every line the bridge sends until it has been quiet for ``wait`` seconds."""
        lines: list[str] = []
        self.sock.settimeout(wait)
        while True:
            while (line := self.reader.next_message()) is not None:
                lines.append(line)
                if line.endswith(" OK PNG"):  # a picture follows its reply line
                    picture = self._picture()
                    if picture is not None:
                        self.pictures.append(picture)
            try:
                chunk = self.sock.recv(65536)
            except TimeoutError:
                return lines
            if not chunk:
                return lines
            self.reader.feed(chunk)

    def _picture(self) -> bytes | None:
        while (picture := self.reader.next_binary()) is None:
            try:
                self.reader.feed(self.sock.recv(65536))
            except TimeoutError:
                return None  # no picture came
        return picture

    def close(self) -> None:
        self.sock.close()
        self.emuhawk.stop()
        assert self.emuhawk.errors == []


@pytest.fixture
def raw_lab() -> Iterator[RawLab]:
    lab = RawLab()
    yield lab
    lab.close()


@pytest.mark.parametrize(
    "message",
    [
        "7 GAME",  # no check
        "7 GAME #5",  # the check counts wrong
        "7 GAME #06x",  # not a number
        "7 GAME #",  # no number
        "7 GA",  # cut short
        "1234567 B",  # the user's: the first nine bytes of a longer request
        "UTTONS 50312041 #37",  # the end of a request, with its (now wrong) check
        "x GAME #6",  # the id isn't a number
        "7x GAME #7",
        "7 #1",  # no command
        " #0",
        "#0",
        "",
    ],
)
def test_the_bridge_says_nothing_to_a_damaged_message(message: str, raw_lab: RawLab) -> None:
    assert raw_lab.replies() == [GREETING]
    raw_lab.send(message)
    assert raw_lab.replies() == []
    raw_lab.send("8 FRAME #7")  # and it goes on answering what arrives whole
    assert raw_lab.replies() == ["R8 OK 0"]
    assert raw_lab.emuhawk.game.frame == 0


def test_the_bridge_answers_a_whole_request_for_something_unknown_with_an_error(
    raw_lab: RawLab,
) -> None:
    assert raw_lab.replies() == [GREETING]
    raw_lab.send("7 NOPE #6")
    assert raw_lab.replies() == ["R7 ERR " + b"unknown command NOPE".hex()]


def test_the_bridge_answers_the_same_request_again_without_doing_it_again(
    raw_lab: RawLab,
) -> None:
    assert raw_lab.replies() == [GREETING]
    raw_lab.send("7 ADVANCE 2 #11")
    assert raw_lab.replies() == ["R7 OK 2"]
    raw_lab.send("7 ADVANCE 2 #11")
    raw_lab.send("7 ADVANCE 2 #11")
    assert raw_lab.replies() == ["R7 OK 2", "R7 OK 2"]
    assert raw_lab.emuhawk.game.frame == 2  # not 4, not 6
    raw_lab.send("8 ADVANCE 2 #11")  # another request, though it reads the same
    assert raw_lab.replies() == ["R8 OK 4"]
    raw_lab.send("9 NOPE #6")  # an error is the answer too
    raw_lab.send("9 NOPE #6")
    assert raw_lab.replies() == ["R9 ERR " + b"unknown command NOPE".hex()] * 2
    raw_lab.send("10 SCREEN #9")
    assert raw_lab.replies() == ["R10 OK PNG"]
    assert len(raw_lab.pictures) == 1
    assert raw_lab.pictures[0].startswith(b"\x89PNG")
    raw_lab.send("10 SCREEN #9")  # the reply line again; the picture is not sent twice
    assert raw_lab.replies() == ["R10 OK PNG"]
    assert len(raw_lab.pictures) == 1


def ask(lab: RawLab, request_id: int, text: str) -> str:
    """Send one whole request by hand; what came after its ``OK``."""
    body = f"{request_id} {text}"
    lab.send(f"{body} #{len(body)}")
    (reply,) = lab.replies()
    head = f"R{request_id} OK"
    assert reply.startswith(head), reply
    return reply[len(head) :].strip()


def test_only_a_hash_of_a_whole_domain_makes_the_bridge_report_it(raw_lab: RawLab) -> None:
    assert raw_lab.replies() == [GREETING]
    game = raw_lab.emuhawk.game
    name, size = b"RAM".hex(), len(game.ram)
    ask(raw_lab, 1, f"HASH {name} 0 {size - 1} 4096")  # from the start, but not all of it
    assert ask(raw_lab, 2, "ADVANCE 1") == "1"
    ask(raw_lab, 3, f"HASH {name} 1 {size - 1} 4096")  # to the end, but not from the start
    assert ask(raw_lab, 4, "ADVANCE 1") == "2"
    before = ask(raw_lab, 5, f"HASH {name} 0 {size} 4096")
    assert before == hashlib.sha256(bytes(game.ram)).hexdigest().upper()
    state = ask(raw_lab, 6, "SAVE")
    frame, told = ask(raw_lab, 7, "ADVANCE 1").split(" ")
    domain, number, after, data = told.split(":")
    assert (frame, domain, number) == ("3", name, "0")
    assert bytes.fromhex(data) == bytes(game.ram)
    assert after == hashlib.sha256(bytes(game.ram)).hexdigest().upper() != before
    # Loading the state puts the memory back: that is a change from what was last told.
    frame, told = ask(raw_lab, 8, f"LOAD {state}").split(" ")
    assert (frame, told.split(":")[2]) == ("2", before)
    assert ask(raw_lab, 9, f"LOAD {state}") == "2"  # the same again: nothing new


def test_forget_stops_the_reports_and_takes_any_names(raw_lab: RawLab) -> None:
    assert raw_lab.replies() == [GREETING]
    name, size = b"RAM".hex(), len(raw_lab.emuhawk.game.ram)
    ask(raw_lab, 1, f"HASH {name} 0 {size} 4096")
    assert ask(raw_lab, 2, "FORGET") == ""  # nothing named
    assert ask(raw_lab, 3, f"FORGET {b'Nope'.hex()}") == ""  # a domain never reported
    assert ask(raw_lab, 4, "ADVANCE 1").startswith(f"1 {name}:0:")  # RAM still is
    hashed = raw_lab.emuhawk.hashed
    assert ask(raw_lab, 5, f"FORGET {b'Nope'.hex()},{name}") == ""
    assert ask(raw_lab, 6, "ADVANCE 1") == "2"
    assert ask(raw_lab, 7, "POWERON") == "0"
    assert raw_lab.emuhawk.hashed == hashed  # and costs EmuHawk nothing more


# --- sound while running fast (T-768, from the review) --------------------------------------


def test_above_normal_speed_the_sound_is_off_and_comes_back_as_it_was(
    lua_pair: Callable[..., Pair],
) -> None:
    """Practice copies run as fast as they can, out of sight: their sound would be noise."""
    adapter, emuhawk = lua_pair()
    adapter.set_speed(6400)
    assert (emuhawk.speed, emuhawk.sound) == (6400, False)
    adapter.set_speed(400)  # still fast: nothing more to do
    assert emuhawk.sound_calls == [False]
    adapter.set_speed(100)
    assert (emuhawk.speed, emuhawk.sound) == (100, True)
    adapter.set_speed(100)
    assert emuhawk.sound_calls == [False, True]


def test_sound_the_user_had_off_stays_off(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    emuhawk.sound = False
    adapter.set_speed(6400)
    adapter.set_speed(100)
    assert emuhawk.sound is False
    assert True not in emuhawk.sound_calls


def test_the_sound_is_put_back_when_the_lab_lets_go(lua_pair: Callable[..., Pair]) -> None:
    adapter, emuhawk = lua_pair()
    adapter.set_speed(6400)
    adapter.disconnect()
    for _ in range(200):
        if emuhawk.sound:
            break
        time.sleep(0.01)
    assert emuhawk.sound is True


def test_an_emuhawk_without_the_sound_calls_still_changes_speed() -> None:
    script = bridge_script()
    speed = script[script.index("handlers.SPEED") : script.index("-- Save states live only")]
    assert "if client.SetSoundOn and client.GetSoundOn then" in script
    assert speed.index("client.speedmode") < speed.index("quiet(")
