"""The real goblin_bridge.lua, run under a mock EmuHawk, driven by the real adapter."""

from __future__ import annotations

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
from ai_goblin_gamer.adapters.bizhawk import PROTOCOL_VERSION, BizHawkAdapter, bridge_script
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
        assert emuhawk._response() == "0 BYE"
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
