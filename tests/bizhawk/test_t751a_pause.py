"""T-751a, AC 6: on EmuHawk, the hand-over is ``PAUSE`` (protocol 7).

The Python side against the fake bridge; the real goblin_bridge.lua under the mock EmuHawk.
The user plays frames the lab did not ask for (EmuHawk unpaused); ``PAUSE`` stops EmuHawk
there and its reply tells the frame and every piece that changed, as a power-on's does.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import pytest
from fake_bridge import FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import (
    GREETING,
    PROTOCOL_VERSION,
    BizHawkAdapter,
    bridge_script,
)
from ai_goblin_gamer.core import AdapterError, Frame, InvalidValueError

RAM = "RAM"
Sent = list[str]


def watch(adapter: BizHawkAdapter) -> Sent:
    """Every command the adapter sends from now on."""
    sent: Sent = []
    original = adapter._request

    def request(command: str, *args: str, timeout: float | None = None) -> str:
        sent.append(command)
        return original(command, *args, timeout=timeout)

    adapter._request = request  # type: ignore[method-assign]
    return sent


def ram(adapter: BizHawkAdapter) -> bytes:
    return adapter.read_memory(RAM, 0, adapter.capabilities.region(RAM).size)


@pytest.fixture
def fake() -> Iterator[Callable[[], tuple[BizHawkAdapter, FakeBridge]]]:
    made: list[tuple[BizHawkAdapter, FakeBridge]] = []

    def make() -> tuple[BizHawkAdapter, FakeBridge]:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        bridge = FakeBridge(adapter.start_listening()).start()
        adapter.connect()
        made.append((adapter, bridge))
        return adapter, bridge

    yield make
    for adapter, bridge in made:
        adapter.close()
        bridge.stop()


@pytest.fixture
def mock() -> Iterator[Callable[[], tuple[BizHawkAdapter, MockEmuHawk]]]:
    made: list[tuple[BizHawkAdapter, MockEmuHawk]] = []

    def make() -> tuple[BizHawkAdapter, MockEmuHawk]:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        emuhawk = MockEmuHawk(adapter.start_listening()).start()
        adapter.connect()
        made.append((adapter, emuhawk))
        return adapter, emuhawk

    yield make
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


# --- the Python side, against the fake bridge --------------------------------------------------


def test_take_over_sends_pause_once_as_a_changing_request(
    fake: Callable[[], tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = fake()
    before = ram(adapter)  # RAM read whole: the bridge reports its changes from now on
    sent = watch(adapter)
    bridge.play(40, ("Right",))  # the user plays: the lab is not told
    assert bytes(bridge.game.ram) != before
    adapter.take_over()
    assert sent == ["PAUSE"]
    assert sum(1 for r in bridge.received if r.split(" ")[1] == "PAUSE") == 1
    assert bridge.paused
    # The frame and the changed pieces came with the reply: neither is asked for again.
    assert adapter.current_frame() == Frame(40)
    assert ram(adapter) == bytes(bridge.game.ram)
    assert sent == ["PAUSE"]
    assert adapter.history.handed_over
    assert adapter.history.clean_start


def test_after_the_hand_over_power_on_is_not_sent(
    fake: Callable[[], tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = fake()
    bridge.play(10)
    adapter.take_over()
    sent = watch(adapter)
    with pytest.raises(InvalidValueError, match="handed over by the user"):
        adapter.power_on()
    assert sent == []
    assert not any(r.split(" ")[1] == "POWERON" for r in bridge.received)


def test_a_failed_pause_claims_no_start(
    fake: Callable[[], tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = fake()
    bridge.behaviour.error.add("PAUSE")
    with pytest.raises(AdapterError, match="core is busy"):
        adapter.take_over()
    assert not adapter.handed_over
    assert not adapter.history.handed_over
    assert not adapter.history.clean_start


# --- the script's side, under the mock EmuHawk -------------------------------------------------


def _let_frames_run(emuhawk: MockEmuHawk, frames: int) -> None:
    """The user unpauses EmuHawk and plays: frames run while the script waits for the lab."""
    start = emuhawk.free_frames
    emuhawk.paused = False
    deadline = time.monotonic() + 10
    while emuhawk.free_frames - start < frames:
        assert time.monotonic() < deadline, "EmuHawk ran no frames while unpaused"
        time.sleep(0.005)


def test_pause_pauses_and_tells_the_frame_and_the_changes(
    mock: Callable[[], tuple[BizHawkAdapter, MockEmuHawk]],
) -> None:
    adapter, emuhawk = mock()
    before = ram(adapter)
    assert emuhawk.paused  # the script paused EmuHawk when it started
    _let_frames_run(emuhawk, 30)
    emuhawk.game.ram[7] ^= 0xFF  # and memory changed besides, with nothing told to the lab
    sent = watch(adapter)
    calls = len(emuhawk.calls)
    adapter.take_over()
    assert emuhawk.paused
    assert "client.pause" in emuhawk.calls[calls:]
    frame = emuhawk.game.frame
    assert frame >= 30
    assert adapter.current_frame() == Frame(frame)
    now = ram(adapter)
    assert now == bytes(emuhawk.game.ram) != before
    assert sent == ["PAUSE"]  # the frame and the new bytes came with its reply
    # No frame runs after it while the lab is idle.
    time.sleep(0.2)
    assert emuhawk.game.frame == frame
    assert bytes(emuhawk.game.ram) == now


def test_the_script_greets_with_the_current_protocol(
    mock: Callable[[], tuple[BizHawkAdapter, MockEmuHawk]],
) -> None:
    adapter, _emuhawk = mock()
    # was: 7 (T-751a); 8 since T-760 (PRACTICE). PAUSE is in every protocol from 7 on.
    assert PROTOCOL_VERSION == 8
    assert GREETING == "HELLO goblin-bridge 8"
    assert "local PROTOCOL = 8\n" in bridge_script()
    assert adapter.is_connected  # the adapter takes no other greeting than GREETING


def test_a_script_that_says_6_is_refused_at_connect() -> None:
    adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
    old = bridge_script().replace("local PROTOCOL = 8\n", "local PROTOCOL = 6\n")
    assert old != bridge_script()
    emuhawk = MockEmuHawk(adapter.start_listening(), script=old, reconnect=False).start()
    try:
        with pytest.raises(AdapterError, match=r"unexpected greeting 'HELLO goblin-bridge 6'"):
            adapter.connect()
        assert not adapter.is_connected
    finally:
        adapter.close()
        emuhawk.stop()


def test_the_pause_handler_pauses_before_it_tells() -> None:
    script = bridge_script()
    handler = script[script.index("handlers.PAUSE") : script.index("local function drop_states")]
    assert handler.index("client.pause()") < handler.index("return with_changes()")
