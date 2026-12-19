"""T-760: the practice step on EmuHawk is one request (protocol 8)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import (
    GREETING,
    PROTOCOL_VERSION,
    BizHawkAdapter,
    bridge_script,
)
from ai_goblin_gamer.core import AdapterError, Button
from practice_game import PracticeGame

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]
LuaPair = Callable[..., tuple[BizHawkAdapter, MockEmuHawk]]


def test_protocol_8() -> None:
    assert PROTOCOL_VERSION == 8
    assert GREETING == "HELLO goblin-bridge 8"
    assert "local PROTOCOL = 8\n" in bridge_script()


def test_the_script_sends_the_picture_after_the_practice_reply() -> None:
    script = bridge_script()
    reply = script.index('reply_ok(id, "PNG " .. result)')
    assert reply < script.index("comm.socketServerScreenShot()", reply)


def test_a_play_step_is_one_request(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    before = len(bridge.received)
    right = Button("Right")
    shot = adapter.play_step([right], 4)
    sent = [body.split(" ", 1)[1] for body in bridge.received[before:]]
    assert sent == ["PRACTICE " + b"Right".hex() + " 4"]
    assert shot.pixels == bridge.game.render()
    assert adapter.current_frame().number == 4
    assert len(bridge.received) == before + 1  # the frame came with the reply
    adapter.play_step((), 2)
    assert bridge.received[-1].split(" ", 1)[1] == "PRACTICE - 2"


def test_buttons_held_by_a_play_step_are_known_to_the_adapter(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    right = Button("Right")
    adapter.play_step([right], 1)
    before = len(bridge.received)
    adapter.set_buttons([right])  # already held: nothing to send
    assert len(bridge.received) == before
    adapter.set_buttons(())
    assert bridge.received[-1].split(" ", 1)[1] == "BUTTONS"


def test_a_play_step_that_is_asked_twice_runs_once(make_pair: MakePair) -> None:
    adapter, bridge = make_pair(Behaviour(deaf_until={"PRACTICE": 1}))
    adapter.play_step((), 4)
    assert bridge.game.frame == 4


def test_losing_emuhawk_mid_step_is_an_adapter_error(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(hang_up={"PRACTICE"}))
    with pytest.raises(AdapterError):
        adapter.play_step((), 4)
    with pytest.raises(AdapterError, match="lost"):  # as after any lost link: fast, until
        adapter.play_step((), 4)  # the caller disconnects
    adapter.disconnect()
    assert not adapter.is_connected


def test_a_bad_practice_reply_is_a_protocol_error(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(malformed={"PRACTICE"}))
    with pytest.raises(AdapterError):
        adapter.play_step((), 4)


def test_the_lua_play_step_matches_the_game_stepped_directly(lua_pair: LuaPair) -> None:
    adapter, emuhawk = lua_pair(seed=6)
    reference = PracticeGame(6)
    plan: list[tuple[tuple[str, ...], int]] = [
        (("Start",), 1),
        ((), 1),
        (("Right",), 30),
        (("Right", "Jump"), 2),
        ((), 4),
    ]
    for buttons, frames in plan:
        shot = adapter.play_step([Button(b) for b in buttons], frames)
        for _ in range(frames):
            reference.step(buttons)
        assert shot.pixels == reference.render()
        assert adapter.current_frame().number == reference.frame
    size = adapter.capabilities.region("RAM").size
    assert adapter.read_memory("RAM", 0, size) == bytes(reference.ram)
    assert emuhawk.paused  # the bridge leaves EmuHawk paused, as after ADVANCE


def test_the_lua_play_step_refuses_an_unknown_button(lua_pair: LuaPair) -> None:
    adapter, _ = lua_pair()
    with pytest.raises(AdapterError, match="unknown button"):
        adapter._request("PRACTICE", b"Nope".hex(), "4")
    assert adapter.current_frame().number == 0


@pytest.fixture
def lua_pair() -> Any:
    made: list[tuple[BizHawkAdapter, MockEmuHawk]] = []

    def make(seed: int = 0, **options: Any) -> tuple[BizHawkAdapter, MockEmuHawk]:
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
