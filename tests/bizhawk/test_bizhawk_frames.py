from __future__ import annotations

from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script
from ai_goblin_gamer.core import AdapterError, Button, Frame, InvalidValueError
from practice_game import PracticeGame

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def ram(adapter: BizHawkAdapter) -> bytes:
    return adapter.read_memory("RAM", 0, adapter.capabilities.region("RAM").size)


def sent(bridge: FakeBridge, command: str) -> list[str]:
    return [m for m in bridge.received if m.split(" ")[1] == command]


def test_capabilities(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    # Since T-117 the BizHawk adapter reports every capability.
    assert adapter.capabilities.missing() == ()


def test_advance(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    assert adapter.advance_frames() == Frame(1)
    assert adapter.advance_frames(30) == Frame(31)


def test_inputs_applied_every_frame(make_pair: MakePair) -> None:
    adapter, _ = make_pair(seed=4)
    reference = PracticeGame(4)
    plan = [(("Start",), 1), ((), 1), (("Right",), 40), (("Right", "Jump"), 3), ((), 20)]
    for buttons, frames in plan:
        adapter.set_buttons([Button(b) for b in buttons])
        adapter.advance_frames(frames)
        for _ in range(frames):
            reference.step(buttons)
    assert ram(adapter) == bytes(reference.ram)


def test_long_advance_gets_longer_timeout() -> None:
    adapter = BizHawkAdapter(port=0, reply_timeout=2)
    assert adapter.advance_timeout(1) == pytest.approx(2.05)
    assert adapter.advance_timeout(600) == pytest.approx(32.0)


def test_speed(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.set_speed(400)
    assert bridge.speed == 400


def test_save_and_load(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    adapter.set_buttons([Button("Start")])
    adapter.advance_frames(2)
    first = adapter.save_state()
    first_ram, first_frame = ram(adapter), adapter.current_frame()
    adapter.set_buttons([Button("Right")])
    adapter.advance_frames(25)
    second = adapter.save_state()
    second_ram = ram(adapter)
    adapter.advance_frames(25)
    adapter.load_state(first)
    assert (ram(adapter), adapter.current_frame()) == (first_ram, first_frame)
    adapter.load_state(second)
    assert ram(adapter) == second_ram
    assert first.id != second.id


def test_foreign_and_unknown_states_refused_before_sending(make_pair: MakePair) -> None:
    a, bridge_a = make_pair()
    b, _ = make_pair()
    handle = b.save_state()
    for bad in (handle, StateHandle("never-made")):
        with pytest.raises(InvalidValueError):
            a.load_state(bad)
    assert sent(bridge_a, "LOAD") == []


def test_states_forgotten_after_disconnect(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    handle = adapter.save_state()
    adapter.disconnect()
    adapter.connect()
    with pytest.raises(InvalidValueError):
        adapter.load_state(handle)


def test_release_sends_drop_and_frees_the_bridges_state(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    kept, dropped = adapter.save_state(), adapter.save_state()
    adapter.release_state(dropped)
    assert [m.split()[-1] for m in sent(bridge, "DROP")] == [dropped.id.encode().hex()]
    assert dropped.id not in bridge.states
    assert kept.id in bridge.states
    adapter.load_state(kept)
    with pytest.raises(InvalidValueError):
        adapter.release_state(dropped)
    assert len(sent(bridge, "DROP")) == 1  # refused before sending


def test_a_failed_drop_still_forgets_the_state(make_pair: MakePair) -> None:
    adapter, bridge = make_pair(Behaviour(error={"DROP"}))
    handle = adapter.save_state()
    with pytest.raises(AdapterError):
        adapter.release_state(handle)
    with pytest.raises(InvalidValueError):
        adapter.load_state(handle)
    assert sent(bridge, "LOAD") == []


@pytest.mark.parametrize("command", ["ADVANCE", "SPEED", "SAVE", "LOAD"])
def test_bridge_errors(make_pair: MakePair, command: str) -> None:
    adapter, _ = make_pair(Behaviour(error={command}))
    handle = adapter.save_state() if command == "LOAD" else StateHandle("unused")
    calls: dict[str, Callable[[], object]] = {
        "ADVANCE": lambda: adapter.advance_frames(1),
        "SPEED": lambda: adapter.set_speed(100),
        "SAVE": adapter.save_state,
        "LOAD": lambda: adapter.load_state(handle),
    }
    with pytest.raises(AdapterError):
        calls[command]()


@pytest.mark.parametrize("reply", ["zz", "", b"  ".hex()])
def test_bad_save_reply(make_pair: MakePair, reply: str) -> None:
    adapter, bridge = make_pair()
    bridge._cmd_save = lambda args: reply  # type: ignore[method-assign]
    with pytest.raises(AdapterError):
        adapter.save_state()


def test_lua_frames_speed_states() -> None:
    script = bridge_script()
    advance = script[script.index("handlers.ADVANCE") : script.index("handlers.SPEED")]
    # EmuHawk runs frames only while unpaused (T-622a): unpause, advance, pause again.
    order = ["apply_held()", "client.unpause()", "emu.frameadvance()", "client.pause()"]
    assert [advance.index(step) for step in order] == sorted(advance.index(s) for s in order)
    for needed in (
        "client.speedmode",
        "memorysavestate.savecorestate()",
        "memorysavestate.loadcorestate(id)",
        "memorysavestate.removestate(id)",
    ):
        assert needed in script
    # was: no savestate.save at all; since T-761 once, in SAVEFILE (the starting point's file).
    assert script.replace("memorysavestate.save", "").count("savestate.save") == 1
