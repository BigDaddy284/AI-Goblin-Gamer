from __future__ import annotations

import time
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script, parse_caps
from ai_goblin_gamer.core import AdapterError, Button, Capability, InvalidValueError

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def buttons_sent(bridge: FakeBridge) -> list[str]:
    return [m for m in bridge.received if m.split(" ")[1] == "BUTTONS"]


def test_input_capability(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    assert adapter.capabilities.supports(Capability.INPUT)


def test_set_replaces_and_releases(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.set_buttons([Button("Jump")])
    assert bridge.held == ("Jump",)
    adapter.set_buttons([Button("Start"), Button("Left")])
    assert set(bridge.held) == {"Start", "Left"}
    adapter.set_buttons([])
    assert len(bridge.held) == 0


def test_message_is_sorted_hex(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.set_buttons([Button("Start"), Button("Left")])
    expected = ",".join(sorted(n.encode().hex() for n in ("Start", "Left")))
    assert buttons_sent(bridge)[-1].split(" ")[2] == expected


def test_names_with_spaces() -> None:
    caps = parse_caps(";" + b"P1 Up".hex())
    assert caps.buttons == (Button("P1 Up"),)


def test_unreported_button_sends_nothing(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    with pytest.raises(InvalidValueError):
        adapter.set_buttons([Button("Turbo")])
    time.sleep(0.05)
    assert buttons_sent(bridge) == []


def test_bridge_error(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(error={"BUTTONS"}))
    with pytest.raises(AdapterError):
        adapter.set_buttons([Button("Jump")])


def test_lua_holds_and_applies_buttons() -> None:
    script = bridge_script()
    assert "handlers.BUTTONS" in script
    assert "joypad.set(state)" in script
    assert 'error("unknown button "' in script
