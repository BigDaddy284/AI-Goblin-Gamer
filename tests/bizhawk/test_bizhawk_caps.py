from __future__ import annotations

from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import (
    BizHawkAdapter,
    bridge_script,
    console_controls,
    parse_caps,
    unreadable_domains,
)
from ai_goblin_gamer.core import AdapterError, Button, Capability, MemoryRegion

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def h(text: str) -> str:
    return text.encode().hex()


def test_parse_normal() -> None:
    caps = parse_caps(f"{h('RAM')}:2048,{h('System Bus')}:65536;{h('P1 A')},{h('P1 Start')}")
    assert caps.regions == (MemoryRegion("RAM", 2048), MemoryRegion("System Bus", 65536))
    assert caps.buttons == (Button("P1 A"), Button("P1 Start"))
    assert caps.supported == frozenset()


def test_parse_unicode_names() -> None:
    caps = parse_caps(f"{h('Mémoire')}:16;{h('Bouton é')}")
    assert caps.regions[0].name == "Mémoire"
    assert caps.buttons[0].name == "Bouton é"


@pytest.mark.parametrize(
    ("payload", "regions", "buttons"),
    [(";", 0, 0), (f"{h('RAM')}:4;", 1, 0), (f";{h('A')}", 0, 1)],
)
def test_parse_empty_lists(payload: str, regions: int, buttons: int) -> None:
    caps = parse_caps(payload)
    assert (len(caps.regions), len(caps.buttons)) == (regions, buttons)


@pytest.mark.parametrize(
    ("payload", "unreadable"),
    [
        (f"{h('RAM')}:4;", ()),
        (f"{h('RAM')}:4;;", ()),
        (f"{h('RAM')}:4;;{h('Bus')}", ("Bus",)),
        (f"{h('RAM')}:4;{h('A')};{h('Bus')},{h('Work Bus')}", ("Bus", "Work Bus")),
        (f";;,{h('Bus')},", ("Bus",)),
    ],
)
def test_parse_unreadable_domains(payload: str, unreadable: tuple[str, ...]) -> None:
    """The third part names domains EmuHawk lists but can't read; it is optional (T-622a)."""
    assert unreadable_domains(payload) == unreadable
    caps = parse_caps(payload)
    assert not {r.name for r in caps.regions} & set(unreadable)


def test_writable_only_with_write_capability_and_not_rom() -> None:
    payload = f"{h('RAM')}:4,{h('Cartridge ROM')}:4;"
    assert not any(r.writable for r in parse_caps(payload).regions)
    caps = parse_caps(payload, frozenset({Capability.WRITE_MEMORY, Capability.READ_MEMORY}))
    assert caps.region("RAM").writable
    assert not caps.region("Cartridge ROM").writable


@pytest.mark.parametrize(
    "payload",
    [
        "",
        f"{h('RAM')}:4",
        f"{h('RAM')}:4;;;",
        f"{h('RAM')}:4;;zz",
        f"{h('RAM')}:4;;{h('Bus')},{h('Bus')}",
        f"{h('RAM')}:4;;{h(' ')}",
        f"{h('RAM')}:4;;{h('RAM')}",
        "zz:4;",
        f"{h('RAM')};",
        f"{h('RAM')}:x;",
        f"{h('RAM')}:0;",
        f"{h('RAM')}:-4;",
        f"{h('RAM')}:4,{h('RAM')}:8;",
        f";{h('A')},{h('A')}",
        ":4;",
        f";{h('B' * 65)}",
        f"{h(' RAM')}:4;",
    ],
)
def test_parse_bad(payload: str) -> None:
    with pytest.raises(AdapterError):
        parse_caps(payload)


def test_connect_reports_domains_and_buttons(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    caps = adapter.capabilities
    assert [r.name for r in caps.regions] == ["RAM", "Cartridge ROM"]
    assert caps.region("Cartridge ROM").size == len(bridge.game.rom())
    assert {b.name for b in caps.buttons} == {"Left", "Right", "Jump", "Start"}


def test_bad_caps_fails_connect(make_pair: MakePair) -> None:
    adapter, _bridge = make_pair(Behaviour(caps="nonsense"), connect=False, reconnect=False)
    with pytest.raises(AdapterError, match="CAPS"):
        adapter.connect()
    assert not adapter.is_connected


def test_lua_handles_caps() -> None:
    script = bridge_script()
    for needed in ("handlers.CAPS", "memory.getmemorydomainlist", "memory.getmemorydomainsize"):
        assert needed in script
    assert "joypad.get()" in script


# --- T-624a: the console's own power and reset controls are not buttons ---------------------


def test_console_controls_are_left_out_and_named() -> None:
    names = ["P1 A", "Power", "P1 Start", "reset", "P1 Reset", "Powerup", " RESET "]
    payload = f"{h('RAM')}:16;" + ",".join(h(n) for n in names)
    assert console_controls(payload) == ("Power", "reset", " RESET ")
    caps = parse_caps(payload)
    assert [b.name for b in caps.buttons] == ["P1 A", "P1 Start", "P1 Reset", "Powerup"]


def test_without_console_controls_nothing_is_left_out() -> None:
    payload = f"{h('RAM')}:16;{h('P1 A')},{h('P1 B')}"
    assert console_controls(payload) == ()
    assert [b.name for b in parse_caps(payload).buttons] == ["P1 A", "P1 B"]
    assert console_controls(f"{h('RAM')}:16;") == ()
