from __future__ import annotations

import re
from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script
from ai_goblin_gamer.core import AdapterError, Capability, Frame, InvalidValueError

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def writes(bridge: FakeBridge) -> list[list[str]]:
    return [m.split(" ")[2:] for m in bridge.received if m.split(" ")[1] == "WRITE"]


def test_all_capabilities_and_writable_rule(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    caps = adapter.capabilities
    assert caps.supported == frozenset(Capability)
    assert caps.region("RAM").writable
    assert not caps.region("Cartridge ROM").writable


def test_write_reads_back_and_is_logged(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.advance_frames(7)
    record = adapter.write_memory("RAM", 0x40, b"\xde\xad", source="cheat-3")
    assert adapter.read_memory("RAM", 0x40, 2) == b"\xde\xad"
    assert bytes(bridge.game.ram[0x40:0x42]) == b"\xde\xad"
    assert (record.frame, record.region, record.address) == (Frame(7), "RAM", 0x40)
    assert (record.data, record.source) == (b"\xde\xad", "cheat-3")
    assert adapter.write_log.records == (record,)


def test_write_changes_play(make_pair: MakePair) -> None:
    # Test-only knowledge of the practice game: where its lives live.
    adapter, bridge = make_pair()
    lives_at = bridge.game.address_of("lives")
    adapter.write_memory("RAM", lives_at, b"\x09", source="cheat-lives")
    assert bridge.game.peek("lives") == 9


def test_chunked_write(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.write_chunk = 3
    adapter.write_memory("RAM", 10, bytes(range(8)), source="cheat-1")
    assert [(w[1], w[2]) for w in writes(bridge)] == [
        ("10", "000102"),
        ("13", "030405"),
        ("16", "0607"),
    ]
    assert bytes(bridge.game.ram[10:18]) == bytes(range(8))
    assert len(adapter.write_log) == 1


def test_rom_write_refused_before_sending(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    with pytest.raises(InvalidValueError, match="not writable"):
        adapter.write_memory("Cartridge ROM", 0, b"\x00", source="cheat-1")
    assert writes(bridge) == []
    assert adapter.write_log.is_clean


@pytest.mark.parametrize("behaviour", [Behaviour(error={"WRITE"}), Behaviour(hang_up={"WRITE"})])
def test_failed_write_still_logged(make_pair: MakePair, behaviour: Behaviour) -> None:
    adapter, _ = make_pair(behaviour)
    with pytest.raises(AdapterError):
        adapter.write_memory("RAM", 0, b"\x01", source="cheat-1")
    assert len(adapter.write_log) == 1


def test_lua_writes_only_in_write_handler() -> None:
    script = bridge_script()
    writes_in_script = [m.start() for m in re.finditer(r"memory\.write", script)]
    handler = script.index("handlers.WRITE")
    handler_end = script.index("\nend", handler)
    assert writes_in_script
    assert all(handler < pos < handler_end for pos in writes_in_script)
