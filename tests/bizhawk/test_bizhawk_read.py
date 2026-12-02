from __future__ import annotations

from collections.abc import Callable

import pytest
from fake_bridge import Behaviour, FakeBridge

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter, bridge_script
from ai_goblin_gamer.core import AdapterError, Capability, InvalidValueError

MakePair = Callable[..., tuple[BizHawkAdapter, FakeBridge]]


def reads(bridge: FakeBridge) -> list[list[str]]:
    return [m.split(" ")[2:] for m in bridge.received if m.split(" ")[1] == "READ"]


def test_read_capability_on(make_pair: MakePair) -> None:
    adapter, _ = make_pair()
    assert adapter.capabilities.supports(Capability.READ_MEMORY)


def test_whole_ram(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    size = adapter.capabilities.region("RAM").size
    assert adapter.read_memory("RAM", 0, size) == bytes(bridge.game.ram)


def test_range_and_second_domain(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    assert adapter.read_memory("RAM", 0x123, 7) == bytes(bridge.game.ram[0x123:0x12A])
    rom = bridge.game.rom()
    assert adapter.read_memory("Cartridge ROM", 1, 3) == rom[1:4]


def test_reads_are_chunked_in_order(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    adapter.read_chunk = 300
    data = adapter.read_memory("RAM", 100, 1000)
    assert data == bytes(bridge.game.ram[100:1100])
    domain = b"RAM".hex()
    assert reads(bridge) == [
        [domain, "100", "300"],
        [domain, "400", "300"],
        [domain, "700", "300"],
        [domain, "1000", "100"],
    ]


@pytest.mark.parametrize(
    "reply", ["00", "00" * 5, "zz" * 4, ""], ids=["short", "long", "hex", "none"]
)
def test_bad_replies(make_pair: MakePair, reply: str) -> None:
    adapter, _ = make_pair(Behaviour(read_reply=reply))
    with pytest.raises(AdapterError):
        adapter.read_memory("RAM", 0, 4)


def test_bridge_error(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(error={"READ"}))
    with pytest.raises(AdapterError, match="core is busy") as failed:
        adapter.read_memory("RAM", 3, 4)
    # Which domain, address and length (T-622a); the connection stays up.
    assert str(failed.value).startswith("reading RAM at 0x3 (4 bytes): ")
    assert adapter.is_connected


def test_a_read_when_the_connection_goes_says_only_that(make_pair: MakePair) -> None:
    adapter, _ = make_pair(Behaviour(hang_up={"READ"}), reconnect=False)
    with pytest.raises(AdapterError, match="closed the connection") as failed:
        adapter.read_memory("RAM", 0, 4)
    assert not str(failed.value).startswith("reading")
    with pytest.raises(AdapterError, match="link to EmuHawk was lost"):
        adapter.current_frame()  # and later calls fail at once


def test_out_of_range_sends_nothing(make_pair: MakePair) -> None:
    adapter, bridge = make_pair()
    size = adapter.capabilities.region("RAM").size
    with pytest.raises(InvalidValueError):
        adapter.read_memory("RAM", size - 1, 2)
    assert reads(bridge) == []


def test_lua_reads_with_domain() -> None:
    script = bridge_script()
    assert "handlers.READ" in script
    # T-623d: the request is read from EmuHawk in pieces of at most 4096 bytes.
    assert "pcall(memory.read_bytes_as_array, address + offset, size, domain)" in script
    assert "local READ_PIECE = 4096\n" in script


def test_reads_ask_for_up_to_64_kb_at_a_time() -> None:
    # T-623d: protocol 3 lets one READ carry 65536 bytes; writes stay at 4096.
    adapter = BizHawkAdapter(port=0)
    assert adapter.read_chunk == 65536
    assert adapter.write_chunk == 4096
    adapter.close()
