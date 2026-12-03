"""Only memory that changed is fetched (T-624b): EmuHawk hashes each piece, the lab reads the
pieces whose hash changed and keeps the rest from its last read."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import HASH_PIECE, BizHawkAdapter, _runs
from ai_goblin_gamer.core import AdapterError
from practice_game import BUTTONS, PracticeGame

BIG = 0x10000
Sent = list[tuple[str, ...]]
MockPair = tuple[BizHawkAdapter, MockEmuHawk, Sent]


def watch(adapter: BizHawkAdapter) -> Sent:
    """Every HASH and READ the adapter sends from now on: (command, address, length)."""
    sent: Sent = []
    original = adapter._request

    def request(command: str, *args: str, timeout: float | None = None) -> str:
        if command in ("HASH", "READ"):
            sent.append((command, *args[1:3]))
        return original(command, *args, timeout=timeout)

    adapter._request = request  # type: ignore[method-assign]
    return sent


@pytest.fixture
def big() -> Iterator[Callable[..., MockPair]]:
    """The real script under the mock, with a 64 KB domain the test can change directly."""
    made: list[tuple[BizHawkAdapter, MockEmuHawk]] = []

    def make(**setup: Any) -> MockPair:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        emuhawk = MockEmuHawk(adapter.start_listening(), broken={"Big": (BIG, range(0))})
        for name, value in setup.items():
            setattr(emuhawk, name, value)
        content = bytes(random.Random(8).randrange(256) for _ in range(BIG))
        emuhawk.broken_memory["Big"] = bytearray(content)
        emuhawk.start()
        made.append((adapter, emuhawk))
        adapter.connect()
        return adapter, emuhawk, watch(adapter)

    yield make
    for adapter, emuhawk in made:
        adapter.close()
        emuhawk.stop()
        assert emuhawk.errors == []


def whole(adapter: BizHawkAdapter, name: str = "Big") -> bytes:
    return adapter.read_memory(name, 0, adapter.capabilities.region(name).size)


def test_runs() -> None:
    assert _runs([]) == []
    assert _runs([3]) == [(3, 3)]
    assert _runs([0, 1, 2, 5, 7, 8]) == [(0, 2), (5, 5), (7, 8)]


def test_nothing_changed_sends_the_hashes_and_reads_nothing(
    big: Callable[..., MockPair],
) -> None:
    adapter, emuhawk, sent = big()
    first = whole(adapter)
    assert first == bytes(emuhawk.broken_memory["Big"])
    assert sent == [("HASH", "0", str(BIG)), ("READ", "0", str(BIG))]
    sent.clear()
    assert whole(adapter) == first
    assert sent == [("HASH", "0", str(BIG))]
    assert emuhawk.hashed == 2 * (BIG // HASH_PIECE)


def test_only_the_pieces_that_changed_are_read(big: Callable[..., MockPair]) -> None:
    adapter, emuhawk, sent = big()
    whole(adapter)
    memory = emuhawk.broken_memory["Big"]
    sent.clear()
    memory[0x2345] ^= 0xFF  # one byte, in piece 2
    assert whole(adapter) == bytes(memory)
    assert sent == [("HASH", "0", str(BIG)), ("READ", str(0x2000), "4096")]
    sent.clear()
    memory[0x4FFF] ^= 1  # the last byte of piece 4 and the first of piece 5: one request
    memory[0x5000] ^= 1
    memory[0xF000] ^= 1  # and the last piece, apart from them
    assert whole(adapter) == bytes(memory)
    assert sent == [
        ("HASH", "0", str(BIG)),
        ("READ", str(0x4000), "8192"),
        ("READ", str(0xF000), "4096"),
    ]
    sent.clear()
    memory[0x2345] ^= 0xFF  # back to what it was at first: still read, the last read differs
    assert whole(adapter) == bytes(memory)
    assert sent[1:] == [("READ", str(0x2000), "4096")]


def test_a_domain_that_ends_part_way_through_a_piece(big: Callable[..., MockPair]) -> None:
    adapter, emuhawk, sent = big()
    size = adapter.capabilities.region("RAM").size
    assert size % HASH_PIECE  # the practice game's RAM is smaller than a piece
    assert whole(adapter, "RAM") == bytes(emuhawk.game.ram)
    assert sent == [("HASH", "0", str(size)), ("READ", "0", str(size))]
    sent.clear()
    adapter.advance_frames(3)
    # T-632: what the frames changed came back with them, so this read asks nothing...
    assert whole(adapter, "RAM") == bytes(emuhawk.game.ram)
    assert sent == []
    # ...and a second read with nothing run between is a real look at the game.
    assert whole(adapter, "RAM") == bytes(emuhawk.game.ram)
    assert sent == [("HASH", "0", str(size))]


def test_part_of_a_domain_is_read_as_before(big: Callable[..., MockPair]) -> None:
    adapter, emuhawk, sent = big()
    assert adapter.read_memory("Big", 0, BIG - 1) == bytes(emuhawk.broken_memory["Big"][:-1])
    assert adapter.read_memory("Big", 1, BIG - 1) == bytes(emuhawk.broken_memory["Big"][1:])
    assert [command for command, *_ in sent] == ["READ", "READ"]


def test_a_recording_of_play_equals_the_game_stepped_directly(
    big: Callable[..., MockPair],
) -> None:
    adapter, _emuhawk, sent = big()
    game = PracticeGame(0)
    buttons = adapter.capabilities.buttons
    state = adapter.save_state()
    for frame in range(60):
        held = [buttons[(frame // 7) % len(buttons)]]
        adapter.set_buttons(held)
        adapter.advance_frames(1)
        game.step([b.name for b in held])
        assert whole(adapter, "RAM") == bytes(game.ram)
    adapter.load_state(state)
    assert whole(adapter, "RAM") == bytes(PracticeGame(0).ram)
    assert {command for command, *_ in sent} == {"HASH", "READ"}
    assert sorted(BUTTONS) == [b.name for b in buttons]


def test_turned_off_no_hash_is_asked_for(big: Callable[..., MockPair]) -> None:
    adapter, emuhawk, sent = big()
    adapter.use_hashes = False
    assert whole(adapter) == bytes(emuhawk.broken_memory["Big"])
    assert whole(adapter) == bytes(emuhawk.broken_memory["Big"])
    assert sent == [("READ", "0", str(BIG))] * 2
    assert emuhawk.hashed == 0


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        ({"hashing": False}, "this EmuHawk has no memory.hash_region"),
        ({"no_hash": {"Big"}}, "no hash for the piece at 0x0 (4096 bytes)"),
    ],
    ids=["no-hash_region", "empty-hash"],
)
def test_a_domain_emuhawk_cant_hash_is_read_in_full_and_said_once(
    big: Callable[..., MockPair],
    caplog: pytest.LogCaptureFixture,
    setup: dict[str, Any],
    reason: str,
) -> None:
    adapter, emuhawk, sent = big(**setup)
    with caplog.at_level("WARNING", logger="ai_goblin_gamer"):
        for _ in range(3):
            assert whole(adapter) == bytes(emuhawk.broken_memory["Big"])
    assert sent == [("HASH", "0", str(BIG))] + [("READ", "0", str(BIG))] * 3
    warnings = [r.getMessage() for r in caplog.records if "can't hash" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].startswith("EmuHawk can't hash Big (")
    assert reason in warnings[0]
    assert warnings[0].endswith("it is read in full every time")
    assert adapter.unhashed == {"Big"}
    assert adapter.is_connected
    sent.clear()
    whole(adapter, "RAM")  # another domain is asked for its own hashes, and uses them if it can
    whole(adapter, "RAM")
    if "no_hash" in setup:
        assert [command for command, *_ in sent] == ["HASH", "READ", "HASH"]
        assert adapter.unhashed == {"Big"}
    else:
        assert [command for command, *_ in sent] == ["HASH", "READ", "READ"]
        assert adapter.unhashed == {"Big", "RAM"}


def test_kept_memory_is_forgotten_when_the_connection_ends(
    make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = make_pair()
    whole(adapter, "RAM")
    adapter.disconnect()
    adapter.connect()
    sent = watch(adapter)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)
    assert [command for command, *_ in sent] == ["HASH", "READ"]


def test_the_fake_bridge_hashes_too(
    make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = make_pair()
    sent = watch(adapter)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)
    assert [command for command, *_ in sent] == ["HASH", "READ", "HASH"]
    adapter.advance_frames(1)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)


def test_an_error_from_the_bridge_falls_back_for_that_domain_only(
    make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, bridge = make_pair(Behaviour(unhashable={"RAM"}))
    sent = watch(adapter)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)
    assert whole(adapter, "RAM") == bytes(bridge.game.ram)
    assert whole(adapter, "Cartridge ROM") == bridge.game.rom()
    assert whole(adapter, "Cartridge ROM") == bridge.game.rom()
    assert [command for command, *_ in sent] == ["HASH", "READ", "READ", "HASH", "READ", "HASH"]
    assert adapter.unhashed == {"RAM"}


@pytest.mark.parametrize("reply", ["", "AB,CD", "AB, ", " "], ids=["none", "two", "blank", "space"])
def test_a_bad_hash_reply_is_a_protocol_error(
    make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]], reply: str
) -> None:
    adapter, _bridge = make_pair(Behaviour(hash_reply=reply))
    with pytest.raises(AdapterError, match="bad HASH reply for RAM"):
        whole(adapter, "RAM")


def test_a_read_that_fails_keeps_nothing_half_read(big: Callable[..., MockPair]) -> None:
    adapter, emuhawk, sent = big()
    whole(adapter)
    emuhawk.broken_memory["Big"][0x3010] ^= 1
    watched = adapter._request
    failing = True

    def request(command: str, *args: str, timeout: float | None = None) -> str:
        if command == "READ" and failing:
            raise AdapterError("EmuHawk reported an error in READ: no")
        return watched(command, *args, timeout=timeout)

    adapter._request = request  # type: ignore[method-assign]
    with pytest.raises(AdapterError, match=r"reading Big at 0x3000 \(4096 bytes\)"):
        whole(adapter)
    failing = False
    sent.clear()
    assert whole(adapter) == bytes(emuhawk.broken_memory["Big"])
    assert sent == [("HASH", "0", str(BIG)), ("READ", "0", str(BIG))]  # nothing kept was used


def test_a_domain_whose_hash_fails_part_way_is_read_in_full(
    big: Callable[..., MockPair],
) -> None:
    adapter, emuhawk, sent = big()
    whole(adapter)
    emuhawk.broken["Big"] = (BIG, range(0x3000, 0x3001))  # that byte now throws when touched
    with pytest.raises(AdapterError, match="the piece at 0x3000"):
        whole(adapter)  # the hash failed, then the full read named the piece
    assert adapter.unhashed == {"Big"}
    emuhawk.broken["Big"] = (BIG, range(0))
    sent.clear()
    assert whole(adapter) == bytes(emuhawk.broken_memory["Big"])
    assert sent == [("READ", "0", str(BIG))]


def test_a_link_lost_while_hashing_is_a_lost_link_not_a_fallback(
    make_pair: Callable[..., tuple[BizHawkAdapter, FakeBridge]],
) -> None:
    adapter, _bridge = make_pair(Behaviour(hang_up={"HASH"}), reconnect=False)
    with pytest.raises(AdapterError):
        whole(adapter, "RAM")
    assert adapter.unhashed == frozenset()
