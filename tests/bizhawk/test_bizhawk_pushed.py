"""A frame of play is one request (T-632, protocol 6): what changed comes back with the reply to
whatever changed the game, and the lab's next read of each domain is answered from that."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from fake_bridge import Behaviour, FakeBridge
from mock_emuhawk import MockEmuHawk

from ai_goblin_gamer.adapters.bizhawk import FORGET_AFTER, HASH_PIECE, BizHawkAdapter
from ai_goblin_gamer.core import AdapterError, Button, Frame
from ai_goblin_gamer.observation.recording import Recorder
from practice_game import PracticeGame

RAM, ROM, BIG = "RAM", "Cartridge ROM", "Big"
BIG_SIZE = 0x10000
Sent = list[tuple[str, ...]]


def named(name: str) -> str:
    return name.encode().hex()


@dataclass
class Link:
    adapter: BizHawkAdapter
    emulator: FakeBridge | MockEmuHawk
    sent: Sent  # every request the adapter sent: (command, *arguments)

    @property
    def game(self) -> PracticeGame:
        return self.emulator.game

    def commands(self) -> list[str]:
        return [command for command, *_ in self.sent]

    def read(self, name: str = RAM) -> bytes:
        return self.adapter.read_memory(name, 0, self.adapter.capabilities.region(name).size)

    def everything(self) -> dict[str, bytes]:
        return {r.name: self.read(r.name) for r in self.adapter.capabilities.regions}

    def buttons(self) -> list[Button]:
        return sorted(self.adapter.capabilities.buttons, key=lambda b: b.name)

    def fail_next_advance(self) -> None:
        if isinstance(self.emulator, MockEmuHawk):
            self.emulator.fail_frame = self.game.frame
        else:
            self.emulator.behaviour.error.add("ADVANCE")

    def advances_again(self) -> None:
        if isinstance(self.emulator, MockEmuHawk):
            self.emulator.fail_frame = None
        else:
            self.emulator.behaviour.error.discard("ADVANCE")


def watch(adapter: BizHawkAdapter) -> Sent:
    sent: Sent = []
    original = adapter._request

    def request(command: str, *args: str, timeout: float | None = None) -> str:
        sent.append((command, *args))
        return original(command, *args, timeout=timeout)

    adapter._request = request  # type: ignore[method-assign]
    return sent


Make = Callable[..., Link]


@pytest.fixture
def links() -> Iterator[Callable[..., Link]]:
    made: list[Link] = []

    def make(kind: str, behaviour: Behaviour | None = None, **options: Any) -> Link:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=2)
        port = adapter.start_listening()
        emulator: FakeBridge | MockEmuHawk
        if kind == "fake bridge":
            emulator = FakeBridge(port, behaviour).start()
        else:
            emulator = MockEmuHawk(port, **options)
            if BIG in emulator.broken:
                content = bytes(random.Random(8).randrange(256) for _ in range(BIG_SIZE))
                emulator.broken_memory[BIG] = bytearray(content)
            emulator.start()
        adapter.connect()
        made.append(Link(adapter, emulator, watch(adapter)))
        return made[-1]

    yield make
    for link in made:
        link.adapter.close()
        link.emulator.stop()
        if isinstance(link.emulator, MockEmuHawk):
            assert link.emulator.errors == []


@pytest.fixture(params=["fake bridge", "real script"])
def link(request: pytest.FixtureRequest, links: Callable[..., Link]) -> Make:
    """A link of either kind: to the fake bridge, or to the real script under the mock."""
    return lambda **options: links(request.param, **options)


@pytest.fixture
def real(links: Callable[..., Link]) -> Make:
    """The real script under the mock, with a 64 KB domain the test can change directly."""
    return lambda **options: links(
        "real script", **{"broken": {BIG: (BIG_SIZE, range(0))}, **options}
    )


@pytest.fixture
def fake(links: Callable[..., Link]) -> Make:
    return lambda behaviour=None: links("fake bridge", behaviour)


# --- AC 1: a frame of play is one request -----------------------------------------------------


def test_a_frame_of_play_is_one_request(link: Make) -> None:
    made = link()
    adapter, game = made.adapter, PracticeGame(0)
    buttons = made.buttons()
    assert made.everything() == {RAM: bytes(game.ram), ROM: game.rom()}
    assert made.commands() == ["HASH", "READ", "HASH", "READ"]  # the first look at each domain
    made.sent.clear()
    expected: Sent = []
    seen = set()
    for frame in range(40):
        held = buttons[(frame // 8) % len(buttons)]
        if frame % 8 == 0:
            expected.append(("BUTTONS", named(held.name)))
        expected.append(("ADVANCE", "1"))
        adapter.set_buttons([held])
        assert adapter.advance_frames(1) == Frame(frame + 1)
        assert adapter.current_frame() == Frame(frame + 1)
        game.step([held.name])
        assert made.everything() == {RAM: bytes(game.ram), ROM: game.rom()}, frame
        seen.add(bytes(game.ram))
    assert made.sent == expected  # no HASH, no READ, no FRAME; buttons only when they change
    assert len(seen) > 30  # and the memory did change from frame to frame
    assert bytes(made.game.ram) == bytes(game.ram)


def test_a_recording_costs_one_request_a_frame(link: Make) -> None:
    made = link()
    game = PracticeGame(0)
    held = made.buttons()[:2]
    recorder = Recorder(made.adapter, screen=False)
    recorder.start()
    made.sent.clear()
    for _ in range(25):
        record = recorder.step(held)
        game.step([b.name for b in held])
        assert dict(record.memory) == {RAM: bytes(game.ram), ROM: game.rom()}
    buttons = ("BUTTONS", ",".join(sorted(named(b.name) for b in held)))
    # The frame number is asked for once: no reply has said it yet. After that, one a frame.
    assert made.sent == [("FRAME",), buttons] + [("ADVANCE", "1")] * 25


def test_several_frames_at_once_come_back_as_one_set_of_changes(link: Make) -> None:
    made = link()
    game = PracticeGame(0)
    made.everything()
    made.sent.clear()
    assert made.adapter.advance_frames(17) == Frame(17)
    for _ in range(17):
        game.step([])
    assert made.read() == bytes(game.ram)
    assert made.sent == [("ADVANCE", "17")]


# --- buttons are sent only when they differ ---------------------------------------------------


def test_buttons_are_sent_only_when_they_differ_from_the_ones_held(link: Make) -> None:
    made = link()
    adapter = made.adapter
    first, second = made.buttons()[:2]
    adapter.set_buttons([])  # a bridge that has just started holds nothing
    assert made.sent == []
    for held in ([first], [first], [first, second], [second, first], [], [], [second]):
        adapter.set_buttons(held)
    assert made.sent == [
        ("BUTTONS", named(first.name)),
        ("BUTTONS", ",".join(sorted([named(first.name), named(second.name)]))),
        ("BUTTONS",),
        ("BUTTONS", named(second.name)),
    ]


def test_buttons_not_answered_for_are_sent_again(fake: Make) -> None:
    made = fake()
    adapter = made.adapter
    first = made.buttons()[0]
    assert isinstance(made.emulator, FakeBridge)
    made.emulator.behaviour.error.add("BUTTONS")
    with pytest.raises(AdapterError):
        adapter.set_buttons([first])
    with pytest.raises(AdapterError):
        adapter.set_buttons([])  # what the bridge holds isn't known: even "none" is sent
    made.emulator.behaviour.error.discard("BUTTONS")
    adapter.set_buttons([])
    adapter.set_buttons([])
    assert made.commands() == ["BUTTONS", "BUTTONS", "BUTTONS"]


def test_a_new_link_holds_no_buttons(link: Make) -> None:
    made = link()
    adapter = made.adapter
    first = made.buttons()[0]
    adapter.set_buttons([first])
    adapter.disconnect()
    adapter.start_listening()
    adapter.connect()
    sent = watch(adapter)
    adapter.set_buttons([first])  # held on the old link, not on this one
    adapter.advance_frames(1)
    assert [command for command, *_ in sent] == ["BUTTONS", "ADVANCE"]
    game = PracticeGame(0)
    game.step([first.name])
    assert adapter.read_memory(RAM, 0, len(game.ram)) == bytes(game.ram)


# --- AC 2: a state loaded, a power-on ---------------------------------------------------------


def test_after_a_load_and_after_a_power_on_the_first_reads_cost_nothing(link: Make) -> None:
    made = link()
    adapter = made.adapter
    held = made.buttons()[:1]
    adapter.set_buttons(held)
    adapter.advance_frames(12)
    saved = made.everything()
    state = adapter.save_state()
    adapter.advance_frames(30)
    later = made.everything()
    assert later != saved
    made.sent.clear()

    adapter.load_state(state)
    assert adapter.current_frame() == Frame(12)
    assert made.everything() == saved
    assert made.commands() == ["LOAD"]

    adapter.advance_frames(30)
    assert made.everything() == later  # the same play from the same state
    adapter.power_on()
    assert adapter.current_frame() == Frame(0)
    fresh = PracticeGame(0)
    assert made.everything() == {RAM: bytes(fresh.ram), ROM: fresh.rom()}
    assert made.commands() == ["LOAD", "ADVANCE", "POWERON"]


# --- AC 3: a second read is a real look at the game -------------------------------------------


def test_a_second_read_with_nothing_run_between_asks_emuhawk(link: Make) -> None:
    made = link()
    size = made.adapter.capabilities.region(RAM).size
    made.everything()
    made.adapter.advance_frames(1)
    made.sent.clear()
    first = made.read()
    assert made.sent == []
    assert made.read() == first == bytes(made.game.ram)
    assert made.sent == [("HASH", named(RAM), "0", str(size), str(HASH_PIECE))]
    made.read()
    assert made.commands() == ["HASH", "HASH"]  # and every one after that


def test_bytes_that_read_differently_every_time_still_show_as_such(real: Make) -> None:
    noisy = range(0x10, 0x13)
    made = real(noisy={RAM: noisy})
    made.read()
    made.adapter.advance_frames(1)
    made.sent.clear()
    with_the_frame, asked = made.read(), made.read()
    assert made.commands() == ["HASH", "READ"]  # the second read went to EmuHawk
    assert {a for a in range(len(asked)) if asked[a] != with_the_frame[a]} == set(noisy)
    quiet = [a for a in range(len(asked)) if a not in noisy]
    assert all(asked[a] == made.game.ram[a] for a in quiet)


# --- AC 4: a write ----------------------------------------------------------------------------


def test_what_a_write_changed_comes_back_with_it(link: Make) -> None:
    made = link()
    adapter = made.adapter
    made.everything()
    adapter.advance_frames(3)
    made.sent.clear()
    adapter.write_chunk = 2
    adapter.write_memory(RAM, 0x40, b"\x01\x02\x03\x04\x05", source="cheat-1")
    after = made.read()
    assert after[0x40:0x45] == b"\x01\x02\x03\x04\x05"
    assert after == bytes(made.game.ram)
    assert adapter.current_frame() == Frame(3)
    assert made.sent == [
        ("WRITE", named(RAM), str(0x40), "0102"),
        ("WRITE", named(RAM), str(0x42), "0304"),
        ("WRITE", named(RAM), str(0x44), "05"),
    ]


def test_writes_and_loads_between_reads_are_not_frames_going_by(link: Make) -> None:
    """A cheat held on several values is several writes a frame, and thinking ahead loads a
    state before each future: a domain read after each frame is never forgotten for that."""
    made = link()
    adapter = made.adapter
    made.everything()
    state = adapter.save_state()
    adapter.advance_frames(1)
    made.sent.clear()
    for frame in range(6):
        for address in range(0x40, 0x45):
            adapter.write_memory(RAM, address, bytes([frame + 1]), source="cheat-1")
        if frame % 2:
            adapter.load_state(state)
        adapter.advance_frames(1)
        assert made.everything() == {RAM: bytes(made.game.ram), ROM: made.game.rom()}
    assert set(made.commands()) == {"WRITE", "LOAD", "ADVANCE"}


# --- AC 5: a domain nobody reads is forgotten -------------------------------------------------


def test_a_domain_not_read_is_forgotten_after_three_reports(link: Make) -> None:
    made = link()
    made.everything()
    made.sent.clear()
    for _ in range(6):
        made.adapter.advance_frames(1)
        assert made.read() == bytes(made.game.ram)
    advance = ("ADVANCE", "1")
    assert made.sent == [advance] * FORGET_AFTER + [("FORGET", named(ROM))] + [advance] * 3
    if isinstance(made.emulator, FakeBridge):
        assert list(made.emulator.reported) == [RAM]
    made.sent.clear()
    assert made.read(ROM) == made.game.rom()  # asked for again: a real look, and right
    assert made.commands() == ["HASH"]
    made.adapter.advance_frames(1)
    made.sent.clear()
    assert made.read(ROM) == made.game.rom()  # and reported again from then on
    assert made.sent == []


def test_a_domain_read_every_third_frame_is_never_forgotten(link: Make) -> None:
    made = link()
    made.everything()
    made.sent.clear()
    for frame in range(1, 13):
        made.adapter.advance_frames(1)
        made.read()
        if frame % FORGET_AFTER == 0:
            assert made.read(ROM) == made.game.rom()
    assert made.sent == [("ADVANCE", "1")] * 12


def test_forgotten_domains_cost_emuhawk_no_more_hashing(real: Make) -> None:
    made = real()
    emuhawk = made.emulator
    assert isinstance(emuhawk, MockEmuHawk)
    made.read()
    made.read(BIG)
    big_pieces = BIG_SIZE // HASH_PIECE
    hashed = []
    for _ in range(5):
        before = emuhawk.hashed
        made.adapter.advance_frames(1)
        made.read()
        hashed.append(emuhawk.hashed - before)
    assert hashed == [1 + big_pieces] * 3 + [1, 1]  # RAM is one piece
    assert made.commands().count("FORGET") == 1
    emuhawk.broken_memory[BIG][0x5001] ^= 0xFF  # it changes while nobody is told
    made.adapter.advance_frames(1)
    made.sent.clear()
    assert made.read(BIG) == bytes(emuhawk.broken_memory[BIG])
    assert made.sent == [
        ("HASH", named(BIG), "0", str(BIG_SIZE), str(HASH_PIECE)),
        ("READ", named(BIG), str(0x5000), str(HASH_PIECE)),
    ]


def test_only_the_pieces_that_changed_are_read_from_emuhawk(real: Make) -> None:
    made = real()
    emuhawk = made.emulator
    assert isinstance(emuhawk, MockEmuHawk)
    made.read()
    made.read(BIG)
    mark = len(emuhawk.read_sizes)
    made.adapter.advance_frames(1)
    assert emuhawk.read_sizes[mark:] == [len(emuhawk.game.ram)]  # nothing of Big changed
    emuhawk.broken_memory[BIG][0x5001] ^= 0xFF
    emuhawk.broken_memory[BIG][0xFFFF] ^= 0xFF
    mark = len(emuhawk.read_sizes)
    made.sent.clear()
    made.adapter.advance_frames(1)
    assert emuhawk.read_sizes[mark:] == [len(emuhawk.game.ram), HASH_PIECE, HASH_PIECE]
    assert made.read(BIG) == bytes(emuhawk.broken_memory[BIG])
    assert made.read() == bytes(emuhawk.game.ram)
    assert made.sent == [("ADVANCE", "1")]


def test_two_forgotten_domains_are_named_in_one_request(real: Make) -> None:
    made = real()
    made.everything()
    made.sent.clear()
    for _ in range(4):
        made.adapter.advance_frames(1)
    names = ",".join(named(n) for n in sorted([BIG, ROM, RAM]))
    assert made.sent == [("ADVANCE", "1")] * 3 + [("FORGET", names), ("ADVANCE", "1")]
    made.sent.clear()
    made.adapter.advance_frames(1)
    assert made.everything() == {
        BIG: bytes(made.emulator.broken_memory[BIG]),  # type: ignore[union-attr]
        RAM: bytes(made.game.ram),
        ROM: made.game.rom(),
    }
    assert made.commands() == ["ADVANCE", "HASH", "HASH", "READ", "HASH"]  # only RAM changed


# --- AC 6: a request that fails leaves nothing stale ------------------------------------------


def test_after_an_advance_that_failed_everything_is_asked_for_again(link: Make) -> None:
    made = link()
    adapter = made.adapter
    made.everything()
    adapter.advance_frames(3)
    made.fail_next_advance()
    made.sent.clear()
    with pytest.raises(AdapterError):
        adapter.advance_frames(2)
    assert adapter.current_frame() == Frame(made.game.frame)
    assert adapter.current_frame() == Frame(made.game.frame)
    assert made.read() == bytes(made.game.ram)
    assert made.commands() == ["ADVANCE", "FRAME", "FRAME", "HASH"]  # nothing ran: no READ
    made.advances_again()
    made.sent.clear()
    assert adapter.advance_frames(2) == Frame(5)
    assert made.read() == bytes(made.game.ram)
    assert made.sent == [("ADVANCE", "2")]


def test_frames_that_ran_before_the_one_that_failed_are_seen(real: Make) -> None:
    made = real()
    adapter, emuhawk = made.adapter, made.emulator
    assert isinstance(emuhawk, MockEmuHawk)
    made.read()
    adapter.advance_frames(3)
    before = made.read()
    emuhawk.fail_frame = 5  # frames 3 and 4 run, then the core fails
    made.sent.clear()
    with pytest.raises(AdapterError, match="the core failed on this frame"):
        adapter.advance_frames(4)
    assert adapter.current_frame() == Frame(5)
    assert made.read() == bytes(emuhawk.game.ram) != before
    assert made.commands() == ["ADVANCE", "FRAME", "HASH", "READ"]


def test_after_a_load_that_failed_everything_is_asked_for_again(link: Make) -> None:
    made = link()
    adapter = made.adapter
    made.everything()
    state = adapter.save_state()
    adapter.advance_frames(4)
    for known in made.emulator.states:  # the state has gone bad behind the bridge's back
        made.emulator.states[known] = b"not a state"
    made.sent.clear()
    with pytest.raises(AdapterError):
        adapter.load_state(state)
    assert adapter.current_frame() == Frame(4)
    assert made.read() == bytes(made.game.ram)
    assert made.commands() == ["LOAD", "FRAME", "HASH"]


# --- AC 7: a domain that can no longer be hashed ----------------------------------------------


@pytest.mark.parametrize("how", ["an empty hash", "a hash that throws"])
def test_a_domain_that_stops_hashing_while_reported_is_read_the_old_way(
    how: str, real: Make, caplog: pytest.LogCaptureFixture
) -> None:
    made = real()
    emuhawk = made.emulator
    assert isinstance(emuhawk, MockEmuHawk)
    made.read()
    made.read(BIG)
    made.adapter.advance_frames(1)
    assert made.read(BIG) == bytes(emuhawk.broken_memory[BIG])
    if how == "an empty hash":
        emuhawk.no_hash.add(BIG)
    else:
        emuhawk.broken[BIG] = (BIG_SIZE, range(0x3000, 0x3001))
    emuhawk.broken_memory[BIG][0x0123] ^= 0xFF
    made.sent.clear()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer"):
        made.adapter.advance_frames(1)  # the bridge says it can't go through Big any more
        assert made.read() == bytes(emuhawk.game.ram)  # the other domain came with the frame
        made.adapter.advance_frames(1)  # and it says so once: it has stopped trying
        assert made.read() == bytes(emuhawk.game.ram)
        assert made.sent == [("ADVANCE", "1")] * 2
        emuhawk.broken[BIG] = (BIG_SIZE, range(0))  # readable (again); still no hash, if none
        made.sent.clear()
        for _ in range(3):
            assert made.read(BIG) == bytes(emuhawk.broken_memory[BIG])
            made.adapter.advance_frames(1)
            assert made.read() == bytes(emuhawk.game.ram)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if how == "an empty hash":  # asked the old way it can't be hashed either: said once
        assert made.commands() == ["HASH", "READ", "ADVANCE"] + ["READ", "ADVANCE"] * 2
        assert len(warnings) == 1
        assert warnings[0].startswith("EmuHawk can't hash Big (")
    else:  # it hashes again: the piece that changed is read, and it is reported once more
        assert made.commands() == ["HASH", "READ", "ADVANCE", "ADVANCE", "ADVANCE"]
        assert made.sent[1] == ("READ", named(BIG), "0", str(HASH_PIECE))
        assert warnings == []


@pytest.mark.parametrize("kind", ["fake bridge", "real script"])
def test_a_domain_that_stops_hashing_between_two_reads_is_no_longer_reported(
    kind: str, links: Callable[..., Link], caplog: pytest.LogCaptureFixture
) -> None:
    """Found by a mutation check: the lab stopped expecting reports of the domain, the bridge
    went on sending them, and the first one ended the link as a protocol error."""
    if kind == "fake bridge":
        made = links(kind, Behaviour(more_memory={BIG: bytearray(BIG_SIZE)}))
        memory = made.emulator.behaviour.more_memory[BIG]  # type: ignore[union-attr]
    else:
        made = links(kind, broken={BIG: (BIG_SIZE, range(0))})
        memory = made.emulator.broken_memory[BIG]  # type: ignore[union-attr]
    made.everything()
    made.adapter.advance_frames(1)
    assert made.everything()[BIG] == bytes(memory)  # reported, and came with the frame
    if isinstance(made.emulator, FakeBridge):
        made.emulator.behaviour.unhashable.add(BIG)
    else:
        made.emulator.no_hash.add(BIG)
    made.sent.clear()
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer"):
        for turn in range(6):
            memory[0x7000 + turn] ^= 0xFF
            assert made.everything()[BIG] == bytes(memory), turn  # the first is a second read
            made.adapter.advance_frames(1)
    whole = ("READ", named(BIG), "0", str(BIG_SIZE))
    assert [s for s in made.sent if s[1:2] == (named(BIG),)] == [
        ("HASH", named(BIG), "0", str(BIG_SIZE), str(HASH_PIECE)),  # refused: read in full
        *[whole] * 6,
    ]
    assert "FORGET" not in made.commands()  # the bridge was never left reporting it
    assert made.commands().count("ADVANCE") == 6
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].startswith("EmuHawk can't hash Big (")


def test_a_new_link_starts_with_nothing_kept_from_the_old_one(link: Make) -> None:
    made = link()
    adapter = made.adapter
    made.everything()
    adapter.advance_frames(7)  # every domain's changes came with it; nothing reads them
    adapter.disconnect()
    made.game.step(())  # the game moves on while nobody is connected
    adapter.start_listening()
    adapter.connect()
    sent = watch(adapter)
    assert adapter.current_frame() == Frame(made.game.frame) == Frame(8)
    assert made.read() == bytes(made.game.ram)
    for _ in range(FORGET_AFTER + 1):  # the ROM isn't reported on this link: nothing to forget
        adapter.advance_frames(1)
        assert made.read() == bytes(made.game.ram)
    assert [command for command, *_ in sent] == ["FRAME", "HASH", "READ"] + ["ADVANCE"] * 4


def test_a_domain_the_bridge_gives_up_on_is_asked_for_afresh(fake: Make) -> None:
    made = fake()
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    made.everything()
    made.adapter.advance_frames(2)
    bridge.behaviour.extra_changes = f" {named(RAM)}:!"
    made.adapter.advance_frames(2)
    bridge.behaviour.extra_changes = ""
    made.sent.clear()
    assert made.read() == bytes(bridge.game.ram)
    assert made.read(ROM) == bridge.game.rom()
    size = made.adapter.capabilities.region(RAM).size
    assert made.sent == [  # RAM is looked at afresh (its one piece changed); the ROM came as usual
        ("HASH", named(RAM), "0", str(size), str(HASH_PIECE)),
        ("READ", named(RAM), "0", str(size)),
    ]
    made.adapter.advance_frames(1)
    made.sent.clear()
    assert made.read() == bytes(bridge.game.ram)  # hashed again: reported again
    assert made.sent == []


# --- a reply that isn't what the bridge sends -------------------------------------------------


def piece(name: str, number: str, digest: str, data: str) -> str:
    return f" {named(name)}:{number}:{digest}:{data}"


RAM_HEX = "00" * 0x800


@pytest.mark.parametrize(
    "extra",
    [
        " zz:0:AB:00",
        f" {named(RAM)}",
        f" {named(RAM)}:",
        f" {named(RAM)}:0:AB",
        piece(RAM, "0", "AB", RAM_HEX) + ":00",
        piece("Nope", "0", "AB", "00"),
        piece(ROM, "0", "AB", "00"),  # a real domain, but not one the lab hashed
        piece(RAM, "x", "AB", RAM_HEX),
        piece(RAM, "-1", "AB", RAM_HEX),
        piece(RAM, "0", "", RAM_HEX),
        piece(RAM, "1", "AB", RAM_HEX),
        piece(RAM, "0", "AB", RAM_HEX[2:]),
        piece(RAM, "0", "AB", RAM_HEX + "00"),
        piece(RAM, "0", "AB", "zz" * 0x800),
        "  ",
    ],
)
def test_changes_that_make_no_sense_lose_the_link(extra: str, fake: Make) -> None:
    made = fake()
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    assert len(RAM_HEX) == 2 * made.adapter.capabilities.region(RAM).size
    made.read()
    made.adapter.advance_frames(1)
    kept = made.read()
    bridge.behaviour.extra_changes = extra
    with pytest.raises(AdapterError, match="protocol error: bad ADVANCE reply '2"):
        made.adapter.advance_frames(1)
    with pytest.raises(AdapterError, match="lost"):  # nothing half-applied is left to be read
        made.read()
    assert kept != bytes(bridge.game.ram)


@pytest.mark.parametrize("reply", ["", "x", "-1", "1.5", f"x{piece(RAM, '0', 'AB', RAM_HEX)}"])
@pytest.mark.parametrize("command", ["ADVANCE", "LOAD", "POWERON", "WRITE"])
def test_a_reply_without_the_frame_number_loses_the_link(
    command: str, reply: str, fake: Make
) -> None:
    made = fake()
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    adapter = made.adapter
    made.read()
    state = adapter.save_state()
    bridge.behaviour.changes_reply = reply
    ask: dict[str, Callable[[], object]] = {
        "ADVANCE": lambda: adapter.advance_frames(1),
        "LOAD": lambda: adapter.load_state(state),
        "POWERON": adapter.power_on,
        "WRITE": lambda: adapter.write_memory(RAM, 0, b"\x01", source="cheat-1"),
    }
    with pytest.raises(AdapterError, match=f"protocol error: bad {command} reply"):
        ask[command]()
    with pytest.raises(AdapterError, match="lost"):
        made.read()


@pytest.mark.parametrize(
    ("number", "data"),
    [("-1", "00" * HASH_PIECE), ("16", ""), ("99", ""), ("15", "00" * (HASH_PIECE - 1))],
    ids=["before the first", "one past the last", "far past", "a byte short"],
)
def test_a_piece_outside_a_domain_of_whole_pieces_loses_the_link(
    number: str, data: str, fake: Make
) -> None:
    made = fake(Behaviour(more_memory={BIG: bytearray(BIG_SIZE)}))
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    made.read(BIG)
    bridge.behaviour.extra_changes = piece(BIG, number, "AB", data)
    with pytest.raises(AdapterError, match="protocol error: bad ADVANCE reply '1"):
        made.adapter.advance_frames(1)
    with pytest.raises(AdapterError, match="lost"):
        made.read(BIG)


def test_the_last_piece_of_a_domain_of_whole_pieces_is_put_in_its_place(fake: Make) -> None:
    made = fake(Behaviour(more_memory={BIG: bytearray(BIG_SIZE)}))
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    made.read(BIG)
    bridge.behaviour.extra_changes = piece(BIG, "15", "AB", "5a" * HASH_PIECE)
    made.adapter.advance_frames(1)
    assert made.read(BIG) == bytes(BIG_SIZE - HASH_PIECE) + b"\x5a" * HASH_PIECE


def test_a_right_piece_is_taken_whatever_its_hash_looks_like(fake: Make) -> None:
    made = fake()
    bridge = made.emulator
    assert isinstance(bridge, FakeBridge)
    made.read()
    bridge.behaviour.extra_changes = piece(RAM, "0", "anything", "5a" * 0x800)
    made.adapter.advance_frames(1)
    assert made.read() == b"\x5a" * 0x800  # the last piece named in the reply is the one kept
    bridge.behaviour.extra_changes = ""
    assert made.read() == bytes(bridge.game.ram)  # and a real look puts it right


# --- AC 9: part of a domain -------------------------------------------------------------------


def test_part_of_a_domain_is_asked_for_and_leaves_the_whole_read_free(link: Make) -> None:
    made = link()
    made.everything()
    made.adapter.advance_frames(5)
    made.sent.clear()
    assert made.adapter.read_memory(RAM, 4, 9) == bytes(made.game.ram[4:13])
    assert made.sent == [("READ", named(RAM), "4", "9")]
    assert made.read() == bytes(made.game.ram)
    assert len(made.sent) == 1


def test_with_hashes_turned_off_nothing_is_answered_from_what_was_kept(link: Make) -> None:
    made = link()
    size = made.adapter.capabilities.region(RAM).size
    made.everything()
    made.adapter.advance_frames(2)
    made.adapter.use_hashes = False
    made.sent.clear()
    assert made.read() == bytes(made.game.ram)
    assert made.sent == [("READ", named(RAM), "0", str(size))]


# --- AC 10: the traffic line ------------------------------------------------------------------


def test_the_traffic_line_says_the_frames_run(link: Make) -> None:
    made = link()
    adapter = made.adapter
    adapter.stats.flush()
    adapter.advance_frames(5)
    adapter.advance_frames(1)
    made.fail_next_advance()
    with pytest.raises(AdapterError):
        adapter.advance_frames(7)  # not run (or not all): not counted
    assert adapter.stats.summary().startswith("EmuHawk answered 3 requests and ran 6 frames in ")
