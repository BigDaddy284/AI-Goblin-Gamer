"""T-743 Part A (AC 1 to 5): other lives values found from the failed lives test's own play.

The lives test's play without the lives cheat holds health where it runs out until the game
ends; what it spent while the game was still in play becomes further lives candidates. Every
game here is scripted in the test; nothing in it is any real game's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, CheatStatus, infinite_lives, search_lives
from ai_goblin_gamer.cheats import lives as lives_module
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.player.reaching import reach_further
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    LIVES_TEST,
    SPENT,
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    RelationKind,
    Relationship,
    Role,
    lives_candidates,
    name_lives,
    record_roles,
    role_place,
    ruled_out_lives,
    spent_values,
    value_places,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY, Press
from ai_goblin_gamer.understanding.countdowns import COUNTDOWN
from ai_goblin_gamer.understanding.relationships import Support
from ai_goblin_gamer.understanding.roles import is_count
from ai_goblin_gamer.understanding.starting import StartPress

GAME = GameId("TEST", "crc32", "07430001")
SIZE = 32
POS, OVER, HEALTH, DECOY, COUNTER = 0, 1, 2, 3, 4
GAP = 250  # frames between two losses while health is at 0
LEFT, RIGHT = Button("Left"), Button("Right")
SIGN = (("RAM", POS, "Right", "Left"),)
INPUTS = [[RIGHT]] * 10 + [[LEFT]] * 10  # the lab's own inputs, played over and over


def name(address: int) -> str:
    return f"RAM 0x{address:04X}"


Loss = Callable[[bytearray, int], None]


class Spender(EmulatorAdapter):
    """Right and Left move a position one a frame. While health is 0, a loss comes every
    ``GAP`` frames (the first ``GAP`` frames after the start): the decoy falls by one (down to
    0), the counter falls by one, ``on_loss`` changes what the test asks, and health is back to
    3. The game is over when the counter reaches 0 (``on_end`` then runs); then the pad moves
    nothing. With ``endless`` the game never ends."""

    def __init__(
        self,
        start: Mapping[int, int] | None = None,
        *,
        on_loss: Loss | None = None,
        on_end: Callable[[bytearray], None] | None = None,
        endless: bool = False,
        counter: int = 4,
    ) -> None:
        super().__init__()
        self.ram = bytearray(SIZE)
        self.ram[POS], self.ram[HEALTH], self.ram[DECOY], self.ram[COUNTER] = 100, 3, 2, counter
        for address, value in (start or {}).items():
            self.ram[address] = value
        self.on_loss, self.on_end, self.endless = on_loss, on_end, endless
        self.frame, self.last_loss, self.losses = 0, 0, 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int, int, int]] = {}
        self.made = 0
        self.advanced = 0  # every frame played, by anyone (AC 5)
        self.reads: list[str] = []

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", SIZE, True),), (LEFT, RIGHT)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.advanced += 1
            ram = self.ram
            if not ram[OVER]:
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[HEALTH] == 0 and self.frame - self.last_loss >= GAP:
                    self._loss()
            self.frame += 1

    def _loss(self) -> None:
        ram = self.ram
        self.losses += 1
        self.last_loss = self.frame
        ram[DECOY] = max(ram[DECOY] - 1, 0)
        ram[COUNTER] = max(ram[COUNTER] - 1, 0)
        if self.on_loss is not None:
            self.on_loss(ram, self.losses)
        ram[HEALTH] = 3
        if ram[COUNTER] == 0 and not self.endless:
            ram[OVER] = 1
            if self.on_end is not None:
                self.on_end(ram)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads.append(region)
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes([self.ram[OVER] * 200, 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame, self.last_loss, self.losses)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame, self.last_loss, self.losses = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        pass


def value(address: int, low: int, high: int, *, size: int = 1, region: str = "RAM") -> Finding:
    return Candidate(
        CandidateKind.BOUNDED,
        region,
        address,
        size,
        None if size == 1 else "little",
        "moves",
        (),
        100,
        {"min": low, "max": high, "distinct": high - low + 1},
    ).to_finding()


def falls_when_health_runs_out(address: int) -> Finding:
    """The lab's own relationship: this value goes down when health is held at 0."""
    supports = tuple(Support((Frame(300 * (k + 1)),), "seen", value=0) for k in range(2))
    return Relationship(
        RelationKind.AT_LIMIT,
        ((name(address), "goes down"),),
        None,
        name(HEALTH),
        "lowest",
        0,
        supports,
    ).to_finding()


def way_in() -> Finding:
    way = PlayStart(
        Frame(0),
        (),
        (StartPress(RIGHT, Press.TAP, ("Left", "Right")),),
        Frame(40),
        20,
        20,
        opposed=SIGN,
    )
    return way.to_finding()


def notebook(*places: Finding) -> Notebook:
    """What the lab knows: health, the decoy (which goes down when health runs out, so it is
    named lives with health), the sign of play and any other ``places``. The counter never
    changed in exploring: it is no value."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(DECOY, 0, 2))
    for place in places:
        book.record(place)
    book.record(falls_when_health_runs_out(DECOY))
    record_roles(book)
    book.record(way_in())
    return book


def connected(**options: object) -> Spender:
    game = Spender(**options)  # type: ignore[arg-type]
    game.connect()
    return game


def lives_test(game: Spender, book: Notebook) -> lives_module.LivesTest:
    cheat = infinite_lives(book)
    assert cheat is not None
    return lives_module.test_infinite_lives(game, CheatEngine(game), book, cheat, inputs=INPUTS)


def spent_entries(book: Notebook) -> list[list[object]]:
    finding = book.get(SPENT)
    assert finding is not None
    (evidence,) = finding.evidence
    return [list(entry) for entry in evidence.details["spent"]]


def spent_names(book: Notebook) -> list[str]:
    return [str(entry[0]) for entry in spent_entries(book)]


# --- AC 1: the relationship's value fails, the counter it spent is found and works ------------


def test_ac1_the_counter_spent_in_the_failed_test_is_named_tested_and_works() -> None:
    game, book = connected(), notebook()
    assert role_place(book, Role.LIVES) is not None
    assert role_place(book, Role.LIVES)[0] == name(DECOY)  # type: ignore[index]
    assert name(COUNTER) not in value_places(book)  # never changed in exploring
    engine = CheatEngine(game)
    before = bytes(game.ram), game.frame, set(game.states)
    search = search_lives(game, engine, book, inputs=INPUTS)
    assert [t.value for t in search.tried] == [name(DECOY), name(COUNTER)]
    decoy, counter = search.tried
    # The decoy, held at 2, doesn't stop the counter running out: the game ends (the fourth
    # loss, frame 1000) and the check at frame 1200 finds it, with the cheat and without.
    assert decoy.status is CheatStatus.FAILED
    assert decoy.reason == (
        "holding RAM 0x0003 at 2 did not keep the game going: it ended at frame 1200"
    )
    # The counter, held at 4 (read at the start of the play), keeps it going.
    assert counter.status is CheatStatus.WORKS
    assert counter.cheat.address == COUNTER
    assert counter.cheat.data == bytes([4])
    assert counter.reason == (
        "holding RAM 0x0004 at 4 kept the game going: with RAM 0x0002 (health) at 0, without it "
        "the game ended at frame 1200, and with it the game was in play at all 6 checks over "
        "1800 frames"
    )
    assert search.line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0004 (kept the game going)"
    )
    # The lab's notebook: the decoy is shown not to be lives; the counter, found spent, became a
    # value and is named lives from the spent finding.
    assert ruled_out_lives(book) == {name(DECOY)}
    assert name(COUNTER) in value_places(book)
    role = book.get(Role.LIVES.subject)
    assert role is not None
    assert role.claim == (
        "RAM 0x0004 is lives: it went down while health was held at the value it runs out at, "
        "until the game ended"
    )
    assert role.confidence is Confidence.MEDIUM
    spent = book.get(SPENT)
    assert spent is not None
    assert spent_entries(book) == [[name(COUNTER), 4, 1, 3]]  # 4, 3, 2, 1 at the checks in play
    # The game is put back exactly; only cheats wrote, and all are off.
    assert (bytes(game.ram), game.frame, set(game.states)) == before
    assert not engine.any_on


def test_ac1_step_3s_line_lists_both_tries() -> None:
    game, book = connected(), notebook()
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.cheat.address == COUNTER
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0004 (kept the game going)"
    )


def test_ac1_the_spent_finding_says_what_was_read() -> None:
    game, book = connected(), notebook()
    test = lives_test(game, book)
    assert test.status is CheatStatus.FAILED
    spent = book.get(SPENT)
    assert spent is not None
    assert spent.claim == (
        "with RAM 0x0002 (health) held at 0, until the game ended at frame 1200, these went "
        "down and never up: RAM 0x0004 (4 to 1, 3 falls)"
    )
    assert spent.confidence is Confidence.MEDIUM
    (evidence,) = spent.evidence
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 1
    assert evidence.with_cheats
    assert evidence.supports
    assert evidence.frames == (Frame(1200),)
    assert evidence.details["health"] == name(HEALTH)
    assert evidence.details["held_at"] == 0
    assert evidence.details["ended"] == 1200
    assert evidence.summary == (
        "read the memory areas of the lab's values at the start of the lives test's play "
        "without the lives cheat and at each check while the game was in play (4 readings), "
        "with RAM 0x0002 (health) held at 0"
    )


# --- AC 2: which bytes count as spent ----------------------------------------------------------


def run(start: Mapping[int, int], on_loss: Loss, *places: Finding, **options: object) -> Notebook:
    """The decoy's lives test on a game whose losses also do ``on_loss``; the counter starts
    at 5, so the game ends at the fifth loss (frame 1250) and the check at 1500 finds it: the
    readings are those of the start and the checks at 300, 600, 900 and 1200."""
    game = connected(start=start, on_loss=on_loss, counter=5, **options)
    book = notebook(*places)
    assert lives_test(game, book).status is CheatStatus.FAILED
    return book


def falls(*addresses: int) -> Loss:
    def loss(ram: bytearray, _: int) -> None:
        for address in addresses:
            ram[address] -= 1

    return loss


def test_ac2_a_byte_that_rises_once_between_two_falls_is_left_out() -> None:
    def loss(ram: bytearray, number: int) -> None:
        ram[5] += 1 if number == 2 else -1  # 10, 9, 10, 9, 8 at the readings
        ram[6] -= 1

    book = run({5: 10, 6: 10}, loss)
    assert name(5) not in spent_names(book)
    assert name(6) in spent_names(book)  # the same falls without the rise: spent


def test_ac2_a_byte_that_rises_only_at_the_reading_that_found_the_end_still_counts() -> None:
    def back(ram: bytearray) -> None:
        ram[6] = 10  # a game that ends sets it back

    book = run({6: 10}, falls(6), on_end=back)
    assert [name(6), 10, 6, 4] in spent_entries(book)


def test_ac2_the_held_health_is_left_out() -> None:
    book = run({}, falls())
    # Health read 3 at the start and 0 at every check (held there): it fell and never rose.
    assert name(HEALTH) not in spent_names(book)
    assert spent_names(book) == [name(COUNTER)]


def test_ac2_a_value_shown_not_to_be_lives_is_left_out() -> None:
    failed = Finding(
        f"{LIVES_TEST}{name(7)}",
        "holding RAM 0x0007 at 9 did not keep the game going: it ended at frame 300",
        Confidence.CONFIRMED,
        (
            Evidence(
                EvidenceKind.EXPERIMENT,
                "tested",
                trials=2,
                with_cheats=True,
                details={"lives_test": "failed", "named": name(7)},
            ),
        ),
    )
    book = run({7: 9}, falls(7), value(7, 5, 9), failed)
    assert name(7) in ruled_out_lives(book)
    assert name(7) not in spent_names(book)
    assert name(DECOY) not in spent_names(book)  # the decoy itself, just shown not to be lives


def found_twice(subject: str, details: Mapping[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=details)
        for k in (1, 2)
    )
    return Finding(subject, "seen", Confidence.HIGH, evidence)


def at(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def test_ac2_a_pad_copy_is_left_out() -> None:
    copy = found_twice(f"{INPUT_COPY}{name(8)}", at(8))
    book = run({8: 9}, falls(8), value(8, 5, 9), copy)
    assert name(8) not in spent_names(book)


def test_ac2_a_countdown_is_left_out() -> None:
    clock = found_twice(f"{COUNTDOWN}{name(9)}", at(9))
    book = run({9: 9}, falls(9), value(9, 5, 9), clock)
    assert name(9) not in spent_names(book)


def test_ac2_a_progress_value_is_left_out() -> None:
    progress = found_twice(f"progress: {name(10)}", at(10, kind="progress"))
    book = run({10: 9}, falls(10), value(10, 5, 9), progress)
    assert name(10) not in spent_names(book)


def test_ac2_the_game_score_is_left_out() -> None:
    # The game score's place, even though it is no value place of its own.
    score = found_twice(GAME_SCORE, at(11, kind="game score", value_subject=name(11)))
    book = run({11: 9}, falls(11), score)
    assert name(11) not in spent_names(book)


def test_ac2_each_left_out_value_would_count_without_its_finding() -> None:
    """The controls of the left-out tests: the same bytes, with no finding to leave them out,
    are spent."""
    book = run({7: 9, 8: 9, 9: 9, 10: 9, 11: 9}, falls(7, 8, 9, 10, 11), value(7, 5, 9))
    assert {name(a) for a in (7, 8, 9, 10, 11)} <= set(spent_names(book))


def test_ac2_ordered_by_falls_then_area_and_address() -> None:
    """T-746 (AC 3): most falls first (was fewest first: 12, 15, 20, 14, the counter, 13, the
    claim "RAM 0x000C (9 to 8, 1 fall), RAM 0x000F (9 to 8, 1 fall), RAM 0x0014 (9 to 8, 1
    fall), RAM 0x000E (9 to 7, 2 falls), RAM 0x0004 (5 to 1, 4 falls), RAM 0x000D (9 to 5, 4
    falls)"); then area and address, as before."""

    def loss(ram: bytearray, number: int) -> None:
        ram[13] -= 1  # every loss: 4 falls by the check at 1200
        if number <= 2:
            ram[14] -= 1  # 2 falls
        if number == 1:
            ram[12] -= 1  # 1 fall
            ram[15] -= 1  # 1 fall
        if number == 3:
            ram[20] -= 1  # 1 fall

    book = run({12: 9, 13: 9, 14: 9, 15: 9, 20: 9}, loss, value(15, 5, 9))
    assert spent_entries(book) == [
        [name(COUNTER), 5, 1, 4],
        [name(13), 9, 5, 4],
        [name(14), 9, 7, 2],
        [name(12), 9, 8, 1],
        [name(15), 9, 8, 1],  # a value place: the same order as a byte that is none
        [name(20), 9, 8, 1],
    ]
    assert book.get(SPENT).claim.endswith(  # type: ignore[union-attr]
        "these went down and never up: RAM 0x0004 (5 to 1, 4 falls), RAM 0x000D (9 to 5, 4 "
        "falls), RAM 0x000E (9 to 7, 2 falls), RAM 0x000C (9 to 8, 1 fall), RAM 0x000F (9 to 8, "
        "1 fall), RAM 0x0014 (9 to 8, 1 fall)"
    )


def test_ac2_the_claim_names_the_first_10_and_how_many_more() -> None:
    addresses = range(12, 24)
    book = run({a: 9 for a in addresses}, falls(*addresses))
    assert len(spent_entries(book)) == 13  # the twelve and the counter
    claim = book.get(SPENT).claim  # type: ignore[union-attr]
    assert claim.endswith(", and 3 more")
    assert claim.count(" falls)") == 10


def test_ac2_a_value_of_several_bytes_is_read_in_its_order() -> None:
    def loss(ram: bytearray, _: int) -> None:
        number = int.from_bytes(ram[16:18], "little") - 1
        ram[16:18] = number.to_bytes(2, "little")

    # 256 is 00 01: its low byte goes 0 to 255 (a fall of one, as a byte) and back down, its
    # high byte 1 to 0; read as one value it falls 256, 255, 254, 253, 252.
    book = run({16: 0, 17: 1}, loss, value(16, 200, 300, size=2))
    entries = spent_entries(book)
    assert ["RAM 0x0010-0x0011", 256, 252, 4] in entries
    assert name(16) not in spent_names(book)
    assert name(17) not in spent_names(book)  # its bytes are the value's, not values of their own


def test_ac2_a_byte_that_is_no_value_yet_gets_a_value_finding() -> None:
    book = run({}, falls())
    assert name(COUNTER) in value_places(book)
    found = book.get(name(COUNTER))
    assert found is not None
    assert found.confidence is Confidence.MEDIUM
    assert not found.found_with_cheats  # read at the start, before any cheat was on
    fell, start = found.evidence
    assert fell.with_cheats
    assert not start.with_cheats
    assert start.summary == "read at 5 at the start of that play, before any cheat was on"
    details = value_places(book)[name(COUNTER)]
    assert dict(details) == {
        "kind": "bounded value",
        "region": "RAM",
        "address": COUNTER,
        "size": 1,
        "order": None,
        "min": 5,
        "max": 5,
        "distinct": 1,
        "values": (5,),
        "fell_through": (1, 2, 3, 4, 5),
        "changes_without": 0,
        "changes_fell": 4,
    }
    # A count, judged by what it fell through (it held still at the start).
    assert is_count(details["fell_through"], details["changes_fell"])
    # A value place spent is not recorded again.
    assert book.get(name(DECOY)) is not None
    assert book.get(name(DECOY)).claim != found.claim  # type: ignore[union-attr]


def test_ac2_only_the_areas_the_emulator_offers_are_read() -> None:
    gone = value(0, 0, 9, region="Bus")  # a value in an area left out as a view
    game = connected(counter=5)
    book = notebook(gone)
    assert "Bus" in {p["region"] for p in value_places(book).values()}
    assert lives_test(game, book).status is CheatStatus.FAILED
    assert "Bus" not in game.reads
    assert spent_names(book) == [name(COUNTER)]


def test_a_game_that_ends_by_the_first_check_spent_nothing_read() -> None:
    """Only the start was read while the game was in play: nothing can have fallen."""
    game = connected(counter=1)  # the first loss, at frame 250, ends it
    book = notebook()
    assert lives_test(game, book).status is CheatStatus.FAILED
    spent = book.get(SPENT)
    assert spent is not None
    assert spent_entries(book) == []
    assert spent.claim == (
        "nothing was spent but the game ended at frame 300, with RAM 0x0002 (health) held at 0: "
        "no value went down and never up while the game was in play"
    )
    assert lives_candidates(book) == (name(DECOY),)


# --- AC 3: no game end, no spent finding -------------------------------------------------------


def test_ac3_no_game_end_in_the_play_without_records_no_spent_finding() -> None:
    game, book = connected(endless=True), notebook()
    test = lives_test(game, book)
    assert test.status is CheatStatus.UNTESTED
    assert book.get(SPENT) is None
    assert name(COUNTER) not in value_places(book)


def test_ac3_a_check_that_cant_tell_records_no_spent_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game, book = connected(), notebook()
    monkeypatch.setattr(lives_module, "in_play", lambda *_: None)
    assert lives_test(game, book).status is CheatStatus.UNTESTED
    assert book.get(SPENT) is None


# --- AC 5: the reading plays no frame and writes nothing --------------------------------------

# Measured on main at a50bc6c with this test's game and inputs, before T-743's reading: the
# frames every request played and the memory writes of one lives test, of the decoy (it fails)
# and of the counter when the counter is named lives (it works).
MAIN_FRAMES = {"decoy": 2_720, "counter": 3_400}
MAIN_WRITES = {"decoy": 3_612, "counter": 4_816}


def counter_named() -> Notebook:
    """The counter, seen as a value going down when health runs out, named lives."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(COUNTER, 1, 4))
    book.record(falls_when_health_runs_out(COUNTER))
    record_roles(book)
    book.record(way_in())
    return book


@pytest.mark.parametrize("which", ["decoy", "counter"])
def test_ac5_the_reading_plays_no_extra_frame_and_writes_nothing(which: str) -> None:
    game = connected()
    book = notebook() if which == "decoy" else counter_named()
    reads = len(game.reads)
    test = lives_test(game, book)
    assert test.status is (CheatStatus.FAILED if which == "decoy" else CheatStatus.WORKS)
    assert book.get(SPENT) is not None  # it read and recorded
    assert len(game.reads) > reads
    assert (game.advanced, len(game.write_log)) == (MAIN_FRAMES[which], MAIN_WRITES[which])
    assert {w.source for w in game.write_log.records} <= {
        "cheat:infinite-lives",
        "cheat:lowhealth-ram-2-0",
    }


# --- AC 4: lives candidates and naming --------------------------------------------------------


def spent_finding(*entries: tuple[str, int, int, int]) -> Finding:
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        "read",
        frames=(Frame(1200),),
        trials=1,
        with_cheats=True,
        details={"spent": [list(e) for e in entries], "health": name(HEALTH), "held_at": 0},
    )
    return Finding(SPENT, "spent", Confidence.MEDIUM, (evidence,))


def test_ac4_relationship_targets_first_then_spent_values_once_each() -> None:
    book = notebook(value(6, 0, 9), value(7, 0, 9))
    book.record(falls_when_health_runs_out(6))
    book.record(spent_finding((name(7), 9, 5, 1), (name(DECOY), 2, 0, 2), (name(6), 9, 8, 3)))
    assert lives_candidates(book) == (name(DECOY), name(6), name(7))
    assert spent_values(book) == (name(7), name(DECOY), name(6))


def test_ac4_spent_values_that_are_no_value_are_not_candidates() -> None:
    book = notebook()
    book.record(spent_finding(("RAM 0x001F", 9, 5, 1)))
    assert spent_values(book) == ()
    assert lives_candidates(book) == (name(DECOY),)


def test_ac4_name_lives_from_the_spent_finding() -> None:
    book = notebook(value(7, 0, 9))
    spent = book.record(spent_finding((name(7), 9, 5, 1)))
    role = name_lives(book, name(7))
    assert role.subject == Role.LIVES.subject
    assert role.confidence is Confidence.MEDIUM
    assert role.claim == (
        "RAM 0x0007 is lives: it went down while health was held at the value it runs out at, "
        "until the game ended"
    )
    assert len(role.evidence) == len(spent.evidence)
    for mine, theirs in zip(role.evidence, spent.evidence, strict=True):
        assert (mine.kind, mine.summary, mine.frames, mine.trials, mine.with_cheats) == (
            theirs.kind,
            theirs.summary,
            theirs.frames,
            theirs.trials,
            theirs.with_cheats,
        )
        assert mine.details["via"] == SPENT
        assert mine.details["named"] == name(7)
        assert (mine.details["region"], mine.details["address"]) == ("RAM", 7)
    book.record(role)
    found = role_place(book, Role.LIVES)
    assert found is not None
    assert found[0] == name(7)
    # A MEDIUM lives role makes no cheat unless asked to take medium (T-743's plan change).
    assert infinite_lives(book) is None
    cheat = infinite_lives(book, least=Confidence.MEDIUM)
    assert cheat is not None
    assert (cheat.address, cheat.data) == (7, bytes([9]))


def test_ac4_the_relationship_way_is_preferred_when_both_fit() -> None:
    book = notebook()
    book.record(spent_finding((name(DECOY), 2, 0, 2)))
    role = name_lives(book, name(DECOY))
    assert role.claim == "RAM 0x0003 is lives: it goes down when RAM 0x0002 runs out"


def test_ac4_a_value_neither_way_fits_is_refused() -> None:
    book = notebook(value(7, 0, 9))
    with pytest.raises(InvalidValueError):
        name_lives(book, name(7))


def test_ac4_record_roles_doesnt_name_lives_from_the_spent_finding_by_itself() -> None:
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(7, 0, 9))
    book.record(spent_finding((name(7), 9, 5, 1)))
    record_roles(book)
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.confidence is Confidence.UNKNOWN  # not found: no relationship names it
    # And a lives role named by search_lives from it is kept by record_roles, as now.
    book.record(name_lives(book, name(7)))
    record_roles(book)
    kept = role_place(book, Role.LIVES)
    assert kept is not None
    assert kept[0] == name(7)


# --- T-746: a fall is a small step; most falls first; five tries ------------------------------


def test_t746_ac3_jumps_are_not_spent_and_small_falls_are() -> None:
    """A byte going 0 to 181 (read as 75 down), a number of four bytes falling by millions and a
    byte falling by 17 at once are left out; a byte falling by 16 at once, one falling 3 to 2
    to 1 and one going through 0 to 255 (down 1) are in."""

    def loss(ram: bytearray, number: int) -> None:
        if number == 1:
            ram[12] = 181  # from 0: one jump
        ram[13] = max(ram[13] - 17, 0)  # 17 at once
        ram[14] = max(ram[14] - 16, 0)  # 16 at once: still small
        if number <= 2:
            ram[15] -= 1  # 3, 2, 1
        ram[20] = (ram[20] - 1) % 256  # 1, 0, 255, 254, 253
        big = int.from_bytes(ram[24:28], "little") - 3_000_000  # millions
        ram[24:28] = big.to_bytes(4, "little")

    start = {
        13: 100,
        14: 100,
        15: 3,
        20: 1,
        **dict(enumerate((50_000_000).to_bytes(4, "little"), 24)),
    }
    book = run(start, loss, value(24, 0, 60_000_000, size=4))
    entries = spent_entries(book)
    names = spent_names(book)
    assert name(12) not in names
    assert name(13) not in names
    four = "RAM 0x0018-0x001B"
    assert four in value_places(book)
    assert four not in names
    assert not {name(a) for a in range(24, 28)} & set(names)  # its bytes are the value's
    assert [name(14), 100, 36, 4] in entries
    assert [name(15), 3, 1, 2] in entries
    assert [name(20), 1, 253, 4] in entries
    assert entries == [
        [name(COUNTER), 5, 1, 4],
        [name(14), 100, 36, 4],
        [name(20), 1, 253, 4],
        [name(15), 3, 1, 2],
    ]


def test_t746_ac3_a_fall_of_17_between_two_readings_rules_out_a_value_that_also_fell_by_1() -> None:
    """Every fall must be small: one big fall among small ones leaves the value out."""

    def loss(ram: bytearray, number: int) -> None:
        ram[12] -= 17 if number == 2 else 1

    book = run({12: 100}, loss)
    assert name(12) not in spent_names(book)


def test_t746_ac3_a_value_of_several_bytes_falling_by_16_at_once_is_in() -> None:
    def loss(ram: bytearray, _: int) -> None:
        number = int.from_bytes(ram[16:18], "little") - 16
        ram[16:18] = number.to_bytes(2, "little")

    book = run({16: 0, 17: 1}, loss, value(16, 100, 300, size=2))
    assert ["RAM 0x0010-0x0011", 256, 192, 4] in spent_entries(book)


def noisy_loss(ram: bytearray, number: int) -> None:
    """At each loss a noise byte jumps from 0 (to 181, read as 75 down): the first loss byte
    5, the second byte 6, the third byte 7."""
    ram[4 + number] = 181


def test_t746_ac4_noise_bytes_jumping_at_each_loss_dont_hide_lives() -> None:
    game, book = connected(on_loss=noisy_loss), notebook()
    engine = CheatEngine(game)
    search = search_lives(game, engine, book, inputs=INPUTS)
    assert [t.value for t in search.tried] == [name(DECOY), name(COUNTER)]
    decoy, counter = search.tried
    assert decoy.status is CheatStatus.FAILED
    assert counter.status is CheatStatus.WORKS
    assert counter.cheat.address == COUNTER
    assert spent_entries(book) == [[name(COUNTER), 4, 1, 3]]  # no noise byte
    assert not engine.any_on


def test_t746_ac4_step_3s_line_lists_the_tries() -> None:
    game, book = connected(on_loss=noisy_loss), notebook()
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.cheat.address == COUNTER
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0004 (kept the game going)"
    )


def test_t746_ac5_five_lives_tries() -> None:
    assert lives_module.LIVES_TRIES == 5


NOISE = tuple(range(12, 18))  # six bytes, each falling by one at every loss


def endless_noise(ram: bytearray, number: int) -> None:
    """Each noise byte falls by one; at the first loss the counter rises by 2 (so it is never
    spent): the counter ends the game at the sixth loss, which nothing found can stop."""
    for address in NOISE:
        ram[address] -= 1
    if number == 1:
        ram[COUNTER] += 2


def test_t746_ac5_search_lives_stops_after_five_failed_tries() -> None:
    game = connected(start=dict.fromkeys(NOISE, 9), on_loss=endless_noise)
    book = notebook()
    search = search_lives(game, CheatEngine(game), book, inputs=INPUTS)
    assert [t.value for t in search.tried] == [name(DECOY), *(name(a) for a in NOISE[:4])]
    assert {t.status for t in search.tried} == {CheatStatus.FAILED}
    # Not for want of values: two more were spent and not tried.
    done = {t.value for t in search.tried}
    assert [v for v in lives_candidates(book) if v not in done] == [name(16), name(17)]
    assert search.line == "lives values tried for the infinite-lives cheat: " + ", ".join(
        f"{v} (did not keep the game going)" for v in [name(DECOY), *(name(a) for a in NOISE[:4])]
    )


def test_t746_ac5_the_control_six_tries_try_a_sixth() -> None:
    game = connected(start=dict.fromkeys(NOISE, 9), on_loss=endless_noise)
    search = search_lives(game, CheatEngine(game), notebook(), inputs=INPUTS, tries=6)
    assert len(search.tried) == 6
