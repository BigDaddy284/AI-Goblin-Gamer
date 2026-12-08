"""T-739 (AC 2 and 3): the play sign's bytes in a memory area left out as a view are not read.

Every game here is scripted in the test; nothing in it is any real game's. ``Twice`` has a
16-byte area "RAM" and a 64-byte area "Bus" that shows RAM four times over (Bus first in the
emulator's order). Right and Left move a position byte one a frame while the game is in play.
Whenever health is 0 at a frame a life goes and health is back to 3; when lives reach 0 the game
is over and the pad moves nothing. With ``end`` the game is over from that frame on, whatever is
done. With ``title`` the pad moves nothing until Start is tapped.

The readers of the sign (the build plan's step 1): ``in_play`` (AC 2), and through it the lives
cheat's test and practice's play check; and ``retrace_play``, which never reads the kept sign
but finds the sign afresh in the areas the emulator offers (AC 3).
"""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import CheatEngine, CheatStatus, infinite_lives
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
from ai_goblin_gamer.player.learning import (
    EPISODE_FRAMES,
    LIVES_PENALTY,
    GameEnvironment,
)
from ai_goblin_gamer.understanding import (
    LIVES_TEST,
    Candidate,
    CandidateKind,
    Finding,
    Notebook,
    PlayStart,
    RelationKind,
    Relationship,
    in_play,
    reach_play,
    record_roles,
    retrace_play,
    usable_sign,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.relationships import Support
from ai_goblin_gamer.understanding.starting import Opposed, StartPress

GAME = GameId("TEST", "crc32", "07390001")
POS, OVER, HEALTH, LIVES, PLAYING = 0, 1, 2, 3, 4
SIZE, COPIES = 16, 4
LEFT, RIGHT, START = Button("Left"), Button("Right"), Button("Start")
IN_RAM: Opposed = (("RAM", POS, "Right", "Left"),)
IN_BUS: Opposed = tuple(("Bus", SIZE * k + POS, "Right", "Left") for k in range(COPIES))
BOTH: Opposed = (*IN_BUS, *IN_RAM)  # as the way in records it: Bus first
INPUTS = [[RIGHT]] * 10 + [[LEFT]] * 10  # the lab's own inputs, played over and over


class Twice(EmulatorAdapter):
    """See the module's notes. Every read asked of the adapter is kept in ``asked`` as (region,
    address, length), refused ones too."""

    def __init__(self, *, end: int | None = None, title: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(SIZE)
        self.end, self.title = end, title
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.asked: list[tuple[str, int, int]] = []
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(SIZE)
        self.ram[POS], self.ram[HEALTH], self.ram[LIVES] = 100, 3, 3
        self.ram[PLAYING] = 0 if self.title else 1
        self.frame = 0

    def read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked.append((region, address, length))
        return super().read_memory(region, address, length)

    def bus_reads(self) -> list[tuple[str, int, int]]:
        return [read for read in self.asked if read[0] == "Bus"]

    def _do_connect(self) -> Capabilities:
        regions = (MemoryRegion("Bus", SIZE * COPIES, True), MemoryRegion("RAM", SIZE, True))
        return Capabilities(frozenset(Capability), regions, (LEFT, RIGHT, START))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if self.end is not None and self.frame >= self.end:
                ram[OVER] = 1
            if not ram[PLAYING]:
                ram[PLAYING] = int(START in self.held)
            elif not ram[OVER]:
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[HEALTH] == 0:
                    ram[LIVES] = max(ram[LIVES] - 1, 0)
                    ram[HEALTH] = 3
                    if ram[LIVES] == 0:
                        ram[OVER] = 1
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        whole = bytes(self.ram) * COPIES if region == "Bus" else bytes(self.ram)
        return whole[address : address + length]

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        for k, byte in enumerate(data):
            self.ram[(address + k) % SIZE] = byte

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes([self.ram[OVER] * 200, 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"t{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self._reset()


def connected(*, left_out: bool = True, **options: object) -> Twice:
    """A connected ``Twice``; with ``left_out`` Bus is left out, as a view would be."""
    game = Twice(**options)  # type: ignore[arg-type]
    game.connect()
    if left_out:
        game.leave_out(["Bus"])
    return game


def value(address: int, low: int, high: int) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED,
        "RAM",
        address,
        1,
        None,
        "moves",
        (),
        100,
        {"min": low, "max": high, "distinct": high - low + 1},
    ).to_finding()


def falls_when_health_runs_out() -> Finding:
    """The lab's own relationship: lives go down when health is held at 0."""
    supports = tuple(Support((Frame(300 * (k + 1)),), "seen", value=0) for k in range(2))
    return Relationship(
        RelationKind.AT_LIMIT,
        (("RAM 0x0003", "goes down"),),
        None,
        "RAM 0x0002",
        "lowest",
        0,
        supports,
    ).to_finding()


def notebook(sign: Opposed) -> Notebook:
    """Health and lives named from the lab's own relationship, and the way into play with
    ``sign`` as its sign of play."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(LIVES, 1, 3))
    book.record(falls_when_health_runs_out())
    record_roles(book)
    way = PlayStart(
        Frame(0),
        (),
        (StartPress(RIGHT, Press.TAP, ("Left", "Right")),),
        Frame(40),
        20,
        20,
        opposed=sign,
    )
    book.record(way.to_finding())
    return book


# --- AC 2: usable_sign and in_play ---------------------------------------------------------------


def test_ac2_usable_sign_keeps_the_bytes_in_areas_still_offered_in_order() -> None:
    whole, left = connected(left_out=False), connected()
    assert usable_sign(whole, BOTH) == BOTH
    assert usable_sign(left, BOTH) == IN_RAM
    assert usable_sign(left, IN_BUS) == ()
    assert usable_sign(left, ()) == ()
    mixed = (IN_BUS[0], IN_RAM[0], IN_BUS[1], ("RAM", 7, "Left", "Right"))
    assert usable_sign(left, mixed) == (IN_RAM[0], ("RAM", 7, "Left", "Right"))
    assert left.asked == []  # nothing is read to say which bytes are usable
    assert left.made == 0


def test_ac2_a_sign_only_in_a_left_out_area_cant_be_judged_and_nothing_is_read() -> None:
    game = connected()
    before = bytes(game.ram), game.frame
    assert in_play(game, IN_BUS) is None  # can't be judged, never False
    assert game.bus_reads() == []  # the spy: no read of the left-out area asked
    assert game.asked == []
    assert game.made == 0  # not even a save state: nothing was tried
    assert (bytes(game.ram), game.frame) == before
    assert len(game.write_log) == 0


def test_ac2_with_bus_offered_the_same_sign_is_read_there() -> None:
    """The control: while Bus is offered, its bytes are read as any others."""
    game = connected(left_out=False)
    assert in_play(game, IN_BUS) is True
    assert game.bus_reads()
    assert {read[0] for read in game.asked} == {"Bus"}


def test_ac2_a_sign_in_both_areas_is_read_in_the_area_still_offered_only() -> None:
    game = connected()
    assert in_play(game, BOTH) is True
    assert game.bus_reads() == []
    assert game.asked == [("RAM", POS, 1)] * 40  # one byte, two holds of 20 frames
    over = connected()
    over.ram[OVER] = 1  # the game is over: the pad moves nothing
    assert in_play(over, BOTH) is False
    assert over.bus_reads() == []


def test_ac2_a_left_out_sign_still_refuses_bad_bytes() -> None:
    game = connected()
    for bad in ((("Bus", 0, "Right"),), (("Bus", True, "Right", "Left"),), ("Bus",)):
        with pytest.raises(InvalidValueError):
            usable_sign(game, bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidValueError):
            in_play(game, bad)  # type: ignore[arg-type]


# --- AC 3: the lives cheat's test ----------------------------------------------------------------

WORKED = (
    "holding RAM 0x0003 at 3 kept the game going: with RAM 0x0002 (health) at 0, without it the "
    "game ended at frame 300, and with it the game was in play at all 6 checks over 1800 frames"
)


def test_ac3_the_lives_test_with_a_sign_in_both_areas_reads_ram_and_works() -> None:
    game, book = connected(), notebook(BOTH)
    cheat = infinite_lives(book)
    assert cheat is not None
    test = lives_module.test_infinite_lives(game, CheatEngine(game), book, cheat, inputs=INPUTS)
    assert test.status is CheatStatus.WORKS
    assert test.reason == WORKED
    assert game.bus_reads() == []
    # The same as the same game gives with its sign in RAM alone (nothing left out).
    plain, alone = connected(left_out=False), notebook(IN_RAM)
    cheat = infinite_lives(alone)
    assert cheat is not None
    same = lives_module.test_infinite_lives(plain, CheatEngine(plain), alone, cheat, inputs=INPUTS)
    assert (same.status, same.reason, same.ended) == (test.status, test.reason, test.ended)


def test_ac3_the_lives_test_with_a_sign_only_in_a_left_out_area_cant_be_judged() -> None:
    game, book = connected(), notebook(IN_BUS)
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    before = bytes(game.ram), game.frame
    test = lives_module.test_infinite_lives(game, engine, book, cheat, inputs=INPUTS)
    assert test.status is CheatStatus.UNTESTED
    assert test.reason == (
        "can't be judged: the sign of play lies only in memory areas left out as views, so "
        "whether the game is in play can't be read"
    )
    found = book.get(f"{LIVES_TEST}RAM 0x0003")
    assert found is not None
    assert found.claim.startswith("not sure whether holding RAM 0x0003 keeps the game going: ")
    assert game.asked == []  # nothing read, nothing played, nothing written
    assert (bytes(game.ram), game.frame) == before
    assert len(game.write_log) == 0
    assert not engine.any_on
    lives = book.get("role: lives")
    assert lives is not None
    assert not lives.contradicted


# --- AC 3: practice's play check -----------------------------------------------------------------

END = 1000  # the frame the game ends at here, whatever is done; no lives value falls


def attempt(env: GameEnvironment) -> list[tuple[float, bool]]:
    """One attempt from the start, nothing held: (reward, done) after each step."""
    env.reset()
    steps: list[tuple[float, bool]] = []
    while not steps or not steps[-1][1]:
        _, reward, done = env.step(0)
        steps.append((reward, done))
    return steps


def test_ac3_practice_with_a_sign_in_both_areas_checks_ram_and_sees_the_end() -> None:
    game = connected(end=END)
    env = GameEnvironment(game, notebook(BOTH), start=game.save_state())
    assert env.sign == IN_RAM
    steps = attempt(env)
    # Updated on purpose by T-748b (lost at the fourth check in a row without control). The
    # old lines: "The checks are at 300, 600, 900 (in play) and 1200 (over): the attempt ends
    # there." and ``assert len(steps) * env.action_frames == 1200``.
    # The checks are at 300, 600, 900 (in play) and 1200 to 2100 (over): it ends at the fourth.
    assert len(steps) * env.action_frames == 2100
    assert steps[-1] == (LIVES_PENALTY, True)
    assert env.ended_games == 1
    assert game.bus_reads() == []


def test_ac3_practice_with_a_sign_only_in_a_left_out_area_checks_nothing() -> None:
    """As with no sign at all (T-736's AC 5): the attempt runs its frames, no check is made."""
    game = connected(end=END)
    env = GameEnvironment(game, notebook(IN_BUS), start=game.save_state())
    assert env.sign == ()
    steps = attempt(env)
    assert len(steps) * env.action_frames == EPISODE_FRAMES
    assert steps[-1] == (0.0, True)
    assert env.ended_games == 0
    assert game.bus_reads() == []
    assert game.made == 1  # only the start: no check ever saved the game


# --- AC 3: retrace_play --------------------------------------------------------------------------


def test_ac3_retrace_play_follows_a_kept_way_whose_sign_names_a_left_out_area() -> None:
    """``retrace_play`` never reads the kept way's sign: it learns the controls afresh from the
    areas the emulator offers, so a sign in a left-out area costs it nothing."""
    first = connected(left_out=False, title=True)
    way = reach_play(first)
    assert [p.button for p in way.presses] == [START]
    assert way.opposed == BOTH  # recorded in both areas, Bus first
    later = connected(title=True)  # the same game, Bus left out (a run on the same connection)
    later.asked.clear()
    assert retrace_play(later, way)
    assert later.current_frame() == way.reached
    assert later.asked  # the controls were learned again ...
    assert later.bus_reads() == []  # ... from RAM alone
    assert in_play(later, way.opposed) is True  # and the kept sign still tells play, from RAM
    assert later.bus_reads() == []
