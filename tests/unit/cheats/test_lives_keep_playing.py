"""T-736 (AC 2, 3 and 4): the infinite-lives cheat works only if it keeps the game going; a lives
value whose cheat doesn't is contradicted and the next one is tried. Every game here is scripted
in the test; nothing in it is any real game's."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    LIVES_TRIES,
    CheatEngine,
    CheatStatus,
    infinite_lives,
    search_lives,
)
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
from ai_goblin_gamer.player.reaching import ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    LIVES_TEST,
    Candidate,
    CandidateKind,
    Confidence,
    Finding,
    Notebook,
    PlayStart,
    RelationKind,
    Relationship,
    Role,
    lives_candidates,
    name_values,
    record_roles,
    role_place,
    ruled_out_lives,
)
from ai_goblin_gamer.understanding.controls import Press
from ai_goblin_gamer.understanding.relationships import Support
from ai_goblin_gamer.understanding.starting import StartPress

GAME = GameId("TEST", "crc32", "07360002")
POS, OVER, HEALTH, LIVES = 0, 1, 2, 7
DECOYS = (3, 4, 5, 6)  # each falls by one each time health runs out, down to 0
LEFT, RIGHT = Button("Left"), Button("Right")
NAME = {a: f"RAM 0x{a:04X}" for a in (POS, OVER, HEALTH, LIVES, *DECOYS)}
SIGN = (("RAM", POS, "Right", "Left"),)
INPUTS = [[RIGHT]] * 10 + [[LEFT]] * 10  # the lab's own inputs, played over and over


class Keeper(EmulatorAdapter):
    """Right and Left move a position one a frame. Whenever health is 0 at a frame, a life goes,
    each decoy falls by one (down to 0) and health is back to 3; when lives reach 0 the game is
    over and the pad moves nothing. With ``endless`` the game never ends: lives stop at 0 and
    play goes on."""

    def __init__(self, *, endless: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.ram[POS], self.ram[HEALTH], self.ram[LIVES] = 100, 3, 3
        for decoy in DECOYS:
            self.ram[decoy] = 1
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.endless = endless
        self.ended_at: int | None = None  # the first frame the game was over, if ever

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), (MemoryRegion("RAM", 16, True),), (LEFT, RIGHT))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if not ram[OVER]:
                ram[POS] = (ram[POS] + (RIGHT in self.held) - (LEFT in self.held)) % 256
                if ram[HEALTH] == 0:
                    ram[LIVES] = max(ram[LIVES] - 1, 0)
                    for decoy in DECOYS:
                        ram[decoy] = max(ram[decoy] - 1, 0)
                    ram[HEALTH] = 3
                    if ram[LIVES] == 0 and not self.endless:
                        ram[OVER] = 1
                        if self.ended_at is None:
                            self.ended_at = self.frame
            self.frame += 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes([self.ram[OVER] * 200, 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"k{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        pass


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


def falls_when_health_runs_out(address: int) -> Finding:
    """The lab's own relationship: this value goes down when health is held at 0."""
    supports = tuple(Support((Frame(300 * (k + 1)),), "seen", value=0) for k in range(2))
    return Relationship(
        RelationKind.AT_LIMIT,
        ((NAME[address], "goes down"),),
        None,
        NAME[HEALTH],
        "lowest",
        0,
        supports,
    ).to_finding()


def notebook(decoys: tuple[int, ...] = DECOYS[:1], *, sign: bool = True) -> Notebook:
    """What the lab knows: the decoys' relationships were seen first, so the first decoy was
    named lives (and health named with it); the real lives count's relationship came later,
    and the names stayed (``record_roles`` keeps a named role over a "not found")."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(LIVES, 1, 3))
    for decoy in decoys:
        book.record(value(decoy, 0, 1))
    for decoy in decoys:
        book.record(falls_when_health_runs_out(decoy))
        record_roles(book)
    book.record(falls_when_health_runs_out(LIVES))
    record_roles(book)
    if sign:
        way = PlayStart(
            Frame(0),
            (),
            (StartPress(RIGHT, Press.TAP, ("Left", "Right")),),
            Frame(40),
            20,
            20,
            opposed=SIGN,
        )
        book.record(way.to_finding())
    return book


def connected(**options: bool) -> Keeper:
    game = Keeper(**options)
    game.connect()
    return game


def named_lives(book: Notebook) -> str | None:
    found = role_place(book, Role.LIVES)
    return None if found is None else found[0]


def test_the_notebook_names_the_decoy_first_and_lists_both_candidates() -> None:
    book = notebook()
    assert named_lives(book) == NAME[DECOYS[0]]
    assert role_place(book, Role.HEALTH) is not None
    assert lives_candidates(book) == (NAME[DECOYS[0]], NAME[LIVES])
    cheat = infinite_lives(book)
    assert cheat is not None
    assert (cheat.address, cheat.data) == (DECOYS[0], bytes([1]))


def test_ac2_the_decoy_fails_is_contradicted_and_the_real_lives_works() -> None:
    game, book = connected(), notebook()
    engine = CheatEngine(game)
    before = bytes(game.ram), game.frame, set(game.states)
    search = search_lives(game, engine, book, inputs=INPUTS)
    assert [t.value for t in search.tried] == [NAME[DECOYS[0]], NAME[LIVES]]
    decoy, real = search.tried
    # The decoy: held at 1 it stays at 1, but lives still run out and the game ends at the
    # first check (frame 300); without the cheat it ends there too.
    assert decoy.status is CheatStatus.FAILED
    assert decoy.cheat.status is CheatStatus.FAILED
    assert decoy.ended == 300
    assert decoy.reason == (
        "holding RAM 0x0003 at 1 did not keep the game going: it ended at frame 300"
    )
    # The real lives count: without it the game ended at frame 300; with it, in play at all six.
    assert real.status is CheatStatus.WORKS
    assert real.cheat.status is CheatStatus.WORKS
    assert real.ended == 300
    assert real.reason == (
        "holding RAM 0x0007 at 3 kept the game going: with RAM 0x0002 (health) at 0, without it "
        "the game ended at frame 300, and with it the game was in play at all 6 checks over "
        "1800 frames"
    )
    assert search.line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0007 (kept the game going)"
    )
    # The lab's notebook: the decoy is shown not to be lives; the role names the real count.
    assert ruled_out_lives(book) == {NAME[DECOYS[0]]}
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.claim == "RAM 0x0007 is lives: it goes down when RAM 0x0002 runs out"
    assert not lives.contradicted
    assert named_lives(book) == NAME[LIVES]
    failed = book.get(f"{LIVES_TEST}{NAME[DECOYS[0]]}")
    worked = book.get(f"{LIVES_TEST}{NAME[LIVES]}")
    assert failed is not None
    assert worked is not None
    assert failed.claim == decoy.reason
    assert worked.claim == real.reason
    assert failed.evidence[0].details["lives_test"] == "failed"
    assert worked.evidence[0].details["lives_test"] == "works"
    # The game is put back exactly; only cheats wrote, and all are off.
    assert (bytes(game.ram), game.frame, set(game.states)) == before
    assert not engine.any_on
    assert {w.source for w in game.write_log.records} == {
        "cheat:infinite-lives",
        "cheat:lowhealth-ram-2-0",
    }


def test_ac2_the_decoys_role_finding_is_marked_contradicted_by_the_test() -> None:
    """Before the next value is named, the lives role naming the decoy carries the test as
    evidence against it (seen here by testing the decoy alone)."""
    game, book = connected(), notebook()
    cheat = infinite_lives(book)
    assert cheat is not None
    test = lives_module.test_infinite_lives(game, CheatEngine(game), book, cheat, inputs=INPUTS)
    assert test.status is CheatStatus.FAILED
    role = book.get(Role.LIVES.subject)
    assert role is not None
    assert role.contradicted
    assert role.claim == "RAM 0x0003 is lives: it goes down when RAM 0x0002 runs out"
    (against,) = [e for e in role.evidence if not e.supports]
    assert against.summary == (
        "holding RAM 0x0003 at 1 did not keep the game going: it ended at frame 300"
    )
    assert against.frames == (Frame(300),)
    assert against.with_cheats
    assert role.confidence < Confidence.HIGH
    assert infinite_lives(book) is None  # a contradicted lives value makes no cheat


def only_the_decoy() -> Notebook:
    """Health and one value that goes down when it runs out: the decoy, named lives."""
    book = Notebook(GAME)
    book.record(value(HEALTH, 0, 3))
    book.record(value(DECOYS[0], 0, 1))
    book.record(falls_when_health_runs_out(DECOYS[0]))
    record_roles(book)
    sign = notebook().get("how play starts")
    assert sign is not None
    book.record(sign)
    return book


def test_a_value_shown_not_to_be_lives_is_never_named_lives_again() -> None:
    book = only_the_decoy()
    roles = {f.subject: f for f in name_values(book)}
    assert roles[Role.LIVES.subject].claim.startswith("RAM 0x0003 is lives")
    game = connected()
    cheat = infinite_lives(book)
    assert cheat is not None
    lives_module.test_infinite_lives(game, CheatEngine(game), book, cheat, inputs=INPUTS)
    assert ruled_out_lives(book) == {"RAM 0x0003"}
    roles = {f.subject: f for f in name_values(book)}
    assert roles[Role.LIVES.subject].confidence is Confidence.UNKNOWN
    assert roles[Role.HEALTH.subject].claim.startswith("RAM 0x0002 is health")
    record_roles(book)  # named again: the contradicted role is kept, never replaced by the decoy
    held = book.get(Role.LIVES.subject)
    assert held is not None
    assert held.contradicted


def test_ac2_step_3_then_plays_without_the_game_ending() -> None:
    game, book = connected(), notebook()
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.cheat.address == LIVES
    assert [t.value for t in reach.lives] == [NAME[DECOYS[0]], NAME[LIVES]]
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0007 (kept the game going)"
    )
    assert reach.frames == 600  # it played on with the real lives count held
    assert reach.recordings
    assert all(r.memory["RAM"][OVER] == 0 for rec in reach.recordings for r in rec.records)
    assert all(r.memory["RAM"][LIVES] > 0 for rec in reach.recordings for r in rec.records)
    assert reach.outcome is ReachOutcome.NO_LEVEL_END  # this game has no levels


def test_without_the_real_lives_the_decoys_failure_stops_step_3() -> None:
    """Only the decoy goes down when health runs out: it fails, nothing is next, nothing plays."""
    game, book = connected(), only_the_decoy()
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.outcome is ReachOutcome.CHEAT_FAILED
    assert reach.line == "the infinite-lives cheat didn't hold"
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game going)"
    )
    assert reach.recordings == ()
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.contradicted


def test_ac3_where_the_game_never_ends_the_cheat_cant_be_judged_and_isnt_trusted() -> None:
    game, book = connected(endless=True), notebook()
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.outcome is ReachOutcome.CHEAT_UNJUDGED
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.UNTESTED
    assert reach.line == (
        "the infinite-lives cheat can't be judged, so it isn't trusted: can't be judged: with "
        "RAM 0x0002 (health) at 0 and without the cheat the game was still in play at all 6 "
        "checks over 1800 frames, so the test can't tell"
    )
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (can't be judged)"
    )
    assert reach.recordings == ()  # nothing played with an untrusted cheat
    assert reach.frames == 0
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert not lives.contradicted  # not shown wrong either
    unsure = book.get(f"{LIVES_TEST}{NAME[DECOYS[0]]}")
    assert unsure is not None
    assert unsure.confidence is Confidence.UNKNOWN
    assert unsure.claim.startswith("not sure whether holding RAM 0x0003 keeps the game going: ")


@pytest.mark.parametrize(
    ("book", "why"),
    [
        (notebook(sign=False), "no sign of play is known"),
        (None, "no inputs of the lab's own were given to play"),
    ],
)
def test_ac3_no_play_sign_or_no_inputs_cant_be_judged(book: Notebook | None, why: str) -> None:
    game = connected()
    chosen = notebook() if book is None else book
    inputs = None if book is None else INPUTS
    frames = game.frame
    reach = reach_further(game, CheatEngine(game), chosen, frames=600, chunk=100, inputs=inputs)
    assert reach.outcome is ReachOutcome.CHEAT_UNJUDGED
    assert why in reach.line
    assert game.frame == frames  # nothing played
    assert len(game.write_log) == 0  # nothing written


def test_ac3_health_not_named_cant_be_judged() -> None:
    game = connected()
    book = Notebook(GAME)
    book.record(value(LIVES, 1, 3))
    book.record(value(DECOYS[0], 0, 1))
    for finding in notebook():
        if finding.subject == Role.LIVES.subject:
            book.record(finding)
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert reach.outcome is ReachOutcome.CHEAT_UNJUDGED
    assert reach.line.endswith("can't be judged: health isn't named")


def test_ac4_only_lives_tries_values_are_tried_and_the_line_lists_them() -> None:
    """T-746 (step 5): ``LIVES_TRIES`` is 5 (was 3). With it, the four decoys and then the real
    lives are tried, five values, and the last works (was: the first three decoys, all failed,
    ``CHEAT_FAILED``). The old limit's case is kept below with ``tries=3`` (T-746's own test,
    ``test_t746_ac5_search_lives_stops_after_five_failed_tries``, stops after five)."""
    game, book = connected(), notebook(DECOYS)
    assert LIVES_TRIES == 5
    assert lives_candidates(book) == (*(NAME[d] for d in DECOYS), NAME[LIVES])
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100, inputs=INPUTS)
    assert [t.value for t in reach.lives] == [
        "RAM 0x0003",
        "RAM 0x0004",
        "RAM 0x0005",
        "RAM 0x0006",
        NAME[LIVES],
    ]
    assert len(reach.lives) == LIVES_TRIES
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.lives_line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0004 (did not keep the game going), RAM 0x0005 (did not keep the game "
        "going), RAM 0x0006 (did not keep the game going), RAM 0x0007 (kept the game going)"
    )
    assert ruled_out_lives(book) == {"RAM 0x0003", "RAM 0x0004", "RAM 0x0005", "RAM 0x0006"}
    # The old limit, three tries: only the first three decoys, the line lists them.
    game, book = connected(), notebook(DECOYS)
    search = search_lives(game, CheatEngine(game), book, inputs=INPUTS, tries=3)
    assert [t.value for t in search.tried] == ["RAM 0x0003", "RAM 0x0004", "RAM 0x0005"]
    assert search.line == (
        "lives values tried for the infinite-lives cheat: RAM 0x0003 (did not keep the game "
        "going), RAM 0x0004 (did not keep the game going), RAM 0x0005 (did not keep the game "
        "going)"
    )
    assert ruled_out_lives(book) == {"RAM 0x0003", "RAM 0x0004", "RAM 0x0005"}
    assert book.get(f"{LIVES_TEST}RAM 0x0006") is None  # never tried
    assert book.get(f"{LIVES_TEST}{NAME[LIVES]}") is None


def test_ac4_a_later_search_leaves_out_what_was_ruled_out_before() -> None:
    """T-746: the first search is given ``tries=3`` (was the default, then 3), so that, as
    before, three decoys are ruled out and lives is left contradicted."""
    game, book = connected(), notebook(DECOYS)
    engine = CheatEngine(game)
    search_lives(game, engine, book, inputs=INPUTS, tries=3)  # three decoys ruled out
    again = search_lives(game, engine, book, inputs=INPUTS)
    assert again.tried == ()  # lives is contradicted: no cheat is made from it
    assert infinite_lives(book) is None


def test_bad_arguments_are_refused() -> None:
    game, book = connected(), notebook()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    test = lives_module.test_infinite_lives
    for kwargs in ({"frames": 0}, {"every": 0}, {"frames": 100, "every": 300}, {"start": "s"}):
        with pytest.raises(InvalidValueError):
            test(game, engine, book, cheat, inputs=INPUTS, **kwargs)
    with pytest.raises(InvalidValueError):
        test(game, engine, book, cheat, inputs=[["Right"]])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        search_lives(game, engine, book, inputs=INPUTS, tries=0)
    engine.switch_on(cheat)
    with pytest.raises(InvalidValueError):
        test(game, engine, book, cheat, inputs=INPUTS)
