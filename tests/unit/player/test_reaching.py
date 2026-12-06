"""Reaching further with infinite lives (T-512c1)."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.cheats import (
    INFINITE_LIVES,
    CheatEngine,
    CheatKind,
    CheatStatus,
    check_limits,
    find_running_out_costs,
    infinite_lives,
    try_cheat,
)
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.memory_changes import ByteChange
from ai_goblin_gamer.player import explore_inputs
from ai_goblin_gamer.player.reaching import (
    LABEL,
    REACHED,
    TEST_FRAMES,
    ReachOutcome,
    reach_further,
    recheck_further,
)
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    learn_controls,
    map_game,
    reach_play,
    record_roles,
    rejudge_end_of_level,
)
from ai_goblin_gamer.understanding.controls import ControlEffect, Press
from ai_goblin_gamer.understanding.relationships import Support
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512c1000")
X, LEVEL, LIVES, SHADOW = 0x10, 0x20, 0x30, 0x31
END = 250  # x at which a level ends
HAZARD = 150  # frames between lives lost, whatever the player does
NAMES = {a: f"RAM 0x{a:04X}" for a in (X, LEVEL, LIVES)}


class Runner(EmulatorAdapter):
    """Right walks one step a frame; at the end of the level the level count goes up. A
    life goes every 150 frames whatever happens; at none the game starts over. So without
    infinite lives the game always ends before the second level does."""

    def __init__(self, *, stubborn: bool = False) -> None:
        super().__init__()
        self.ram = bytearray(64)
        self.ram[LIVES] = self.ram[SHADOW] = 3
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.stubborn = stubborn  # lives is copied back from a shadow every frame

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("RAM", 64, True),),
            (Button("Left"), Button("Right")),
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            ram = self.ram
            if self.stubborn:
                ram[LIVES] = ram[SHADOW]
            if Button("Right") in self.held:
                ram[X] += 1
            elif Button("Left") in self.held and ram[X]:
                ram[X] -= 1
            if ram[X] >= END:
                ram[X], ram[LEVEL] = 0, ram[LEVEL] + 1
            self.frame += 1
            if self.frame % HAZARD == 0:
                ram[LIVES] = max(ram[LIVES] - 1, 0)
                ram[SHADOW] = ram[LIVES]
                if ram[LIVES] == 0:
                    ram[X], ram[LEVEL], ram[LIVES], ram[SHADOW] = 0, 0, 3, 3

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes([self.ram[LEVEL], 0, 0]))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.ram[:] = bytes(64)
        self.frame = 0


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


def held(button: str, address: int, idle: int, pressed: int) -> Finding:
    return ControlEffect(
        Button(button),
        Press.HOLD,
        Frame(0),
        "s0",
        20,
        2,
        True,
        (ByteChange("RAM", address, idle, pressed),),
        (("RAM", address),),
        0.0,
        1,
    ).to_finding()


def notebook(*, lives_high: int = 3, level_high: int = 1, named: bool = True) -> Notebook:
    """What the lab knew before: it had seen the first level end once or twice, and that when
    lives runs out the game starts over."""
    book = Notebook(GAME)
    for finding in (
        value(X, 0, 249),
        value(LEVEL, 0, level_high),
        value(LIVES, 1, lives_high),
        held("Right", X, 0, 20),
        held("Left", X, 20, 0),
        Finding(
            END_OF_LEVEL,
            f"a level ends when {NAMES[LEVEL]} goes up with a scene change (seen 1 time)",
            Confidence.MEDIUM,
            (
                Evidence(
                    EvidenceKind.RECORDING,
                    "went up with a scene change",
                    frames=(Frame(250),),
                    details={
                        "value_subject": NAMES[LEVEL],
                        "region": "RAM",
                        "address": LEVEL,
                        "size": 1,
                        "order": None,
                    },
                ),
            ),
        ),
        Finding(
            f"progress: {NAMES[LEVEL]}",
            "goes up only when the screen changes scene",
            Confidence.MEDIUM,
            (
                Evidence(
                    EvidenceKind.RECORDING,
                    "went up with a scene change",
                    frames=(Frame(250),),
                    details={
                        "kind": "progress",
                        "region": "RAM",
                        "address": LEVEL,
                        "size": 1,
                        "order": None,
                        "before": 0,
                        "after": 1,
                    },
                ),
            ),
        ),
    ):
        book.record(finding)
    if named:
        supports = tuple(Support((Frame(450 * (k + 1)),), "seen", value=0) for k in range(2))
        book.record(
            Relationship(
                RelationKind.AT_LIMIT,
                ((NAMES[LEVEL], "goes down"),),
                None,
                NAMES[LIVES],
                "lowest",
                0,
                supports,
            ).to_finding()
        )
        record_roles(book)
    return book


def connected(**kwargs: bool) -> Runner:
    game = Runner(**kwargs)
    game.connect()
    return game


def test_the_cheat_holds_lives_at_its_highest_seen() -> None:
    book = notebook()
    cheat = infinite_lives(book)
    assert cheat is not None
    assert cheat.id == INFINITE_LIVES
    assert (cheat.kind, cheat.region, cheat.address, cheat.data) == (
        CheatKind.HOLD,
        "RAM",
        LIVES,
        bytes([3]),
    )
    assert cheat.finding == Role.LIVES.subject
    assert cheat.status is CheatStatus.UNTESTED


def test_no_named_lives_no_cheat() -> None:
    assert infinite_lives(notebook(named=False)) is None
    game = connected()
    reach = reach_further(game, CheatEngine(game), notebook(named=False), frames=10)
    assert reach.outcome is ReachOutcome.NO_CHEAT
    assert reach.cheat is None
    assert not reach.counts


def test_reaches_the_level_a_game_over_always_came_before() -> None:
    game, book = connected(), notebook()
    engine = CheatEngine(game)
    reach = reach_further(game, engine, book, frames=600, chunk=100)
    assert reach.outcome is ReachOutcome.REACHED_NEW
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.new == {NAMES[LEVEL]: (1, 2)}
    assert reach.frames == 600
    assert sum(len(r) for r in reach.recordings) >= 600
    assert reach.label == LABEL
    assert not reach.counts
    finding = book.get(f"{REACHED}{NAMES[LEVEL]}")
    assert finding is not None
    assert finding.found_with_cheats
    assert finding.claim.startswith(f"with infinite lives the lab reached {NAMES[LEVEL]} = 2")
    assert reach.recorded == (finding.subject,)


def test_without_the_cheat_the_same_play_never_gets_there() -> None:
    # The control: the scripted game really does end before the second level without it.
    game, book = connected(), notebook()
    steps = explore_inputs(game, book, 600)
    seen = []
    for held_now in steps:
        game.set_buttons(held_now)
        game.advance_frames(1)
        seen.append(game.ram[LEVEL])
    assert max(seen) == 1


def test_the_game_is_put_back_and_cheats_verified_off() -> None:
    game, book = connected(), notebook()
    game.advance_frames(5)
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    engine = CheatEngine(game)
    reach_further(game, engine, book, frames=300, chunk=100)
    assert not engine.any_on
    assert game.current_frame() == frame
    assert bytes(game.ram) == ram
    assert set(game.states) == states
    records = game.write_log.records
    assert records
    assert all(w.source == f"cheat:{INFINITE_LIVES}" for w in records)


def test_a_cheat_that_does_not_hold_is_reported() -> None:
    game = connected(stubborn=True)
    reach = reach_further(game, CheatEngine(game), notebook(lives_high=5), frames=100)
    assert reach.outcome is ReachOutcome.CHEAT_FAILED
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.FAILED
    assert reach.recordings == ()


def test_nothing_further_records_nothing() -> None:
    game, book = connected(), notebook(level_high=5)
    before = len(book)
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100)
    assert reach.outcome is ReachOutcome.NOTHING_NEW
    assert reach.new == {}
    assert reach.recorded == ()
    assert len(book) == before


@pytest.mark.parametrize(
    "kwargs",
    [{"frames": 0}, {"frames": True}, {"chunk": 0}, {"chunk": 2.5}, {"settings": "deep"}],
)
def test_bad_arguments_refused(kwargs: dict[str, object]) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        reach_further(game, CheatEngine(game), notebook(), **kwargs)  # type: ignore[arg-type]


def test_refuses_while_a_cheat_is_on_or_for_another_game() -> None:
    game, book = connected(), notebook()
    engine = CheatEngine(game)
    cheat = infinite_lives(book)
    assert cheat is not None
    engine.switch_on(cheat)
    with pytest.raises(InvalidValueError):
        reach_further(game, engine, book, frames=10)
    engine.all_off()
    with pytest.raises(InvalidValueError):
        reach_further(game, engine, Notebook(GameId("TEST", "crc32", "00000000")), frames=10)
    with pytest.raises(InvalidValueError):
        reach_further(game, engine, "notebook", frames=10)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [13, 99])
def test_practice_game_reaches_a_later_level(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    plays = [explore_inputs(adapter, book, 900) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=900, plays=2), inputs=plays)
    engine = CheatEngine(adapter)
    check_limits(adapter, engine, book, frames=120)
    find_running_out_costs(adapter, engine, book, plays[0])
    reach = reach_further(adapter, engine, book, frames=4500)
    assert reach.outcome is ReachOutcome.REACHED_NEW, (reach.before, reach.after)
    assert reach.new
    assert all(now > was for was, now in reach.new.values())
    assert not engine.any_on


# --- checking again without cheats (T-512c2) ----------------------------------------------------


def test_recheck_further_plays_clean_and_judges_again() -> None:
    game, book = connected(), notebook()
    game.advance_frames(3)
    frame, ram, states = game.current_frame(), bytes(game.ram), set(game.states)
    check = recheck_further(game, book, frames=600, chunk=100)
    assert len(game.write_log) == 0
    assert game.history.clean
    assert (game.current_frame(), bytes(game.ram), set(game.states)) == (frame, ram, states)
    assert check.frames == 600
    assert check.reached == {NAMES[LEVEL]: 1}  # without infinite lives, never the second
    assert check.rejudged.level_ends
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert level.claim.startswith(f"a level ends when {NAMES[LEVEL]} goes up")
    assert not level.found_with_cheats
    # The game over sent the level count back to its start with the scene: that is allowed.
    count = book.get(f"progress: {NAMES[LEVEL]}")
    assert count is not None
    assert not count.contradicted


@pytest.mark.parametrize("kwargs", [{"frames": 0}, {"chunk": True}, {"settings": 3}])
def test_recheck_bad_arguments_refused(kwargs: dict[str, object]) -> None:
    game = connected()
    with pytest.raises(InvalidValueError):
        recheck_further(game, notebook(), **kwargs)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        recheck_further(game, "notebook")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        recheck_further(game, Notebook(GameId("TEST", "crc32", "00000000")), frames=10)


@pytest.mark.parametrize("seed", [13, 99, 7])
def test_practice_game_level_count_judged_again(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    plays = [explore_inputs(adapter, book, 900) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=900, plays=2), inputs=plays)
    engine = CheatEngine(adapter)
    check_limits(adapter, engine, book, frames=120)
    find_running_out_costs(adapter, engine, book, plays[0])
    reach = reach_further(adapter, engine, book, frames=4500)
    assert reach.outcome is ReachOutcome.REACHED_NEW
    rejudge_end_of_level(book, reach.recordings, with_cheats=True)
    marked = book.get(END_OF_LEVEL)
    assert marked is not None
    assert marked.found_with_cheats  # the choice rests on play with cheats so far
    recheck_further(adapter, book, frames=4500)
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert not level.found_with_cheats, level.claim
    assert level.confidence >= Confidence.HIGH
    named = level.evidence[0].details["value_subject"]
    assert named in reach.new  # the value that went higher with infinite lives
    progress = [f for f in book if f.subject.startswith("progress: ")]
    assert len(progress) >= 2
    for finding in progress:
        assert finding.contradicted == (finding.subject != f"progress: {named}"), finding.subject


# --- T-729 Part F: step 3 says when it can't judge --------------------------------------------


class Counting(Runner):
    """The runner, counting every frame it plays."""

    def __init__(self) -> None:
        super().__init__()
        self.played = 0

    def _do_advance_frames(self, count: int) -> None:
        self.played += count
        super()._do_advance_frames(count)


def without_progress() -> Notebook:
    """What ``notebook`` knew, lives named, but no "progress: ..." finding: no progress value
    is named for reaching to judge "further" by."""
    book = Notebook(GAME)
    for finding in notebook():
        if not finding.subject.startswith("progress: "):
            book.record(finding)
    assert book.get(f"progress: {NAMES[LEVEL]}") is None
    assert infinite_lives(book) is not None  # lives is named: a cheat can be made
    return book


def test_f1_with_no_progress_value_it_cant_judge_and_plays_only_the_cheats_test() -> None:
    # The cheat's test alone, on its own game: the frames and writes it costs.
    alone = Counting()
    alone.connect()
    cheat = infinite_lives(without_progress())
    assert cheat is not None
    try_cheat(alone, CheatEngine(alone), cheat, frames=TEST_FRAMES)
    game = Counting()
    game.connect()
    book = without_progress()
    findings = len(book)
    reach = reach_further(game, CheatEngine(game), book, frames=600, chunk=100)
    assert reach.outcome is ReachOutcome.CANT_JUDGE
    assert reach.outcome.value == "can't judge how far it got: no progress value is named"
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS  # tested
    assert reach.recordings == ()
    assert reach.frames == 0
    assert game.played == alone.played  # nothing played beyond the cheat's test
    assert len(game.write_log) == len(alone.write_log)  # nothing written beyond it either
    assert len(book) == findings  # nothing recorded


def test_f1_with_a_progress_value_it_plays_as_before() -> None:
    game = Counting()
    game.connect()
    reach = reach_further(game, CheatEngine(game), notebook(), frames=600, chunk=100)
    assert reach.outcome is ReachOutcome.REACHED_NEW
    assert reach.frames == 600
    assert game.played >= 600 + TEST_FRAMES
