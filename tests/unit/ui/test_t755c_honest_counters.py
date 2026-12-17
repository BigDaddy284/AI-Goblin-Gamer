"""T-755c: the run bar and the end card count only what the run is judged on.

The game is the test's own (``Hall``): a setback value at RAM 0 (from 3), which falls by one at
the frames asked; a progress value at RAM 1; a value named lives at RAM 2 and one named health
at RAM 3 (both from 200), which fall by one every few frames whatever is pressed. The lab's
notebook holds, as each test asks, the setback value proven, the lives and health namings and
a level's end. Nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    RunMoment,
    play_counted_run,
    prove_counted_run,
    watching_runs,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, Capabilities, Capability, Frame, GameId, MemoryRegion
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.ui.end_card import NOT_KEPT, NOT_NAMED, EndCard, end_card, end_card_text
from ai_goblin_gamer.ui.end_card_view import EndCardView
from ai_goblin_gamer.ui.run_strip import CANT_COUNT, Strip, StripTracker, strip_text
from ai_goblin_gamer.ui.run_strip_view import RunStripView
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    SETBACK,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
)

GAME = GameId("TEST", "crc32", "0755c0f1")
SETBACK_AT, PROGRESS, LIVES, HEALTH = 0, 1, 2, 3
LIVES_EVERY, HEALTH_EVERY = 10, 7  # the named values fall this often, whatever is pressed
RIGHT = Button("Right")
FAR = Challenge(
    "get as far as you can without losing a life, no cheats",
    Finish.FAR,
    (Rule(RuleKind.NO_LIVES_LOST), Rule(RuleKind.NO_CHEATS)),
)
FAR_NO_DAMAGE = Challenge(
    "get as far as you can with no damage, no cheats",
    Finish.FAR,
    (Rule(RuleKind.NO_DAMAGE), Rule(RuleKind.NO_CHEATS)),
)
FRAMES = 120

pytestmark = pytest.mark.usefixtures("qapp")  # the views are built too


class Hall(EmulatorAdapter):
    def __init__(self, *, falls: Iterable[int] = ()) -> None:
        super().__init__()
        self.falls = frozenset(falls)
        self.ram = bytearray(16)
        self.ram[SETBACK_AT], self.ram[PROGRESS] = 3, 1
        self.ram[LIVES] = self.ram[HEALTH] = 200
        self.frame = 0
        self.states: dict[str, tuple[bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability), (MemoryRegion("RAM", 16, writable=True),), (RIGHT,)
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self.frame += 1
            if self.frame in self.falls:
                self.ram[SETBACK_AT] -= 1
            if self.frame % LIVES_EVERY == 0:
                self.ram[LIVES] -= 1
            if self.frame % HEALTH_EVERY == 0:
                self.ram[HEALTH] -= 1

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"h{len(self.states)}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_power_on(self) -> None:
        pass


def _place(address: int, **extra: object) -> dict[str, object]:
    return {"region": "RAM", "address": address, "size": 1, "order": None, **extra}


def setback_finding() -> Finding:
    details = _place(SETBACK_AT, named="RAM 0x0000")
    return Finding(
        SETBACK,
        "RAM 0x0000 goes down at a setback",
        Confidence.CONFIRMED,
        (
            Evidence(EvidenceKind.RECORDING, "it fell", frames=(Frame(300),), details=details),
            Evidence(EvidenceKind.EXPERIMENT, "avoided", trials=2, details=details),
        ),
    )


def named(role: Role, address: int) -> Finding:
    details = _place(address, named=f"RAM 0x{address:04X}", role=role.value)
    return Finding(
        role.subject,
        f"RAM 0x{address:04X} is {role.value}",
        Confidence.CONFIRMED,
        (
            Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(1),), details=details),
            Evidence(EvidenceKind.RECORDING, "seen again", frames=(Frame(2),), details=details),
            Evidence(EvidenceKind.EXPERIMENT, "set", trials=2, with_cheats=True, details=details),
        ),
    )


def level_finding() -> Finding:
    details = _place(PROGRESS, value_subject="RAM 0x0001", after=2)
    return Finding(
        END_OF_LEVEL,
        "a level ends when RAM 0x0001 goes up",
        Confidence.HIGH,
        tuple(
            Evidence(EvidenceKind.RECORDING, f"seen {n}", frames=(Frame(n),), details=details)
            for n in (1, 2)
        ),
    )


def notebook(*, setback: bool = True, lives: bool = True, health: bool = True) -> Notebook:
    book = Notebook(GAME)
    book.record(level_finding())
    if setback:
        book.record(setback_finding())
    if lives:
        book.record(named(Role.LIVES, LIVES))
    if health:
        book.record(named(Role.HEALTH, HEALTH))
    return book


def walker(count: int = FRAMES) -> Callable[[FrameRecord], Iterable[Button] | None]:
    given = [0]

    def player(_record: FrameRecord) -> Iterable[Button] | None:
        if given[0] >= count:
            return None
        given[0] += 1
        return (RIGHT,)

    return player


def run(
    book: Notebook,
    challenge: Challenge = FAR,
    *,
    falls: Iterable[int] = (),
    prove: bool = True,
) -> tuple[CountedRun, list[Strip], list[Strip]]:
    """The counted run (proved if asked), with the bar after each of its moments and after each
    of its replay's moments."""
    game = Hall(falls=falls)
    game.connect()
    game.take_over()
    start = game.save_state()
    engine = CheatEngine(game)
    tracker = StripTracker()
    bars: list[Strip] = []
    replay_bars: list[Strip] = []

    def seen(moment: RunMoment) -> None:
        (replay_bars if moment.replay else bars).append(tracker.see(moment, book))

    with watching_runs(seen):
        counted = play_counted_run(game, engine, book, challenge, walker(), start=start)
        if prove:
            counted = prove_counted_run(game, engine, book, counted)
    return counted, bars, replay_bars


def lives_fell(frames: int) -> int:
    return frames // LIVES_EVERY


def health_fell(frames: int) -> int:
    return frames // HEALTH_EVERY


def view_text(strip: Strip) -> str:
    view = RunStripView()
    view.show_strip(strip)
    return view.counters.text()


# --- AC 1: the proven setback value never falls; named lives and health fall many times ----------


def test_ac1_the_bar_counts_the_setback_value_and_shows_no_health() -> None:
    counted, bars, _ = run(notebook())
    assert counted.verdict.outcome is Outcome.PASSED
    last = bars[-1]
    assert last.frames == FRAMES
    assert last.lives_lost == 0  # the named lives fell lives_fell(FRAMES) times: not counted
    assert lives_fell(FRAMES) > 5
    assert health_fell(FRAMES) > 5
    assert last.shows_health is False
    text = strip_text(last)
    assert "lives lost 0" in text
    assert "health" not in text.lower()
    shown = view_text(last)
    assert "lives lost 0" in shown
    assert "health" not in shown.lower()
    assert all(b.lives_lost == 0 and not b.shows_health for b in bars)


def test_ac1_the_end_card_of_the_proved_run_says_lives_lost_0() -> None:
    counted, _, _ = run(notebook())
    assert counted.proven
    card = end_card(counted, notebook())
    assert card == EndCard(FAR.name, len(counted.inputs), 0, "lives", lives_lost=True)
    assert card.hits_text == "lives lost 0"
    text = end_card_text(card)
    assert text.endswith("| lives lost 0")
    assert "hits" not in text
    view = EndCardView()
    view.show_card(card)
    assert view.details.text().endswith("Lives lost 0")
    assert "hits" not in view.details.text().lower()


# --- AC 2: the setback value falls twice -----------------------------------------------------


def test_ac2_the_bar_counts_the_setback_value_falling_twice() -> None:
    counted, bars, _ = run(notebook(), falls=(30, 80), prove=False)
    assert counted.verdict.outcome is Outcome.FAILED
    assert bars[-1].lives_lost == 2
    assert [b.lives_lost for b in bars if b.frames in (29, 30, 79, 80)] == [0, 1, 1, 2]
    assert "lives lost 2" in strip_text(bars[-1])
    assert "lives lost 2" in view_text(bars[-1])


# --- AC 3: no setback value, then neither --------------------------------------------------


def test_ac3_with_no_setback_value_the_named_lives_are_counted() -> None:
    book = notebook(setback=False)
    counted, bars, _ = run(book, prove=False)
    assert bars[-1].lives_lost == lives_fell(FRAMES)
    assert bars[-1].shows_health is False
    assert f"lives lost {lives_fell(FRAMES)}" in strip_text(bars[-1])
    assert counted.verdict.outcome is Outcome.FAILED  # the referee reads the named lives too
    # the card on ``book`` (no setback value) of a proved run: the named lives' falls
    proven_pass, _, _ = run(notebook())
    card = end_card(proven_pass, book)
    assert card is not None
    assert (card.hits, card.hit_value, card.lives_lost) == (lives_fell(FRAMES), "lives", True)
    assert card.hits_text == f"lives lost {lives_fell(FRAMES)}"


def test_ac3_with_neither_the_bar_and_the_card_cant_count() -> None:
    book = notebook(setback=False, lives=False)
    _, bars, _ = run(book, prove=False)
    assert bars[-1].lives_lost is None
    assert f"lives lost {CANT_COUNT}" in strip_text(bars[-1])
    assert f"lives lost {CANT_COUNT}" in view_text(bars[-1])
    proven_pass, _, _ = run(notebook())
    card = end_card(proven_pass, book)
    assert card == EndCard(FAR.name, len(proven_pass.inputs), None, why=NOT_NAMED, lives_lost=True)
    assert card.hits_text == f"lives can't be counted ({NOT_NAMED})"
    assert "hits" not in end_card_text(card).replace(NOT_NAMED, "")


def test_ac3_with_no_record_kept_the_card_says_so_for_lives() -> None:
    proven_pass, _, _ = run(notebook())
    card = end_card(dataclasses.replace(proven_pass, record=None), notebook())
    assert card == EndCard(FAR.name, len(proven_pass.inputs), None, "lives", NOT_KEPT, True)
    assert card.hits_text == f"lives can't be counted ({NOT_KEPT})"


# --- AC 4: a challenge with a no-damage rule is as today -----------------------------------


def test_ac4_no_damage_keeps_the_health_counter_and_hits_taken() -> None:
    _, bars, _ = run(notebook(), FAR_NO_DAMAGE, prove=False)
    last = bars[-1]
    assert last.shows_health is True
    assert last.health_lost == health_fell(FRAMES)
    assert last.lives_lost == 0  # the lives counter reads the referee's place for any challenge
    text = strip_text(last)
    assert f"health lost {health_fell(FRAMES)}" in text
    assert f"Health lost {health_fell(FRAMES)}" in view_text(last)
    # the card: a proved pass needs no damage, so health named but never falling here
    calm = notebook(health=False)
    calm.record(named(Role.HEALTH, 9))  # a value that never moves in this game
    passed, _, _ = run(calm, FAR_NO_DAMAGE)
    assert passed.proven
    card = end_card(passed, calm)
    assert card == EndCard(FAR_NO_DAMAGE.name, len(passed.inputs), 0, "health")
    assert card.lives_lost is False
    assert end_card_text(card).endswith("| hits taken 0")
    # health not named: the card falls back on the lives naming as today, and says hits
    lives_only = notebook(health=False)
    hits = end_card(passed, lives_only)
    assert hits == EndCard(FAR_NO_DAMAGE.name, len(passed.inputs), lives_fell(FRAMES), "lives")
    assert hits.hits_text == f"hits taken {lives_fell(FRAMES)}"


def test_ac4_no_damage_with_nothing_named_is_as_today() -> None:
    calm = notebook(health=False)
    calm.record(named(Role.HEALTH, 9))
    passed, _, _ = run(calm, FAR_NO_DAMAGE)
    card = end_card(passed, notebook(setback=False, lives=False, health=False))
    assert card == EndCard(FAR_NO_DAMAGE.name, len(passed.inputs), None, why=NOT_NAMED)
    assert card.hits_text == f"hits can't be counted ({NOT_NAMED})"


# --- AC 5: the replay's bar follows the same rules ------------------------------------------


def test_ac5_the_replays_bar_counts_the_setback_value_and_shows_no_health() -> None:
    counted, _, replay_bars = run(notebook())
    assert counted.proven
    assert replay_bars, "the replay was watched"
    last = replay_bars[-1]
    assert last.replay is True
    assert last.lives_lost == 0
    assert last.shows_health is False
    assert "health" not in strip_text(last).lower()
    assert "health" not in view_text(last).lower()
    assert strip_text(last).startswith(f"Replay of {FAR.name} |")


def test_ac5_the_replays_bar_with_no_damage_keeps_health() -> None:
    calm = notebook()
    calm.record(named(Role.HEALTH, 9))  # never moves: the run passes and is replayed
    counted, _, replay_bars = run(calm, FAR_NO_DAMAGE)
    assert counted.proven
    last = replay_bars[-1]
    assert (last.replay, last.shows_health, last.health_lost) == (True, True, 0)
    assert "health lost 0" in strip_text(last)


@pytest.mark.parametrize("challenge", [FAR, FAR_NO_DAMAGE])
def test_the_bar_and_the_text_agree_on_each_moment(challenge: Challenge) -> None:
    _, bars, _ = run(notebook(), challenge, prove=False)
    for bar in bars:
        assert ("health lost" in strip_text(bar)) is bar.shows_health
