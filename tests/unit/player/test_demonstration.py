"""The first working demonstration, DESIGN.md §10 (T-512e)."""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

import pytest
from hand_over import bring_to_play, brought
from scroller_game import Scroller

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle, WriteRecord
from ai_goblin_gamer.challenges import (
    Challenge,
    Finish,
    Outcome,
    Rule,
    RuleKind,
    prove_counted_run,
    set_up,
)
from ai_goblin_gamer.cheats import CheatEngine, CheatStatus, infinite_lives
from ai_goblin_gamer.cheats import running_out as running_out_module
from ai_goblin_gamer.cheats.running_out import RUN_OUT_LIMITS
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.views import find_views
from ai_goblin_gamer.player import PlayerAI, demonstration, imagining, moves
from ai_goblin_gamer.player.demonstration import (
    CHALLENGE,
    CHEATS_OFF,
    LEARN_WITH_CHEATS,
    NOW_HAND_OVER,
    NOW_NAMING,
    PLAY_CLEAN,
    SCOUT_WITH_CHEATS,
    SHOW_REFUSAL,
    TITLES,
    Demonstration,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.player.learning import PRACTICE, PRACTICE_WITH_CHEATS
from ai_goblin_gamer.player.player import AttemptSettings, attempt
from ai_goblin_gamer.player.reaching import ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    AWAY_BUTTONS,
    END_OF_GAME,
    END_OF_LEVEL,
    ESCAPES,
    GAME_SCORE,
    LIVES_TEST,
    PLAY_START,
    SETBACK,
    SETTING,
    SPENT,
    STOP_BUTTONS,
    TOGETHER,
    VIEWS,
    Confidence,
    ControlEffect,
    EndingOutcome,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    PlayStart,
    Press,
    Together,
    learn_together,
    look_for_ending,
    map_game,
    reach_play,
    value_places,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512e0000")
SMALL = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=60,
    limit_frames=20,
    reach_frames=60,
    attempt_frames=60,
    tries=1,
    practise_frames=200,  # T-734: the network's practice, kept short here
    reach_most=60,  # T-734 (T-733): one stretch with infinite lives, as before
    setback_rounds=(1_000,),  # T-748d5: the setback finder's one long play, kept short here
    level_frames=64,  # T-753b: step 3's unbroken play, kept short here
)


class Still(EmulatorAdapter):
    """A game where nothing ever happens: there is nothing to name."""

    def __init__(self, capabilities: frozenset[Capability] = frozenset(Capability)) -> None:
        super().__init__()
        self.frame = 0
        self.caps = capabilities
        self.states: dict[str, int] = {}
        self.made = 0

    def _do_connect(self) -> Capabilities:
        return Capabilities(self.caps, (MemoryRegion("RAM", 16, True),), (Button("A"),))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        self.frame += count

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        pass

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = self.frame
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.frame = self.states[handle.id]

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]

    def _do_power_on(self) -> None:
        self.frame = 0


@pytest.mark.parametrize("seed", [13, 99])
def test_every_step_on_the_practice_game(seed: int) -> None:
    said: list[str] = []
    looked: list[tuple[int, Notebook, tuple[str, ...]]] = []

    def look(book: Notebook) -> None:
        looked.append((len(said), book, tuple(f.subject for f in book)))

    decided: list[tuple[int, str, set[str]]] = []  # steps said, the decision, writes so far
    game = PracticeAdapter(seed)

    def decide(text: str) -> None:
        decided.append((len(said), text, {w.source for w in game.write_log.records}))

    bring_to_play(game)  # T-751b: the test stands in for the user
    result = demonstrate(
        game, settings=DemoSettings(far=False), say=said.append, look=look, decide=decide
    )  # T-755b: today's steps, as this test pins them
    report = result.report()
    # T-751b (step 10), was: assert "button(s) to reach play (frame " in result.steps[1].text()
    assert "started where the user handed the game over (frame " in result.steps[1].text()
    assert "play was not found" not in report
    assert result.complete, report
    assert [s.title for s in result.steps] == list(TITLES)
    assert said == [s.text() for s in result.steps]  # each step said as it finished
    # the notebook as it stood after each step, told once the step was said
    assert [n for n, _, _ in looked] == list(range(1, len(TITLES) + 1))
    assert all(book is result.notebook for _, book, _ in looked)
    named = {"role: health", "role: lives", "role: position"}
    assert not named & set(looked[0][2])
    assert named <= set(looked[1][2])
    assert all(set(a[2]) <= set(b[2]) for a, b in itertools.pairwise(looked))
    # each deliberate choice said as it was made, before what it decides (T-613b)
    assert [(n, text) for n, text, _ in decided] == [
        (1, LEARN_WITH_CHEATS),
        (2, SCOUT_WITH_CHEATS),
        (3, CHEATS_OFF),
        (4, PLAY_CLEAN),
        (5, SHOW_REFUSAL),
    ]
    assert decided[0][2] == set()  # nothing written before the lab said it would test with cheats
    assert result.cheat is not None
    assert f"cheat:{result.cheat.id}" not in decided[1][2]  # said before the cheat first wrote
    mapped = result.steps[1].text()
    for role in ("lives:", "health:", "position:", "progress:"):
        assert role in mapped
    assert "evidence" in mapped
    # T-614a: what gets out of a hit, measured in step 2 without cheats, from moments of danger
    assert "what gets out of a hit, from " in mapped
    escapes = [s for s in looked[1][2] if s.startswith(ESCAPES)]
    assert escapes
    assert result.notebook is not None
    for subject in escapes:
        finding = result.notebook.get(subject)
        assert finding is not None
        assert finding.confidence >= Confidence.HIGH
        assert not finding.found_with_cheats
    assert "infinite lives" in result.steps[2].text()
    assert "reached" in result.steps[2].text()
    assert result.run is not None
    assert result.run.proven
    assert result.cheated is not None
    assert result.cheated.verdict.outcome is Outcome.FAILED
    assert "memory was written" in result.steps[5].text()
    assert "the referee gave the same verdict (passed)" in result.steps[6].text()


def test_nothing_to_name_stops_at_mapping_and_skips_the_rest() -> None:
    game = Still()
    bring_to_play(game)  # T-751b: the test stands in for the user
    result = demonstrate(game, settings=SMALL)
    outcomes = [s.outcome for s in result.steps]
    assert outcomes == [StepOutcome.DONE, StepOutcome.NOT_DONE] + [StepOutcome.SKIPPED] * 5
    # T-751b plan change 1 (A): mapping where no button steers anything is gone on purpose;
    # step 2 is not done with the one line that says the lab can't steer the game where it was
    # handed over. Was:
    # assert "lives: not found" in result.steps[1].text()
    # assert "what gets out of a hit: not measured (no value is named" in result.steps[1].text()
    # assert (
    #     "play was not found: no button steers the game at any moment the lab reached from "
    #     "power-on; mapped from frame 0 all the same"
    # ) in result.steps[1].text()
    # assert "to reach play" not in result.steps[1].text()
    # assert result.steps[1].text().splitlines()[2].strip() == (
    #     "no memory area shows another's bytes"
    # )
    # assert result.steps[1].text().splitlines()[3].strip() == (
    #     "buttons held together: the pad has fewer than two buttons, so there is none"
    # )
    assert result.steps[1].lines == (demonstration.no_sign_line(0),)
    assert all("step 2 wasn't done" in s.text() for s in result.steps[2:])
    assert result.run is None
    assert not result.complete
    assert len(game.write_log) == 0


def test_a_missing_capability_stops_at_connecting() -> None:
    game = Still(frozenset(Capability) - {Capability.SAVE_STATES})
    result = demonstrate(game, settings=SMALL)
    assert result.steps[0].outcome is StepOutcome.NOT_DONE
    assert Capability.SAVE_STATES.value in result.steps[0].text()
    assert [s.outcome for s in result.steps[1:]] == [StepOutcome.SKIPPED] * 6
    assert result.notebook is None


def test_saying_decisions_changes_nothing() -> None:
    quiet = demonstrate(brought(PracticeAdapter(7)), settings=SMALL)
    decided: list[str] = []
    told = demonstrate(brought(PracticeAdapter(7)), settings=SMALL, decide=decided.append)
    assert decided
    assert told.report() == quiet.report()
    assert told.notebook is not None
    assert quiet.notebook is not None

    def kept(book: Notebook) -> list[tuple[str, str, Confidence]]:
        return [(f.subject, f.claim, f.confidence) for f in book]

    assert kept(told.notebook) == kept(quiet.notebook)  # the same findings, just as sure


def test_look_is_told_only_once_there_is_a_notebook() -> None:
    looked: list[Notebook] = []
    demonstrate(Still(frozenset(Capability) - {Capability.SAVE_STATES}), look=looked.append)
    assert looked == []  # never connected properly: nothing to look at
    result = demonstrate(brought(Still()), settings=SMALL, look=looked.append)
    assert result.notebook is not None
    assert looked == [result.notebook] * len(TITLES)


def test_an_error_mid_way_is_reported_not_raised() -> None:
    class Broken(Still):
        # T-751b plan change 1 (B): the lab no longer powers on; the hand-over fails instead.
        # Was: def _do_power_on(self) -> None:
        def _do_take_over(self) -> None:
            raise InvalidValueError("the reset button is stuck")

    result = demonstrate(Broken(), settings=SMALL)
    assert result.steps[1].outcome is StepOutcome.NOT_DONE
    assert "the reset button is stuck" in result.steps[1].text()
    assert [s.outcome for s in result.steps[2:]] == [StepOutcome.SKIPPED] * 5


class StopError(Exception):
    """Stop pressed in the window, while a cheat is on."""


@pytest.mark.parametrize("held", [False, True])
def test_stopped_part_way_it_leaves_no_cheat_on_and_no_button_held(held: bool) -> None:
    """Stopped in step 3 while a cheat is on: first while it is being tested (nothing held),
    then while buttons are held."""
    game = PracticeAdapter(13)
    said: list[str] = []
    stopped_at: list[int] = []

    def watch(frame: Frame, _count: int) -> None:
        if len(said) == 2 and game.frame_hooks and (game._held or not held) and not stopped_at:
            stopped_at.append(frame.number)
            raise StopError

    game.connect()
    game.watch_frames(watch)
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(StopError):  # a stop is not a failed step: it reaches the caller
        demonstrate(game, say=said.append)
    assert stopped_at
    assert len(said) == 2  # steps 1 and 2 were said; step 3 was under way
    assert game.frame_hooks == ()  # every cheat off
    assert game._held == ()  # and nothing held
    game.watch_frames(None)


def test_a_stop_in_any_step_leaves_no_cheat_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """However a step is written, the demonstration itself turns every cheat off at the end."""
    game = PracticeAdapter(13)
    game.connect()

    def careless(state: demonstration._Run) -> bool:  # leaves its cheat on when stopped
        assert state.engine is not None
        assert state.cheat is not None
        state.engine.switch_on(state.cheat)
        game.watch_frames(stop)
        game.advance_frames(1)
        return True

    def stop(_frame: Frame, _count: int) -> None:
        raise StopError

    monkeypatch.setattr(demonstration, "_cheats_off", careless)
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(StopError):
        demonstrate(game)
    assert game.frame_hooks == ()


@pytest.mark.parametrize(
    "field", ["explore_frames", "limit_frames", "reach_frames", "attempt_frames", "tries"]
)
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_bad_settings_refused(field: str, bad: object) -> None:
    with pytest.raises(InvalidValueError):
        DemoSettings(**{field: bad})  # type: ignore[arg-type]


def test_bad_arguments_refused() -> None:
    with pytest.raises(InvalidValueError):
        demonstrate(Still(), settings="fast")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        demonstrate(Still(), say="loudly")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        demonstrate(Still(), look="closely")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        demonstrate(Still(), decide="firmly")  # type: ignore[arg-type]


# --- T-628e: starting again picks up the way into play kept from before -----------------------


class EnoughError(Exception):
    """The test has seen what it came for: step 2 was said."""


def through_step_2(game: PracticeAdapter, **parts: object) -> tuple[list[str], Notebook]:
    """Run the demonstration until step 2 has been said: what was said, and the notebook."""
    said: list[str] = []
    books: list[Notebook] = []

    def look(book: Notebook) -> None:
        books.append(book)
        if len(said) == 2:
            raise EnoughError

    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstrate(game, settings=SMALL, say=said.append, look=look, **parts)  # type: ignore[arg-type]
    return said, books[-1]


def test_a_first_run_records_how_play_starts_and_started_from_nothing() -> None:
    said, book = through_step_2(PracticeAdapter(13))
    start = book.get(PLAY_START)
    assert start is not None
    assert start.confidence is Confidence.CONFIRMED
    assert len(start.evidence) == 1  # the looks at the hand-over (T-751b; was: the search)
    way = PlayStart.from_finding(start)
    assert way is not None
    # T-751b (step 10): how play starts is now the hand-over. Was:
    # assert way.found
    # assert said[1].splitlines()[1].strip() == (
    #     f"started from power-on and pressed {len(way.presses)} button(s) to reach play "
    #     f"(frame {way.reached.number})"
    # )
    assert way.handed_over
    assert not way.found  # a hand-over has no way in to follow
    assert said[1].splitlines()[1].strip() == (
        f"started where the user handed the game over (frame {way.start.number})"
    )
    assert book.started_empty


# T-751b (step 10): taken out as no longer applicable, by the user's decision of 10 December
# (the lab starts where the user hands the game over; it never follows or searches a way into
# play): test_a_run_given_what_was_kept_follows_the_kept_way_in_without_searching and
# test_kept_knowledge_that_doesnt_serve_is_passed_over_and_the_search_is_made (with its helper
# kept_that_doesnt_serve), which asserted "started from power-on and followed the way into
# play kept from before ..." and "the way into play kept from before no longer leads there".


def test_what_is_kept_must_be_a_notebook() -> None:
    with pytest.raises(InvalidValueError, match="known must be a Notebook"):
        demonstrate(PracticeAdapter(13), known={"how play starts": "press Start"})  # type: ignore[arg-type]


# --- T-630b: what buttons do together, learned at the start of play ---------------------------


class Watched(PracticeAdapter):
    """The practice game, with the buttons last held kept for the test to see."""

    last: frozenset[Button] = frozenset()

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.last = pressed
        super()._do_set_buttons(pressed)


def test_step_2_learns_what_buttons_do_together_from_the_clean_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = Watched(13)
    asked: list[list[str]] = []
    moments: list[tuple[Frame, int]] = []
    held: list[frozenset[Button]] = []

    def watched(adapter: EmulatorAdapter, regions: list[str]) -> Together:
        asked.append(regions)
        moments.append((adapter.current_frame(), len(adapter.write_log)))
        found = learn_together(adapter, regions)
        moments.append((adapter.current_frame(), len(adapter.write_log)))
        held.append(game.last)
        return found

    monkeypatch.setattr(demonstration, "learn_together", watched)
    said, book = through_step_2(game)
    (regions,) = asked  # learned once
    before, after = moments
    caps = game.capabilities
    assert regions == [r.name for r in caps.regions if r.writable]  # what it thinks ahead with
    assert after == before  # back at the moment it started from, and nothing written
    assert before[1] == 0  # no memory write on the way there: the start of play is clean
    assert held == [frozenset()]  # nothing left held
    finding = book.get(TOGETHER)
    assert finding is not None
    assert finding.confidence is Confidence.CONFIRMED
    assert not finding.imported
    found = Together.from_finding(finding)
    start = book.get(PLAY_START)
    assert start is not None
    way = PlayStart.from_finding(start)
    assert way is not None
    assert found.start == way.reached == before[0]  # learned at the start of play
    pad = [b.name for b in caps.buttons]
    tried = {frozenset(h.buttons) for h in found.held}
    assert tried == {frozenset(c) for size in (1, 2, 3) for c in itertools.combinations(pad, size)}
    # the fourth line since T-704 put the line on memory areas that show others third (was [2])
    assert said[1].splitlines()[3].strip() == f"buttons held together: {found.claim()}"
    assert said[1].splitlines()[3].strip().startswith("buttons held together: held for 20 ")


def test_the_player_made_after_step_2_thinks_ahead_with_what_was_learned() -> None:
    game = PracticeAdapter(13)
    _, book = through_step_2(game)
    finding = book.get(TOGETHER)
    assert finding is not None
    found = Together.from_finding(finding)
    buttons = game.capabilities.buttons
    player = PlayerAI(game, book, demonstration.CHALLENGE)
    assert player.options == moves(buttons, player.settings.move_frames, together=found)
    # What it learned is used: the list is not the one for nothing known.
    old = [o.name for o in moves(buttons, player.settings.move_frames)]
    learned = [o.name for o in player.options]
    assert learned != old
    assert [n for n in learned if n.count("+") > 1] == [
        "hold " + "+".join(b.name for b in buttons if b.name in names) for names in found.adding(3)
    ]


# --- T-705: thinking ahead costs far fewer frames ----------------------------------------------


class Imagining(PracticeAdapter):
    """The practice game, counting the frames played while the lab imagines futures."""

    imagined = 0

    def _do_advance_frames(self, count: int) -> None:
        if imagining():
            self.imagined += count
        super()._do_advance_frames(count)


# Measured on main at 52fa479, before any change of T-705: demonstrate(game, say=...) with
# default settings on the practice game (seeds 13 and 99 alike), the frames played while
# imagining() (counted in the adapter's frame advance, as Imagining does) between step 1 being
# said and step 2 being said. All seven steps were done and the challenge proven on both.
MAIN_STEP_2_IMAGINED = 72_320


@pytest.mark.parametrize("seed", [13, 99])
def test_step_2_imagines_at_most_a_quarter_of_the_frames_it_did(seed: int) -> None:
    """T10 (AC 7): with default settings, every step done and the challenge passed and
    proven as before; the frames imagined in step 2 at most a quarter of main's."""
    game = Imagining(seed)
    at_each_step: list[int] = []
    bring_to_play(game)  # T-751b: the test stands in for the user
    result = demonstrate(game, say=lambda _: at_each_step.append(game.imagined))
    assert result.complete, result.report()
    assert result.run is not None
    assert result.run.passed
    assert result.run.proven
    assert "the referee gave the same verdict (passed)" in result.steps[6].text()
    step_2 = at_each_step[1] - at_each_step[0]
    assert 0 < step_2 <= MAIN_STEP_2_IMAGINED / 4, step_2


# --- T-702: the lab says what it is doing inside a long step ----------------------------------

# Small enough to be quick, big enough for every step to be done on the practice game (seed 13).
# 605 frames of exploring: told at every 30th frame and at the last, which is not a 30th.
WHOLE = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=605,
    limit_frames=20,
    reach_frames=1500,
    attempt_frames=1500,
    tries=1,
    practise_frames=20_000,  # T-734: the network's practice before step 3 scouts
    reach_most=6_000,  # T-734 (T-733): up to four stretches with infinite lives
    setback_rounds=(6_000,),  # T-748d5: the setback finder's one long play, kept short here
)


def exploring(play: int, frames: int, told: Sequence[int]) -> list[str]:
    """What one exploring play says: as it starts, then at each frame in ``told``."""
    head = f"step 2 of 7: playing to explore, play {play} of 2"
    return [head, *(f"{head}, frame {n} of {frames}" for n in told)]


def naming(written: int) -> list[str]:
    """What naming lives, health, position and progress says: as it starts, then each stage of
    the mapping (T-711), ``written`` being how many findings it writes."""
    head = "step 2 of 7: naming lives, health, position and progress"
    stages = [
        "probing memory",
        "exploring, play 1 of 2",
        "exploring, play 2 of 2",
        "looking for values that change",
        "looking for events",
        "looking for relationships",
        "looking for progress",
        "trying each button",
        f"writing {written} findings",
        "naming lives, health and position",
    ]
    return [head, *(f"{head}: {stage}" for stage in stages)]


# T-719: the checks and the holds the practice game (seed 13, WHOLE) makes, in the order they are
# made; measured on the branch (main said only the stage's name, which is still said first).
LIMIT_CHECKS = [
    "relationship: RAM 0x0041 goes down when RAM 0x0041 is at 12",
    "relationship: RAM 0x0041 goes down when RAM 0x008E is at 193",
    "relationship: RAM 0x0041 goes down when RAM 0x00C2 is at 31",
    "relationship: RAM 0x0041 goes down when RAM 0x010D is at 2",
    "relationship: RAM 0x0041 goes down when RAM 0x01BB is at 2",
    "relationship: RAM 0x0041 goes down, RAM 0x0041 goes up, RAM 0x0054 goes down, "
    "RAM 0x0054 goes up, RAM 0x0123 goes down and RAM 0x0123 goes up when RAM 0x01D5 is at 0",
    "relationship: RAM 0x008E goes down when RAM 0x009C is at 59",
    "relationship: RAM 0x008E goes down, RAM 0x0155 goes up, RAM 0x01CE goes up and "
    "RAM 0x0202 goes up when RAM 0x0155 is at 0",
    "relationship: RAM 0x0155 goes down, RAM 0x01CE goes down and RAM 0x0202 goes down "
    "when RAM 0x008E is at 200",
    "relationship: RAM 0x01BB goes up when RAM 0x01BA is at 254",
]
RUN_OUTS = [
    "RAM 0x00EB",
    "RAM 0x012D",
    "RAM 0x017D",
    "RAM 0x010D",
    "RAM 0x0155",
    "RAM 0x010D",
    "RAM 0x0193",
    "RAM 0x01BB",
    "RAM 0x0193",
    "RAM 0x00C2",
    "RAM 0x01D5",
    "RAM 0x01CE",
    "RAM 0x0202",
    "RAM 0x008E",
    "RAM 0x008E",
    "RAM 0x0054",
    "RAM 0x0123",
    "RAM 0x00F8",
    "RAM 0x0030",
    "RAM 0x00E5",
    "RAM 0x00EA",
    "RAM 0x01BA",
    "RAM 0x009C",
    "RAM 0x00CE",
    "RAM 0x00CE",
    "RAM 0x021A-0x021B",
    "RAM 0x021A-0x021B",
    "RAM 0x00AB",
    "RAM 0x00AC",
]


def checking(subjects: Sequence[str]) -> list[str]:
    """What testing limits with cheats says (T-719): as it starts, then before each check."""
    head = "step 2 of 7: testing limits with cheats"
    count = len(subjects)
    return [head, *(f"{head}: check {k} of {count}: {s}" for k, s in enumerate(subjects, 1))]


def running_out(subjects: Sequence[str]) -> list[str]:
    """What measuring what running out costs says (T-719): as it starts, then before each hold
    (a value held at its lowest seen and at 0 is said twice)."""
    head = "step 2 of 7: measuring what running out costs"
    count = len(subjects)
    return [head, *(f"{head}: value {k} of {count}: {s}" for k, s in enumerate(subjects, 1))]


# T-734: what step 3's practice and its scouting say on the practice game (seed 13, WHOLE).
PRACTISING = [
    "step 3 of 7: practising with the network",
    *(
        f"step 3 of 7: practising with the network: {text}"
        for text in (
            "practice: starting a new network (no network is kept for this game yet)",
            # Updated on purpose by T-743: each says its game part, and the best and the last 10
            # average are the game part's (old, attempt 1: "attempt score 1.53 (best 1.53, last
            # 10 average 1.53)"); the attempt scores are the same. Measured on its branch.
            "practice attempt 1: attempt score 1.53, game part 1.00 (best game part 1.00, last "
            "10 average 1.00)",
            "practice attempt 2: attempt score 1.00, game part 1.00 (best game part 1.00, last "
            "10 average 1.00)",
            "practice attempt 3: attempt score 11.33, game part 11.00 (best game part 11.00, "
            "last 10 average 4.33)",
            "practice attempt 4: attempt score -4.00, game part -4.00 (best game part 11.00, "
            "last 10 average 2.25)",
            "practice attempt 5: attempt score 1.01, game part 1.00 (best game part 11.00, last "
            "10 average 2.00)",
            "practice attempt 6: attempt score 2.00, game part 2.00 (best game part 11.00, last "
            "10 average 2.00)",
            "practice attempt 7: attempt score -4.00, game part -4.00 (best game part 11.00, "
            "last 10 average 1.14)",
            "practice attempt 8: attempt score 12.00, game part 12.00 (best game part 12.00, "
            "last 10 average 2.50)",
        )
    ),
]
# Plan change (6 December): a progress value is named here, so scouting plays as on main and
# says nothing more (the network plays step 3 only where none is named).
SCOUTING: list[str] = []


FINDING_SETBACK = [  # T-748d5
    "step 2 of 7: finding what goes down at a setback",
    "step 2 of 7: finding what goes down at a setback: long play 1 of 1: 6,000 frames",
    "step 2 of 7: finding what goes down at a setback: long play 1 of 1: 4,900 of 6,000 frames, "
    "control lost 0 times",
    "step 2 of 7: finding what goes down at a setback: long play 1 of 1: 6,000 of 6,000 frames, "
    "control lost 0 times",
]

EVERY_NOW = [
    "step 1 of 7: connecting to the emulator",
    # T-751b: step 2 starts where the user hands the game over. Was:
    # "step 2 of 7: finding the way into play",
    "step 2 of 7: checking it can steer the game where it was handed over",
    "step 2 of 7: finding memory areas that show others",  # T-704
    "step 2 of 7: learning what each button does",
    # Updated on purpose by T-748d4: its text, said after the controls are learned and the stop
    # buttons found; there was none between these two.
    "step 2 of 7: finding the buttons that take control away",
    # Updated on purpose by T-752a (plan change 1): what the button test is doing at each moment,
    # said after its text; there were none between these two. Measured: the practice game, seed
    # 13, WHOLE (the 2 leads and 10 moments reached by play).
    *(
        f"step 2 of 7: finding the buttons that take control away: moment {k} of 12"
        for k in range(1, 13)
    ),
    "step 2 of 7: learning what buttons do together",
    # Updated on purpose by T-748d5: the setback finder's texts, said after "together" and before
    # the exploring plays; there were none between these. Measured: the practice game, seed 13,
    # WHOLE (one long play of 6,000 frames, which never lost control: nothing to prove).
    *FINDING_SETBACK,
    *exploring(1, 605, [*range(30, 601, 30), 605]),
    *exploring(2, 605, [*range(30, 601, 30), 605]),
    *naming(102),  # T-711; measured: the practice game, seed 13
    *checking(LIMIT_CHECKS),  # T-719
    *running_out(RUN_OUTS),  # T-719
    "step 2 of 7: measuring what gets out of a hit",
    # Updated on purpose by T-734: step 3 now practises with the network first (12 texts); its
    # scouting says what it said on main. Measured: the practice game, seed 13, WHOLE. Old:
    # "scouting further with a cheat" came straight after the hit.
    *PRACTISING,
    "step 3 of 7: scouting further with a cheat",
    *SCOUTING,
    "step 3 of 7: checking again without cheats",
    "step 4 of 7: turning every cheat off and checking",
    "step 5 of 7: playing the challenge",
    "step 6 of 7: replaying the run with the cheat on",
    "step 7 of 7: replaying the run to prove it",
]


def test_every_now_text_of_a_whole_demonstration() -> None:
    """T1 (AC 1): the whole list, in order, on a demonstration where every step is done."""
    texts: list[str] = []
    result = demonstrate(brought(PracticeAdapter(13)), settings=WHOLE, now=texts.append)
    assert result.complete, result.report()
    assert scores_hidden(texts) == scores_hidden(EVERY_NOW)
    assert all("\n" not in text for text in texts)  # each one line


class Connecting(PracticeAdapter):
    """The practice game, telling the test when it is connected."""

    def __init__(self, seed: int, heard: list[str]) -> None:
        super().__init__(seed)
        self.heard = heard

    def _do_connect(self) -> Capabilities:
        self.heard.append("work: connect")
        return super()._do_connect()


# The work each text names: the next thing that happens after it is said (step 7 only reads the
# proof its run already holds, so the next thing after it is step 7 being said).
NAMED_WORK = {
    "step 1 of 7: connecting to the emulator": "work: connect",
    # T-751b, was: "step 2 of 7: finding the way into play": "work: reach_play",
    "step 2 of 7: checking it can steer the game where it was handed over": "work: hand_over",
    "step 2 of 7: finding memory areas that show others": "work: find_views",  # T-704
    "step 2 of 7: learning what each button does": "work: learn_controls",
    # T-748d4: its text and the work it names
    "step 2 of 7: finding the buttons that take control away": "work: find_away_buttons",
    "step 2 of 7: learning what buttons do together": "work: learn_together",
    "step 2 of 7: finding what goes down at a setback": "work: find_setback",  # T-748d5
    "step 2 of 7: playing to explore, play 1 of 2": "work: explore_inputs",
    "step 2 of 7: playing to explore, play 2 of 2": "work: explore_inputs",
    "step 2 of 7: naming lives, health, position and progress": "work: map_game",
    "step 2 of 7: testing limits with cheats": "work: check_limits",
    "step 2 of 7: measuring what running out costs": "work: find_running_out_costs",
    "step 2 of 7: measuring what gets out of a hit": "work: measure_escapes",
    "step 3 of 7: scouting further with a cheat": "work: reach_further",
    "step 3 of 7: checking again without cheats": "work: recheck_further",
    "step 4 of 7: turning every cheat off and checking": "work: all_off",
    "step 5 of 7: playing the challenge": "work: attempt",
    "step 6 of 7: replaying the run with the cheat on": "work: replay_with_cheat",
    "step 7 of 7: replaying the run to prove it": "say: 7",
}


def test_each_text_is_said_just_before_its_work_and_before_its_step_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2 (AC 1): ``now`` and ``say`` in one list, with the work each text names."""
    heard: list[str] = []

    def marked(name: str, work: Callable[..., object]) -> Callable[..., object]:
        def run(*args: object, **kwargs: object) -> object:
            heard.append(f"work: {name}")
            done = work(*args, **kwargs)
            heard.append(f"done: {name}")
            return done

        return run

    for name in (
        "hand_over",  # T-751b, was: "reach_play"
        "find_views",  # T-704
        "learn_controls",
        "find_away_buttons",  # T-748d4
        "learn_together",
        "find_setback",  # T-748d5
        "explore_inputs",
        "map_game",
        "check_limits",
        "find_running_out_costs",
        "measure_escapes",
        "reach_further",
        "recheck_further",
        "attempt",
        "replay_with_cheat",
    ):
        monkeypatch.setattr(demonstration, name, marked(name, getattr(demonstration, name)))
    monkeypatch.setattr(CheatEngine, "all_off", marked("all_off", CheatEngine.all_off))
    # T-751b: the test stands in for the user and brings the game into play, then lets go of
    # the emulator, so that step 1's text is still said just before the lab connects.
    game = brought(Connecting(13, heard))
    game.disconnect()
    heard.clear()
    result = demonstrate(
        game,
        settings=WHOLE,
        now=lambda text: heard.append(f"now: {text}"),
        say=lambda text: heard.append(f"say: {text[0]}"),
    )
    assert result.complete, result.report()
    nows = [e.removeprefix("now: ") for e in heard if e.startswith("now: ")]
    assert scores_hidden(nows) == scores_hidden(EVERY_NOW)
    says = [i for i, e in enumerate(heard) if e.startswith("say: ")]
    assert [heard[i] for i in says] == [f"say: {n}" for n in range(1, 8)]
    # Every text of step N comes after step N - 1 was said and before step N is: so each
    # step's first text comes before its say.
    for number, (begin, end) in enumerate(itertools.pairwise([-1, *says]), start=1):
        within = [e for e in heard[begin + 1 : end] if e.startswith("now: ")]
        assert within, number
        assert all(e.startswith(f"now: step {number} of 7: ") for e in within), number
    # Each text is said just before the work it names: the next thing that happens.
    for i, event in enumerate(heard):
        text = event.removeprefix("now: ")
        if text in NAMED_WORK:
            assert heard[i + 1] == NAMED_WORK[text], (text, heard[i + 1])
    # The progress of an exploring play is told while it plays, never outside it.
    playing = False
    for event in heard:
        if event == "work: explore_inputs":
            playing = True
        elif event == "done: explore_inputs":
            playing = False
        elif event.startswith("now: ") and ", frame " in event:
            assert playing, event


SMALL_EXPLORING = [*exploring(1, 60, [30, 60]), *exploring(2, 60, [30, 60])]


def test_a_run_that_stops_early_says_only_the_work_it_started() -> None:
    """T3 (AC 2): the still game: step 2 is not done, and nothing after it is said."""
    texts: list[str] = []
    result = demonstrate(brought(Still()), settings=SMALL, now=texts.append)
    assert [s.outcome for s in result.steps][:2] == [StepOutcome.DONE, StepOutcome.NOT_DONE]
    # T-751b plan change 1 (A): the still game shows no sign of play where it is handed over,
    # so step 2 stops at the hand-over's check: mapping a game the lab can't see it steers is
    # gone on purpose. Was the full step 2 list:
    # "step 2 of 7: finding the way into play",
    # "step 2 of 7: finding memory areas that show others",  # T-704
    # "step 2 of 7: learning what each button does",
    # "step 2 of 7: finding the buttons that take control away",  # T-748d4
    # "step 2 of 7: finding what goes down at a setback",  # T-748d5
    # "step 2 of 7: finding what goes down at a setback: long play 1 of 1: 1,000 frames",
    # *SMALL_EXPLORING,
    # *naming(7),  # T-711; measured: the still game
    # "step 2 of 7: testing limits with cheats",
    # "step 2 of 7: measuring what running out costs",
    # "step 2 of 7: measuring what gets out of a hit",
    assert texts == [
        "step 1 of 7: connecting to the emulator",
        NOW_HAND_OVER,
    ]


def test_a_run_stopped_by_an_error_says_only_the_work_it_started() -> None:
    """T3 (AC 2): an error before the way into play is looked for: only connecting was said."""

    class Broken(Still):
        # T-751b plan change 1 (B): the lab no longer powers on; the hand-over fails instead.
        # Was: def _do_power_on(self) -> None:
        def _do_take_over(self) -> None:
            raise InvalidValueError("the reset button is stuck")

    texts: list[str] = []
    result = demonstrate(Broken(), settings=SMALL, now=texts.append)
    assert result.steps[1].outcome is StepOutcome.NOT_DONE
    assert texts == ["step 1 of 7: connecting to the emulator"]
    texts.clear()
    demonstrate(Still(frozenset(Capability) - {Capability.SAVE_STATES}), now=texts.append)
    assert texts == ["step 1 of 7: connecting to the emulator"]  # step 1 not done


def test_one_button_gets_no_together_text() -> None:
    """T4 (AC 3): the one-button game says nothing about buttons held together."""
    # T-751b plan change 1 (A): a one-button game can show no sign of play where it is handed
    # over (a sign is a byte one held button raises and another lowers), so the demonstration
    # stops at the hand-over's check before the buttons are learned. The part of step 2 that
    # decides about buttons held together is asked directly, on the one-button game connected
    # and handed over, as the demonstration asks it. Was:
    # demonstrate(brought(Still()), settings=SMALL, now=texts.append)
    # assert "step 2 of 7: learning what each button does" in texts
    texts: list[str] = []
    game = Still()
    game.connect()
    game.take_over()
    run = demonstration._Run(
        game,
        SMALL,
        say=lambda _: None,
        look=lambda _: None,
        decide=lambda _: None,
        now=texts.append,
    )
    run.notebook = Notebook(game.game_id())
    line = demonstration._learn_together(run)
    assert line == "buttons held together: the pad has fewer than two buttons, so there is none"
    assert texts == []
    assert len(run.notebook) == 0  # nothing learned, nothing recorded
    # Through the whole demonstration: nothing about buttons held together either.
    demonstrate(brought(Still()), settings=SMALL, now=texts.append)
    assert not [t for t in texts if "together" in t]


@pytest.mark.parametrize("now", [3, "loudly", True])
def test_now_that_isnt_callable_is_refused(now: object) -> None:
    """T6 (AC 5)."""
    game = Still()
    with pytest.raises(InvalidValueError) as refused:
        demonstrate(game, now=now)  # type: ignore[arg-type]
    assert str(refused.value) == "now must be a function that takes a line of text"
    assert not game.is_connected  # refused before anything was done


class Counted(PracticeAdapter):
    """The practice game, counting every request made of it and every frame played."""

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.requests: Counter[str] = Counter()
        self.played = 0

    def _count(self, name: str) -> None:
        self.requests[name] += 1

    def _do_connect(self) -> Capabilities:
        self._count("connect")
        return super()._do_connect()

    def _do_game_id(self) -> GameId:
        self._count("game_id")
        return super()._do_game_id()

    def _do_current_frame(self) -> Frame:
        self._count("current_frame")
        return super()._do_current_frame()

    def _do_advance_frames(self, count: int) -> None:
        self._count("advance_frames")
        self.played += count
        super()._do_advance_frames(count)

    def _do_set_speed(self, percent: int) -> None:
        self._count("set_speed")
        super()._do_set_speed(percent)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self._count("read_memory")
        return super()._do_read_memory(region, address, length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self._count("write_memory")
        super()._do_write_memory(region, address, data)

    def _do_screen(self) -> ScreenImage:
        self._count("screen")
        return super()._do_screen()

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self._count("set_buttons")
        super()._do_set_buttons(pressed)

    def _do_save_state(self) -> StateHandle:
        self._count("save_state")
        return super()._do_save_state()

    def _do_load_state(self, handle: StateHandle) -> None:
        self._count("load_state")
        super()._do_load_state(handle)

    def _do_release_state(self, handle: StateHandle) -> None:
        self._count("release_state")
        super()._do_release_state(handle)

    def _do_power_on(self) -> None:
        self._count("power_on")
        super()._do_power_on()


def test_t8_naming_says_each_stage_of_the_mapping_while_it_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-711 T8 (AC 8): the ``now`` texts of step 2's naming carry the mapping's stage, each
    said while map_game is at work, in the order map_game tells them."""
    heard: list[str] = []
    real = map_game

    def marked(*args: object, **kwargs: object) -> object:
        heard.append("work: map_game")
        done = real(*args, **kwargs)  # type: ignore[arg-type]
        heard.append("done: map_game")
        return done

    monkeypatch.setattr(demonstration, "map_game", marked)
    result = demonstrate(
        brought(PracticeAdapter(13)),  # T-751b: the test stands in for the user
        settings=WHOLE,
        now=lambda text: heard.append(f"now: {text}"),
    )
    assert result.complete, result.report()
    begin, end = heard.index("work: map_game"), heard.index("done: map_game")
    assert heard[begin - 1] == f"now: {NOW_NAMING}"
    assert [e.removeprefix("now: ") for e in heard[begin + 1 : end]] == naming(102)[1:]
    assert all(e.startswith(f"now: {NOW_NAMING}: ") for e in heard[begin + 1 : end])
    assert not [e for e in heard[end:] if e.startswith(f"now: {NOW_NAMING}")]
    assert demonstration.now_naming("looking for events") == (
        "step 2 of 7: naming lives, health, position and progress: looking for events"
    )


def test_saying_what_it_is_doing_costs_nothing() -> None:
    """T10 (AC 8): the same requests and frames with and without ``now``."""
    quiet, told = Counted(13), Counted(13)
    bring_to_play(quiet)  # T-751b: the test stands in for the user
    plain = demonstrate(quiet, settings=WHOLE)
    texts: list[str] = []
    bring_to_play(told)  # T-751b: the test stands in for the user
    said = demonstrate(told, settings=WHOLE, now=texts.append)
    assert scores_hidden(texts) == scores_hidden(EVERY_NOW)
    assert said.complete
    assert [s.outcome for s in said.steps] == [s.outcome for s in plain.steps]
    assert told.requests == quiet.requests
    assert sum(told.requests.values()) > 0
    assert told.played == quiet.played > 0


# --- T-706: the log says where the buttons' changes lie at the start of play ------------------

BY_REGION = "What the buttons changed at the start of play, by memory area: "


def pairs(listed: object) -> list[tuple[str, int]]:
    """(area, address) pairs as a finding's evidence keeps them."""
    assert isinstance(listed, (list, tuple))
    return [(str(region), int(address)) for region, address in listed]


def line_from_findings(game: PracticeAdapter, book: Notebook) -> str:
    """The T-706 line, worked out here from the control findings' own evidence, not by the lab:
    buttons in the order the lab tries them (as the pad lists them), each tapped then held."""
    presses = [p.value for p in Press]
    order = [b.name for b in game.capabilities.buttons]
    controls = sorted(
        (
            e
            for f in book
            if f.subject.startswith("button ")
            for e in f.evidence
            if {"button", "press", "touched", "set_aside"} <= e.details.keys()
        ),
        key=lambda e: (
            order.index(str(e.details["button"])),
            presses.index(str(e.details["press"])),
        ),
    )
    assert len(controls) == len(order) * len(presses)  # each button tapped and held, no more
    touched: dict[str, set[tuple[str, int]]] = {}
    areas: list[str] = []
    for e in controls:
        if e.supports:  # repeatable
            seen = pairs(e.details["touched"])
            touched.setdefault(str(e.details["button"]), set()).update(seen)
            areas.extend(dict.fromkeys(r for r, _ in seen if r not in areas))
    shared = set.intersection(*touched.values()) if len(touched) >= 2 else set()
    aside = [r for r, _ in pairs(controls[0].details["set_aside"])]
    parts = [
        f"{area}: {sum(r == area for r, _ in shared)} shared by every button, "
        f"{aside.count(area)} set aside, own: "
        + ", ".join(
            f"{button} {sum(r == area for r, _ in addresses - shared)}"
            for button, addresses in touched.items()
        )
        for area in areas
    ]
    return BY_REGION + ("; ".join(parts) or "nothing")


@pytest.mark.parametrize("seed", [13, 99])
def test_t4_step_2_logs_where_the_buttons_changes_lie(
    seed: int, caplog: pytest.LogCaptureFixture
) -> None:
    """T4 (AC 4): exactly one such line, in step 2, equal to the line built from the findings."""
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    game = PracticeAdapter(seed)
    said: list[str] = []
    books: list[Notebook] = []
    logged_by_step: list[list[str]] = []

    def lines() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.getMessage().startswith(BY_REGION)]

    def look(book: Notebook) -> None:
        books.append(book)
        logged_by_step.append(lines())
        if len(said) == 2:
            raise EnoughError

    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstrate(game, settings=SMALL, say=said.append, look=look)
    assert said[1].startswith("2. ")
    assert logged_by_step[0] == []  # not in step 1
    (line,) = logged_by_step[1]  # exactly one, in step 2
    (record,) = [r for r in caplog.records if r.getMessage() == line]
    assert record.levelno == logging.INFO
    assert record.name == "ai_goblin_gamer.player.demonstration"
    expected = line_from_findings(game, books[-1])
    assert line == expected
    assert not line.endswith(": nothing")  # the practice game's buttons do change memory
    assert " shared by every button, " in line


def test_t4_no_area_touched_says_nothing() -> None:
    """T4 (AC 4): the line's form when no button's repeatable effect touched any memory."""
    assert demonstration.by_region_line(()) == f"{BY_REGION}nothing"


def test_t4_the_lines_form_area_by_area() -> None:
    """T4 (AC 4): one area after another, separated by "; ", in the plan's form."""
    start = Frame(100)

    def made(button: str, touched: tuple[tuple[str, int], ...]) -> ControlEffect:
        return ControlEffect(
            Button(button),
            Press.TAP,
            start,
            "s",
            20,
            2,
            True,
            (),
            touched,
            0.0,
            0,
            (("WRAM", 9),),
        )

    effects = (
        made("P1 A", (("WRAM", 0),)),
        made("P1 Left", (("OAM", 3), ("WRAM", 0), ("WRAM", 1))),
    )
    assert demonstration.by_region_line(effects) == (
        f"{BY_REGION}WRAM: 1 shared by every button, 1 set aside, own: P1 A 0, P1 Left 1; "
        "OAM: 0 shared by every button, 0 set aside, own: P1 A 0, P1 Left 1"
    )


# Measured on main at b023869, before T-706 changed anything: a whole demonstration of the
# practice game (seed 13) with SMALL settings, which stops after step 3 with step 2 done. The
# step texts and the findings (subject, a tab, claim; in the notebook's order) are kept as
# SHA-256 digests of their lines joined with newlines; frames and requests as counted.
#
# Updated on purpose by T-729 (Parts D and F, the planner's plan of 6 December), measured on its
# branch: step 3 says "can't judge how far it got: no progress value is named" instead of
# "nothing further than before" and plays nothing beyond the cheat's test (Part F), and the lives
# value found by running out says "(values seen 3)" instead of "(values seen 0, 1, 2, 3)", its
# values coming only from the plays without the cheat (Part D). Nothing else changes. Main's
# values were: steps cf3b0d70ca6f00aaf2ae682b594c57cb0b6ff6943bdb053c27c9e8b6654ed164, findings
# 886ed3ac444d522b7977d37d92a5816c4e258ed337f71cbed3aae5ec7b2c0d38 (53), played 17746, requests
# advance_frames 17746, current_frame 54377, game_id 764, load_state 846, read_memory 16969,
# release_state 146, save_state 151, screen 444, set_buttons 17788, write_memory 3851 (connect
# and power_on 1, unchanged). The same frames and requests hold for seed 99 (MAIN_ON).
#
# Updated on purpose by T-731 (AC 5), measured on its branch and diffed against main at 2836d3b:
# with no progress value named, step 3 now plays its 60 frames with infinite lives and looks for
# one; it finds none, so its line says "no level end seen, even with infinite lives" instead of
# "can't judge how far it got: no progress value is named". Nothing else said or recorded
# changes (the findings' digest and count are T-729's). T-729's values were: steps
# 3328586061036d678b8c4bd7157ed5ad22338a36dd41e66bd19567e215347751, played 16234, requests
# advance_frames 16234, current_frame 49652, game_id 578, load_state 659, read_memory 15271,
# release_state 86, save_state 91, screen 428, set_buttons 16274, write_memory 3790; the frames
# and requests are again those from before T-729, as step 3 plays as long as it did then. The
# same frames and requests hold for seed 99 (MAIN_ON).
MAIN_STEPS = "044a40cba52c94fd437b5750b2c420e3f2b1c35498bf011149047b4bd7fdee6a"  # T-731
MAIN_FINDINGS = "9f0b43745caf38157a0b8b80291842693ec7b681d3cee2920e5d8dd3da526aef"  # T-729
MAIN_FINDING_COUNT = 53
MAIN_PLAYED = 17746  # T-731
MAIN_REQUESTS = {  # T-731
    "advance_frames": 17746,
    "connect": 1,
    "current_frame": 54377,
    "game_id": 764,
    "load_state": 846,
    "power_on": 1,
    "read_memory": 16969,
    "release_state": 146,
    "save_state": 151,
    "screen": 444,
    "set_buttons": 17788,
    "write_memory": 3851,
}


def digest(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


# T-704 adds to every demonstration what finding the memory areas that show others costs: on
# a game where none does, one save, eight reads of its one area at eight moments, seven
# stretches of ten frames each with a button held, the buttons let go, one load and one release.
VIEWS_REQUESTS = {
    "advance_frames": 7,
    "current_frame": 7,  # one after each advance
    "load_state": 1,
    "read_memory": 8,
    "release_state": 1,
    "save_state": 1,
    "set_buttons": 8,
}
VIEWS_PLAYED = 70
NO_VIEWS_LINE = "   no memory area shows another's bytes"

# T-731 Part B adds to every demonstration what finding the buttons that stop the game costs, on
# a game with four buttons (the practice game and the scripted side-scroller, where none does):
# one save; for doing nothing and each button, two trials of 60 frames (20 held, 40 not), each
# loading the moment and reading its one area at the start and after every frame; one load and
# one release at the end. Measured on T-731's branch against the same demonstration with the
# search taken out (its line put in by hand), in the same run: everything else said, recorded,
# played and asked for was the same.
STOPS_REQUESTS = {
    "advance_frames": 600,
    "current_frame": 1810,
    "game_id": 10,
    "load_state": 11,
    "read_memory": 610,
    "release_state": 1,
    "save_state": 1,
    "set_buttons": 600,
}
STOPS_PLAYED = 600
NO_STOPS_LINE = "   buttons that stop the game: no button stops the game"

# T-748d4 adds to every demonstration what finding the buttons that take control away costs, on
# a game with four buttons and a sign of play of two (the practice game and the scripted
# side-scroller, where none does): one save; the first control (three holds of 20 frames); at
# each of the two leads, nothing for the lead and the tap then control; at each lead each button
# tapped then control (each control one save, two loads, one release and 60 frames, each read
# after); one load and one release at the end. Measured on T-748d4's branch against the same
# demonstration with the test taken out (its line put in by hand), in the same run, on the
# practice game with seeds 13 and 99 (SMALL), 13 (WHOLE) and the side-scroller (frames): the
# same on all four, and everything else said, recorded, played and asked for was the same.
AWAY_REQUESTS = {
    "advance_frames": 678,
    "current_frame": 678,
    "load_state": 44,
    "read_memory": 660,
    "release_state": 12,
    "save_state": 12,
    "set_buttons": 71,
}
AWAY_PLAYED = 2040
AWAY_LINE = "   buttons that take control away: no button takes control away"
# Updated on purpose by T-748d4: were VIEWS_PLAYED + STOPS_PLAYED and the two requests alone
ADDED_PLAYED = VIEWS_PLAYED + STOPS_PLAYED + AWAY_PLAYED  # T-704's, T-731's and T-748d4's
ADDED_REQUESTS = Counter(VIEWS_REQUESTS) + Counter(STOPS_REQUESTS) + Counter(AWAY_REQUESTS)

# T-748d5 adds to every demonstration what the setback finder costs: its long play (a check every
# 100 frames, each a control and a read of every watched area; a save at each check in control),
# with the moment saved before and loaded and let go after. Measured on T-748d5's branch against
# the same demonstration with the finder taken out (its line and finding put in by hand), in the
# same run: everything else said, recorded, played and asked for was the same. With SMALL (one long
# play of 1,000 frames) the same on the practice game, seeds 13 and 99, and the side-scroller
# (frames); with WHOLE (6,000 frames) on the practice game, seed 13. No play lost control, so
# nothing was proved and the line says so.
SETBACK_SMALL_PLAYED = 1660
SETBACK_SMALL_REQUESTS = {
    "advance_frames": 790,
    "current_frame": 790,
    "load_state": 35,
    "read_memory": 670,
    "release_state": 22,
    "save_state": 22,
    "set_buttons": 187,
}
SETBACK_WHOLE_PLAYED = 9660
SETBACK_WHOLE_REQUESTS = {
    "advance_frames": 4440,
    "current_frame": 4440,
    "load_state": 185,
    "read_memory": 3720,
    "release_state": 122,
    "save_state": 122,
    "set_buttons": 1087,
}
SETBACK_LINE = "   what goes down at a setback: "
SETBACK_SMALL_LINE = (
    f"{SETBACK_LINE}not found: the lab never lost control in 1,000 frames of play "
    "[unknown, 1 piece of evidence]"
)
SETBACK_WHOLE_LINE = SETBACK_SMALL_LINE.replace("1,000", "6,000")

# T-751b (plan change 1, C): the lab starts where the user hands the game over. The test stands
# in for the user (``bring_to_play``: power-on and main's search for the way into play, as main's
# demonstration made them), then the lab checks for a sign of play there (``hand_over``) and
# makes no search of its own. Measured on T-751b's branch against main (b13b814) in the same
# Python 3.13 run, on the practice game (seeds 13 and 99 with SMALL, 13 with WHOLE) and the
# scripted side-scroller (SMALL, frames only): what changes is step 2's first line, the play
# start's claim before its sign (the sign itself is the same), four more save states before step
# 5 (WHOLE: the run is replayed from "practice-X-21", was "practice-X-17"), and the frames and
# requests of the hand-over's check below, the same in all four. Every outcome, every other line
# and every other finding is main's: ``without_views`` reads the three changed things as main's
# (``T751B_ON_MAIN``) and checks them, so main's digests stand.
T751B_PLAYED = 400
T751B_REQUESTS = {
    "advance_frames": 400,
    "current_frame": 782,
    "game_id": 18,
    "load_state": 24,
    "read_memory": 420,
    "release_state": 4,
    "save_state": 4,
    "screen": 36,
    "set_buttons": 403,
}
T751B_STATES = 4

# T-752a (plan change 1): the button test goes on at moments reached by play (2 leads and 10
# play moments, each button tapped at each, control waited for when away). Measured on T-752a's
# branch against main (a2ddb00) with each checkout's own helpers, on the practice game (seeds 13
# and 99 with SMALL, 13 with WHOLE) and the scripted side-scroller (SMALL, frames only;
# runs/T-752a/build/measure/): the frames and requests below, the same in all of them; every
# step text (as T8 reads it), every finding (as ``without_views`` gives it) and every other
# ``now`` text is main's.
T752A_PLAYED = 10220
T752A_REQUESTS = {
    "advance_frames": 5138,
    "current_frame": 5138,
    "load_state": 318,
    "read_memory": 4920,
    "release_state": 94,
    "save_state": 94,
    "set_buttons": 568,
}
# T-753b: with SMALL, the practice game names no progress value in step 2 and its lives cheat
# works, so step 3 plays on in one unbroken play of SMALL's `level_frames` (64 frames: 8 moves,
# each followed by a look at the screen and RAM) in place of the network's scouting (60 frames,
# recorded, with the progress search). Measured on T-753b's branch, against the sums before it,
# on the practice game with seeds 13 and 99 (the same on both): the frames and requests below;
# every step text (as T8 reads it, ``before_t753b``), every finding but the scouting's practice
# finding (no longer made, ``T734_SMALL``) and every other ``now`` text is as before.
T753B_SMALL_PLAYED = -56
T753B_SMALL_REQUESTS = {
    "advance_frames": -56,
    "current_frame": -58,
    "game_id": -3,
    "load_state": -4,
    "read_memory": -131,
    "release_state": -2,
    "save_state": -2,
    "screen": -8,
    "set_buttons": -11,
    "write_memory": 4,
}
T751B_WAY_LINE = "   started where the user handed the game over (frame 100)"
T751B_CLAIM = "handed over by the user at frame 100"
T751B_ON_MAIN = {  # the pad's buttons that steer -> main's step 2 line and play start claim
    "Left, Right": (
        "   started from power-on and pressed 2 button(s) to reach play (frame 100)",
        "Start tapped, then Right held: afterwards 2 buttons steer the game (Left, Right), where "
        "0 did before",
    ),
    "Jump, Left, Right": (
        "   started from power-on and pressed 2 button(s) to reach play (frame 100)",
        "Start tapped, then Right held: afterwards 3 buttons steer the game (Jump, Left, Right), "
        "where 0 did before",
    ),
}


def as_on_main(text: str, *, whole: bool) -> str:
    """A step text as T8 compares it with main's: with SMALL the save states' ids only; with
    WHOLE read as before T-736 Part F and T-751b too."""
    # T-751e (plan change 1): before_t751e added; was
    # return before_part_f(before_t751b_states(text)) if whole else same_ids(text)
    return before_part_f(before_t751b_states(before_t751e(text))) if whole else same_ids(text)


def before_t751e(text: str) -> str:
    """T-751e (plan change 1, the planner's word of 11 December): a step text with the replay's
    reason read as on main. T-751e words a run from the user's starting point "your starting
    point (save state X)" where main said "save state X"; measured on the seed-13 whole
    demonstration on main c27bffd and on T-751e's branch, that is the only difference in its
    report (steps 5 and 7)."""
    return re.sub(r"from your starting point \(save state ([^)\s]+)\)", r"from save state \1", text)


def before_t751b_states(text: str) -> str:
    """T-751b: a step text with its save states' numbers read as on main (four fewer)."""
    return re.sub(
        r"practice-X-(\d+)", lambda m: f"practice-X-{int(m[1]) - T751B_STATES}", same_ids(text)
    )


# Updated on purpose by T-734: step 3 changes what it plays and asks for, and nothing else does.
# Measured on its branch and on main (b4a472e) in the same Python 3.13 run, step by step (the
# frames and requests between one step's first ``now`` text and the next's): steps 1 and 2 are
# the same, and with SMALL (the practice game, seeds 99 and 13) step 3 played 1,752 frames on
# main (the explorer's 60 with infinite lives, and the futures it imagined) and plays 500 here
# (200 of practice, 60 with infinite lives, and the cheat's test). So the frames are main's
# 17,746 + 670 - 1,252, and the requests main's with the changes below.
T734_PLAYED = 500 - 1752
T734_REQUESTS = {
    "advance_frames": 350 - 1752,
    "current_frame": 1174 - 5575,
    "game_id": 9 - 191,
    "load_state": 10 - 192,
    "read_memory": 374 - 1942,
    "release_state": 3 - 61,
    "save_state": 3 - 61,
    "screen": 17 - 16,
    "set_buttons": 356 - 1755,
    "write_memory": 197 - 183,
}


def with_t734(requests: Mapping[str, int]) -> dict[str, int]:
    """``requests`` with T-734's changes to step 3 (SMALL) made."""
    names = set(requests) | set(T734_REQUESTS)
    return {k: requests.get(k, 0) + T734_REQUESTS.get(k, 0) for k in sorted(names)}


# T-724: the "how play starts" claim says where a held button raises a value another lowers.
PLAY_SIGN = re.compile(r"; there a held button raises a value another lowers \([^()]*\)$")


def before_t724(finding: Finding) -> str:
    """A finding's claim as it was before T-724: the play start's without the sign of play."""
    if finding.subject != PLAY_START:
        return finding.claim
    return PLAY_SIGN.sub("", finding.claim)


def without_views(
    demo: Demonstration, steering: str = "Left, Right"
) -> tuple[list[str], list[str]]:
    """The step texts without T-704's line in step 2, and the findings (subject, a tab, claim)
    without T-704's finding: what the demonstration said and recorded before T-704.

    Updated on purpose by T-724: the play start's claim is taken without the sign of play it
    now adds (``before_t724``), so the findings are compared with main's digests; the tests
    that compare them check the sign itself (``t724_sign``).

    Updated on purpose by T-731 (Part B) in the same way: step 2's line on the buttons that
    stop the game (checked to say none does) and its finding are left out too.

    Updated on purpose by T-734 in the same way: step 2's game score line, step 3's practice
    line and the three findings T-734 adds (the game score and the two practices) are left out,
    and step 3's "no level end seen in N frames, even with infinite lives" is read as main's
    "no level end seen, even with infinite lives"; ``t734_lines`` gives what was left out, and
    the tests that compare with main's digests check it.

    Updated on purpose by T-736 in the same way: step 3's line on the lives values tried for the
    infinite-lives cheat and the lives test findings it adds are left out; ``t736_lines`` gives
    them, and the tests that compare with main's digests check them.

    Updated on purpose by T-743 in the same way: the finding of what the lives test's play
    without the cheat spent (``SPENT``) is left out; ``t743_lines`` gives it, and the tests
    that compare with main's digests check it.

    Updated on purpose by T-748d4 in the same way: step 2's line on the buttons that take
    control away (checked to say none does) and its finding are left out too. The lines kept
    were ``lines[:2] + lines[3:4] + lines[5:]``.

    Updated on purpose by T-748d5 in the same way: step 2's line on what goes down at a setback
    (after the buttons that take control away) and its finding are left out too; ``t748d5_line``
    gives the line. The lines kept were ``lines[:2] + lines[3:4] + lines[6:]``.

    Updated on purpose by T-751b (plan change 1, C): step 2's first line and the play start's
    claim (before its sign) are checked to be the hand-over's and read as main's for the game
    whose steering buttons are ``steering`` (``T751B_ON_MAIN``)."""
    assert demo.notebook is not None
    main_line, main_claim = T751B_ON_MAIN[steering]
    texts = [s.text() for s in demo.steps]
    lines = texts[1].split("\n")
    assert lines[1] == T751B_WAY_LINE  # T-751b
    lines[1] = main_line
    assert lines[2] == NO_VIEWS_LINE  # after the way-in line
    assert lines[4] == NO_STOPS_LINE  # after the buttons held together
    assert lines[5] == AWAY_LINE  # T-748d4: after the stop buttons
    assert lines[6].startswith(SETBACK_LINE)  # T-748d5: after the buttons that take control away
    texts[1] = "\n".join(
        line for line in lines[:2] + lines[3:4] + lines[7:] if not line.startswith(SCORE_LINE)
    )
    texts[2] = "\n".join(
        NO_END_IN.sub(NO_END_ON_MAIN, line)
        for line in before_t753b(texts[2]).split("\n")  # T-753b: its line read as before
        if not line.startswith((PRACTISED_LINE, LIVES_LINE))  # T-736: and the lives line
    )
    left_out = (  # T-743; T-748d4: + AWAY_BUTTONS; T-748d5: + SETBACK
        VIEWS,
        STOP_BUTTONS,
        AWAY_BUTTONS,
        SETBACK,
        GAME_SCORE,
        PRACTICE,
        PRACTICE_WITH_CHEATS,
        SPENT,
    )
    start = demo.notebook.get(PLAY_START)  # T-751b: the hand-over's claim, read as main's
    assert start is not None
    assert before_t724(start) == T751B_CLAIM
    findings = [
        f"{f.subject}\t{main_claim if f.subject == PLAY_START else before_t724(f)}"
        for f in demo.notebook
        if f.subject not in left_out and not f.subject.startswith(LIVES_TEST)  # T-736
    ]
    return texts, findings


def t748d5_line(demo: Demonstration) -> str:
    """T-748d5: step 2's line on what goes down at a setback, as ``without_views`` leaves it out."""
    return demo.steps[1].text().split("\n")[6]


RIGHT_UP_LEFT_DOWN = "; there a held button raises a value another lowers (Right up, Left down)"

# T-734: what it adds to the step texts, left out by ``without_views`` and checked by itself.
SCORE_LINE = "   game score: "
PRACTISED_LINE = "   practised "
NO_END_IN = re.compile(r"^   no level end seen in \d+ frames, even with infinite lives$")
NO_END_ON_MAIN = "   no level end seen, even with infinite lives"
# T-753b: with no progress value named and a cheat that works, step 3 plays on in one unbroken
# play with the cheat on and says its own line last, in place of the scouting's line second.
T753B_NO_END = re.compile(
    r"^   no level end seen in [\d,]+ frames of one unbroken play, even with the cheat on$"
)


def before_t753b(text: str) -> str:
    """Step 3's text as before T-753b where the unbroken play found no level end: its line
    (last) taken out, and the scouting's line before (the network's, at most ``reach_most``
    frames: ``SMALL``'s 60) put back second; other texts as they are. ``t753b_line`` gives the
    line taken out, and the tests that use this check it."""
    lines = text.split("\n")
    if not T753B_NO_END.match(lines[-1]):
        return text
    return "\n".join(
        [*lines[:2], "   no level end seen in 60 frames, even with infinite lives", *lines[2:-1]]
    )


def t753b_line(demo: Demonstration) -> str | None:
    """T-753b's line in step 3 where its unbroken play found no level end (None otherwise)."""
    last = demo.steps[2].text().split("\n")[-1]
    return last if T753B_NO_END.match(last) else None


T753B_SMALL = "   no level end seen in 64 frames of one unbroken play, even with the cheat on"
# Tests that train pin outcomes, never exact scores (T-734's plan): a practice text's scores are
# compared as their form only.
SCORE = re.compile(r"-?\d+\.\d\d")


def scores_hidden(texts: Iterable[str]) -> list[str]:
    """The texts with every score of a practice text written as "S" (T-734)."""
    return [SCORE.sub("S", t) if "attempt score" in t else t for t in texts]


def t734_lines(demo: Demonstration) -> tuple[str, str | None, str, list[str]]:
    """What T-734 adds (``without_views`` leaves it out): step 2's game score line, step 3's
    practice line (scores hidden; None where step 3 was skipped) and the line after it, and the
    subjects of its findings."""
    assert demo.notebook is not None
    (score,) = [x for x in demo.steps[1].text().split("\n") if x.startswith(SCORE_LINE)]
    step_3 = before_t753b(demo.steps[2].text()).split("\n")  # T-753b: read as before it
    practised = [x for x in step_3 if x.startswith(PRACTISED_LINE)]
    if demo.steps[2].outcome is StepOutcome.SKIPPED:
        assert practised == []
        return score, None, step_3[1], [s for s in T734_ALL if demo.notebook.get(s)]
    assert practised == step_3[1:2]  # once, the first line of the step
    found = [s for s in T734_ALL if demo.notebook.get(s)]
    return score, scores_hidden(practised)[0], step_3[2], found


def practised(count: int) -> str:
    """Step 3's practice line with its scores hidden (T-743: it says the game part, then the
    attempt score; the old words were "   practised N attempts: attempt score from S to S")."""
    return (
        f"   practised {count} attempt{'s' * (count != 1)}: the network's game part went from S "
        f"to S on average (first and last 10 of {count} attempts), best S; with the bonus for "
        "new places, which shrinks as fewer places are new, its attempt score went from S to S"
    )


T734_ALL = [GAME_SCORE, PRACTICE, PRACTICE_WITH_CHEATS]
T734_NONE_FOUND = "   game score: not found yet: none did [unknown, 1 piece of evidence]"
T734_SMALL = (  # the practice game, seeds 99 and 13, with SMALL
    T734_NONE_FOUND,
    practised(1),  # T-743: the new words
    "   no level end seen in 60 frames, even with infinite lives",
    # T-753b: the network does not play with the cheat, so no PRACTICE_WITH_CHEATS (was T734_ALL)
    [GAME_SCORE, PRACTICE],
)
T734_ADDED = {
    "practice game, seed 99": T734_SMALL,
    "practice game, seed 13, every step": (
        "   game score: RAM 0x01D5: never went down, and went up 12 times with no scene change: "
        "it looks like the game's own score [high, 12 pieces of evidence]",
        practised(8),  # T-743: the new words
        "   reached a part of the game not reached before",
        [GAME_SCORE, PRACTICE],  # scouting as on main (a progress value is named): no practice
    ),
    "scripted side-scroller": (  # step 2 not done: step 3 skipped, as on main
        T734_NONE_FOUND,
        None,
        "   step 2 wasn't done",
        [GAME_SCORE],
    ),
}


# T-736: what it adds to the step texts and findings, left out by ``without_views`` and checked
# by itself. Measured on its branch and diffed against main at a87f2a2 line by line, finding by
# finding, in the same run: step 3 says one line more (the lives values tried, here the first
# value named lives, which keeps the game going) and records one finding more (its lives test);
# nothing else said or recorded changes, so the digests and counts are main's.
LIVES_LINE = "   lives values tried for the infinite-lives cheat: "


def t736_lines(demo: Demonstration) -> tuple[str | None, list[str]]:
    """What T-736 adds (``without_views`` leaves it out): step 3's line on the lives values
    tried (None where there is none) and its lives test findings (subject, a tab, claim)."""
    assert demo.notebook is not None
    lines = [x for x in demo.steps[2].text().split("\n") if x.startswith(LIVES_LINE)]
    assert len(lines) <= 1, lines
    tests = [f"{f.subject}\t{f.claim}" for f in demo.notebook if f.subject.startswith(LIVES_TEST)]
    return (lines[0] if lines else None), tests


def t736_kept(lives: str, health: str, ended: int) -> tuple[str, list[str]]:
    """``t736_lines`` where the first lives value tried keeps the game going (T-736)."""
    return f"{LIVES_LINE}{lives} (kept the game going)", [
        f"{LIVES_TEST}{lives}\tholding {lives} at 3 kept the game going: with {health} (health) "
        f"at 0, without it the game ended at frame {ended}, and with it the game was in play at "
        "all 6 checks over 1800 frames"
    ]


T736_SMALL_13 = t736_kept("RAM 0x0068", "RAM 0x008E", 400)  # seed 13, SMALL (T5)
T736_ADDED = {
    "practice game, seed 99": t736_kept("RAM 0x00A6", "RAM 0x00D0", 400),
    "practice game, seed 13, every step": t736_kept("RAM 0x0068", "RAM 0x0193", 700),
    "scripted side-scroller": (None, []),  # step 3 skipped, as on main
}

# Updated on purpose by T-736: step 3 plays the lives test (the lab's own inputs without and with
# the cheat, checking every 300 frames whether the game is still in play) and practice checks the
# game is in play, and the recorder takes each frame from the emulator's answer to advancing
# (T-736 step 5, for speed) instead of asking for it again, so ``current_frame`` falls in every
# step that records. In step 3's play with the network the cheat stays on between actions and
# an action's buttons are set once (T-736 step 5, the planner's word of 7 December), so it asks
# for set_buttons, current_frame and write_memory less there. Measured on its branch and on main
# (a87f2a2) in the same Python 3.13 run, step by step: with SMALL (the practice game, seeds 99
# and 13) step 2 asks for current_frame 14,772 times fewer and plays the same (Part F's replays
# apart: PART_F_REQUESTS), and step 3 plays 2,640 frames instead of 500 and asks as below
# (current_frame 5,322 more); steps 1 and 4 to 7 are the same.
T736_PLAYED = 2640 - 500
T736_REQUESTS = {
    "advance_frames": 2140,
    "current_frame": 5322 - 14772,
    "game_id": -3,
    "load_state": 12,
    "read_memory": 36,
    "release_state": 8,
    "save_state": 8,
    "set_buttons": 1838,
    "write_memory": 3777,
}


# Updated on purpose by T-736 (Part F, the planner's word of 7 December): the moment step 2's
# way in ends at shows T-724's sign, so its byte is replayed frame by frame under each of its two
# buttons for 20 frames (``starting.moving``), the game put back after each: step 2 plays 40
# frames more and asks for what they take, on the practice game (SMALL and WHOLE) and the
# scripted side-scroller alike. Measured on its branch against the same demonstrations without
# Part F in the same run: everything said and recorded is the same, but that with WHOLE the save
# state made for the replays moves the counter in step 5's and step 7's save-state ids on by one
# (see MAIN_ON).
PART_F_PLAYED = 2 * 20
PART_F_REQUESTS = {
    "advance_frames": 40,
    "current_frame": 40,
    "load_state": 2,
    "read_memory": 42,
    "release_state": 1,
    "save_state": 1,
    "set_buttons": 42,
}


# Updated on purpose by T-736 (AC 6 as the fourth plan change has it, the planner's word of 7
# December): the adapter keeps the frame the last advance gave until something can move the game
# on (``EmulatorAdapter.known_frame``), and a write logged and a hold's start use it instead of
# asking again. Measured on its branch with SMALL (the practice game, seed 99), before and after
# that change: everything said, recorded and played is the same, and current_frame is asked
# 34,801 times instead of 42,383.
T736_FRAME_KEPT = {"current_frame": 34801 - 42383}


def with_t736(requests: Mapping[str, int]) -> dict[str, int]:
    """``requests`` with T-736's changes (SMALL) made, Part F's replays and the frame kept
    (``T736_FRAME_KEPT``) included."""
    changes = Counter(PART_F_REQUESTS)
    changes.update(T736_REQUESTS)  # update keeps the negative changes too
    changes.update(T736_FRAME_KEPT)
    names = set(requests) | set(changes)
    return {k: requests.get(k, 0) + changes.get(k, 0) for k in sorted(names)}


# Updated on purpose by T-741 (Part B1): the running-out search plays its plays without a cheat
# once, before its first hold, not again for every hold whose cheat works (each a load of the
# start, the play and a read after every frame), and reads its areas at each hold's start to see
# that it is the same moment. Measured on its branch and on T-739's (c2b878a) in the same Python
# 3.13 run: everything said and recorded is the same (the same steps' and findings' digests, the
# same save states made); step 2 plays fewer frames and asks for less: with SMALL (the practice
# game, seeds 13 and 99) 1,560 frames fewer (13 holds' two plays of 60), with WHOLE (seed 13)
# 14,400 fewer, and on the scripted side-scroller (SMALL) 120 fewer.
T741_SMALL_PLAYED = -1560
T741_SMALL_REQUESTS = {
    "advance_frames": -1560,
    "current_frame": -3131,
    "game_id": -26,
    "load_state": -26,
    "read_memory": -1571,
    "set_buttons": -1560,
}
T741_WHOLE_PLAYED = -14400
T741_WHOLE_REQUESTS = {
    "advance_frames": -14400,
    "current_frame": -28822,
    "game_id": -48,
    "load_state": -48,
    "read_memory": -14422,
    "set_buttons": -14400,
}
T741_SCROLLER_PLAYED = -120


# Updated on purpose by T-748b2: ``control`` holds nothing for its frames before the buttons'
# holds (one more hold, put back, of 20 frames: 20 frames, 20 reads and 20 frame numbers, a
# set of the buttons and a load), and practice asks ``control`` once at its first start, with
# the sign, to work out the least alive (a whole call: a save state, three holds, three loads,
# four sets of the buttons, a let-go). Measured on its branch and on main at b61a109 in the
# same Python 3.13 run: everything said and recorded is the same (the steps' and findings'
# digests); with SMALL (seeds 13 and 99) the two practices' first looks and no check, 120
# frames more; with WHOLE (seed 13) one first look and 64 checks, 60 + 64 x 20 = 1,340 more.
T748B2_SMALL_PLAYED = 120
T748B2_SMALL_REQUESTS = {
    "advance_frames": 120,
    "current_frame": 120,
    "load_state": 6,
    "read_memory": 120,
    "release_state": 2,
    "save_state": 2,
    "set_buttons": 8,
}
T748B2_WHOLE_PLAYED = 1340
T748B2_WHOLE_REQUESTS = {
    "advance_frames": 1340,
    "current_frame": 1340,
    "load_state": 67,
    "read_memory": 1340,
    "release_state": 1,
    "save_state": 1,
    "set_buttons": 68,
}


def with_t741(requests: Mapping[str, int], changes: Mapping[str, int]) -> dict[str, int]:
    """``requests`` with T-741's ``changes`` made."""
    names = set(requests) | set(changes)
    return {k: requests.get(k, 0) + changes.get(k, 0) for k in sorted(names)}


# T-743: what it adds, left out by ``without_views`` and checked by itself. Measured on its
# branch and diffed against main at a50bc6c in the same run: the lives test's play without the
# cheat is read at its start and at each check while the game is in play (RAM, the area of the
# lab's values: 2 reads with SMALL, where the game ended at the second check, 3 with WHOLE), and
# the finding of what it spent is recorded; nothing else said, recorded, played or asked changes,
# so the digests, the counts and the frames are main's.
T743_SMALL_REQUESTS = {"read_memory": 2}
T743_WHOLE_REQUESTS = {"read_memory": 3}


def t743_nothing(health: str) -> str:
    return (
        f"nothing was spent but the game ended at frame 400, with {health} (health) held at 0: "
        "no value went down and never up while the game was in play"
    )


T743_SMALL_13 = t743_nothing("RAM 0x008E")  # seed 13, SMALL (T5)
T743_ADDED = {
    "practice game, seed 99": t743_nothing("RAM 0x00D0"),
    "practice game, seed 13, every step": (
        "with RAM 0x0193 (health) held at 0, until the game ended at frame 700, these went down "
        "and never up: RAM 0x0068 (3 to 1, 1 fall)"
    ),
    "scripted side-scroller": None,  # step 3 skipped, as on main
}


def t743_lines(demo: Demonstration) -> str | None:
    """What T-743 adds (``without_views`` leaves it out): the claim of what the lives test's
    play without the cheat spent (None where there is none)."""
    assert demo.notebook is not None
    spent = demo.notebook.get(SPENT)
    return None if spent is None else spent.claim


def t724_sign(demo: Demonstration) -> str:
    """The sign of play the play start's claim ends with (T-724): it must be there."""
    assert demo.notebook is not None
    start = demo.notebook.get(PLAY_START)
    assert start is not None
    found = PLAY_SIGN.search(start.claim)
    assert found is not None, start.claim
    assert start.confidence is Confidence.CONFIRMED
    return found.group()


def test_t5_steps_findings_frames_and_requests_as_on_main() -> None:
    """T5 (AC 5): the log line changes nothing the demonstration says, records or asks for.

    Updated on purpose by T-704 (T8): the step texts and findings are compared without its
    line and its finding, still with main's digests; the frames played were 17746 and are
    17746 + 70; the requests were MAIN_REQUESTS and are MAIN_REQUESTS + VIEWS_REQUESTS.
    Updated on purpose by T-731 (Part B) in the same way: its line and finding are left out
    too, and the frames and requests add STOPS_PLAYED and STOPS_REQUESTS (ADDED_...).
    """
    game = Counted(13)
    bring_to_play(game)  # T-751b: the test stands in for the user
    demo = demonstrate(game, settings=SMALL)
    assert demo.notebook is not None
    texts, findings = without_views(demo)
    assert t724_sign(demo) == RIGHT_UP_LEFT_DOWN  # T-724: the sign of play, said
    assert t734_lines(demo) == T734_SMALL  # T-734: what it adds, said and recorded
    assert t736_lines(demo) == T736_SMALL_13  # T-736: what it adds, said and recorded
    assert t743_lines(demo) == T743_SMALL_13  # T-743: what it adds, recorded
    assert t748d5_line(demo) == SETBACK_SMALL_LINE  # T-748d5: its line
    assert t753b_line(demo) == T753B_SMALL  # T-753b: its line, read as before it above
    assert [s.number for s in demo.steps] == list(range(1, 8))
    assert digest(texts) == MAIN_STEPS
    assert len(findings) == MAIN_FINDING_COUNT
    assert digest(findings) == MAIN_FINDINGS
    assert not any(BY_REGION.strip() in f for f in findings)  # a log line, never a finding
    assert game.played == (  # T-736 (with Part F); T-741: + T741_SMALL_PLAYED
        MAIN_PLAYED
        + ADDED_PLAYED
        + T734_PLAYED
        + T736_PLAYED
        + PART_F_PLAYED
        + T741_SMALL_PLAYED
        + T748B2_SMALL_PLAYED  # T-748b2: + T748B2_SMALL_PLAYED
        + SETBACK_SMALL_PLAYED  # T-748d5: + SETBACK_SMALL_PLAYED
        + T751B_PLAYED  # T-751b: + T751B_PLAYED
        + T752A_PLAYED  # T-752a: + T752A_PLAYED
        + T753B_SMALL_PLAYED  # T-753b: + T753B_SMALL_PLAYED
    )
    assert dict(game.requests) == with_t741(  # T-753b: + T753B_SMALL_REQUESTS
        with_t741(  # T-752a: + T752A_REQUESTS
            with_t741(  # T-751b: + T751B_REQUESTS
                with_t741(  # T-748d5: + SETBACK_SMALL_REQUESTS
                    with_t741(  # T-748b2: + T748B2_SMALL_REQUESTS
                        with_t741(  # T-741: was with_t736(...) alone
                            with_t741(  # T-743: + T743_SMALL_REQUESTS
                                with_t736(with_t734(Counter(MAIN_REQUESTS) + ADDED_REQUESTS)),
                                T741_SMALL_REQUESTS,
                            ),
                            T743_SMALL_REQUESTS,
                        ),
                        T748B2_SMALL_REQUESTS,
                    ),
                    SETBACK_SMALL_REQUESTS,
                ),
                T751B_REQUESTS,
            ),
            T752A_REQUESTS,
        ),
        T753B_SMALL_REQUESTS,
    )


# --- T-704 T8 (AC 8): nothing is left out on the practice game and the scripted side-scroller ----

# Measured on main at 9c88aa6, before T-704 changed anything, in the same way as MAIN_STEPS:
# the step texts (with the save states' ids, which hold the emulator object's id and so differ
# from run to run, written as "practice-X-") and the findings as SHA-256 digests, the frames
# played, and for the practice game the requests. On Python 3.11 the frames a whole
# demonstration plays after step 3 depend on the run's hash seed, on main as here (152,999 or
# 152,359 frames with PYTHONHASHSEED 0 to 5; its steps and findings are the same every time;
# 3.13 plays 152,999 each time), so for it the frames and requests are compared with the same
# demonstration in the same run without T-704's work, not with main's numbers.
#
# T-719 (the planner's plan change of 5 December) updates the seed-13 whole demonstration only,
# whose plays are longer than the 300 frames the running-out stage now plays: one claim changes
# (RAM 0x0068's value finding names the hold that found it under the new order), so the findings'
# digest was dc47cfc3790270ae70002d95fe63a84d82fc4d2a9fd09be8811db40a11122ea7 and is now the one
# below (139 findings, as before); the frames were 152,999 (152,359 with some hash seeds on 3.11)
# and are now 122,499 (121,859); the requests below were those of main and are now T-719's
# (read_memory 161,655 to 131,155, current_frame 494,679 to 387,929, write_memory 35,912 to
# 20,662, set_buttons 153,062 to 122,562, advance_frames as the frames; the rest unchanged).
# Measured on T-719's branch with Python 3.13, and with 3.11 at PYTHONHASHSEED 0 and 1.
#
# T-713 found why the frames depended on the hash seed: the explorer summed what each situation
# it had seen before adds in the order of a set, which follows the hash seed; a sum of fractions
# in another order can differ in its last bit, and that was enough to change which of two equally
# good futures it kept (in step 3, scouting and checking again; on 3.11 it played 121,929,
# 122,569 or 123,209 frames with the views' frames, the last the one CI got on cee818c). It now
# sums them in their sorted order, so the alternatives are gone: the seed-13 whole demonstration
# plays 122,499 frames (with the views' 70 more) and makes MAIN_REQUESTS_WHOLE's requests (with
# the views' more) on Python 3.11 and 3.13 under every hash seed, the 3.13 values, unchanged.
#
# T-729 (Parts D and F) updates two, measured on its branch. Seed 99: step 3 says "can't judge
# how far it got: no progress value is named" (was "nothing further than before") and plays
# nothing beyond the cheat's test, and RAM 0x00A6's claim says "(values seen 3)" (was "0, 1, 2,
# 3"): the steps' digest was a170ffbcc4cc83c580845e1e0b8b1859e3e8bb774bb7c2d2e36682887bf5c577,
# the findings' 86204859f6e70ffdf8a17c6db6cc2a9b0d6b8457d65587b19d85282ed479d25d (53), the frames
# 17746; the requests are MAIN_REQUESTS's, updated there. Seed 13, every step: the same steps and
# frames; three value claims say only the values seen without the cheat (RAM 0x0068 "3", was "1,
# 2, 3"; RAM 0x0168 and RAM 0x01E1 "1", was "0, 1"), so the findings' digest was T-719's
# 84a646926894da9417b4948503c25cc597f847436561d809d128770dbe6ed887 (139).
#
# T-731 (AC 5) updates seed 99 again, measured on its branch and diffed against main at 2836d3b:
# step 3 plays its 60 frames with infinite lives, finds no progress value in them and says "no
# level end seen, even with infinite lives" (was "can't judge how far it got: no progress value
# is named"); nothing else changes. The steps' digest was T-729's
# 23ba4fe6d6552c70091666590e8e2da28548adc923ffd0e7a61b896354fba7fd and the frames 16234; the
# frames are again 17746, as before T-729. The findings, and the other two, are unchanged.
#
# T-734 updates the seed-13 whole demonstration, measured on its branch (after the planner's plan
# change of 6 December) and diffed against main at b4a472e line by line and step by step: with
# what T-734 adds left out (``without_views``), every step and finding is main's, so the digests
# and the count are main's. Step 2 names a progress value here, so step 3 plays with the cheat as
# on main, after 20,000 frames of practice. Frames by step: steps 1, 2, 4, 6 and 7 the same; step
# 3 55,968 to 75,968 (the practice); step 5 8,196 to 8,356 (the network's move imagined, 16
# frames, before each of 10 full searches, never good enough to be played: the run is main's,
# frame 510, 410 inputs). So the frames were 122,499 and are 142,659, and MAIN_REQUESTS_WHOLE's
# were advance_frames 122,499, current_frame 387,929, game_id 9,381, load_state 9,498,
# read_memory 131,155, release_state 2,803, save_state 2,810, set_buttons 122,562 (connect,
# power_on, screen and write_memory unchanged).
#
# T-736 updates the seed-13 whole demonstration's frames and requests, measured on its branch and
# diffed against main at a87f2a2 line by line and step by step in the same Python 3.13 run: with
# what T-736 adds left out (``without_views``; ``t736_lines`` checks it), every step and finding is
# main's, so the digests and the count are main's. Frames by step: step 3 75,968 to 81,008 (the
# lives test and practice's checks that the game is in play), the rest the same. Requests: step 3
# advance_frames +5,040, current_frame -44,071, game_id -3, load_state +142, read_memory +2,636,
# release_state +73, save_state +73, set_buttons +2,378, write_memory +4,092; and current_frame
# -54,091 in step 2, -8,356 in step 5 and -410 in step 6 (the recorder takes each frame from the
# emulator's answer to advancing, T-736 step 5). So the frames were 142,659 and are 147,699, and
# MAIN_REQUESTS_WHOLE's were T-734's: advance_frames 127,659, current_frame 393,440, game_id
# 9,412, load_state 9,537, read_memory 136,363, release_state 2,824, save_state 2,831,
# set_buttons 127,731, write_memory 20,662 (connect, power_on and screen unchanged).
MAIN_ON = {
    "practice game, seed 99": (
        "25ddd99cbcaa63e6ea640e29ab10c1bee18e1e9ddaf7c802c051be62515910fd",  # T-731
        53,
        "33c110f7c77a73ac9b24c831c42c57d9994287bdbfe9ad4cdf194b54d74efd61",  # T-729
        17746,  # T-731
    ),
    "practice game, seed 13, every step": (
        "b27b2ecf6311abd11e2292750ca38ef5ca7b77b27d44afc292c3fc101780ce8f",
        139,
        "4c1ee3af44cc9ff74866361a48af11c994d8d20761fe5f8042d69acc9b3ed5c1",  # T-729
        147699,  # T-736
    ),
    "scripted side-scroller": (
        "36cf5d787b28f0581820e1da2ea55c7ce2d94ab1568ab6c5585b6205f482dc32",
        24,
        "9ca163716fc7303d538723ee72de0bc6c654b94c19e24260d3c938b8d3a13130",
        7778,
    ),
}
MAIN_REQUESTS_WHOLE = {  # T-736's, as said above (T-734's and T-719's before)
    "advance_frames": 132699,
    "connect": 1,
    # T-736 (AC 6, fourth plan change): was 286,512; the frame the last advance gave is used by
    # writes and holds instead of asked again (T736_FRAME_KEPT; measured with WHOLE, seed 13:
    # 263,772 asked in all instead of 288,369, everything else the same)
    "current_frame": 286512 - (288369 - 263772),
    "game_id": 9409,
    "load_state": 9679,
    "power_on": 1,
    "read_memory": 138999,
    "release_state": 2897,
    "save_state": 2904,
    "screen": 1460,
    "set_buttons": 130109,
    "write_memory": 24754,
}


def same_ids(text: str) -> str:
    return re.sub(r"practice-[0-9a-f]+-", "practice-X-", text)


def before_part_f(text: str) -> str:
    """A step text of the seed-13 whole demonstration as it read before T-736 Part F: one save
    state fewer was made before step 5 (Part F replays the sign from one in step 2), so the save
    state the run was replayed from was "practice-X-16", not "practice-X-17". Updated on purpose
    by T-736 (Part F, the planner's word of 7 December): the steps' digest is compared with main's
    (MAIN_ON) through this; read as they are, the steps give
    b9648a71a82ddb79a2d52f3d6a85a703eb5bcd967898707c185962da159ecafe."""
    return re.sub(r"practice-X-(\d+)", lambda m: f"practice-X-{int(m[1]) - 1}", same_ids(text))


# T-751b: each game's steering buttons, for main's play start claim (``T751B_ON_MAIN``)
T751B_STEERING = {
    "practice game, seed 99": "Left, Right",
    "practice game, seed 13, every step": "Left, Right",
    "scripted side-scroller": "Jump, Left, Right",
}


@pytest.mark.parametrize("which", list(MAIN_ON))
def test_t8_nothing_is_left_out_and_every_result_is_as_on_main(which: str) -> None:
    """T8 (AC 8): apart from the new ``now`` text, step line and finding, as measured on main."""
    steps, count, findings_digest, played = MAIN_ON[which]
    game: EmulatorAdapter
    if which == "scripted side-scroller":
        game, settings = Scroller(), SMALL
    elif which == "practice game, seed 99":
        game, settings = Counted(99), SMALL
    else:
        game, settings = Counted(13), WHOLE
    game.connect()
    frames: list[int] = []
    game.watch_frames(lambda _frame, count: frames.append(count))
    texts: list[str] = []
    # T-751b: the test stands in for the user (``brought``)
    demo = demonstrate(brought(game), settings=settings, now=texts.append)
    assert game.left_out == ()
    assert [r.name for r in game.capabilities.regions] == ["RAM"]
    assert texts[1:3] == [
        NOW_HAND_OVER,  # T-751b, was: "step 2 of 7: finding the way into play"
        "step 2 of 7: finding memory areas that show others",
    ]
    assert demo.notebook is not None
    views = demo.notebook.get(VIEWS)
    assert views is not None
    assert views.claim == "no memory area shows another's bytes"
    assert views.confidence is Confidence.CONFIRMED
    said, findings = without_views(demo, T751B_STEERING[which])  # T-751b: and its buttons
    assert t724_sign(demo) == RIGHT_UP_LEFT_DOWN  # T-724: the sign of play, said
    # T-734, T-736 and T-743: what each adds, said and recorded (T-743 added the third; T-748d5
    # the fourth, its line)
    # T-753b: and its line where step 3 met the unbroken play (the practice game with SMALL),
    # read as before it by ``without_views``; elsewhere none (was the first four alone)
    assert (
        t734_lines(demo),
        t736_lines(demo),
        t743_lines(demo),
        t748d5_line(demo),
        t753b_line(demo),
    ) == (
        T734_ADDED[which],
        T736_ADDED[which],
        T743_ADDED[which],
        SETBACK_SMALL_LINE if settings is SMALL else SETBACK_WHOLE_LINE,
        T753B_SMALL if which == "practice game, seed 99" else None,
    )

    # T-736 Part F: with WHOLE, the save state's counter read as before it (``before_part_f``)
    # T-751b: and as on main (``before_t751b_states``); was
    # assert digest([(same_ids if settings is SMALL else before_part_f)(t) for t in said]) == steps
    assert digest([as_on_main(t, whole=settings is WHOLE) for t in said]) == steps
    assert len(findings) == count
    assert digest(findings) == findings_digest
    if settings is SMALL:
        if isinstance(game, Counted):  # T-734: step 3 plays and asks otherwise (above)
            assert sum(frames) == (  # T-736 (with Part F); T-741: + T741_SMALL_PLAYED
                played
                + ADDED_PLAYED
                + T734_PLAYED
                + T736_PLAYED
                + PART_F_PLAYED
                + T741_SMALL_PLAYED
                + T748B2_SMALL_PLAYED  # T-748b2: + T748B2_SMALL_PLAYED
                + SETBACK_SMALL_PLAYED  # T-748d5: + SETBACK_SMALL_PLAYED
                + T751B_PLAYED  # T-751b: + T751B_PLAYED
                + T752A_PLAYED  # T-752a: + T752A_PLAYED
                + T753B_SMALL_PLAYED  # T-753b: + T753B_SMALL_PLAYED
            )
            assert dict(game.requests) == with_t741(  # T-753b: + T753B_SMALL_REQUESTS
                with_t741(  # T-752a: + T752A_REQUESTS
                    with_t741(  # T-751b: + T751B_REQUESTS
                        with_t741(  # T-748d5: + SETBACK_SMALL_REQUESTS
                            with_t741(  # T-748b2: + T748B2_SMALL_REQUESTS
                                with_t741(  # T-741: was with_t736(...) alone
                                    with_t741(  # T-743: + T743_SMALL_REQUESTS
                                        with_t736(
                                            with_t734(Counter(MAIN_REQUESTS) + ADDED_REQUESTS)
                                        ),
                                        T741_SMALL_REQUESTS,
                                    ),
                                    T743_SMALL_REQUESTS,
                                ),
                                T748B2_SMALL_REQUESTS,
                            ),
                            SETBACK_SMALL_REQUESTS,
                        ),
                        T751B_REQUESTS,
                    ),
                    T752A_REQUESTS,
                ),
                T753B_SMALL_REQUESTS,
            )
        else:  # the side-scroller: step 3 skipped, as on main
            # T-731 Part B: was + VIEWS_PLAYED; T-736 Part F: + PART_F_PLAYED; T-741: + its own
            # T-748d5: + SETBACK_SMALL_PLAYED; T-751b: + T751B_PLAYED; T-752a: + T752A_PLAYED
            assert sum(frames) == (
                played
                + ADDED_PLAYED
                + PART_F_PLAYED
                + T741_SCROLLER_PLAYED
                + SETBACK_SMALL_PLAYED
                + T751B_PLAYED
                + T752A_PLAYED
            )
        return
    assert demo.complete
    assert isinstance(game, Counted)
    # T-713: one value, on every Python and under every hash seed (see the comment above MAIN_ON)
    # T-731 Part B: was + VIEWS_PLAYED; T-736 Part F: + PART_F_PLAYED and PART_F_REQUESTS
    # T-741: + T741_WHOLE_PLAYED and T741_WHOLE_REQUESTS
    # T-748b2: + T748B2_WHOLE_PLAYED and T748B2_WHOLE_REQUESTS
    # T-748d5: + SETBACK_WHOLE_PLAYED and SETBACK_WHOLE_REQUESTS
    # T-751b: + T751B_PLAYED and T751B_REQUESTS
    # T-752a: + T752A_PLAYED and T752A_REQUESTS
    assert sum(frames) == (
        played
        + ADDED_PLAYED
        + PART_F_PLAYED
        + T741_WHOLE_PLAYED
        + T748B2_WHOLE_PLAYED
        + SETBACK_WHOLE_PLAYED
        + T751B_PLAYED
        + T752A_PLAYED
    )
    assert dict(game.requests) == with_t741(
        with_t741(
            with_t741(
                with_t741(
                    with_t741(  # T-743: + T743_WHOLE_REQUESTS
                        with_t741(
                            dict(
                                Counter(MAIN_REQUESTS_WHOLE)
                                + ADDED_REQUESTS
                                + Counter(PART_F_REQUESTS)
                            ),
                            T741_WHOLE_REQUESTS,
                        ),
                        T743_WHOLE_REQUESTS,
                    ),
                    T748B2_WHOLE_REQUESTS,
                ),
                SETBACK_WHOLE_REQUESTS,
            ),
            T751B_REQUESTS,
        ),
        T752A_REQUESTS,
    )
    # without T-704's work, in this same run: the frames and requests it adds and nothing else
    plain = Counted(13)
    plain.connect()
    plain_frames: list[int] = []
    plain.watch_frames(lambda _frame, count: plain_frames.append(count))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(demonstration, "_leave_out_views", lambda _state: NO_VIEWS_LINE.strip())
        before = demonstrate(brought(plain), settings=WHOLE)  # T-751b: brought by the test
    assert [same_ids(s.text()) for s in before.steps] == [same_ids(s.text()) for s in demo.steps]
    assert sum(frames) == sum(plain_frames) + VIEWS_PLAYED
    assert dict(game.requests) == dict(plain.requests + Counter(VIEWS_REQUESTS))
    if sum(plain_frames) == played:  # as on main with this hash seed: main's requests too
        assert dict(plain.requests) == MAIN_REQUESTS_WHOLE


# --- T-704 T9 (AC 9): a notebook kept from before names places in an area now left out ---------

# The practice game seen through a scripted emulator with two more areas (defined here, no game
# facts): Echo, 24 bytes of which 20 count up every frame a button is held; and Bus, 8 bytes of
# its own that count up every frame, then the practice game's memory, then Echo twice. Echo is
# what proves Bus a view (the practice game's memory changes too little in the moments to prove
# anything by itself), so Bus is left out, and with it every place a notebook names in it.
BUS_HEAD, ECHO = 8, 24


class Bus(PracticeAdapter):
    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.echo = bytearray(ECHO)
        self.saved: dict[str, bytes] = {}
        self.asked: Counter[str] = Counter()  # reads and writes the lab asked for, by area
        self.ram_size = 0

    def read_memory(self, region: str, address: int, length: int) -> bytes:
        self.asked[region] += 1
        return super().read_memory(region, address, length)

    def write_memory(
        self, region: str, address: int, data: bytes | bytearray, *, source: str
    ) -> WriteRecord:
        self.asked[region] += 1
        return super().write_memory(region, address, data, source=source)

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        (ram,) = caps.regions
        self.ram_size = ram.size
        regions = (
            ram,
            MemoryRegion("Echo", ECHO, True),
            MemoryRegion("Bus", BUS_HEAD + ram.size + 2 * ECHO, True),
        )
        return Capabilities(caps.supported, regions, caps.buttons)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            super()._do_advance_frames(1)
            if self._held:
                for i in range(20):
                    self.echo[i] = (self.echo[i] + i + 1) % 256

    def _bus(self) -> bytes:
        frame = super()._do_current_frame().number
        head = bytes((frame * (i + 3)) % 256 for i in range(BUS_HEAD))
        ram = super()._do_read_memory("RAM", 0, self.ram_size)
        return head + ram + bytes(self.echo) * 2

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        if region == "Bus":
            return self._bus()[address : address + length]
        if region == "Echo":
            return bytes(self.echo[address : address + length])
        return super()._do_read_memory(region, address, length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        if region == "Echo":
            self.echo[address : address + len(data)] = data
        elif region == "Bus":
            for i, value in enumerate(data):
                at = address + i - BUS_HEAD
                if 0 <= at < self.ram_size:
                    super()._do_write_memory("RAM", at, bytes([value]))
                elif at >= self.ram_size:
                    self.echo[(at - self.ram_size) % ECHO] = value
        else:
            super()._do_write_memory(region, address, data)

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        self.saved[handle.id] = bytes(self.echo)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.echo[:] = self.saved[handle.id]

    def _do_power_on(self) -> None:
        super()._do_power_on()
        self.echo[:] = bytes(ECHO)


BUS_CLAIM = (
    "Bus shows Echo (2 times): left out, so each byte is watched once; 22 changing bytes of it "
    "are in no other area and are no longer watched"
)


def on_bus(text: str) -> str:
    """Text naming places in the practice game's memory, naming the same bytes in Bus."""
    return re.sub(
        r"\bRAM 0x([0-9A-Fa-f]+)", lambda m: f"Bus 0x{int(m.group(1), 16) + BUS_HEAD:04X}", text
    )


def moved(value: object) -> object:
    """Evidence details with every place in the practice game's memory moved to Bus."""
    if isinstance(value, str):
        return on_bus(value)
    if isinstance(value, Mapping):
        details = {str(k): moved(v) for k, v in value.items()}
        if details.get("region") == "RAM" and isinstance(details.get("address"), int):
            details["region"] = "Bus"
            details["address"] = int(details["address"]) + BUS_HEAD  # type: ignore[call-overload]
        return details
    if isinstance(value, list | tuple):
        if len(value) == 2 and value[0] == "RAM" and isinstance(value[1], int):
            return ["Bus", value[1] + BUS_HEAD]
        return [moved(v) for v in value]
    return value


def moved_finding(finding: Finding) -> Finding:
    evidence = tuple(
        replace(e, summary=on_bus(e.summary), details=moved(e.details))  # type: ignore[arg-type]
        for e in finding.evidence
    )
    return replace(
        finding, subject=on_bus(finding.subject), claim=on_bus(finding.claim), evidence=evidence
    )


@functools.cache
def learned() -> Notebook:
    """What the lab learns of the practice game (seed 13) in a whole demonstration."""
    demo = demonstrate(brought(PracticeAdapter(13)), settings=WHOLE)
    assert demo.complete
    assert demo.notebook is not None
    return demo.notebook


KINDS: dict[str, Callable[[Notebook, Finding], bool]] = {
    "role": lambda _book, f: f.subject.startswith("role: "),
    "value": lambda book, f: f.subject in value_places(book),
    "input copy": lambda _book, f: (
        f.subject.startswith(("input copy: ", "button ")) or f.subject == TOGETHER
    ),
    "end of level": lambda _book, f: (
        f.subject in (END_OF_LEVEL, END_OF_GAME) or f.subject.startswith("progress: ")
    ),
    "everything": lambda _book, _f: True,
}


def kept(kind: str) -> Notebook:
    """The notebook kept from before, with the findings of one kind naming places in Bus."""
    book = learned()
    chosen = [f for f in book if KINDS[kind](book, f)]
    assert chosen
    copy = Notebook(book.game)
    for finding in book:
        copy.record(moved_finding(finding) if finding in chosen else finding)
    now = [copy.get(on_bus(f.subject)) for f in chosen]
    assert all(f is not None and not names(f, "RAM") for f in now)  # none names RAM any more
    assert any(f is not None and names(f, "Bus") for f in now)
    return copy


def names(finding: Finding, region: str) -> bool:
    """Whether the finding names a place in ``region``, in its words or its details."""

    def within(value: object) -> bool:
        if isinstance(value, str):
            return f"{region} 0x" in value
        if isinstance(value, Mapping):
            return value.get("region") == region or any(within(v) for v in value.values())
        if isinstance(value, list | tuple):
            return (len(value) == 2 and value[0] == region) or any(within(v) for v in value)
        return False

    texts = [finding.subject, finding.claim, *(e.summary for e in finding.evidence)]
    return any(within(t) for t in texts) or any(within(e.details) for e in finding.evidence)


def test_t9_with_a_kept_notebook_about_bus_the_lab_starts_maps_and_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T9 (AC 9): the whole demonstration, given the notebook kept from before."""
    game = Bus(13)
    when_left: list[int] = []
    leave = Bus.leave_out

    def leaving(adapter: Bus, names: Iterable[str]) -> None:
        when_left.append(adapter.asked["Bus"])
        leave(adapter, names)

    monkeypatch.setattr(Bus, "leave_out", leaving)
    bring_to_play(game)  # T-751b: the test stands in for the user
    demo = demonstrate(game, settings=WHOLE, known=kept("everything"))
    assert demo.complete, demo.report()
    assert game.left_out == ("Bus",)
    assert demo.steps[1].lines[1] == BUS_CLAIM
    # T-751b: the kept notebook's way into play is not followed: the lab starts where the user
    # handed the game over. Was:
    # assert "followed the way into play kept from before" in demo.steps[1].lines[0]
    assert demo.steps[1].lines[0].startswith("started where the user handed the game over (")
    (before,) = when_left
    assert game.asked["Bus"] == before  # nothing in Bus asked for once it was left out


def left_out_bus(game: Bus, ways: list[PlayStart] | None = None) -> StateHandle:
    """As the lab does: from power-on to play, that moment kept as the clean start, then Bus
    found to be a view and left out. The start is given back; the way into play found is
    added to ``ways`` when it is given (T-751b plan change 1, D)."""
    game.connect()
    game.power_on()
    way = reach_play(game)
    if ways is not None:
        ways.append(way)
    start = game.save_state()
    views = find_views(game)
    assert [v.region for v in views] == ["Bus"]
    game.leave_out(v.region for v in views)
    game.asked.clear()
    return start


@pytest.mark.parametrize("kind", ["role", "value", "input copy", "end of level"])
def test_t9_a_kept_finding_in_a_left_out_area_is_not_read_when_the_lab_plays(kind: str) -> None:
    """T9 (AC 9): one test for each kind: the challenge played and its pass proved (or not)
    with the kept notebook, without an error, and nothing in Bus asked for."""
    game = Bus(13)
    start = left_out_bus(game)
    book = kept(kind)
    engine = CheatEngine(game)
    played = AttemptSettings(tries=1, max_frames=WHOLE.attempt_frames)
    report = attempt(game, engine, book, CHALLENGE, settings=played, start=start)
    (run,) = report.runs
    proved = prove_counted_run(game, engine, book, run)
    assert proved.proof is not None
    assert proved.proof.holds
    assert game.asked["Bus"] == 0
    assert game.asked["RAM"] > 0
    (line,) = report.lines
    if kind == "role":  # said where the referee says such things
        assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
        assert run.verdict.reason == "lives's memory (Bus) wasn't recorded"
        assert line.endswith("can't be judged: lives's memory (Bus) wasn't recorded")
    elif kind == "end of level":
        assert "the progress value's memory (Bus) wasn't recorded" in line
        assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
        look = look_for_ending(game, book, frames=30)
        assert look.outcome is EndingOutcome.CANT_TELL
        assert re.fullmatch(
            r"Bus 0x[0-9A-F]{4}'s memory \(Bus\) isn't among the memory the lab watches, so it "
            r"can't tell how far the game has got",
            look.reason,
        ), look.reason
        game_over = Challenge("finish the game", Finish.GAME, (Rule(RuleKind.NO_CHEATS),))
        ended = attempt(game, engine, book, game_over, settings=played, start=start)
        (over,) = ended.runs
        assert over.verdict.outcome is not Outcome.PASSED
    else:  # the roles and the end of a level are still in the practice game's memory: the
        # run is judged; whether this one play reaches the end is not what is tested here
        assert run.verdict.outcome in (Outcome.PASSED, Outcome.FAILED)
    assert game.asked["Bus"] == 0


def test_t9_a_cheat_made_from_kept_findings_in_a_left_out_area_is_refused() -> None:
    """T9 (AC 9): the cheats' places: refused when switched on (the Cheats tab says why)."""
    game = Bus(13)
    left_out_bus(game)
    cheat = infinite_lives(kept("everything"))
    assert cheat is not None
    assert cheat.region == "Bus"
    engine = CheatEngine(game)
    with pytest.raises(InvalidValueError, match="no memory region named 'Bus'"):
        engine.switch_on(cheat)
    assert engine.active == ()
    assert game.frame_hooks == ()
    assert game.write_log.is_clean
    assert game.asked["Bus"] == 0


def test_t9_a_kept_setting_in_a_left_out_area_is_not_read() -> None:
    """T9 (AC 9): a game setup rule whose setting is in Bus: said, not read, no error."""
    game = Bus(13)
    ways: list[PlayStart] = []
    start = left_out_bus(game, ways)
    book = kept("everything")
    # T-751b plan change 1 (D): the demonstration no longer records the way into play, so
    # the kept notebook is given a searched way's finding, as set_up needs to reach the start
    # (set_up is unchanged).
    (way,) = ways
    book.record(way.to_finding())
    subject = f"{SETTING}Bus 0x0010"
    details = {
        "kind": "setting",
        "region": "Bus",
        "address": 0x10,
        "size": 1,
        "order": None,
        "screen": 0,
        "button": "Right",
        "plain": 0,
        "values": (0, 1),
    }
    evidence = (
        Evidence(
            EvidenceKind.EXPERIMENT,
            "played twice",
            trials=2,
            details={"kind": "setting unchosen", "region": "Bus", "address": 0x10, "value": 0},
        ),
        Evidence(
            EvidenceKind.EXPERIMENT,
            "Right tapped once",
            trials=1,
            details={**details, "taps": 1, "value": 1},
        ),
    )
    book.record(Finding(subject, "set on the opening screens", Confidence.HIGH, evidence))
    challenge = Challenge(
        "at setting 1",
        Finish.LEVEL,
        (Rule(RuleKind.NO_CHEATS), Rule(RuleKind.SETTING, setting=subject, value=1)),
    )
    made = set_up(game, book, challenge)  # reaching the start at the chosen setting
    assert not made.done
    assert made.reason == (
        f"{Rule(RuleKind.SETTING, setting=subject, value=1).describe()}: its memory (Bus) "
        "isn't among the memory the lab watches"
    )
    played = AttemptSettings(tries=1, max_frames=WHOLE.attempt_frames)
    report = attempt(game, CheatEngine(game), book, challenge, settings=played, start=start)
    (run,) = report.runs
    assert run.verdict.outcome is Outcome.CANT_BE_JUDGED
    assert "Bus 0x0010's memory (Bus) wasn't recorded" in run.verdict.reason
    assert game.asked["Bus"] == 0


# --- T-717: a memory area with an odd name no longer stops step 2 --------------------------------

ODD = "Odd (name) #2 / x"


class Renamed(PracticeAdapter):
    """The practice game, its memory area named as an emulator might name it."""

    def __init__(self, seed: int, region: str) -> None:
        super().__init__(seed)
        self.region = region

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        (ram,) = caps.regions
        regions = (MemoryRegion(self.region, ram.size, ram.writable),)
        return Capabilities(caps.supported, regions, caps.buttons)


def step_2_with(region: str) -> tuple[str, list[WriteRecord]]:
    """Step 2 of a whole demonstration (default settings) on the renamed practice game."""
    game = Renamed(13, region)
    said: list[str] = []

    def look(book: Notebook) -> None:
        if len(said) == 2:
            raise EnoughError

    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstrate(game, say=said.append, look=look)
    return said[1], list(game.write_log.records)


def test_t6_step_2_with_an_odd_region_name_is_done_not_stopped() -> None:
    odd, odd_writes = step_2_with(ODD)
    ram, ram_writes = step_2_with("RAM")
    assert odd.splitlines()[0] == f"2. {TITLES[1]}: done", odd
    # Updated on purpose by T-748d6: step 2's setback line may now say "the long play stopped
    # after F frames" (T-748d6 step 4b); a step stopped by an error says "stopped: " and the
    # error. The old line was ``assert "stopped" not in odd``.
    assert "stopped: " not in odd
    assert "cheat id" not in odd
    # the same work as with a plain name: the same text but for the name, the same writes
    assert odd.replace(ODD, "RAM") == ram
    assert odd_writes
    assert {w.source.split("-")[0] for w in odd_writes} >= {"cheat:set", "cheat:runout"}
    assert all(w.region == ODD for w in odd_writes)
    assert [
        (w.frame, w.address, w.data, w.source.replace("odd-name-2-x", "ram")) for w in odd_writes
    ] == [(w.frame, w.address, w.data, w.source) for w in ram_writes]


# --- T-719: the running-out stage is bounded and says where it is ------------------------------

STAGE_LINE = re.compile(r"^(.+): (check|value) (\d+) of (\d+): (.+)$")


def test_t7_t719_the_now_texts_say_check_and_value_k_of_n() -> None:
    """T7 (AC 7): testing limits says "check K of N: <subject>" and running out says "value K
    of N: <subject>", each after its stage's own text, K counting 1 to N without a gap."""
    texts: list[str] = []
    result = demonstrate(brought(Counted(99)), settings=SMALL, now=texts.append)
    assert result.steps[1].outcome is StepOutcome.DONE
    for head, word in (
        ("step 2 of 7: testing limits with cheats", "check"),
        ("step 2 of 7: measuring what running out costs", "value"),
    ):
        start = texts.index(head)
        told = []
        for text in texts[start + 1 :]:
            line = STAGE_LINE.match(text)
            if line is None or line[1] != head:
                break
            assert line[2] == word
            told.append((int(line[3]), int(line[4]), line[5]))
        assert told, head
        count = len(told)
        assert [(k, n) for k, n, _ in told] == [(k, count) for k in range(1, count + 1)]
        assert all(subject.strip() for _, _, subject in told)
    assert sum(1 for t in texts if STAGE_LINE.match(t)) == sum(
        1 for t in texts if ": check " in t or ": value " in t
    )


# The one claim the planner accepted as changed (T-719's plan change, 5 December). Updated on
# purpose by T-729 (Part D): the values seen are those of the plays without the cheat only; they
# were "(values seen 0, 1, 2, 3)" in MAIN_0068 and "(values seen 1, 2, 3)" in T719_0068.
MAIN_0068 = (
    "RAM 0x0068\tit held still in play and went down only when RAM 0x0193 ran out (values seen 3)"
)
T719_0068 = (
    "RAM 0x0068\tit held still in play and went down only when RAM 0x00E5 ran out (values seen 3)"
)


def test_t8_t719_everything_recorded_is_as_with_mains_running_out_in_the_same_run() -> None:
    """T8 (AC 8): the seed-13 whole demonstration twice in this run: once with main's running
    out (every hold, in order of subject, each on the whole play: T-719's bounds lifted and its
    order undone), which gives main's measured digests, and once as T-719 has it. Every step
    and finding is the same, in the same order, but the one claim the planner accepted."""
    real = running_out_module.find_running_out_costs
    with pytest.MonkeyPatch.context() as patch:
        # Updated on purpose by T-741 (Part B2): ``run_out_order`` is now also given
        # ``first_regions``, taken and ignored here as main's order took none; it was
        # ``lambda holds, _places: list(holds)``.
        patch.setattr(running_out_module, "run_out_order", lambda holds, _places, **_: list(holds))
        patch.setattr(
            demonstration,
            "find_running_out_costs",
            functools.partial(real, frames=10**9, most=10**9, seconds=1e9),
        )
        before = demonstrate(brought(Counted(13)), settings=WHOLE)
    after = demonstrate(brought(Counted(13)), settings=WHOLE)
    assert before.complete
    assert after.complete
    said_before, findings_before = without_views(before)
    said_after, findings_after = without_views(after)
    assert t724_sign(before) == t724_sign(after) == RIGHT_UP_LEFT_DOWN  # T-724
    assert (
        # T-736 Part F: was same_ids; T-751b: was before_part_f(t); T-751e (plan change 1): was
        # digest([before_part_f(before_t751b_states(t)) for t in said_before])
        digest([before_part_f(before_t751b_states(before_t751e(t))) for t in said_before])
        == MAIN_ON["practice game, seed 13, every step"][0]
    )
    assert len(findings_before) == 139
    # main's, measured at 9c88aa6 (T-704's T8), was
    # dc47cfc3790270ae70002d95fe63a84d82fc4d2a9fd09be8811db40a11122ea7; T-729 (Part D) changes
    # three value claims' "values seen" in it, as in MAIN_ON's note, measured on its branch.
    assert digest(findings_before) == (
        "0719c497ee45019c07293e9582a00db93fae1d3cd9adf65d770acde8914a79d4"
    )
    assert [same_ids(t) for t in said_after] == [same_ids(t) for t in said_before]
    assert set(findings_before) - set(findings_after) == {MAIN_0068}
    assert set(findings_after) - set(findings_before) == {T719_0068}
    assert [f if f != MAIN_0068 else T719_0068 for f in findings_before] == findings_after
    for demo in (before, after):
        assert demo.notebook is not None
        assert demo.notebook.get(RUN_OUT_LIMITS) is None  # 29 holds: under the bound of 40


# --- T-731: step 3 finds a level end by itself ---------------------------------------------------
#
# The scripted emulator here holds no fact of any game; it is made up for these tests. Right and
# Left move byte 0 by one a frame. Health (byte 1, from 3) loses one at fixed frames that come at
# uneven gaps, whatever is pressed; at none it stays at none for 10 frames (byte 6 holds the frame
# it ran out at), then a life goes (byte 2, from 3) and health is 3 again. When the last life
# goes the game starts over: lives 3, and bytes 0, 3, 4 and 5 back to 0. Bytes 4 and 5 count the
# frames played in the level (low byte first); after 500 of them, with health above none, the
# level ends: byte 3 goes up by one and the screen changes colour with it. Without infinite lives
# the game always starts over before then (at about 425 frames), so step 2's plain plays (300
# frames here) never see a level end; with them, step 3's play does.

T731_GAPS = (31, 53, 37, 67, 43, 41, 59)  # frames between hits, over and over
T731_CYCLE = sum(T731_GAPS)
T731_HITS = frozenset(sum(T731_GAPS[: k + 1]) % T731_CYCLE for k in range(len(T731_GAPS)))
T731_DEATH = 10  # frames at no health before a life goes
T731_LENGTH = 500  # frames of play in a level
T731_X, T731_HEALTH, T731_LIVES, T731_LEVEL, T731_TIME_LO, T731_TIME_HI, T731_OUT_AT = range(7)
# T-736: the game over lasts this many frames, the pad moving nothing, before the game starts
# over (on main it started over at once), so that the lives cheat's test can see it end.
T731_OVER, T731_GAME_OVER = 7, 60
T731_MIDDLE = 100
T731_GAME = GameId("TEST", "crc32", "00000731")
T731_SETTINGS = DemoSettings(
    far=False,  # T-755b: today's steps, as this test pins them
    explore_frames=300,
    limit_frames=20,
    reach_frames=1200,
    attempt_frames=60,
    tries=1,
    practise_frames=200,  # T-734: the network's practice, kept short here
    reach_most=1200,  # T-734 (T-733): one stretch with infinite lives, as before
    level_frames=2400,  # T-753b: step 3's unbroken play
)
T731_LEFT, T731_RIGHT, T731_IDLE = Button("Left"), Button("Right"), Button("Idle")
T731_PLAY = [[T731_RIGHT]] * 30 + [[T731_LEFT]] * 30  # T-736: inputs for the lives cheat's test


class LongLevel(EmulatorAdapter):
    """A level longer than three lives last (see above). ``ends`` False: no level ever ends.
    ``screens`` False: the emulator gives no screens. Updated on purpose by T-736: at no lives
    left the game is over for ``T731_GAME_OVER`` frames before it starts over."""

    def __init__(self, *, ends: bool = True, screens: bool = True) -> None:
        super().__init__()
        self.ram = bytearray(16)
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.played = 0
        self.ends, self.screens = ends, screens
        self._reset()

    def _reset(self) -> None:
        self.ram[:] = bytes(16)
        self.ram[T731_HEALTH] = self.ram[T731_LIVES] = 3
        # T-736: the player starts in the middle (on main at 0, where Left moves nothing), so
        # that the lab finds the sign of play on its way in: Right raises X, Left lowers it.
        self.ram[T731_X] = T731_MIDDLE
        self.frame = 0

    def _do_connect(self) -> Capabilities:
        caps = frozenset(c for c in Capability if self.screens or c is not Capability.SCREEN)
        # T-736: a third button that does nothing, so that X is not a byte every button changes
        # (the lab leaves those out as a copy of the pad) and the sign of play can be found.
        buttons = (T731_LEFT, T731_RIGHT, T731_IDLE)
        return Capabilities(caps, (MemoryRegion("RAM", 16, True),), buttons)

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return T731_GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        for _ in range(count):
            self._tick()
            self.frame += 1
            self.played += 1

    def _tick(self) -> None:
        ram = self.ram
        if ram[T731_OVER]:  # T-736: the game is over; nothing moves until it starts over
            ram[T731_OVER] -= 1
            if ram[T731_OVER] == 0:
                ram[T731_LEVEL] = ram[T731_TIME_LO] = ram[T731_TIME_HI] = 0
                ram[T731_X], ram[T731_LIVES] = T731_MIDDLE, 3
            return
        step = (T731_RIGHT in self.held) - (T731_LEFT in self.held)
        ram[T731_X] = min(max(ram[T731_X] + step, 0), 200)
        if ram[T731_HEALTH] == 0:
            if (self.frame - ram[T731_OUT_AT]) % 256 < T731_DEATH:
                return
            ram[T731_LIVES] = max(ram[T731_LIVES] - 1, 0)
            ram[T731_HEALTH] = 3
            if ram[T731_LIVES] == 0:  # the game is over, then starts over (T-736)
                ram[T731_OVER] = T731_GAME_OVER
            return
        time = (ram[T731_TIME_LO] | ram[T731_TIME_HI] << 8) + 1
        if self.ends and time >= T731_LENGTH:
            ram[T731_LEVEL] += 1
            time = 0
        ram[T731_TIME_LO], ram[T731_TIME_HI] = time & 0xFF, time >> 8
        if self.frame % T731_CYCLE in T731_HITS:
            ram[T731_HEALTH] -= 1
            if ram[T731_HEALTH] == 0:
                ram[T731_OUT_AT] = self.frame % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.ram[address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.ram[address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(4, 4, bytes([self.ram[T731_LEVEL] * 85 % 256]) * 48)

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
        self._reset()


T731_LEVEL_VALUE = "RAM 0x0003"  # the level byte, as the lab names it
T731_PROGRESS = f"progress: {T731_LEVEL_VALUE}"
T731_FOUND_CLAIM = (
    "goes up only when the screen changes scene (2 times), otherwise holds still, and only drops "
    "back to its start (0 times): it looks like progress"
)


def t731_after_step_2(game: LongLevel) -> tuple[list[str], Notebook, list[list[Finding]]]:
    """Run the demonstration on ``game`` until step 2 is said: what was said, the notebook, and
    the notebook's findings after each step."""
    said: list[str] = []
    books: list[Notebook] = []
    seen: list[list[Finding]] = []

    def look(book: Notebook) -> None:
        books.append(book)
        seen.append(list(book))
        if len(said) == 2:
            raise EnoughError

    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    with pytest.raises(EnoughError):
        demonstrate(game, settings=T731_SETTINGS, say=said.append, look=look)
    return said, books[-1], seen


def t731_named(book: Notebook) -> None:
    """Step 2 named lives and health from the lab's own play, and saw no level end."""
    lives, health = book.get("role: lives"), book.get("role: health")
    assert lives is not None
    assert health is not None
    assert lives.claim == "RAM 0x0002 is lives: it goes down when RAM 0x0001 runs out"
    assert health.claim == "RAM 0x0001 is health: when it runs out, RAM 0x0002 goes down"
    assert not [f for f in book if f.subject.startswith("progress: ")]
    level = book.get(END_OF_LEVEL)
    assert level is not None
    assert level.claim == "not found yet: no level was seen to end"


def test_t731_ac1_with_no_progress_value_step_3s_play_finds_the_level_end() -> None:
    """AC 1: with no progress value named, reach_further plays with infinite lives, finds the
    level byte going up with a scene change in that play, records it as step 2 would but found
    with cheats, and returns REACHED_NEW with it."""
    assert T731_SETTINGS.explore_frames < T731_LENGTH  # longer than step 2's plain plays
    game = LongLevel()
    said, book, _ = t731_after_step_2(game)
    t731_named(book)
    assert said[1].splitlines()[0] == "2. Map lives, health, position and progress: done"
    frame, ram = game.current_frame(), bytes(game.ram)
    findings = {f.subject: f for f in book}
    engine = CheatEngine(game)
    reach = reach_further(game, engine, book, frames=1200, inputs=T731_PLAY)  # T-736
    assert reach.outcome is ReachOutcome.REACHED_NEW
    assert reach.outcome.value == "reached a part of the game not reached before"
    assert reach.cheat is not None
    assert reach.cheat.id == "infinite-lives"
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.recorded == (T731_PROGRESS,)
    assert reach.before == {}
    assert reach.after == {T731_LEVEL_VALUE: 2}
    assert reach.new == {}
    assert reach.frames == 1200
    assert sum(len(r) - 1 for r in reach.recordings) == 1200
    assert not reach.counts
    found = book.get(T731_PROGRESS)
    assert found is not None
    assert found.claim == T731_FOUND_CLAIM
    assert found.confidence is Confidence.HIGH
    assert found.found_with_cheats
    assert all(e.with_cheats for e in found.evidence)
    assert [e.summary for e in found.evidence] == [
        "at frame 540 RAM 0x0003 went from 0 to 1, with a scene change at frame 540",
        "at frame 1070 RAM 0x0003 went from 1 to 2, with a scene change at frame 1072",
    ]
    assert [dict(e.details) for e in found.evidence] == [
        {
            "kind": "progress",
            "region": "RAM",
            "address": T731_LEVEL,
            "size": 1,
            "order": None,
            "before": before,
            "after": before + 1,
        }
        for before in (0, 1)
    ]
    # nothing else recorded, nothing else changed; the game put back, every cheat off
    # Updated on purpose by T-736: the lives cheat's test is recorded too (old: nothing else).
    # Updated on purpose by T-743: and what its play without the cheat spent (old: only the
    # progress and the lives test were left aside).
    tested = f"{LIVES_TEST}RAM 0x0002"
    assert book.get(SPENT) is not None
    left = (T731_PROGRESS, tested, SPENT)
    assert {f.subject: f for f in book if f.subject not in left} == findings
    assert (game.current_frame(), bytes(game.ram)) == (frame, ram)
    assert not engine.any_on
    # the control: the same moment played as long without the cheat never ends a level
    game.set_buttons([])
    for _ in range(1200):
        game.advance_frames(1)
        assert game.ram[T731_LEVEL] == 0


# Updated on purpose by T-734: the practice line comes first (old: "reached ..." came first).
# Updated on purpose by T-736: the lives values tried are said after the cheat.
# Updated on purpose by T-743: the practice line's words (old: "practised 3 attempts: attempt
# score from 10.36 to 10.36"); its scores are compared hidden, as before.
# Updated on purpose by T-753b: step 3 plays on with the lives cheat in one unbroken play (the
# `level_frames` of T731_SETTINGS) and names the level's end from it; no recheck without cheats.
# Old, after the practice line: "reached a part of the game not reached before", the cheat's
# two lines, "found with infinite lives: RAM 0x0003 goes up with a scene change (2 times)",
# "what that showed, checked again with a long play and no cheats:", "progress: a level ends
# when RAM 0x0003 goes up with a scene change (seen 2 times) [high, 2 pieces of evidence] (seen
# only with cheats on)".
T731_STEP_3 = """3. Make an infinite-lives cheat, test it, and reach somewhere new with it: done
   practised 3 attempts: the network's game part went from S to S on average (first and last \
10 of 3 attempts), best S; with the bonus for new places, which shrinks as fewer places are new, \
its attempt score went from S to S
   cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)
   lives values tried for the infinite-lives cheat: RAM 0x0002 (kept the game going)
   found with the cheat on: a level ends when RAM 0x0003 goes up with a burst of screen change \
(seen 4 times in one unbroken play of 2,400 frames)"""
T731_LEVEL_CLAIM = (  # T-753b (old: "a level ends when RAM 0x0003 goes up with a scene change
    # (seen 2 times)")
    "a level ends when RAM 0x0003 goes up with a burst of screen change (seen 4 times in one "
    "unbroken play of 2,400 frames)"
)


def test_t731_ac2_the_whole_demonstration_chooses_the_level_end_from_it_and_goes_on() -> None:
    """AC 2: through the whole demonstration, step 3 is done, the end-of-level signal is chosen
    from the value it found (marked with cheats), and step 4 is reached."""
    game = LongLevel()
    game.connect()
    bring_to_play(game)  # T-751b: the test stands in for the user
    demo = demonstrate(game, settings=T731_SETTINGS)
    assert demo.notebook is not None
    t2 = demo.steps[1].text().splitlines()
    assert t2[0] == "2. Map lives, health, position and progress: done"
    assert t2[4] == "   buttons that stop the game: no button stops the game"
    assert t2[5] == AWAY_LINE  # T-748d4: its line; the progress line was t2[8]
    # T-748d5: its line (no value fell at two or more of the times control was lost: this game's
    # lives start over at a game over); the progress line was t2[9]
    assert t2[6].startswith(f"{SETBACK_LINE}not found: no value fell at two or more of the ")
    assert t2[10] == (
        "   progress: not found yet: no level was seen to end [unknown, 1 piece of evidence]"
    )
    assert scores_hidden([demo.steps[2].text()]) == scores_hidden([T731_STEP_3])
    assert demo.steps[2].outcome is StepOutcome.DONE
    level = demo.notebook.get(END_OF_LEVEL)
    assert level is not None
    assert level.claim == T731_LEVEL_CLAIM  # T-753b: the unbroken play's claim
    assert level.confidence is Confidence.HIGH
    assert level.found_with_cheats
    assert {e.details["value_subject"] for e in level.evidence} == {T731_LEVEL_VALUE}
    # Updated on purpose by T-753b: the level's end is named from the unbroken play itself, each
    # rise once (was: a "progress: RAM 0x0003" finding with the claim T731_FOUND_CLAIM, its 2
    # rises once each, found with cheats and not contradicted by a recheck without cheats; that
    # finding and the recheck are not made on this path).
    assert len(level.evidence) == 4
    assert all(e.with_cheats for e in level.evidence)
    assert demo.notebook.get(T731_PROGRESS) is None
    # step 4 reached and done; step 5 can't judge a level end seen only with cheats
    assert demo.steps[3].text() == (
        "4. Turn all cheats off and verify they are off: done\n"
        "   every cheat is off, nothing runs before frames, and nothing has been written since"
    )
    assert demo.steps[4].text().splitlines()[1] == (
        "   attempt 1 (looking 2 moves ahead, keeping 3): can't be judged: finish a level: the "
        f"lab has seen a level end only with cheats on, not yet without ({T731_LEVEL_CLAIM})"
    )  # T-753b: the same verdict and words, with the new claim


# Updated on purpose by T-734: the practice line first, and the frames played are said (old:
# "no level end seen, even with infinite lives"). Updated on purpose by T-736: the lives values
# tried are said after the cheat.
T731_NO_END = """3. Make an infinite-lives cheat, test it, and reach somewhere new with it: not done
   practised 3 attempts: the network's game part went from S to S on average (first and last \
10 of 3 attempts), best S; with the bonus for new places, which shrinks as fewer places are new, \
its attempt score went from S to S
   cheat: infinite lives: keep RAM 0x0002 (lives) at 3, its highest seen value (works)
   lives values tried for the infinite-lives cheat: RAM 0x0002 (kept the game going)
   no level end seen in 2,400 frames of one unbroken play, even with the cheat on"""
# Updated on purpose by T-753b: the unbroken play's line last (old: "no level end seen in 1200
# frames, even with infinite lives" after the practice line).


def test_t731_ac3_where_no_level_ever_ends_it_plays_and_says_so() -> None:
    """AC 3: where no level ever ends, reach_further plays all its frames and records nothing:
    NO_LEVEL_END; step 3 is not done and says so."""
    game = LongLevel(ends=False)
    _, book, _ = t731_after_step_2(game)
    t731_named(book)
    findings = list(book)
    reach = reach_further(game, CheatEngine(game), book, frames=1200, inputs=T731_PLAY)  # T-736
    assert reach.outcome is ReachOutcome.NO_LEVEL_END
    assert reach.outcome.value == "no level end seen, even with infinite lives"
    assert reach.cheat is not None
    assert reach.cheat.status is CheatStatus.WORKS
    assert reach.frames == 1200
    assert sum(len(r) - 1 for r in reach.recordings) == 1200  # played them all
    assert (reach.before, reach.after, reach.new, reach.recorded) == ({}, {}, {}, ())
    # Updated on purpose by T-736: only the lives cheat's test is recorded (old: nothing).
    # Updated on purpose by T-743: and what its play without the cheat spent (old: only the
    # lives test's findings were left aside).
    assert book.get(SPENT) is not None
    assert [f for f in book if not f.subject.startswith(LIVES_TEST) and f.subject != SPENT] == (
        findings
    )
    # the whole demonstration: step 3 says it, records only the step's own findings
    game = LongLevel(ends=False)
    _, _, seen = t731_after_step_2(game)
    after_2 = {f.subject: f for f in seen[-1]}
    game = LongLevel(ends=False)
    game.connect()
    steps: list[list[Finding]] = []
    bring_to_play(game)  # T-751b: the test stands in for the user
    demo = demonstrate(game, settings=T731_SETTINGS, look=lambda b: steps.append(list(b)))
    assert {f.subject: f for f in steps[1]} == after_2  # step 2 as when stopped there
    assert scores_hidden([demo.steps[2].text()]) == scores_hidden([T731_NO_END])
    assert demo.steps[2].outcome is StepOutcome.NOT_DONE
    assert [s.outcome for s in demo.steps[3:]] == [StepOutcome.SKIPPED] * 4
    added = {f.subject for f in steps[2]} - set(after_2)
    changed = {f.subject for f in steps[2] if f.subject in after_2 and after_2[f.subject] != f}
    # Updated on purpose by T-734: step 3 records its two practices (was: nothing added)
    # Updated on purpose by T-736: and the lives cheat's test (was: the two practices).
    # Updated on purpose by T-743: and what its play without the cheat spent (was: the two
    # practices and the lives test).
    # Updated on purpose by T-753b: the network does not play with the cheat (was: and
    # PRACTICE_WITH_CHEATS).
    assert (added, changed) == (
        {PRACTICE, f"{LIVES_TEST}RAM 0x0002", SPENT},
        set(),
    )
