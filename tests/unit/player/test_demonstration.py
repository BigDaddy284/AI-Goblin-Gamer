"""The first working demonstration, DESIGN.md §10 (T-512e)."""

from __future__ import annotations

import hashlib
import itertools
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace

import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.challenges import Outcome
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.player import PlayerAI, demonstration, imagining, moves
from ai_goblin_gamer.player.demonstration import (
    CHEATS_OFF,
    LEARN_WITH_CHEATS,
    PLAY_CLEAN,
    SCOUT_WITH_CHEATS,
    SHOW_REFUSAL,
    TITLES,
    DemoSettings,
    StepOutcome,
    demonstrate,
)
from ai_goblin_gamer.understanding import (
    ESCAPES,
    PLAY_START,
    TOGETHER,
    Confidence,
    ControlEffect,
    Evidence,
    Finding,
    Notebook,
    PlayStart,
    Press,
    Together,
    learn_together,
    reach_play,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512e0000")
SMALL = DemoSettings(
    explore_frames=60, limit_frames=20, reach_frames=60, attempt_frames=60, tries=1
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

    result = demonstrate(game, say=said.append, look=look, decide=decide)
    report = result.report()
    assert "button(s) to reach play (frame " in result.steps[1].text()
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
    result = demonstrate(game, settings=SMALL)
    outcomes = [s.outcome for s in result.steps]
    assert outcomes == [StepOutcome.DONE, StepOutcome.NOT_DONE] + [StepOutcome.SKIPPED] * 5
    assert "lives: not found" in result.steps[1].text()
    assert "what gets out of a hit: not measured (no value is named" in result.steps[1].text()
    # T-628a: it says play itself was not found, not that it pressed 0 buttons to reach it.
    assert (
        "play was not found: no button steers the game at any moment the lab reached from "
        "power-on; mapped from frame 0 all the same"
    ) in result.steps[1].text()
    assert "to reach play" not in result.steps[1].text()
    # T-630b: one button can't be held together with another, and the step says so.
    assert result.steps[1].text().splitlines()[2].strip() == (
        "buttons held together: the pad has fewer than two buttons, so there is none"
    )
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
    quiet = demonstrate(PracticeAdapter(7), settings=SMALL)
    decided: list[str] = []
    told = demonstrate(PracticeAdapter(7), settings=SMALL, decide=decided.append)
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
    result = demonstrate(Still(), settings=SMALL, look=looked.append)
    assert result.notebook is not None
    assert looked == [result.notebook] * len(TITLES)


def test_an_error_mid_way_is_reported_not_raised() -> None:
    class Broken(Still):
        def _do_power_on(self) -> None:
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

    with pytest.raises(EnoughError):
        demonstrate(game, settings=SMALL, say=said.append, look=look, **parts)  # type: ignore[arg-type]
    return said, books[-1]


def test_a_first_run_records_how_play_starts_and_started_from_nothing() -> None:
    said, book = through_step_2(PracticeAdapter(13))
    start = book.get(PLAY_START)
    assert start is not None
    assert start.confidence is Confidence.CONFIRMED
    assert len(start.evidence) == 1  # the search itself
    way = PlayStart.from_finding(start)
    assert way is not None
    assert way.found
    assert said[1].splitlines()[1].strip() == (
        f"started from power-on and pressed {len(way.presses)} button(s) to reach play "
        f"(frame {way.reached.number})"
    )
    assert book.started_empty


def test_a_run_given_what_was_kept_follows_the_kept_way_in_without_searching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, first = through_step_2(PracticeAdapter(13))
    kept = first.get(PLAY_START)
    assert kept is not None
    way = PlayStart.from_finding(kept)
    assert way is not None

    def no_search(*_: object, **__: object) -> PlayStart:
        raise AssertionError("the way into play was searched for again")

    monkeypatch.setattr(demonstration, "reach_play", no_search)
    result = demonstrate(PracticeAdapter(13), known=first)
    assert result.complete, result.report()  # every step, as on a first run
    assert result.steps[1].text().splitlines()[1].strip() == (
        f"started from power-on and followed the way into play kept from before "
        f"({len(way.presses)} button(s), frame {way.reached.number}): the same buttons steer "
        "the game there"
    )
    book = result.notebook
    assert book is not None
    start = book.get(PLAY_START)
    assert start is not None
    assert start.evidence[:-1] == kept.evidence  # the search, from the session that made it
    assert dict(start.evidence[-1].details) == {"retraced": True}  # and this session's check
    assert PlayStart.from_finding(start) == way
    # It did not start from nothing, and no run judged with this notebook may say it did.
    assert not book.started_empty
    assert result.run is not None
    assert result.run.proven
    assert first.get(PLAY_START) == kept  # what it was handed is left as it was


def kept_that_doesnt_serve(what: str, first: Notebook) -> Notebook:
    start = first.get(PLAY_START)
    assert start is not None
    way = PlayStart.from_finding(start)
    assert way is not None
    known = Notebook(GAME if what == "another game's" else first.game)
    if what == "nothing about the start":
        known.record(next(f for f in first if f.subject != PLAY_START))
    elif what == "a damaged start":
        broken = replace(start.evidence[0], details={"presses": [{"button": "Start"}]})
        known.record(Finding(PLAY_START, start.claim, start.confidence, (broken,)))
    elif what == "a way that no longer leads there":
        known.record(replace(way, reached=Frame(way.reached.number + 1)).to_finding())
    elif what == "a start that was not found":
        known.record(replace(way, presses=()).to_finding())
    elif what == "a start with no way recorded":
        seen = Evidence(start.evidence[0].kind, "it started somehow", trials=1)
        known.record(Finding(PLAY_START, start.claim, Confidence.MEDIUM, (seen,)))
    else:
        known.record(start)  # the right finding, in another game's notebook
    return known


@pytest.mark.parametrize(
    "what",
    [
        "another game's",
        "nothing about the start",
        "a damaged start",
        "a way that no longer leads there",
        "a start that was not found",
        "a start with no way recorded",
    ],
)
def test_kept_knowledge_that_doesnt_serve_is_passed_over_and_the_search_is_made(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, what: str
) -> None:
    caplog.set_level(logging.INFO, logger="ai_goblin_gamer")
    _, first = through_step_2(PracticeAdapter(13))
    known = kept_that_doesnt_serve(what, first)
    searched: list[int] = []

    def noted(adapter: EmulatorAdapter) -> PlayStart:
        searched.append(adapter.current_frame().number)
        return reach_play(adapter)

    monkeypatch.setattr(demonstration, "reach_play", noted)
    said, book = through_step_2(PracticeAdapter(13), known=known)
    assert searched == [0]  # searched for, from power-on
    assert "button(s) to reach play (frame " in said[1]
    assert "kept from before" not in said[1]
    start = book.get(PLAY_START)
    assert start == first.get(PLAY_START)  # this run's own search, the same as the first's
    assert book.started_empty  # nothing kept was used
    told = "the way into play kept from before no longer leads there" in caplog.text
    assert told == (what == "a way that no longer leads there")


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
    assert said[1].splitlines()[2].strip() == f"buttons held together: {found.claim()}"
    assert said[1].splitlines()[2].strip().startswith("buttons held together: held for 20 ")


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
    explore_frames=605, limit_frames=20, reach_frames=1500, attempt_frames=1500, tries=1
)


def exploring(play: int, frames: int, told: Sequence[int]) -> list[str]:
    """What one exploring play says: as it starts, then at each frame in ``told``."""
    head = f"step 2 of 7: playing to explore, play {play} of 2"
    return [head, *(f"{head}, frame {n} of {frames}" for n in told)]


EVERY_NOW = [
    "step 1 of 7: connecting to the emulator",
    "step 2 of 7: finding the way into play",
    "step 2 of 7: learning what each button does",
    "step 2 of 7: learning what buttons do together",
    *exploring(1, 605, [*range(30, 601, 30), 605]),
    *exploring(2, 605, [*range(30, 601, 30), 605]),
    "step 2 of 7: naming lives, health, position and progress",
    "step 2 of 7: testing limits with cheats",
    "step 2 of 7: measuring what running out costs",
    "step 2 of 7: measuring what gets out of a hit",
    "step 3 of 7: scouting further with a cheat",
    "step 3 of 7: checking again without cheats",
    "step 4 of 7: turning every cheat off and checking",
    "step 5 of 7: playing the challenge",
    "step 6 of 7: replaying the run with the cheat on",
    "step 7 of 7: replaying the run to prove it",
]


def test_every_now_text_of_a_whole_demonstration() -> None:
    """T1 (AC 1): the whole list, in order, on a demonstration where every step is done."""
    texts: list[str] = []
    result = demonstrate(PracticeAdapter(13), settings=WHOLE, now=texts.append)
    assert result.complete, result.report()
    assert texts == EVERY_NOW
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
    "step 2 of 7: finding the way into play": "work: reach_play",
    "step 2 of 7: learning what each button does": "work: learn_controls",
    "step 2 of 7: learning what buttons do together": "work: learn_together",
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
        "reach_play",
        "learn_controls",
        "learn_together",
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
    result = demonstrate(
        Connecting(13, heard),
        settings=WHOLE,
        now=lambda text: heard.append(f"now: {text}"),
        say=lambda text: heard.append(f"say: {text[0]}"),
    )
    assert result.complete, result.report()
    nows = [e.removeprefix("now: ") for e in heard if e.startswith("now: ")]
    assert nows == EVERY_NOW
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
    result = demonstrate(Still(), settings=SMALL, now=texts.append)
    assert [s.outcome for s in result.steps][:2] == [StepOutcome.DONE, StepOutcome.NOT_DONE]
    assert texts == [
        "step 1 of 7: connecting to the emulator",
        "step 2 of 7: finding the way into play",
        "step 2 of 7: learning what each button does",
        *SMALL_EXPLORING,
        "step 2 of 7: naming lives, health, position and progress",
        "step 2 of 7: testing limits with cheats",
        "step 2 of 7: measuring what running out costs",
        "step 2 of 7: measuring what gets out of a hit",
    ]


def test_a_run_stopped_by_an_error_says_only_the_work_it_started() -> None:
    """T3 (AC 2): an error before the way into play is looked for: only connecting was said."""

    class Broken(Still):
        def _do_power_on(self) -> None:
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
    texts: list[str] = []
    demonstrate(Still(), settings=SMALL, now=texts.append)
    assert "step 2 of 7: learning what each button does" in texts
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


def test_saying_what_it_is_doing_costs_nothing() -> None:
    """T10 (AC 8): the same requests and frames with and without ``now``."""
    quiet, told = Counted(13), Counted(13)
    plain = demonstrate(quiet, settings=WHOLE)
    texts: list[str] = []
    said = demonstrate(told, settings=WHOLE, now=texts.append)
    assert texts == EVERY_NOW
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
MAIN_STEPS = "cf3b0d70ca6f00aaf2ae682b594c57cb0b6ff6943bdb053c27c9e8b6654ed164"
MAIN_FINDINGS = "886ed3ac444d522b7977d37d92a5816c4e258ed337f71cbed3aae5ec7b2c0d38"
MAIN_FINDING_COUNT = 53
MAIN_PLAYED = 17746
MAIN_REQUESTS = {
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


def test_t5_steps_findings_frames_and_requests_as_on_main() -> None:
    """T5 (AC 5): the log line changes nothing the demonstration says, records or asks for."""
    game = Counted(13)
    demo = demonstrate(game, settings=SMALL)
    assert demo.notebook is not None
    findings = [f"{f.subject}\t{f.claim}" for f in demo.notebook]
    assert [s.number for s in demo.steps] == list(range(1, 8))
    assert digest([s.text() for s in demo.steps]) == MAIN_STEPS
    assert len(findings) == MAIN_FINDING_COUNT
    assert digest(findings) == MAIN_FINDINGS
    assert not any(BY_REGION.strip() in f for f in findings)  # a log line, never a finding
    assert game.played == MAIN_PLAYED
    assert dict(game.requests) == MAIN_REQUESTS
