"""Carrying a move on while it goes well (T-705), against the scripted side-scroller in
tests/helpers/scroller_game.py, and with a scripted ``think_ahead`` for the limits.

After a full search has chosen a move, the player asks only whether holding the same move again,
``depth`` moves on, still goes well (the same horizon, the same guards), and holds it without a
full search when it does.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import pytest
from scroller_game import (
    ENEMIES,
    HEALTH,
    JUMP,
    MODE,
    NO_DAMAGE,
    RIGHT,
    Scroller,
    connected,
    lab_notebook,
)

import ai_goblin_gamer.player.player as player_module
from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.challenges import CountedRun, play_counted_run, prove_counted_run
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Option, PlayerAI, PlayerSettings
from ai_goblin_gamer.player.player import CARRY_SHARE
from ai_goblin_gamer.player.thinking import Evaluate, Plan, imagining, watching_thoughts
from ai_goblin_gamer.understanding import Condition, Goal, Notebook, PlayRule, RuleBook, Watched

# --- the scroller's no-damage counted run ---------------------------------------------------


class Counting(Scroller):
    """The scroller, counting the frames played while the lab imagines futures."""

    def __init__(self) -> None:
        super().__init__()
        self.imagined = 0

    def _do_advance_frames(self, count: int) -> None:
        if imagining():
            self.imagined += count
        super()._do_advance_frames(count)


def counting() -> Counting:
    game = Counting()
    game.connect()
    return game


@dataclass(frozen=True, slots=True)
class Played:
    run: CountedRun
    futures: int  # imagined futures, over every plan made
    imagined: int  # frames played while imagining
    player: PlayerAI


def play(settings: PlayerSettings, game: Counting | None = None) -> Played:
    game = counting() if game is None else game
    notebook = lab_notebook(game)
    game.imagined = 0
    plans: list[Plan] = []
    lab = PlayerAI(game, notebook, NO_DAMAGE, settings=settings)
    with watching_thoughts(plans.append):
        run = play_counted_run(game, CheatEngine(game), notebook, NO_DAMAGE, lab)
    return Played(run, sum(p.futures for p in plans), game.imagined, lab)


# Taken on main at 52fa479, before any change of T-705: the same counted run (power-on, the
# scroller's lab notebook, NO_DAMAGE, PlayerAI with PlayerSettings()), its inputs grouped as
# (buttons held, frames in a row), and the futures imagined over every plan, summed from a
# watching_thoughts listener. 251 frames, 32 full searches.
MAIN_INPUTS = (
    (("Right", "Start"), 8),
    (("Jump", "Right"), 8),
    (("Right",), 56),
    (("Jump", "Right"), 8),
    (("Right",), 48),
    (("Jump", "Right"), 8),
    (("Right",), 8),
    (("Jump", "Right"), 8),
    (("Right",), 56),
    (("Jump", "Right"), 8),
    (("Right",), 32),
    (("Jump", "Right"), 3),
)
MAIN_FUTURES = 1408
MAIN_THOUGHTS = 32


def test_without_carrying_on_the_player_plays_exactly_as_before() -> None:
    """T1 (AC 1): with carry_on off, the same inputs and the same futures as on main."""
    played = play(PlayerSettings(carry_on=False))
    expected = [names for names, frames in MAIN_INPUTS for _ in range(frames)]
    assert [tuple(sorted(step)) for step in played.run.inputs] == expected
    assert played.futures == MAIN_FUTURES
    assert played.player.thoughts == MAIN_THOUGHTS
    assert played.player.carries == 0
    assert played.run.passed


@dataclass(frozen=True, slots=True)
class Decision:
    pos: int
    carried_before: int  # moves carried in a row when it was made
    could_carry: bool  # nothing but the line itself stood in the way of carrying on
    hurts: bool | None  # holding the last full search's move, depth moves on, costs health
    carried: bool  # it carried on (else it made a full search)


def holding_hurts(game: Scroller, move: Option, depth: int) -> bool:
    """On a copy of the game as it is now: does holding ``move`` for ``depth`` moves cost health?"""
    copy = Scroller()
    copy.connect()
    copy.ram[:] = game.ram
    copy.frame = game.frame
    before = copy.ram[HEALTH]
    for held in move.steps * depth:
        copy.set_buttons(held)
        copy.advance_frames(1)
    return copy.ram[HEALTH] < before


class Watching:
    """The player as the counted run calls it, noting each decision it makes."""

    def __init__(self, game: Scroller, lab: PlayerAI) -> None:
        self.game, self.lab = game, lab
        self.decisions: list[Decision] = []
        self.health: list[int] = []

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        lab, game = self.lab, self.game
        self.health.append(game.ram[HEALTH])
        if lab.queue:
            return lab(record)
        last, best = lab._last_choice, lab._last_best
        could = (
            last is not None
            and best is not None
            and best > 0
            and lab.carried < lab.settings.carry_most
        )
        hurts = None if last is None else holding_hurts(game, last, lab.settings.depth)
        before, carried_before = lab.carries, lab.carried
        chosen = lab(record)
        self.decisions.append(
            Decision(game.pos, carried_before, could, hurts, lab.carries > before)
        )
        return chosen


def test_carrying_stops_where_holding_on_would_cost_health() -> None:
    """T2 (AC 2): walking toward an enemy, it stops carrying at the move where holding on
    would cost health within depth moves, searches there, is never hurt, and the replay
    proves the run."""
    game = connected()
    notebook = lab_notebook(game)
    engine = CheatEngine(game)
    settings = PlayerSettings()
    lab = PlayerAI(game, notebook, NO_DAMAGE, settings=settings)
    watching = Watching(game, lab)
    run = play_counted_run(game, engine, notebook, NO_DAMAGE, watching)
    decisions = watching.decisions
    assert lab.carries > 0  # it did carry moves on
    # A carried move never was one that holding on would have hurt.
    assert all(d.hurts is False for d in decisions if d.carried)
    # Wherever carrying was open but holding on would cost health, it made a full search.
    stops = [d for d in decisions if d.could_carry and d.hurts]
    assert stops
    assert all(not d.carried for d in stops)
    # At least once it was carrying (walking) when an enemy came within reach of holding on.
    reach = settings.depth * settings.move_frames * 2  # two position a frame
    walking = [d for d in stops if d.carried_before > 0]
    assert walking
    assert all(any(0 < e - d.pos <= reach + game.enemy_width for e in ENEMIES) for d in walking)
    # Never hurt, the run passed and the replay proves it.
    assert all(b >= a for a, b in itertools.pairwise(watching.health))
    assert game.ram[HEALTH] == 3
    assert run.passed, run.verdict.reason
    assert any("Jump" in step for step in run.inputs)  # it jumped the enemies, not walked in
    assert len(game.write_log) == 0  # nothing written while thinking
    proven = prove_counted_run(game, engine, notebook, run)
    assert proven.proven, proven.proof


# --- the limits, with a scripted think_ahead -------------------------------------------------


@dataclass(frozen=True, slots=True)
class Call:
    options: tuple[Option, ...]
    depth: int
    beam: int

    @property
    def carrying(self) -> bool:
        return len(self.options) == 1  # the one line of the move carried on


class Script:
    """Stands in for think_ahead: a full search chooses ``choose(options)`` with score
    ``best``; carrying's one line scores ``line``. Notes every call."""

    def __init__(
        self,
        *,
        best: float | Callable[[], float],
        line: float,
        choose: Callable[[Sequence[Option]], Option] | None = None,
    ) -> None:
        self.best, self.line = best, line
        self.choose = choose if choose is not None else (lambda options: options[2])
        self.calls: list[Call] = []

    def __call__(
        self,
        adapter: EmulatorAdapter,
        options: Sequence[Option],
        evaluate: Evaluate,
        *,
        depth: int = 2,
        beam: int = 3,
    ) -> Plan:
        call = Call(tuple(options), depth, beam)
        self.calls.append(call)
        if call.carrying:
            return Plan(options[0], self.line, (options[0].name,) * depth, depth, "scripted")
        chosen = self.choose(options)
        best = self.best() if callable(self.best) else self.best
        return Plan(chosen, best, (chosen.name,), len(options), "scripted")

    @property
    def kinds(self) -> list[str]:
        return ["carry" if c.carrying else "full" for c in self.calls]


def record(mode: int = 1) -> FrameRecord:
    ram = bytearray(16)
    ram[MODE] = mode
    return FrameRecord(Frame(0), frozenset(), {"RAM": bytes(ram)})


def scripted(
    monkeypatch: pytest.MonkeyPatch,
    script: Script,
    settings: PlayerSettings,
    *,
    book: RuleBook | None = None,
) -> PlayerAI:
    game = connected()
    notebook = Notebook(game.game_id())
    monkeypatch.setattr(player_module, "think_ahead", script)
    return PlayerAI(game, notebook, NO_DAMAGE, settings=settings, book=book)


def moves_made(lab: PlayerAI, count: int) -> list[frozenset[Button]]:
    """Call the player at the start of ``count`` moves (one frame each: move_frames=1)."""
    held = []
    for _ in range(count):
        chosen = lab(record())
        assert chosen is not None
        held.append(frozenset(chosen))
    return held


ONE = PlayerSettings(move_frames=1)  # one frame a move: each call is a decision


def test_never_more_than_carry_most_moves_in_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """T3 (AC 3): at most carry_most (8 by default) moves carried in a row, then a full
    search; the count starts again after it."""
    assert ONE.carry_most == 8
    script = Script(best=10.0, line=10.0)
    lab = scripted(monkeypatch, script, ONE)
    moves_made(lab, 20)
    assert script.kinds == (["full"] + ["carry"] * 8) * 2 + ["full", "carry"]
    assert lab.thoughts == 3
    assert lab.carries == 17
    assert lab.carried == 1
    # Each carried line is the chosen move alone, over the full horizon, one future kept.
    chosen = lab.options[2]
    for call in script.calls:
        if call.carrying:
            assert call.options == (chosen,)
            assert call.depth == ONE.depth
            assert call.beam == 1
        else:
            assert call.depth == ONE.depth
            assert call.beam == ONE.beam
    script = Script(best=10.0, line=10.0)
    three = scripted(monkeypatch, script, PlayerSettings(move_frames=1, carry_most=3))
    moves_made(three, 9)
    assert script.kinds == ["full", "carry", "carry", "carry"] * 2 + ["full"]


@pytest.mark.parametrize("best", [0.0, -5.0])
def test_never_carries_after_a_best_of_zero_or_less(
    monkeypatch: pytest.MonkeyPatch, best: float
) -> None:
    """T4 (AC 3): after a full search whose best score was 0 or less, the next move is a
    full search again, however well the line would go."""
    script = Script(best=best, line=100.0)
    lab = scripted(monkeypatch, script, ONE)
    moves_made(lab, 5)
    assert script.kinds == ["full"] * 5
    assert lab.carries == 0
    # Just above 0, it carries on: the bound is the score, not the test.
    script = Script(best=0.001, line=0.001)
    lab = scripted(monkeypatch, script, ONE)
    moves_made(lab, 3)
    assert script.kinds == ["full", "carry", "carry"]


def test_a_play_rules_move_is_never_carried(monkeypatch: pytest.MonkeyPatch) -> None:
    """T5 (AC 3): when the full search chose a play rule's move, the next move is chosen by
    a full search; when it chose one of the player's own, that one is carried."""
    game_book = RuleBook(connected().game_id())
    health = Watched("RAM 0x0001", "RAM", HEALTH)
    actions = {"leap": (("Jump", "Right"),), "walk": (("Right",),)}
    playing = Condition("RAM", MODE, frozenset({1}))
    rule = PlayRule("rule-1", health, Goal.KEEP, "leap", ("walk",), actions, ("x",), (playing,))
    game_book.add(rule, "test")
    picks = iter(["rule-1: leap", "rule-1: leap", "hold Right"])

    def choose(options: Sequence[Option]) -> Option:
        name = next(picks)
        return next(o for o in options if o.name == name)

    script = Script(best=10.0, line=10.0, choose=choose)
    lab = scripted(monkeypatch, script, ONE, book=game_book)
    held = moves_made(lab, 4)
    assert held == [
        frozenset({JUMP, RIGHT}),
        frozenset({JUMP, RIGHT}),
        frozenset({RIGHT}),
        frozenset({RIGHT}),
    ]
    # No line was even imagined after the rule's move: the move after it was searched.
    assert script.kinds == ["full", "full", "full", "carry"]
    assert any(o.name == "rule-1: leap" for o in script.calls[0].options)  # the rule's move
    assert script.calls[3].options == (next(o for o in lab.options if o.name == "hold Right"),)
    assert lab.carries == 1


def test_carrying_stops_below_half_the_last_best(monkeypatch: pytest.MonkeyPatch) -> None:
    """T6 (AC 3): the line must score at least CARRY_SHARE (half) of the last full search's
    best; just below, a full search is made."""
    assert CARRY_SHARE == 0.5
    script = Script(best=10.0, line=5.0)
    lab = scripted(monkeypatch, script, ONE)
    moves_made(lab, 3)
    assert script.kinds == ["full", "carry", "carry"]
    script = Script(best=10.0, line=4.999)
    lab = scripted(monkeypatch, script, ONE)
    moves_made(lab, 3)
    # Each time the line was imagined, fell short, and the full search was made after it.
    assert script.kinds == ["full", "carry", "full", "carry", "full"]
    assert lab.carries == 0
    assert lab.thoughts == 3


def test_a_line_that_breaks_a_guard_is_never_carried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Call] = []

    def broken(
        adapter: EmulatorAdapter,
        options: Sequence[Option],
        evaluate: Evaluate,
        *,
        depth: int = 2,
        beam: int = 3,
    ) -> Plan:
        calls.append(Call(tuple(options), depth, beam))
        if len(options) == 1:
            return Plan(None, None, (), depth, "every imagined future broke something")
        return Plan(options[2], 10.0, (options[2].name,), len(options), "scripted")

    lab = scripted(monkeypatch, Script(best=10.0, line=10.0), ONE)
    monkeypatch.setattr(player_module, "think_ahead", broken)
    moves_made(lab, 3)
    assert ["carry" if c.carrying else "full" for c in calls] == [
        "full",
        "carry",
        "full",
        "carry",
        "full",
    ]
    assert lab.carries == 0


# --- the measurement of AC 6 ------------------------------------------------------------------


def test_carrying_on_imagines_at_most_a_third_of_the_frames() -> None:
    """T9 (AC 6): on the scroller's no-damage counted run with default settings, frames
    imagined for each real frame with carrying on are at most a third of those without."""
    carrying = play(PlayerSettings())
    searching = play(PlayerSettings(carry_on=False))
    assert carrying.run.passed
    assert searching.run.passed
    with_carry = carrying.imagined / len(carrying.run.inputs)
    without = searching.imagined / len(searching.run.inputs)
    assert carrying.player.carries > 0
    assert with_carry <= without / 3, (with_carry, without)


# --- settings -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"carry_on": "yes"},
        {"carry_on": 1},
        {"carry_on": None},
        {"carry_most": 0},
        {"carry_most": -1},
        {"carry_most": True},
        {"carry_most": 2.5},
    ],
)
def test_bad_carrying_settings_refused(bad: dict[str, object]) -> None:
    """T11: carry_on must be a bool; carry_most a whole number of at least 1, not a bool."""
    with pytest.raises(InvalidValueError):
        PlayerSettings(**bad)  # type: ignore[arg-type]


def test_carrying_settings_have_their_defaults_and_are_kept_deeper() -> None:
    settings = PlayerSettings()
    assert settings.carry_on is True
    assert settings.carry_most == 8
    mine = PlayerSettings(carry_on=False, carry_most=3).deeper()
    assert (mine.carry_on, mine.carry_most) == (False, 3)
