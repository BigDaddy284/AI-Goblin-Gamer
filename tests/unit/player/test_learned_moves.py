"""The moves the lab thinks ahead with, built from what it learned about its buttons (T-630b).

Against hand-made results, the scripted pad in tests/helpers/pad_game.py and the scripted
side-scroller in tests/helpers/scroller_game.py. Nothing here is any real game's.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from pad_game import FIRE, NOTHING, PAD, SHOTS, STOP, TURBO, UP, X, Y, started
from pad_game import LEFT as PAD_LEFT
from pad_game import RIGHT as PAD_RIGHT
from scroller_game import GAME, NO_DAMAGE, RIGHT, connected, lab_notebook

from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, Frame, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import PlayerAI, PlayerSettings, attempt, explorer_for, moves
from ai_goblin_gamer.player.player import learned_together
from ai_goblin_gamer.player.thinking import think_ahead
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    TOGETHER,
    Confidence,
    Finding,
    Held,
    Together,
    learn_together,
)

A, B, C, D = (Button(n) for n in "ABCD")
OLD = [
    "nothing",
    "hold A",
    "hold B",
    "hold C",
    "hold D",
    "hold A+B",
    "hold A+C",
    "hold A+D",
    "hold B+C",
    "hold B+D",
    "hold C+D",
]


def learned(*held: Held, most: int = 3) -> Together:
    return Together(Frame(7), "s1", 20, 2, most, most, held)


def names(options: Sequence[object]) -> list[str]:
    return [o.name for o in options]  # type: ignore[attr-defined]


# A, B and C each do something alone; D does nothing alone at that moment.
ALONE = (Held(("A",)), Held(("B",)), Held(("C",)), Held(("D",), ()))


# --- moves --------------------------------------------------------------------------------


def test_without_anything_learned_the_moves_are_as_before() -> None:
    assert names(moves([A, B, C, D], 4)) == OLD
    assert names(moves([A, B, C, D], 4, together=None)) == OLD


def test_a_moment_that_didnt_answer_to_the_pad_teaches_nothing() -> None:
    """No button alone changed anything: whatever is listed, the old list is used."""
    deaf = learned(
        Held(("A",), ()),
        Held(("B",), ()),
        Held(("A", "B"), ()),
        Held(("A", "B", "C")),
    )
    assert not deaf.answered
    assert names(moves([A, B, C, D], 4, together=deaf)) == OLD


def test_two_working_buttons_that_add_nothing_together_are_left_out() -> None:
    found = learned(
        *ALONE,
        Held(("A", "B"), ()),  # they cancel
        Held(("A", "C"), ("C",)),  # C overrides A
        Held(("B", "C")),  # a move of its own
    )
    assert names(moves([A, B, C, D], 4, together=found)) == [
        "nothing",
        "hold A",
        "hold B",
        "hold C",
        "hold D",
        "hold A+D",
        "hold B+C",
        "hold B+D",
        "hold C+D",
    ]


def test_a_button_that_did_nothing_alone_keeps_its_pairs() -> None:
    """Held with D, each button played out as it does alone. D did nothing alone at that
    moment, which says nothing about another moment: its pairs stay."""
    found = learned(
        *ALONE,
        Held(("A", "D"), ("A",)),
        Held(("B", "D"), ("B",)),
        Held(("C", "D"), ("C",)),
    )
    assert names(moves([A, B, C, D], 4, together=found)) == OLD


def test_a_pair_that_wasnt_tried_or_isnt_known_stays() -> None:
    found = learned(*ALONE, Held(("A", "B"), None, known=False))  # A+C and the rest: not tried
    assert names(moves([A, B, C, D], 4, together=found)) == OLD
    unsure = learned(  # a button whose result alone is not known is not "did something alone"
        Held(("A",)),
        Held(("B",), None, known=False),
        Held(("C",)),
        Held(("A", "C"), ()),
        Held(("A", "B"), ("A",)),  # hand-made: the lab itself calls such a pair not known
    )
    assert names(moves([A, B, C], 4, together=unsure)) == [
        "nothing",
        "hold A",
        "hold B",
        "hold C",
        "hold A+B",
        "hold B+C",
    ]
    # Nor is a button that wasn't tried alone at all (hand-made too: the lab tries each one).
    untried = learned(Held(("A",)), Held(("A", "B"), ("A",)))
    assert names(moves([A, B], 4, together=untried)) == ["nothing", "hold A", "hold B", "hold A+B"]


def test_a_pair_is_found_whichever_way_round_it_was_recorded() -> None:
    found = learned(*ALONE, Held(("B", "A"), ()))
    assert "hold A+B" not in names(moves([A, B, C, D], 4, together=found))


def test_larger_sets_that_do_something_of_their_own_are_added_after_the_pairs() -> None:
    found = learned(
        *ALONE,
        Held(("A", "B")),
        Held(("B", "C", "D")),
        Held(("C", "A", "B")),  # named in the pad's order, whatever order it was recorded in
        Held(("A", "B", "D"), ("A", "B")),  # the same as a part of it: not a move of its own
        Held(("A", "C", "D"), None, known=False),  # not known: not added
        Held(("A", "B", "C", "D")),
        most=4,
    )
    options = moves([A, B, C, D], 6, together=found)
    assert names(options) == [*OLD, "hold B+C+D", "hold A+B+C", "hold A+B+C+D"]
    assert all(len(o.steps) == 6 for o in options)
    assert options[-2].steps[0] == frozenset({A, B, C})
    assert options[-1].steps[0] == frozenset({A, B, C, D})


def test_a_set_with_a_button_the_pad_doesnt_have_is_left_out() -> None:
    found = learned(*ALONE, Held(("A", "B", "D")), Held(("A", "B", "C")))
    assert names(moves([A, B, C], 4, together=found))[-1] == "hold A+B+C"
    assert "hold A+B+D" not in names(moves([A, B, C], 4, together=found))
    assert len(moves([A, B, C], 4, together=found)) == 1 + 3 + 3 + 1


def test_single_buttons_only_stays_single_buttons_only() -> None:
    found = learned(*ALONE, Held(("A", "B")), Held(("A", "B", "C")))
    assert names(moves([A, B, C, D], 4, pairs=False, together=found)) == OLD[:5]


@pytest.mark.parametrize("bad", ["Left+Right", ("A", "B"), 3, {"A": "B"}])
def test_something_that_isnt_what_was_learned_is_refused(bad: object) -> None:
    with pytest.raises(InvalidValueError, match="Together"):
        moves([A, B], 4, together=bad)  # type: ignore[arg-type]


# --- the player reads its notebook --------------------------------------------------------

SCROLLER_OLD = [
    "nothing",
    "hold Left",
    "hold Right",
    "hold Jump",
    "hold Start",
    "hold Left+Right",
    "hold Left+Jump",
    "hold Left+Start",
    "hold Right+Jump",
    "hold Right+Start",
    "hold Jump+Start",
]
# Made by hand for the player tests: Left and Right cancel, and all three working buttons
# together are (for this test) a move of their own.
HAND = learned(
    Held(("Left",)),
    Held(("Right",)),
    Held(("Jump",)),
    Held(("Start",), ()),
    Held(("Left", "Right"), ()),
    Held(("Left", "Right", "Jump")),
)
SCROLLER_HAND = [n for n in SCROLLER_OLD if n != "hold Left+Right"] + ["hold Left+Right+Jump"]


def test_a_player_without_the_finding_thinks_ahead_with_the_old_moves() -> None:
    game = connected()
    notebook = lab_notebook(game)
    assert notebook.get(TOGETHER) is None
    assert learned_together(notebook) is None
    assert names(PlayerAI(game, notebook, NO_DAMAGE).options) == SCROLLER_OLD


def test_a_player_builds_its_moves_from_what_its_notebook_says() -> None:
    game = connected()
    notebook = lab_notebook(game)
    notebook.record(HAND.to_finding())
    assert learned_together(notebook) == HAND
    assert names(PlayerAI(game, notebook, NO_DAMAGE).options) == SCROLLER_HAND
    assert names(explorer_for(game, notebook).options) == SCROLLER_HAND  # exploring too
    singles = PlayerAI(game, notebook, NO_DAMAGE, settings=PlayerSettings(pairs=False))
    assert names(singles.options) == SCROLLER_OLD[:5]


def test_a_finding_that_isnt_confirmed_is_not_used() -> None:
    game = connected()
    notebook = lab_notebook(game)
    deaf = learned(Held(("Left",), ()), Held(("Right",), ()), Held(("Left", "Right"), ()))
    assert deaf.to_finding().confidence is Confidence.UNKNOWN
    notebook.record(deaf.to_finding())
    assert learned_together(notebook) is None
    assert names(PlayerAI(game, notebook, NO_DAMAGE).options) == SCROLLER_OLD
    # Nor one whose confidence was lowered after it was made, though its evidence reads well.
    lowered = HAND.to_finding()
    notebook.record(Finding(lowered.subject, lowered.claim, Confidence.HIGH, lowered.evidence))
    assert learned_together(notebook) is None
    assert names(PlayerAI(game, notebook, NO_DAMAGE).options) == SCROLLER_OLD


def test_a_finding_brought_in_from_elsewhere_is_not_used() -> None:
    """Only what the lab saw for itself decides how it plays."""
    game = connected()
    notebook = lab_notebook(game)
    own = HAND.to_finding()
    notebook.record(Finding(own.subject, own.claim, own.confidence, own.evidence, imported=True))
    assert learned_together(notebook) is None
    assert names(PlayerAI(game, notebook, NO_DAMAGE).options) == SCROLLER_OLD


def test_a_damaged_finding_is_said_and_not_used(caplog: pytest.LogCaptureFixture) -> None:
    game = connected()
    notebook = lab_notebook(game)
    good = HAND.to_finding()
    (evidence,) = good.evidence
    details = {k: v for k, v in dict(evidence.details).items() if k != "sets"}
    notebook.record(
        Finding(good.subject, good.claim, good.confidence, (replace(evidence, details=details),))
    )
    with caplog.at_level(logging.WARNING, logger="ai_goblin_gamer.player.player"):
        player = PlayerAI(game, notebook, NO_DAMAGE)
    assert names(player.options) == SCROLLER_OLD
    (line,) = [r.getMessage() for r in caplog.records]
    assert line.startswith(
        "What buttons do together can't be read from the notebook: a damaged "
        "'buttons held together' finding"
    )


# --- learned on a game, then used ---------------------------------------------------------

# The scripted pad's rules (tests/helpers/pad_game.py), by hand: Left, Right, Up, Fire and Stop
# each do something alone; Turbo and Nothing don't. Left+Right cancel and Stop overrides the
# other four, so those five pairs go; every pair with Turbo or Nothing stays. The threes that
# do something of their own are the six of T-630a's tests.
PAD_OLD = (
    ["nothing"]
    + [f"hold {b.name}" for b in PAD]
    + [f"hold {a.name}+{b.name}" for i, a in enumerate(PAD) for b in PAD[i + 1 :]]
)
PAD_GONE = {
    "hold Left+Right",
    "hold Left+Stop",
    "hold Right+Stop",
    "hold Up+Stop",
    "hold Fire+Stop",
}
PAD_THREES = [
    "hold Left+Up+Fire",
    "hold Left+Up+Turbo",
    "hold Left+Fire+Turbo",
    "hold Right+Up+Fire",
    "hold Right+Up+Turbo",
    "hold Right+Fire+Turbo",
]


def test_moves_from_what_was_learned_on_the_scripted_pad() -> None:
    game = started()
    found = learn_together(game)
    options = moves(PAD, 4, together=found)
    assert names(options) == [n for n in PAD_OLD if n not in PAD_GONE] + PAD_THREES
    assert len(options) == 29 - 5 + 6
    assert options[-6].steps == (frozenset({PAD_LEFT, UP, FIRE}),) * 4
    for inert in (TURBO, NOTHING):  # they did nothing alone: all six pairs of each stay
        assert sum(inert.name in n and n.count("+") == 1 for n in names(options)) == 6
    # Stop is held alone, or with a button that did nothing alone: never with a working one.
    assert [n for n in names(options) if STOP.name in n] == [
        "hold Stop",
        "hold Turbo+Stop",
        "hold Stop+Nothing",
    ]


def best_is_left_up_and_fire(records: Sequence[FrameRecord]) -> float:
    """Highest when Up and Fire were held all the way and X went down by exactly one a frame:
    only Left, Up and Fire held together do all three."""
    ram = records[-1].memory["RAM"]
    return float(ram[Y] + ram[SHOTS] - abs(ram[X] - 96))


def test_thinking_ahead_chooses_three_buttons_where_only_they_reach_the_best_future() -> None:
    game = started()
    assert game.ram[X] == 100
    found = learn_together(game)
    before = (game.frame, bytes(game.ram))
    plan = think_ahead(
        game, moves(PAD, 4, together=found), best_is_left_up_and_fire, depth=1, beam=1
    )
    assert plan.choice is not None
    assert plan.choice.name == "hold Left+Up+Fire"
    assert plan.score == 8.0
    assert plan.futures == 30
    assert (game.frame, bytes(game.ram)) == before
    assert game.write_log.is_clean
    # With the moves as they were (nothing, each button, each pair) that future isn't there.
    old = think_ahead(game, moves(PAD, 4), best_is_left_up_and_fire, depth=1, beam=1)
    assert old.choice is not None
    assert old.choice.name.count("+") == 1
    assert old.score == 4.0
    assert old.futures == 29
    assert PAD_RIGHT.name not in plan.choice.name


def test_a_counted_run_played_with_learned_moves_passes_and_its_replay_proves_it(
    tmp_path: Path,
) -> None:
    """The side-scroller's rules: Right and Left move the player, both together not at all;
    Jump lifts it; Start does nothing once play has begun. Learned a little way into the
    level (at its very start Left does nothing: the player stands at the left wall)."""
    game = connected()
    notebook = lab_notebook(game)
    game.set_buttons([RIGHT])
    game.advance_frames(10)
    game.set_buttons([])
    found = learn_together(game)
    assert found.answered
    assert found.same() == (
        ("Left", "Right"),
        ("Left", "Start"),
        ("Right", "Start"),
        ("Jump", "Start"),
        ("Left", "Right", "Jump"),
        ("Left", "Right", "Start"),
        ("Left", "Jump", "Start"),
        ("Right", "Jump", "Start"),
    )
    notebook.record(found.to_finding())
    engine = CheatEngine(game)
    player = PlayerAI(game, notebook, NO_DAMAGE)
    # Left+Right is the only pair of two working buttons that adds nothing; no three adds.
    assert names(player.options) == [n for n in SCROLLER_OLD if n != "hold Left+Right"]
    with GameStore(tmp_path, GAME) as store:
        report = attempt(game, engine, notebook, NO_DAMAGE, store=store)
    assert report.proven is not None, report.lines
    assert report.proven.passed
    assert "replay: " in report.lines[0]
    assert game.write_log.is_clean
