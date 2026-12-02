"""Show mode's thinking-ahead tree (T-615b): one plan's futures as a tree."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from scroller_game import HEALTH, JUMP, LEFT, POS_LO, RIGHT, START, Scroller

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Future, Option, Plan, think_ahead
from ai_goblin_gamer.ui.thinking_tree import BROKE, Thought, TreeNode, thought_text, tree_of

RUN = Option.hold("run", [RIGHT], 4)


def plan(line: tuple[str, ...], *tried: Future, choice: Option | None = RUN) -> Plan:
    return Plan(choice, 1.0 if choice else None, line, len(tried), "thought", tried)


def flat(nodes: Sequence[TreeNode], depth: int = 0) -> list[tuple[int, str, str, bool, bool]]:
    out = []
    for node in nodes:
        out.append((depth, node.name, node.score_text, node.kept, node.chosen))
        out += flat(node.children, depth + 1)
    return out


def test_a_two_deep_plan_as_a_tree() -> None:
    thought = plan(
        ("run", "jump"),
        Future(("run",), 5.0, True),
        Future(("wait",), None, False),
        Future(("jump",), 2.0, True),
        Future(("back",), 1.0, False),
        Future(("run", "run"), None, False),
        Future(("run", "jump"), 7.5, True),
        Future(("jump", "run"), 3.0, True),
        Future(("jump", "jump"), 0.001234567, False),
    )
    assert flat(tree_of(thought)) == [
        (0, "run", "5", True, True),
        (1, "run", BROKE, False, False),
        (1, "jump", "7.5", True, True),
        (0, "wait", BROKE, False, False),
        (0, "jump", "2", True, False),
        (1, "run", "3", True, False),
        (1, "jump", "0.00123", False, False),
        (0, "back", "1", False, False),
    ]
    assert tree_of(thought)[0].children[1].line == ("run", "jump")
    assert thought_text(thought, 12) == (
        "Thought #12: imagined 8 futures, kept 4; chose run (then jump)"
    )


def test_one_deep_and_no_safe_move() -> None:
    one = plan(("run",), Future(("run",), 1.0, True), Future(("jump",), 0.5, False))
    assert flat(tree_of(one)) == [(0, "run", "1", True, True), (0, "jump", "0.5", False, False)]
    assert thought_text(one, 1) == "Thought #1: imagined 2 futures, kept 1; chose run"
    stuck = plan((), Future(("run",), None, False), Future(("jump",), None, False), choice=None)
    assert [n.chosen for n in tree_of(stuck)] == [False, False]
    assert thought_text(stuck, 3) == "Thought #3: imagined 2 futures, kept 0; no move was safe"
    assert tree_of(plan(())) == ()
    thought = Thought(one, 2)
    assert (thought.text, thought.tree()) == (thought_text(one, 2), tree_of(one))


def test_a_real_plan_agrees_with_what_it_tried() -> None:
    game = Scroller()
    game.connect()
    game.power_on()
    game.set_buttons([START])
    game.advance_frames(1)
    game.set_buttons([])

    def forward_unhurt(records: Sequence[FrameRecord]) -> float | None:
        ram = [r.memory["RAM"] for r in records]
        if ram[-1][HEALTH] < ram[0][HEALTH]:
            return None
        return float(ram[-1][POS_LO])

    options = [RUN, Option.hold("back", [LEFT], 4), Option.hold("jump", [JUMP], 4)]
    made = think_ahead(game, options, forward_unhurt, depth=3, beam=2)
    nodes = flat(tree_of(made))
    assert len(nodes) == len(made.tried) == made.futures
    by_line = {f.line: f for f in made.tried}

    def walk(level: Sequence[TreeNode]) -> None:
        for node in level:
            future = by_line[node.line]
            assert (node.score, node.kept) == (future.score, future.kept)
            assert node.chosen == (made.line[: len(node.line)] == node.line)
            assert all(c.line[:-1] == node.line for c in node.children)
            walk(node.children)

    walk(tree_of(made))
    assert sum(n[4] for n in nodes) == len(made.line)  # one chosen branch a level


ANY: Any = "not a plan"


def test_invalid_input_is_refused() -> None:
    one = plan(("run",), Future(("run",), 1.0, True))
    for bad in (
        lambda: tree_of(ANY),
        lambda: thought_text(ANY, 1),
        lambda: thought_text(one, 0),
        lambda: thought_text(one, True),
        lambda: thought_text(one, ANY),
        lambda: Thought(ANY, 1),
        lambda: Thought(one, 0),
    ):
        with pytest.raises(InvalidValueError):
            bad()
