"""Show mode's thinking-ahead tree (DESIGN.md §6.1; T-615b). No Qt here.

One plan's futures as a tree: a branch per future tried, each under the future it grew from,
with its score or that it broke something, whether it stayed among the best few, and the
chosen line marked from the first option down.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player import Future, Plan

BROKE = "broke a rule"


@dataclass(frozen=True, slots=True)
class TreeNode:
    name: str  # the option played last on this line
    line: tuple[str, ...]
    score: float | None  # None: it broke something and was dropped
    kept: bool
    chosen: bool  # on the line the lab chose
    children: tuple[TreeNode, ...] = ()

    @property
    def score_text(self) -> str:
        return BROKE if self.score is None else f"{self.score:.3g}"


def _plan(plan: object) -> Plan:
    if not isinstance(plan, Plan):
        raise InvalidValueError(f"expected a Plan, got {plan!r}")
    return plan


def tree_of(plan: Plan) -> tuple[TreeNode, ...]:
    """The plan's futures, the first options at the top, in the order they were imagined."""
    tried = _plan(plan).tried
    chosen = plan.line

    def grow(parent: tuple[str, ...]) -> tuple[TreeNode, ...]:
        depth = len(parent) + 1
        return tuple(
            _node(future, chosen, grow(future.line))
            for future in tried
            if len(future.line) == depth and future.line[:-1] == parent
        )

    return grow(())


def _node(future: Future, chosen: tuple[str, ...], children: tuple[TreeNode, ...]) -> TreeNode:
    on_line = chosen[: len(future.line)] == future.line  # never for an empty line chosen
    return TreeNode(future.line[-1], future.line, future.score, future.kept, on_line, children)


def thought_text(plan: Plan, number: int) -> str:
    """ "Thought #12: imagined 30 futures, kept 6; chose run (then duck)"."""
    _plan(plan)
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise InvalidValueError(f"a thought's number is a whole number >= 1, got {number!r}")
    kept = sum(f.kept for f in plan.tried)
    head = f"Thought #{number}: imagined {plan.futures} futures, kept {kept}"
    if plan.choice is None:
        return f"{head}; no move was safe"
    then = f" (then {' then '.join(plan.line[1:])})" if len(plan.line) > 1 else ""
    return f"{head}; chose {plan.line[0]}{then}"


@dataclass(frozen=True, slots=True)
class Thought:
    """A plan the lab made, and which of its thoughts it was (counted from 1 in each job)."""

    plan: Plan
    number: int

    def __post_init__(self) -> None:
        thought_text(self.plan, self.number)  # checks both

    @property
    def text(self) -> str:
        return thought_text(self.plan, self.number)

    def tree(self) -> tuple[TreeNode, ...]:
        return tree_of(self.plan)
