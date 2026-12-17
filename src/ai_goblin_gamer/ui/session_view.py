"""Show mode's step label, session clock and rules checklist (DESIGN.md §6.1). No Qt here.

The rules checklist ticks a part of the challenge only when the referee's own check of what
it needs (``challenges.needs``) says the lab can judge it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ai_goblin_gamer.challenges import Challenge, needs
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.demonstration import TITLES, Demonstration, StepOutcome
from ai_goblin_gamer.understanding import Notebook

NOT_LOOKED_YET = "the lab hasn't looked at the game yet"


def _done(done: object) -> int:
    if isinstance(done, bool) or not isinstance(done, int) or not 0 <= done <= len(TITLES):
        raise InvalidValueError(f"steps done must be 0 to {len(TITLES)}, got {done!r}")
    return done


def _titles(titles: tuple[str, ...]) -> tuple[str, ...]:
    if (
        not isinstance(titles, tuple)
        or len(titles) != len(TITLES)
        or not all(isinstance(t, str) for t in titles)
    ):
        raise InvalidValueError(f"titles must be {len(TITLES)} lines of text, got {titles!r}")
    return titles


def step_label(done: int, titles: tuple[str, ...] = TITLES) -> str:
    """The step in progress once ``done`` steps are done: "Step 2 of 7: Map lives, ...".
    ``titles``: the steps' titles the runner uses (``run_plan``, T-755b)."""
    named = _titles(titles)
    if _done(done) == len(TITLES):
        raise InvalidValueError("every step is done: none is in progress")
    return f"Step {done + 1} of {len(TITLES)}: {named[done]}"


def summary(result: Demonstration) -> str:
    """How the demonstration ended, in a line."""
    if not isinstance(result, Demonstration):
        raise InvalidValueError(f"expected a Demonstration, got {result!r}")
    if result.complete:
        return f"Finished: all {len(TITLES)} steps done."
    stuck = next((s for s in result.steps if s.outcome is not StepOutcome.DONE), None)
    if stuck is None:
        return "Finished."
    return f"Finished: step {stuck.number} ({stuck.title}) wasn't done."


def stopped_label(done: int, *, error: bool = False, titles: tuple[str, ...] = TITLES) -> str:
    """Where the lab was when it was stopped (or when an error stopped it). ``titles``: as
    ``step_label``'s."""
    named = _titles(titles)
    why = "An error stopped the lab" if error else "Stopped"
    if _done(done) == len(TITLES):
        return f"{why} after the last step."
    return f"{why} in step {done + 1} of {len(TITLES)}: {named[done]}."


def clock_text(seconds: float) -> str:
    """The time since Start: "03:07", or "1:02:03" once past an hour."""
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise InvalidValueError(f"seconds must be a number >= 0, got {seconds!r}")
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True, slots=True)
class RuleLine:
    """One part of the challenge: in plain words, whether the lab can judge it, and why."""

    text: str
    met: bool
    reason: str


def rule_lines(challenge: Challenge, notebook: Notebook | None) -> tuple[RuleLine, ...]:
    """The finish, then each rule, ticked when the referee can judge it from ``notebook``.

    With no notebook yet, nothing is ticked.
    """
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    if notebook is None:
        parts = [challenge.finish.value, *(r.describe() for r in challenge.rules)]
        return tuple(RuleLine(_plain(p), False, NOT_LOOKED_YET) for p in parts)
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
    return tuple(RuleLine(_plain(n.part), n.met, n.reason) for n in needs(challenge, notebook))


def _plain(part: str) -> str:
    return part[:1].upper() + part[1:]
