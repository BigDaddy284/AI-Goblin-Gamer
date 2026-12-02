"""Challenges: a finish condition plus rules, each checkable on every frame (DESIGN.md §3.5).

"No cheats" is part of every challenge and can't be taken out. The lab offers only rules it
can check with what it has learned.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.understanding import (
    END_OF_GAME,
    END_OF_LEVEL,
    Confidence,
    Finding,
    Notebook,
    Role,
)


class Finish(Enum):
    LEVEL = "finish a level"
    GAME = "finish the game"


class RuleKind(Enum):
    NO_DAMAGE = "no damage"
    NO_LIVES_LOST = "no lives lost"
    NO_CONTINUES = "no continues"
    NO_CHEATS = "no cheats"
    NO_REWINDS = "no rewinds"
    TIME_LIMIT = "time limit"
    FRESH_NOTEBOOK = "first time seeing the game"
    NO_THINKING_AHEAD = "no thinking ahead"


_ROLE_OF: dict[RuleKind, Role] = {
    RuleKind.NO_DAMAGE: Role.HEALTH,
    RuleKind.NO_LIVES_LOST: Role.LIVES,
    RuleKind.NO_CONTINUES: Role.CONTINUES,
}


@dataclass(frozen=True, slots=True)
class Rule:
    kind: RuleKind
    frames: int | None = None  # only for a time limit

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RuleKind):
            raise InvalidValueError(f"kind must be a RuleKind, got {self.kind!r}")
        if self.kind is RuleKind.TIME_LIMIT:
            if isinstance(self.frames, bool) or not isinstance(self.frames, int) or self.frames < 1:
                raise InvalidValueError("a time limit needs a positive number of frames")
        elif self.frames is not None:
            raise InvalidValueError(f"{self.kind.value} takes no number of frames")

    def describe(self) -> str:
        if self.kind is RuleKind.TIME_LIMIT:
            return f"within {self.frames} frames"
        return str(self.kind.value)


NO_CHEATS = Rule(RuleKind.NO_CHEATS)


@dataclass(frozen=True, slots=True)
class Challenge:
    name: str
    finish: Finish
    rules: tuple[Rule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidValueError("a challenge needs a name")
        if not isinstance(self.finish, Finish):
            raise InvalidValueError(f"finish must be a Finish, got {self.finish!r}")
        if not isinstance(self.rules, tuple) or not all(isinstance(r, Rule) for r in self.rules):
            raise InvalidValueError("rules must be a tuple of Rule")
        kinds = [r.kind for r in self.rules]
        if len(set(kinds)) != len(kinds):
            raise InvalidValueError("a rule can only be given once")
        if RuleKind.NO_CHEATS not in kinds:
            # Never optional: a run with any cheat or any write can never pass.
            object.__setattr__(self, "rules", (*self.rules, NO_CHEATS))

    def describe(self) -> str:
        return f"{self.finish.value}; " + ", ".join(r.describe() for r in self.rules)

    def rule(self, kind: RuleKind) -> Rule | None:
        return next((r for r in self.rules if r.kind is kind), None)


@dataclass(frozen=True, slots=True)
class Need:
    """What one part of a challenge needs from the notebook, and whether it is there."""

    part: str
    met: bool
    reason: str


def _own(finding: Finding | None) -> Finding | None:
    return finding if finding is not None and not finding.imported else None


def _finish_need(finish: Finish, notebook: Notebook) -> Need:
    subject, what = (
        (END_OF_LEVEL, "a level end") if finish is Finish.LEVEL else (END_OF_GAME, "the ending")
    )
    finding = _own(notebook.get(subject))
    if finding is not None and finding.confidence >= Confidence.MEDIUM:
        if finding.found_with_cheats:
            return Need(
                finish.value,
                False,
                f"the lab has seen {what} only with cheats on, not yet without ({finding.claim})",
            )
        return Need(finish.value, True, f"the lab has seen {what}: {finding.claim}")
    return Need(
        finish.value, False, f"the lab hasn't seen {what} yet, so it can't tell when it happens"
    )


def _rule_need(rule: Rule, notebook: Notebook) -> Need:
    role = _ROLE_OF.get(rule.kind)
    if role is None:
        return Need(rule.describe(), True, "checked from the emulator itself")
    finding = _own(notebook.get(role.subject))
    if finding is not None and finding.found_with_cheats:
        return Need(
            rule.describe(),
            False,
            f"{role.value} was found only with cheats on, not yet without ({finding.claim})",
        )
    if finding is not None and finding.confidence is Confidence.CONFIRMED:
        return Need(rule.describe(), True, f"{role.value} is confirmed: {finding.claim}")
    if finding is not None and finding.confidence > Confidence.UNKNOWN:
        return Need(
            rule.describe(),
            False,
            f"{role.value} is only {finding.confidence.value}, not confirmed ({finding.claim})",
        )
    return Need(rule.describe(), False, f"the lab hasn't found {role.value} yet")


def needs(challenge: Challenge, notebook: Notebook) -> tuple[Need, ...]:
    """What each part of the challenge needs, finish first, then each rule."""
    if not isinstance(challenge, Challenge):
        raise InvalidValueError(f"expected a Challenge, got {challenge!r}")
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return (
        _finish_need(challenge.finish, notebook),
        *(_rule_need(r, notebook) for r in challenge.rules),
    )


def offer_rules(notebook: Notebook) -> tuple[RuleKind, ...]:
    """The rules the lab can check now (a time limit is offered with any number of frames)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return tuple(
        kind
        for kind in RuleKind
        if _rule_need(Rule(kind, 1 if kind is RuleKind.TIME_LIMIT else None), notebook).met
    )


def offer_finishes(notebook: Notebook) -> tuple[Finish, ...]:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return tuple(f for f in Finish if _finish_need(f, notebook).met)


# --- records ------------------------------------------------------------------------------


def challenge_to_record(challenge: Challenge) -> dict[str, Any]:
    return {
        "name": challenge.name,
        "finish": challenge.finish.value,
        "rules": [{"kind": r.kind.value, "frames": r.frames} for r in challenge.rules],
    }


def challenge_from_record(record: Mapping[str, Any]) -> Challenge:
    try:
        rules: Iterable[Mapping[str, Any]] = record["rules"]
        return Challenge(
            record["name"],
            Finish(record["finish"]),
            tuple(Rule(RuleKind(r["kind"]), r.get("frames")) for r in rules),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidValueError(f"a damaged challenge record: {exc}") from exc
