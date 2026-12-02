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
    SETTING,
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
    SETTING = "game setup"  # a setting at a chosen value from the start, never changing


_ROLE_OF: dict[RuleKind, Role] = {
    RuleKind.NO_DAMAGE: Role.HEALTH,
    RuleKind.NO_LIVES_LOST: Role.LIVES,
    RuleKind.NO_CONTINUES: Role.CONTINUES,
}


@dataclass(frozen=True, slots=True)
class Rule:
    kind: RuleKind
    frames: int | None = None  # only for a time limit
    setting: str | None = None  # only for game setup: a setting finding's subject
    value: int | None = None  # only for game setup: the value it must have

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RuleKind):
            raise InvalidValueError(f"kind must be a RuleKind, got {self.kind!r}")
        if self.kind is RuleKind.TIME_LIMIT:
            if isinstance(self.frames, bool) or not isinstance(self.frames, int) or self.frames < 1:
                raise InvalidValueError("a time limit needs a positive number of frames")
        elif self.frames is not None:
            raise InvalidValueError(f"{self.kind.value} takes no number of frames")
        if self.kind is RuleKind.SETTING:
            if (
                not isinstance(self.setting, str)
                or not self.setting.startswith(SETTING)
                or not self.setting[len(SETTING) :].strip()
            ):
                raise InvalidValueError(
                    f"game setup needs a setting the lab found ('{SETTING}...'), "
                    f"got {self.setting!r}"
                )
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
                raise InvalidValueError("game setup needs the value the setting must have")
        elif self.setting is not None or self.value is not None:
            raise InvalidValueError(f"{self.kind.value} takes no setting or value")

    @property
    def place(self) -> str:
        """Where the setting is, for a game setup rule ("RAM 0x0145")."""
        return (self.setting or "")[len(SETTING) :]

    def describe(self) -> str:
        if self.kind is RuleKind.TIME_LIMIT:
            return f"within {self.frames} frames"
        if self.kind is RuleKind.SETTING:
            return f"with {self.place} at {self.value}"
        return str(self.kind.value)

    @property
    def key(self) -> tuple[RuleKind, str | None]:
        """What may be given only once: each kind, and each setting for game setup."""
        return (self.kind, self.setting)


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
        keys = [r.key for r in self.rules]
        if len(set(keys)) != len(keys):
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


def setting_values(finding: Finding) -> tuple[int, ...]:
    """The values a setting finding saw the setting take, smallest first."""
    values: set[int] = set()
    for evidence in finding.evidence:
        if evidence.supports and evidence.details.get("kind") == "setting":
            values.update(int(v) for v in evidence.details.get("values", ()))
            values.add(int(evidence.details["value"]))
    return tuple(sorted(values))


def setting_place(finding: Finding) -> Mapping[str, Any] | None:
    """Where a setting is (region, address, size, order), from the finding's experiments."""
    for evidence in finding.evidence:
        if evidence.supports and evidence.details.get("kind") == "setting":
            return evidence.details
    return None


def _usable_setting(finding: Finding | None) -> str | None:
    """Why this setting can't be used for a challenge, or None when it can."""
    if finding is None or finding.confidence <= Confidence.UNKNOWN:
        return "the lab hasn't found that setting"
    if finding.found_with_cheats:
        return f"that setting was found only with cheats on ({finding.claim})"
    if finding.confidence < Confidence.HIGH:
        return f"that setting is only {finding.confidence.value}, not high ({finding.claim})"
    if setting_place(finding) is None or not setting_values(finding):
        return "the lab doesn't know where that setting is or which values it takes"
    return None


def _setting_need(rule: Rule, notebook: Notebook) -> Need:
    assert rule.setting is not None
    finding = _own(notebook.get(rule.setting))
    why = _usable_setting(finding)
    if why is not None:
        return Need(rule.describe(), False, why)
    assert finding is not None
    values = setting_values(finding)
    if rule.value not in values:
        seen = ", ".join(str(v) for v in values)
        return Need(
            rule.describe(),
            False,
            f"the lab never saw {rule.place} at {rule.value}, only at {seen}",
        )
    return Need(rule.describe(), True, f"the lab found this setting: {finding.claim}")


def _rule_need(rule: Rule, notebook: Notebook) -> Need:
    if rule.kind is RuleKind.SETTING:
        return _setting_need(rule, notebook)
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
        if (
            bool(offer_settings(notebook))
            if kind is RuleKind.SETTING
            else _rule_need(Rule(kind, 1 if kind is RuleKind.TIME_LIMIT else None), notebook).met
        )
    )


def offer_settings(notebook: Notebook) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Each setting a game setup rule can use, with the values the lab saw it take."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return tuple(
        (finding.subject, setting_values(finding))
        for finding in sorted(notebook, key=lambda f: f.subject)
        if finding.subject.startswith(SETTING)
        and _own(finding) is not None
        and _usable_setting(finding) is None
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
        "rules": [
            {"kind": r.kind.value, "frames": r.frames}
            | ({"setting": r.setting, "value": r.value} if r.kind is RuleKind.SETTING else {})
            for r in challenge.rules
        ],
    }


def challenge_from_record(record: Mapping[str, Any]) -> Challenge:
    try:
        rules: Iterable[Mapping[str, Any]] = record["rules"]
        return Challenge(
            record["name"],
            Finish(record["finish"]),
            tuple(
                Rule(RuleKind(r["kind"]), r.get("frames"), r.get("setting"), r.get("value"))
                for r in rules
            ),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidValueError(f"a damaged challenge record: {exc}") from exc
