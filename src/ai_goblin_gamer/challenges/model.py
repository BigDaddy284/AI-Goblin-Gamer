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
    HIT_KIND,
    SETBACK,
    SETTING,
    STAGE,
    STAGES,
    Confidence,
    Finding,
    Notebook,
    Role,
    role_place,
    setback_place,
)
from ai_goblin_gamer.understanding.places import first_details, usable, value_places


class Finish(Enum):
    LEVEL = "finish a level"
    GAME = "finish the game"
    FAR = "get as far as you can"  # reached at a counted run's last frame (T-755a)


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
    ONLY_HITS = "only certain hits"  # health goes down only during the allowed kinds of hit
    WAY = "a particular way"  # a value measured at chosen moments, reported as a score
    FOR_REAL = "bonus stages played for real"  # no idling or skipping in stages that end alone


_ROLE_OF: dict[RuleKind, Role] = {
    RuleKind.NO_DAMAGE: Role.HEALTH,
    RuleKind.NO_LIVES_LOST: Role.LIVES,
    RuleKind.NO_CONTINUES: Role.CONTINUES,
}


BUTTON = "button: "


class Better(Enum):
    HIGHER = "as high as possible"
    LOWER = "as low as possible"


@dataclass(frozen=True, slots=True)
class Way:
    """A particular way: ``measure`` read at each moment ``when`` happens, reported as a score.

    ``when`` is a value the lab found (each time it goes up) or "button: <name>" (each time
    that button is newly pressed). With ``apart_from`` the score is the distance between the
    two values. What is read is the frame before the moment, when the deed was done.
    """

    measure: str
    when: str
    better: Better = Better.HIGHER
    apart_from: str | None = None

    def __post_init__(self) -> None:
        for name, text in (("measure", self.measure), ("when", self.when)):
            if not isinstance(text, str) or not text.strip():
                raise InvalidValueError(f"a particular way needs its {name}")
        if self.apart_from is not None and (
            not isinstance(self.apart_from, str) or not self.apart_from.strip()
        ):
            raise InvalidValueError("apart_from must name a value, or be left out")
        if self.apart_from == self.measure:
            raise InvalidValueError("a distance needs two different values")
        if self.when.startswith(BUTTON) and not self.when[len(BUTTON) :].strip():
            raise InvalidValueError("a button moment needs the button's name")
        if not isinstance(self.better, Better):
            raise InvalidValueError(f"better must be a Better, got {self.better!r}")

    @property
    def button(self) -> str | None:
        return self.when[len(BUTTON) :] if self.when.startswith(BUTTON) else None

    @property
    def values(self) -> tuple[str, ...]:
        """The values it reads: the measure, the other value, and a value moment."""
        named = [self.measure]
        if self.apart_from is not None:
            named.append(self.apart_from)
        if self.button is None:
            named.append(self.when)
        return tuple(named)

    def describe(self) -> str:
        what = (
            self.measure
            if self.apart_from is None
            else f"the distance from {self.measure} to {self.apart_from}"
        )
        moment = f"{self.button} is pressed" if self.button is not None else f"{self.when} goes up"
        return f"{what} each time {moment}, {self.better.value}"


def _check_way(rule: Rule) -> None:
    if rule.kind is RuleKind.WAY:
        if not isinstance(rule.way, Way):
            raise InvalidValueError("a particular way needs a Way")
    elif rule.way is not None:
        raise InvalidValueError(f"{rule.kind.value} takes no way")


def _check_frames(rule: Rule) -> None:
    if rule.kind in (RuleKind.TIME_LIMIT, RuleKind.FOR_REAL):
        if isinstance(rule.frames, bool) or not isinstance(rule.frames, int) or rule.frames < 1:
            what = "a time limit" if rule.kind is RuleKind.TIME_LIMIT else "playing for real"
            raise InvalidValueError(f"{what} needs a positive number of frames")
    elif rule.frames is not None:
        raise InvalidValueError(f"{rule.kind.value} takes no number of frames")


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _named(subject: object, prefix: str) -> bool:
    return (
        isinstance(subject, str)
        and subject.startswith(prefix)
        and bool(subject[len(prefix) :].strip())
    )


def _check_setting(rule: Rule) -> None:
    if rule.kind is RuleKind.SETTING:
        if not _named(rule.setting, SETTING):
            raise InvalidValueError(
                f"game setup needs a setting the lab found ('{SETTING}...'), got {rule.setting!r}"
            )
        if not _whole(rule.value):
            raise InvalidValueError("game setup needs the value the setting must have")
    elif rule.setting is not None or rule.value is not None:
        raise InvalidValueError(f"{rule.kind.value} takes no setting or value")


def _check_hits(rule: Rule) -> None:
    if rule.kind is RuleKind.ONLY_HITS:
        if not _named(rule.hits, HIT_KIND):
            raise InvalidValueError(
                f"only certain hits needs kinds of hit the lab found ('{HIT_KIND}...'), "
                f"got {rule.hits!r}"
            )
        allowed = rule.allowed
        if (
            not isinstance(allowed, tuple)
            or not allowed
            or not all(_whole(v) for v in allowed)
            or len(set(allowed)) != len(allowed)
        ):
            raise InvalidValueError("only certain hits needs the allowed values, each once")
        object.__setattr__(rule, "allowed", tuple(sorted(allowed)))
    elif rule.hits is not None or rule.allowed is not None:
        raise InvalidValueError(f"{rule.kind.value} takes no kinds of hit")


@dataclass(frozen=True, slots=True)
class Rule:
    kind: RuleKind
    frames: int | None = None  # only for a time limit
    setting: str | None = None  # only for game setup: a setting finding's subject
    value: int | None = None  # only for game setup: the value it must have
    hits: str | None = None  # only for only certain hits: a kinds-of-hit finding's subject
    allowed: tuple[int, ...] | None = None  # only for only certain hits: the allowed values
    way: Way | None = None  # only for a particular way

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RuleKind):
            raise InvalidValueError(f"kind must be a RuleKind, got {self.kind!r}")
        _check_frames(self)
        _check_setting(self)
        _check_hits(self)
        _check_way(self)

    @property
    def place(self) -> str:
        """Where the value is, for game setup and only certain hits ("RAM 0x0145")."""
        if self.kind is RuleKind.ONLY_HITS:
            return (self.hits or "")[len(HIT_KIND) :]
        return (self.setting or "")[len(SETTING) :]

    def describe(self) -> str:
        if self.kind is RuleKind.TIME_LIMIT:
            return f"within {self.frames} frames"
        if self.kind is RuleKind.SETTING:
            return f"with {self.place} at {self.value}"
        if self.kind is RuleKind.ONLY_HITS:
            values = " or ".join(str(v) for v in self.allowed or ())
            return f"hits only while {self.place} is {values}"
        if self.kind is RuleKind.WAY and self.way is not None:
            return f"scored on {self.way.describe()}"
        if self.kind is RuleKind.FOR_REAL:
            return (
                f"bonus stages played for real (never {self.frames} frames with nothing "
                "pressed, no skips)"
            )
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
    if finish is Finish.FAR:
        return Need(
            finish.value, True, "nothing to find: the run goes on for as long as it is played"
        )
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


def hit_kind_values(finding: Finding) -> tuple[int, ...]:
    """The values a kinds-of-hit finding saw hits come at, smallest first."""
    values: set[int] = set()
    for evidence in finding.evidence:
        if evidence.supports and evidence.details.get("kind") == "hit kind":
            values.update(int(v) for v in evidence.details.get("values", ()))
    return tuple(sorted(values))


def hit_kind_place(finding: Finding) -> Mapping[str, Any] | None:
    """Where the value that tells hits apart is, from the finding's evidence."""
    for evidence in finding.evidence:
        if evidence.supports and evidence.details.get("kind") == "hit kind":
            return evidence.details
    return None


def _usable_hits(finding: Finding | None) -> str | None:
    """Why these kinds of hit can't be used for a challenge, or None when they can."""
    if finding is None or finding.confidence <= Confidence.UNKNOWN:
        return "the lab hasn't found kinds of hit there"
    if finding.found_with_cheats:
        return f"those kinds of hit were seen only with cheats on ({finding.claim})"
    if finding.confidence < Confidence.HIGH:
        return f"those kinds of hit are only {finding.confidence.value}, not high ({finding.claim})"
    if hit_kind_place(finding) is None or not hit_kind_values(finding):
        return "the lab doesn't know where that value is or which values hits came at"
    return None


def _hits_need(rule: Rule, notebook: Notebook) -> Need:
    health = _rule_need(Rule(RuleKind.NO_DAMAGE), notebook)
    if not health.met:
        return Need(rule.describe(), False, health.reason)
    assert rule.hits is not None
    finding = _own(notebook.get(rule.hits))
    why = _usable_hits(finding)
    if why is not None:
        return Need(rule.describe(), False, why)
    assert finding is not None
    seen = hit_kind_values(finding)
    unseen = [v for v in rule.allowed or () if v not in seen]
    if unseen:
        return Need(
            rule.describe(),
            False,
            f"the lab never saw a hit while {rule.place} was "
            f"{', '.join(str(v) for v in unseen)}; hits came at {', '.join(str(v) for v in seen)}",
        )
    return Need(rule.describe(), True, f"health is confirmed, and {finding.claim}")


def lives_place(notebook: Notebook) -> tuple[str, Mapping[str, Any], Confidence] | None:
    """Where "no lives lost" is read: the value step 2 proved goes down at a setback (its name,
    its details, confirmed), else the lives naming; None when there is neither (T-753a)."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    setback = setback_place(notebook)
    if setback is not None:
        return setback[0], setback[1], Confidence.CONFIRMED
    return role_place(notebook, Role.LIVES)


def known_values(notebook: Notebook) -> dict[str, Mapping[str, Any]]:
    """Every value the lab found and can read: mapped values and named roles, by subject."""
    places = dict(value_places(notebook))
    for role in Role:
        named = role_place(notebook, role)
        if named is not None:
            places.setdefault(named[0], named[1])
    return places


def _way_need(rule: Rule, notebook: Notebook) -> Need:
    assert rule.way is not None
    known = known_values(notebook)
    missing = [v for v in rule.way.values if v not in known]
    if missing:
        return Need(
            rule.describe(),
            False,
            f"the lab hasn't found {', '.join(missing)}, so it can't be measured",
        )
    return Need(rule.describe(), True, "measured from values the lab found")


def stage_findings(notebook: Notebook) -> tuple[Finding | None, tuple[Finding, ...]]:
    """The lab's own look at stages (found or not), and its usable stage findings."""
    looked = _own(notebook.get(STAGES))
    stages = tuple(
        f for f in notebook if f.subject.startswith(STAGE) and usable(f) and _own(f) is not None
    )
    return looked, stages


def stages_looked_at(looked: Finding) -> tuple[int, ...]:
    """The stage values the lab looked at, from its stages finding."""
    values: set[int] = set()
    for evidence in looked.evidence:
        if evidence.details.get("kind") == "stages":
            values.update(int(v) for v in evidence.details.get("values", ()))
    return tuple(sorted(values))


def bonus_stages(notebook: Notebook) -> dict[int, tuple[Mapping[str, Any], tuple[str, ...]]]:
    """Each stage that ends on its own: its value, where the progress value is, its skips."""
    _, stages = stage_findings(notebook)
    bonus = {}
    for finding in stages:
        details = first_details(finding)
        if details is not None and details.get("ends_after") is not None:
            bonus[int(details["value"])] = (details, tuple(str(b) for b in details["skips"]))
    return bonus


def _for_real_need(rule: Rule, notebook: Notebook) -> Need:
    looked, _ = stage_findings(notebook)
    if looked is None:
        return Need(
            rule.describe(), False, "the lab hasn't looked for stages that end on their own"
        )
    if looked.found_with_cheats:
        return Need(rule.describe(), False, "the lab looked at stages only with cheats on")
    bonus = bonus_stages(notebook)
    if not bonus:
        return Need(
            rule.describe(), True, f"no stage it looked at ends on its own ({looked.claim})"
        )
    return Need(
        rule.describe(),
        True,
        f"stages that end on their own: {', '.join(str(v) for v in sorted(bonus))}",
    )


def _rule_need(rule: Rule, notebook: Notebook) -> Need:
    special = {
        RuleKind.SETTING: _setting_need,
        RuleKind.ONLY_HITS: _hits_need,
        RuleKind.WAY: _way_need,
        RuleKind.FOR_REAL: _for_real_need,
    }.get(rule.kind)
    if special is not None:
        return special(rule, notebook)
    role = _ROLE_OF.get(rule.kind)
    if role is None:
        return Need(rule.describe(), True, "checked from the emulator itself")
    if rule.kind is RuleKind.NO_LIVES_LOST and setback_place(notebook) is not None:
        return _setback_need(rule, notebook)
    return _role_need(rule, role, notebook)


def _setback_need(rule: Rule, notebook: Notebook) -> Need:
    """No lives lost, read off the value step 2 proved goes down at a setback (T-753a)."""
    setback = notebook.get(SETBACK)
    assert setback is not None
    return Need(rule.describe(), True, f"what goes down at a setback is proven: {setback.claim}")


def _role_need(rule: Rule, role: Role, notebook: Notebook) -> Need:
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
            else bool(offer_hit_kinds(notebook))
            if kind is RuleKind.ONLY_HITS
            else bool(offer_measures(notebook))
            if kind is RuleKind.WAY
            else _for_real_need(Rule(kind, 1), notebook).met
            if kind is RuleKind.FOR_REAL
            else _rule_need(Rule(kind, 1 if kind is RuleKind.TIME_LIMIT else None), notebook).met
        )
    )


def offer_measures(notebook: Notebook) -> tuple[str, ...]:
    """The values a particular way can measure, or be measured each time they go up."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    return tuple(sorted(known_values(notebook)))


def offer_hit_kinds(notebook: Notebook) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Each value an only-certain-hits rule can use, best first, with the values hits came at.

    Nothing is offered until health is confirmed, because the rule is about health going down.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not _rule_need(Rule(RuleKind.NO_DAMAGE), notebook).met:
        return ()
    usable = [
        finding
        for finding in notebook
        if finding.subject.startswith(HIT_KIND)
        and _own(finding) is not None
        and _usable_hits(finding) is None
    ]

    def rank(finding: Finding) -> tuple[int, str]:
        place = hit_kind_place(finding)
        return (int(place.get("rank", 0)) if place is not None else 0, finding.subject)

    return tuple((f.subject, hit_kind_values(f)) for f in sorted(usable, key=rank))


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
    # "get as far as you can" is not offered in the Challenges tab yet (T-755a).
    return tuple(f for f in Finish if f is not Finish.FAR and _finish_need(f, notebook).met)


# --- records ------------------------------------------------------------------------------


def challenge_to_record(challenge: Challenge) -> dict[str, Any]:
    return {
        "name": challenge.name,
        "finish": challenge.finish.value,
        "rules": [
            {"kind": r.kind.value, "frames": r.frames}
            | ({"setting": r.setting, "value": r.value} if r.kind is RuleKind.SETTING else {})
            | (
                {"hits": r.hits, "allowed": list(r.allowed or ())}
                if r.kind is RuleKind.ONLY_HITS
                else {}
            )
            | ({"way": _way_record(r.way)} if r.way is not None else {})
            for r in challenge.rules
        ],
    }


def _way_record(way: Way) -> dict[str, Any]:
    return {
        "measure": way.measure,
        "when": way.when,
        "better": way.better.value,
        "apart_from": way.apart_from,
    }


def _way_from(record: Mapping[str, Any]) -> Way:
    return Way(
        record["measure"], record["when"], Better(record["better"]), record.get("apart_from")
    )


def challenge_from_record(record: Mapping[str, Any]) -> Challenge:
    try:
        rules: Iterable[Mapping[str, Any]] = record["rules"]
        return Challenge(
            record["name"],
            Finish(record["finish"]),
            tuple(
                Rule(
                    RuleKind(r["kind"]),
                    r.get("frames"),
                    r.get("setting"),
                    r.get("value"),
                    r.get("hits"),
                    None if r.get("allowed") is None else tuple(r["allowed"]),
                    None if r.get("way") is None else _way_from(r["way"]),
                )
                for r in rules
            ),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InvalidValueError(f"a damaged challenge record: {exc}") from exc
