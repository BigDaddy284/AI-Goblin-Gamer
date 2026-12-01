"""The AI's own rules of play (DESIGN.md §3.4a, A-015).

A rule says which action to prefer for a value the lab cares about, and is made only from a
lab test in which one action was strictly best. Rules are checked against new moments; where a
rule fails, the lab looks for the memory byte that tells the failing moments apart, splits the
rule on it, and logs the change with its evidence. If nothing tells them apart, the rule is
marked unreliable instead of being trusted.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, GameId, InvalidValueError, StorageError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding.measuring import (
    LabTest,
    MomentResult,
    Watched,
    run_lab_test,
)
from ai_goblin_gamer.understanding.notebook import Notebook

RULES = "play rule"
CHANGES = "rule change"

ActionSteps = tuple[tuple[str, ...], ...]  # button names held on each frame


class Goal(Enum):
    KEEP = "keep {v} from going down"
    LOWER = "bring {v} down"
    RAISE = "raise {v}"

    def phrase(self, subject: str) -> str:
        return self.value.format(v=subject)


@dataclass(frozen=True, slots=True)
class Condition:
    """A memory byte's value is (or, with ``negate``, isn't) one of ``values``."""

    region: str
    address: int
    values: frozenset[int]
    negate: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip():
            raise InvalidValueError("a condition's region must be non-empty text")
        if isinstance(self.address, bool) or not isinstance(self.address, int) or self.address < 0:
            raise InvalidValueError(f"address must be a non-negative integer, got {self.address!r}")
        if (
            not isinstance(self.values, frozenset)
            or not self.values
            or not all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255
                for v in self.values
            )
        ):
            raise InvalidValueError("a condition needs one or more byte values (0-255)")
        if not isinstance(self.negate, bool):
            raise InvalidValueError("negate must be True or False")

    def holds(self, memory: Mapping[str, bytes]) -> bool:
        data = memory.get(self.region)
        if data is None or self.address >= len(data):
            raise InvalidValueError(f"{self.region} 0x{self.address:04X} wasn't read")
        return (data[self.address] in self.values) != self.negate

    def describe(self) -> str:
        values = sorted(self.values)
        listed = str(values[0]) if len(values) == 1 else "one of " + ", ".join(map(str, values))
        verb = "isn't" if self.negate else "is"
        return f"{self.region} 0x{self.address:04X} {verb} {listed}"


@dataclass(frozen=True, slots=True)
class PlayRule:
    id: str
    watched: Watched
    goal: Goal
    prefer: str
    over: tuple[str, ...]
    actions: Mapping[str, ActionSteps]  # the steps of ``prefer`` and of each of ``over``
    support: tuple[str, ...]  # the measured findings it was made from
    when: tuple[Condition, ...] = ()
    reliable: bool = True
    held_at: int = 0  # moments where a check found it held

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise InvalidValueError("a rule needs an id")
        if not isinstance(self.watched, Watched) or not isinstance(self.goal, Goal):
            raise InvalidValueError("a rule needs a watched value and a goal")
        if not self.over or self.prefer in self.over:
            raise InvalidValueError("a rule prefers one action over at least one other")
        if set(self.actions) != {self.prefer, *self.over}:
            raise InvalidValueError("a rule keeps the steps of exactly the actions it compares")
        for name, steps in self.actions.items():
            if not steps or not all(
                isinstance(step, tuple) and all(isinstance(b, str) for b in step) for step in steps
            ):
                raise InvalidValueError(f"action {name!r} needs button names for each frame")
        if not self.support or not all(isinstance(s, str) and s for s in self.support):
            raise InvalidValueError("a rule names the measured findings that support it")
        if not all(isinstance(c, Condition) for c in self.when):
            raise InvalidValueError("conditions must be Conditions")
        if not isinstance(self.reliable, bool):
            raise InvalidValueError("reliable must be True or False")
        if isinstance(self.held_at, bool) or not isinstance(self.held_at, int) or self.held_at < 0:
            raise InvalidValueError("held_at must be a non-negative whole number")

    def applies(self, memory: Mapping[str, bytes]) -> bool:
        return all(c.holds(memory) for c in self.when)

    def text(self) -> str:
        text = (
            f"to {self.goal.phrase(self.watched.subject)}, prefer {self.prefer} "
            f"over {', '.join(self.over)}"
        )
        if self.when:
            text += " when " + " and ".join(c.describe() for c in self.when)
        if not self.reliable:
            text += " (unreliable: it failed where the lab couldn't tell why)"
        return text


@dataclass(frozen=True, slots=True)
class RuleChange:
    """One entry of the log: the bug and the fix."""

    rule_id: str
    before: str | None  # None for a new rule
    after: str
    reason: str
    evidence: tuple[Mapping[str, Any], ...] = ()


class RuleBook:
    """The lab's rules of play for one game, with every change logged."""

    def __init__(self, game: GameId) -> None:
        if not isinstance(game, GameId):
            raise InvalidValueError(f"expected a GameId, got {game!r}")
        self.game = game
        self._rules: dict[str, PlayRule] = {}
        self._changes: list[RuleChange] = []

    def __iter__(self) -> Iterator[PlayRule]:
        return iter(self._rules.values())

    def __len__(self) -> int:
        return len(self._rules)

    def get(self, rule_id: str) -> PlayRule:
        try:
            return self._rules[rule_id]
        except KeyError:
            raise InvalidValueError(f"there is no rule {rule_id!r}") from None

    @property
    def changes(self) -> tuple[RuleChange, ...]:
        return tuple(self._changes)

    def add(
        self, rule: PlayRule, reason: str, evidence: Iterable[Mapping[str, Any]] = ()
    ) -> PlayRule:
        if not isinstance(rule, PlayRule):
            raise InvalidValueError(f"expected a PlayRule, got {rule!r}")
        if rule.id in self._rules:
            raise InvalidValueError(f"there is already a rule {rule.id!r}")
        self._rules[rule.id] = rule
        self._changes.append(RuleChange(rule.id, None, rule.text(), reason, tuple(evidence)))
        return rule

    def change(
        self, rule: PlayRule, reason: str, evidence: Iterable[Mapping[str, Any]] = ()
    ) -> PlayRule:
        before = self.get(rule.id)
        self._rules[rule.id] = rule
        if before.text() != rule.text():
            self._changes.append(
                RuleChange(rule.id, before.text(), rule.text(), reason, tuple(evidence))
            )
        return rule

    def next_id(self) -> str:
        return f"rule-{len(self._rules) + 1}"

    # --- storage ------------------------------------------------------------------------

    def save(self, store: GameStore) -> None:
        if not isinstance(store, GameStore) or store.game != self.game:
            raise InvalidValueError("save the rule book to its own game's store")
        store.put_all(RULES, {rule.id: _rule_record(rule) for rule in self._rules.values()})
        store.put_all(
            CHANGES,
            {f"{n:06d}": _change_record(c) for n, c in enumerate(self._changes, 1)},
        )

    @classmethod
    def load(cls, store: GameStore) -> RuleBook:
        book = cls(store.game)
        for key, record in store.all(RULES).items():
            try:
                rule = _rule_from(record)
                if rule.id != key:
                    raise InvalidValueError("stored under the wrong id")
            except (KeyError, TypeError, ValueError, InvalidValueError) as exc:
                raise StorageError(f"{store.path}: play rule {key!r} is damaged: {exc}") from exc
            book._rules[key] = rule
        for key, record in sorted(store.all(CHANGES).items()):
            try:
                book._changes.append(_change_from(record))
            except (KeyError, TypeError, ValueError, InvalidValueError) as exc:
                raise StorageError(f"{store.path}: rule change {key!r} is damaged: {exc}") from exc
        return book


def _rule_record(rule: PlayRule) -> dict[str, Any]:
    w = rule.watched
    return {
        "id": rule.id,
        "watched": [w.subject, w.region, w.address, w.size, w.order],
        "goal": rule.goal.name,
        "prefer": rule.prefer,
        "over": list(rule.over),
        "actions": {k: [list(step) for step in v] for k, v in rule.actions.items()},
        "support": list(rule.support),
        "when": [[c.region, c.address, sorted(c.values), c.negate] for c in rule.when],
        "reliable": rule.reliable,
        "held_at": rule.held_at,
    }


def _rule_from(r: dict[str, Any]) -> PlayRule:
    subject, region, address, size, order = r["watched"]
    return PlayRule(
        r["id"],
        Watched(subject, region, address, size, order),
        Goal[r["goal"]],
        r["prefer"],
        tuple(r["over"]),
        {k: tuple(tuple(step) for step in v) for k, v in r["actions"].items()},
        tuple(r["support"]),
        tuple(Condition(c[0], c[1], frozenset(c[2]), c[3]) for c in r["when"]),
        r["reliable"],
        r["held_at"],
    )


def _change_record(change: RuleChange) -> dict[str, Any]:
    return {
        "rule": change.rule_id,
        "before": change.before,
        "after": change.after,
        "reason": change.reason,
        "evidence": [dict(e) for e in change.evidence],
    }


def _change_from(r: dict[str, Any]) -> RuleChange:
    for key in ("rule", "after", "reason"):
        if not isinstance(r[key], str):
            raise InvalidValueError(f"{key} must be text")
    if r["before"] is not None and not isinstance(r["before"], str):
        raise InvalidValueError("before must be text or empty")
    if not isinstance(r["evidence"], list) or not all(isinstance(e, dict) for e in r["evidence"]):
        raise InvalidValueError("evidence must be a list of records")
    return RuleChange(r["rule"], r["before"], r["after"], r["reason"], tuple(r["evidence"]))


# --- making rules -------------------------------------------------------------------------


def _score(goal: Goal, results: Sequence[MomentResult]) -> tuple[float, ...]:
    """Lower is better."""
    n = len(results)
    average = sum(m.change for m in results) / n
    if goal is Goal.KEEP:
        return (sum(m.went_down for m in results) / n, -average)
    if goal is Goal.LOWER:
        return (average,)
    return (-average,)


def _strictly_best(goal: Goal, results: Mapping[str, Sequence[MomentResult]]) -> str | None:
    scored = {name: _score(goal, r) for name, r in results.items() if r}
    if len(scored) < 2:
        return None
    best = min(scored, key=lambda name: scored[name])
    if all(scored[best] < s for name, s in scored.items() if name != best):
        return best
    return None


def _names(steps: Iterable[Iterable[Button]]) -> ActionSteps:
    return tuple(tuple(sorted(b.name for b in step)) for step in steps)


def make_rule(
    test: LabTest,
    goal: Goal,
    actions: Mapping[str, Sequence[Iterable[Button]]],
    rule_id: str,
) -> PlayRule | None:
    """A rule from a lab test, if one action was strictly best for the goal; else None."""
    if not isinstance(test, LabTest) or not isinstance(goal, Goal):
        raise InvalidValueError("make a rule from a LabTest and a Goal")
    measured = {r.action: r.moments for r in test.results if r.measured}
    if set(measured) - set(actions):
        raise InvalidValueError("give the steps of every action in the lab test")
    best = _strictly_best(goal, measured)
    if best is None:
        return None
    over = tuple(name for name in measured if name != best)
    support = tuple(r.finding.subject for r in test.results if r.measured and r.finding is not None)
    return PlayRule(
        rule_id,
        test.watched,
        goal,
        best,
        over,
        {name: _names(actions[name]) for name in (best, *over)},
        support,
    )


# --- checking rules -----------------------------------------------------------------------


class CheckOutcome(Enum):
    HELD = "held"
    FIXED = "failed and was fixed"
    UNRELIABLE = "failed, and the lab couldn't tell why"
    NOT_CHECKED = "not checked"


@dataclass(frozen=True, slots=True)
class RuleCheck:
    outcome: CheckOutcome
    reason: str
    held: tuple[str, ...] = ()  # moments where it held
    failed: tuple[str, ...] = ()  # moments where it failed
    changes: tuple[RuleChange, ...] = field(default=())


def _memory(adapter: EmulatorAdapter, moment: StateHandle) -> dict[str, bytes]:
    adapter.load_state(moment)
    regions = adapter.capabilities.regions
    names = [r.name for r in regions if r.writable] or [r.name for r in regions]
    return {n: adapter.read_memory(n, 0, adapter.capabilities.region(n).size) for n in names}


def _separator(
    memories: Mapping[str, Mapping[str, bytes]], failed: Sequence[str], held: Sequence[str]
) -> Condition | None:
    """A byte whose values at the failing moments never appear where the rule held."""
    best: tuple[tuple[int, int, str, int], Condition] | None = None
    first = memories[failed[0]]
    for region, data in first.items():
        for address in range(len(data)):
            bad = {memories[m][region][address] for m in failed}
            good = {memories[m][region][address] for m in held}
            if bad & good:
                continue
            key = (len(bad), len(good), region, address)
            if best is None or key < best[0]:
                best = (key, Condition(region, address, frozenset(bad)))
    return None if best is None else best[1]


def _evidence(
    rule: PlayRule,
    test: LabTest,
    verdicts: Mapping[str, bool],
    memories: Mapping[str, Mapping[str, bytes]],
    split: Condition | None,
) -> tuple[dict[str, Any], ...]:
    out = []
    for moment, held in verdicts.items():
        entry: dict[str, Any] = {"state": moment, "held": held}
        for result in test.results:
            for m in result.moments:
                if m.state == moment:
                    entry[result.action] = {"change": m.change, "went_down": m.went_down}
        if split is not None:
            entry[f"{split.region} 0x{split.address:04X}"] = memories[moment][split.region][
                split.address
            ]
        out.append(entry)
    return tuple(out)


def check_rule(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    book: RuleBook,
    rule_id: str,
    moments: Sequence[StateHandle],
    *,
    follow: int = 0,
) -> RuleCheck:
    """Check a rule from new moments; fix it, or mark it unreliable, if it fails."""
    if not isinstance(book, RuleBook) or book.game != notebook.game:
        raise InvalidValueError("check a rule with its own game's rule book and notebook")
    rule = book.get(rule_id)
    if not moments or not all(isinstance(m, StateHandle) for m in moments):
        raise InvalidValueError("give at least one moment, each a save state")
    here = adapter.save_state()
    try:
        memories = {m.id: _memory(adapter, m) for m in moments}
    finally:
        adapter.load_state(here)
    fitting = [m for m in moments if rule.applies(memories[m.id])]
    if not fitting:
        return RuleCheck(CheckOutcome.NOT_CHECKED, "none of the moments fit the rule's conditions")
    steps = {
        name: [frozenset(Button(b) for b in step) for step in s] for name, s in rule.actions.items()
    }
    test = run_lab_test(
        adapter,
        notebook,
        rule.watched,
        fitting,
        steps,
        follow=follow,
        question=f"does '{rule.text()}' hold?",
    )
    per_moment: dict[str, dict[str, MomentResult]] = {}
    for result in test.results:
        for m in result.moments:
            per_moment.setdefault(m.state, {})[result.action] = m
    steady = {k: v for k, v in per_moment.items() if len(v) == len(rule.actions)}
    if not steady:
        return RuleCheck(CheckOutcome.NOT_CHECKED, "no moment played the same way twice")
    verdicts = {
        moment: all(
            _score(rule.goal, [results[rule.prefer]]) <= _score(rule.goal, [results[other]])
            for other in rule.over
        )
        for moment, results in steady.items()
    }
    held = tuple(m for m, ok in verdicts.items() if ok)
    failed = tuple(m for m, ok in verdicts.items() if not ok)
    if not failed:
        book.change(replace(rule, held_at=rule.held_at + len(held)), "checked")
        return RuleCheck(CheckOutcome.HELD, f"held at all {len(held)} moments", held)
    return _fix(book, rule, test, memories, steady, verdicts, held, failed)


def _fix(
    book: RuleBook,
    rule: PlayRule,
    test: LabTest,
    memories: Mapping[str, Mapping[str, bytes]],
    steady: Mapping[str, Mapping[str, MomentResult]],
    verdicts: Mapping[str, bool],
    held: tuple[str, ...],
    failed: tuple[str, ...],
) -> RuleCheck:
    split = _separator(memories, failed, held) if held else None
    where = f"it failed at {len(failed)} of {len(verdicts)} moments ({', '.join(failed)})"
    evidence = _evidence(rule, test, verdicts, memories, split)
    changes_before = len(book.changes)
    there = {name: [steady[m][name] for m in failed] for name in rule.actions}
    better = _strictly_best(rule.goal, there)
    if split is None:
        if not held and better is not None and better != rule.prefer:
            # Wrong everywhere it applies, and one action was clearly better: a plain fix.
            fixed = replace(
                rule,
                prefer=better,
                over=tuple(n for n in rule.actions if n != better),
                held_at=0,
            )
            book.change(fixed, f"{where}; {better} did better at every one", evidence)
            return RuleCheck(
                CheckOutcome.FIXED,
                f"{where}; now prefers {better}",
                held,
                failed,
                book.changes[changes_before:],
            )
        book.change(
            replace(rule, reliable=False),
            f"{where}, and no memory byte tells those moments apart",
            evidence,
        )
        return RuleCheck(
            CheckOutcome.UNRELIABLE,
            f"{where}; no memory byte tells those moments apart",
            held,
            failed,
            book.changes[changes_before:],
        )
    narrowed = replace(
        rule,
        when=(*rule.when, replace(split, negate=True)),
        held_at=rule.held_at + len(held),
    )
    book.change(narrowed, f"{where}; there {split.describe()}, and nowhere it held", evidence)
    if better is not None and better != rule.prefer:
        new = PlayRule(
            book.next_id(),
            rule.watched,
            rule.goal,
            better,
            tuple(n for n in rule.actions if n != better),
            rule.actions,
            rule.support,
            (*rule.when, split),
        )
        book.add(new, f"{better} did best at the moments where {split.describe()}", evidence)
    return RuleCheck(
        CheckOutcome.FIXED,
        f"{where}; split on {split.region} 0x{split.address:04X}",
        held,
        failed,
        book.changes[changes_before:],
    )
