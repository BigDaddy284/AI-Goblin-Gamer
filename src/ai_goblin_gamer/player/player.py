"""The player AI (DESIGN.md §3.5 "Who plays", §3.4a, §3.4b).

Only the lab plays. Before every move the player thinks ahead with save states. What it aims
for comes from what the lab has learned: the challenge's protected values must never break,
progress is worth a lot, and reaching values of button-moved memory it hasn't seen yet is
worth a little, so it explores forward when progress is far off. A value wider than one byte
carries into the byte beside it (a position past 255, say), so the bytes beside the ones the
buttons moved are explored too, and novelty is judged on each explored byte together with the
next one: a low byte that wraps round to values already seen still counts as new while the
byte above it is new. Its own rules of play add
the moves they recommend. Attempts are counted runs; a pass stands only after its replay.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import (
    Challenge,
    CountedRun,
    Outcome,
    RuleKind,
    play_counted_run,
    prove_counted_run,
    save_counted_run,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.thinking import Guard, Option, think_ahead
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    Notebook,
    Role,
    RuleBook,
    Watched,
    watch_role,
    watched_at,
)
from ai_goblin_gamer.understanding.places import first_details, usable

PROGRESS_WEIGHT = 1000.0
KEEP_WEIGHT = 50.0
NEW_VALUE_WEIGHT = 1.0

_GUARDED = {
    RuleKind.NO_DAMAGE: (Role.HEALTH, Guard.NEVER_DOWN),
    RuleKind.NO_LIVES_LOST: (Role.LIVES, Guard.NEVER_DOWN),
    RuleKind.NO_CONTINUES: (Role.CONTINUES, Guard.NEVER_CHANGES),
}


@dataclass(frozen=True, slots=True)
class PlayerSettings:
    move_frames: int = 8  # frames each move is held
    depth: int = 2  # moves looked ahead
    beam: int = 3  # futures kept at each level
    pairs: bool = True  # also try every pair of buttons together

    def __post_init__(self) -> None:
        for value, name in (
            (self.move_frames, "move_frames"),
            (self.depth, "depth"),
            (self.beam, "beam"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidValueError(f"{name} must be a whole number of at least 1")
        if not isinstance(self.pairs, bool):
            raise InvalidValueError("pairs must be True or False")

    def deeper(self) -> PlayerSettings:
        """More thought for the next attempt."""
        return replace(self, depth=self.depth + 1, beam=self.beam + 1)


def moves(buttons: Iterable[Button], frames: int, *, pairs: bool = True) -> tuple[Option, ...]:
    """Nothing, each button held, and (optionally) each pair of buttons held together."""
    pressable = tuple(buttons)
    if not all(isinstance(b, Button) for b in pressable):
        raise InvalidValueError("moves are made from Buttons")
    options = [Option.hold("nothing", (), frames)]
    options += [Option.hold(f"hold {b.name}", (b,), frames) for b in pressable]
    if pairs:
        options += [
            Option.hold(f"hold {a.name}+{b.name}", (a, b), frames)
            for a, b in itertools.combinations(pressable, 2)
        ]
    return tuple(options)


@dataclass(frozen=True, slots=True)
class Aims:
    """What the player aims for, from the challenge and the notebook."""

    guards: tuple[tuple[Watched, Guard], ...]  # never broken in any future it takes
    progress: Watched | None  # the end-of-level value
    keep: tuple[Watched, ...]  # values it tries not to lose though no rule protects them
    explore: tuple[tuple[str, int], ...]  # (region, address) moved by buttons, and beside them

    def describe(self) -> tuple[str, ...]:
        verbs = {Guard.NEVER_DOWN: "go down", Guard.NEVER_CHANGES: "change"}
        lines = [f"never lets {w.subject} {verbs[g]}" for w, g in self.guards]
        if self.progress is not None:
            lines.append(f"aims to raise {self.progress.subject} (the end of a level)")
        lines += [f"tries not to lose {w.subject}" for w in self.keep]
        if self.explore:
            lines.append(
                f"explores {len(self.explore)} memory bytes the buttons move or that are "
                "beside them"
            )
        return tuple(lines)


def aims_for(challenge: Challenge, notebook: Notebook) -> Aims:
    if not isinstance(challenge, Challenge) or not isinstance(notebook, Notebook):
        raise InvalidValueError("aims come from a Challenge and a Notebook")
    guards = []
    guarded_roles = set()
    for rule in challenge.rules:
        if rule.kind in _GUARDED:
            role, guard = _GUARDED[rule.kind]
            watched = watch_role(notebook, role)
            if watched is not None:
                guards.append((watched, guard))
                guarded_roles.add(role)
    keep = tuple(
        w
        for role in (Role.HEALTH, Role.LIVES)
        if role not in guarded_roles and (w := watch_role(notebook, role)) is not None
    )
    progress = None
    level = notebook.get(END_OF_LEVEL)
    details = first_details(level) if level is not None and usable(level) else None
    if details is not None and "region" in details:
        progress = watched_at(str(details.get("value_subject", "progress")), details)
    explore: set[tuple[str, int]] = set()
    for finding in notebook:
        if not usable(finding):
            continue
        for evidence in finding.evidence:
            touched = evidence.details.get("touched")
            if (
                evidence.supports
                and "button" in evidence.details
                and isinstance(touched, list | tuple)
            ):
                for region, address in touched:
                    explore.update(
                        (str(region), a)
                        for a in (int(address) - 1, int(address), int(address) + 1)
                        if a >= 0
                    )
    return Aims(tuple(guards), progress, keep, tuple(sorted(explore)))


def _value(record: FrameRecord, watched: Watched) -> int | None:
    data = record.memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        return None
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


class PlayerAI:
    """A counted-run player: thinks ahead at the start of every move, then plays it."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        notebook: Notebook,
        challenge: Challenge,
        *,
        settings: PlayerSettings | None = None,
        book: RuleBook | None = None,
        aims: Aims | None = None,
    ) -> None:
        self.settings = PlayerSettings() if settings is None else settings
        if not isinstance(self.settings, PlayerSettings):
            raise InvalidValueError("settings must be PlayerSettings")
        if book is not None and (not isinstance(book, RuleBook) or book.game != notebook.game):
            raise InvalidValueError("the rule book must be this game's")
        self.adapter = adapter
        if aims is not None and not isinstance(aims, Aims):
            raise InvalidValueError("aims must be Aims")
        self.aims = aims_for(challenge, notebook) if aims is None else aims
        self.book = book
        self.options = moves(
            adapter.capabilities.buttons, self.settings.move_frames, pairs=self.settings.pairs
        )
        self._explored = frozenset(self.aims.explore)
        self.seen: set[tuple[str, int, int, int]] = set()
        self.queue: list[frozenset[Button]] = []
        self.thoughts = 0
        self.stopped: str | None = None

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        self._see(record)
        if not self.queue:
            options = self.options + self._rule_moves(record)
            plan = think_ahead(
                self.adapter,
                options,
                self._evaluate,
                depth=self.settings.depth,
                beam=self.settings.beam,
            )
            self.thoughts += 1
            if plan.choice is None:
                self.stopped = f"no safe move: {plan.reason}"
                return None
            self.queue = list(plan.choice.steps)
        return self.queue.pop(0)

    def _see(self, record: FrameRecord) -> None:
        self.seen.update(self._situation(record))

    def _situation(self, record: FrameRecord) -> set[tuple[str, int, int, int]]:
        """Each explored byte with the explored byte after it (-1 if that one isn't explored)."""
        keys = set()
        explored = self._explored
        for region, address in self.aims.explore:
            data = record.memory.get(region)
            if data is None or address >= len(data):
                continue
            after = address + 1
            pair = data[after] if (region, after) in explored and after < len(data) else -1
            keys.add((region, address, data[address], pair))
        return keys

    def _rule_moves(self, record: FrameRecord) -> tuple[Option, ...]:
        if self.book is None:
            return ()
        names = {b.name: b for b in self.adapter.capabilities.buttons}
        extra = []
        for rule in self.book:
            if not rule.reliable:
                continue
            try:
                if not rule.applies(record.memory):
                    continue
            except InvalidValueError:
                continue  # its condition is on memory this run doesn't record
            steps = rule.actions[rule.prefer]
            if all(b in names for step in steps for b in step):
                held = tuple(frozenset(names[b] for b in step) for step in steps)
                extra.append(Option(f"{rule.id}: {rule.prefer}", held))
        return tuple(extra)

    def _evaluate(self, records: Sequence[FrameRecord]) -> float | None:
        aims = self.aims
        if any(_breaks(records, watched, guard) for watched, guard in aims.guards):
            return None
        score = 0.0
        if aims.progress is not None:
            values = _values(records, aims.progress)
            if values:
                score += PROGRESS_WEIGHT * (values[-1] - values[0])
        for watched in aims.keep:
            values = _values(records, watched)
            score -= KEEP_WEIGHT * sum(max(a - b, 0) for a, b in itertools.pairwise(values))
        return score + NEW_VALUE_WEIGHT * len(self._new_values(records))

    def _new_values(self, records: Sequence[FrameRecord]) -> set[tuple[str, int, int, int]]:
        new: set[tuple[str, int, int, int]] = set()
        for record in records[1:]:
            new.update(self._situation(record) - self.seen)
        return new


def _values(records: Sequence[FrameRecord], watched: Watched) -> list[int]:
    values: list[int] = []
    for record in records:
        value = _value(record, watched)
        if value is not None:
            values.append(value)
    return values


def _breaks(records: Sequence[FrameRecord], watched: Watched, guard: Guard) -> bool:
    for a, b in itertools.pairwise(_values(records, watched)):
        if (guard is Guard.NEVER_DOWN and b < a) or (guard is Guard.NEVER_CHANGES and b != a):
            return True
    return False


# --- attempting a challenge -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AttemptSettings:
    player: PlayerSettings = PlayerSettings()  # for the first attempt; deeper after each
    tries: int = 3
    max_frames: int = 36000  # the most frames one attempt may play

    def __post_init__(self) -> None:
        if not isinstance(self.player, PlayerSettings):
            raise InvalidValueError("player must be PlayerSettings")
        for value, name in ((self.tries, "tries"), (self.max_frames, "max_frames")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidValueError(f"{name} must be a whole number of at least 1")


@dataclass(frozen=True, slots=True)
class AttemptReport:
    runs: tuple[CountedRun, ...]  # every attempt, in order
    lines: tuple[str, ...]  # one plain line per attempt

    @property
    def proven(self) -> CountedRun | None:
        return next((r for r in self.runs if r.proven), None)


def attempt(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    challenge: Challenge,
    *,
    settings: AttemptSettings | None = None,
    start: StateHandle | None = None,
    book: RuleBook | None = None,
    store: GameStore | None = None,
) -> AttemptReport:
    """Attempt a challenge in counted runs, thinking harder after each failure.

    Stops at the first pass proven by replay, when a run can't be judged (more thought
    won't change that), or after ``settings.tries`` attempts. Every attempt is kept in
    ``store``.
    """
    plan = AttemptSettings() if settings is None else settings
    if not isinstance(plan, AttemptSettings):
        raise InvalidValueError("settings must be AttemptSettings")
    current = plan.player
    runs: list[CountedRun] = []
    lines: list[str] = []
    for number in range(1, plan.tries + 1):
        player = PlayerAI(adapter, notebook, challenge, settings=current, book=book)
        run = play_counted_run(
            adapter, engine, notebook, challenge, player, start=start, max_frames=plan.max_frames
        )
        if run.passed:
            run = prove_counted_run(adapter, engine, notebook, run)
        if store is not None:
            save_counted_run(store, run)
        runs.append(run)
        line = (
            f"attempt {number} (looking {current.depth} moves ahead, keeping {current.beam}): "
            f"{run.verdict.outcome.value}: {run.verdict.reason}"
        )
        if run.passed and run.proof is not None:
            line += f"; replay: {run.proof.reason}"
        if player.stopped is not None:
            line += f"; the player stopped ({player.stopped})"
        lines.append(line)
        if run.proven or run.verdict.outcome is Outcome.CANT_BE_JUDGED:
            break
        current = current.deeper()
    return AttemptReport(tuple(runs), tuple(lines))
