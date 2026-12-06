"""The player AI (DESIGN.md §3.5 "Who plays", §3.4a, §3.4b).

Only the lab plays. Before every move the player thinks ahead with save states. What it aims
for comes from what the lab has learned: the challenge's protected values must never break,
progress is worth a lot, and reaching values of button-moved memory it hasn't seen yet is
worth a little, so it explores forward when progress is far off. A value wider than one byte
carries into the byte beside it (a position past 255, say), so the bytes beside the ones the
buttons moved are explored too, and novelty is judged on each explored byte together with the
next one: a low byte that wraps round to values already seen still counts as new while the
byte above it is new. Novelty is also judged stage by stage (by the lab's progress values,
when it knows any), so places seen in one level are new again in the next. On a long
exploration (``revisits``), a situation seen before still counts a little, less the more
often it has been seen, so the player heads for the least-visited ways rather than standing
still when nothing in reach is new. Its own rules of play add the moves they recommend.
With bonus stages to play for real, it never imagines a future that idles or skips in one.
Attempts are counted runs; a pass stands only after its replay.
"""

from __future__ import annotations

import itertools
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import (
    Better,
    Challenge,
    CountedRun,
    Outcome,
    RuleKind,
    Watch,
    bonus_stages,
    hit_kind_place,
    known_values,
    play_counted_run,
    prove_counted_run,
    save_counted_run,
)
from ai_goblin_gamer.cheats import CheatEngine
from ai_goblin_gamer.core import Button, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player.network import Network
from ai_goblin_gamer.player.observing import ObservationSpec
from ai_goblin_gamer.player.thinking import Guard, Option, think_ahead
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    END_OF_LEVEL,
    TOGETHER,
    Confidence,
    Notebook,
    Role,
    RuleBook,
    Together,
    Watched,
    stop_buttons,
    watch_role,
    watched_at,
)
from ai_goblin_gamer.understanding.places import first_details, usable, value_places

LOG = logging.getLogger(__name__)

PROGRESS_WEIGHT = 1000.0
KEEP_WEIGHT = 50.0
NEW_VALUE_WEIGHT = 1.0
PROGRESS_DELAY = 1.0  # taken off per frame the progress waits: progress now beats progress later
WAY_WEIGHT = 2.0  # each point of a particular way's measure, at each of its moments
REVISIT_SHARE = 0.5  # at most what seen situations add together: less than one new one
# A move is carried on only while holding it again, ``depth`` moves on, scores at least this
# share of the last full search's best (T-705).
CARRY_SHARE = 0.5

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
    revisits: bool = False  # when nothing in reach is new, head for the least-visited way
    carry_on: bool = True  # hold the chosen move again while that still goes well (T-705)
    carry_most: int = 8  # the most moves carried in a row before a full search

    def __post_init__(self) -> None:
        for value, name in (
            (self.move_frames, "move_frames"),
            (self.depth, "depth"),
            (self.beam, "beam"),
            (self.carry_most, "carry_most"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise InvalidValueError(f"{name} must be a whole number of at least 1")
        if not isinstance(self.pairs, bool):
            raise InvalidValueError("pairs must be True or False")
        if not isinstance(self.revisits, bool):
            raise InvalidValueError("revisits must be True or False")
        if not isinstance(self.carry_on, bool):
            raise InvalidValueError("carry_on must be True or False")

    def deeper(self) -> PlayerSettings:
        """More thought for the next attempt."""
        return replace(self, depth=self.depth + 1, beam=self.beam + 1)


def moves(
    buttons: Iterable[Button],
    frames: int,
    *,
    pairs: bool = True,
    together: Together | None = None,
    leave_out: Iterable[str] = (),
) -> tuple[Option, ...]:
    """Nothing, each button held, and (optionally) buttons held together.

    No move holds a button named in ``leave_out``: the buttons the lab found to stop the game
    (T-731 Part B), which a player holding them would learn nothing from.

    Without anything learned about the buttons, that is each pair. With ``together`` (T-630):
    each pair except those of two buttons that each did something alone and together played out
    exactly as a smaller part of them does (they cancel, or one overrides the other), then each
    larger set shown to do something of its own. A pair with a button that did nothing alone
    stays: what was learned is of one moment, and such a button may only have been of no use
    there.
    """
    given = tuple(buttons)
    if not all(isinstance(b, Button) for b in given):
        raise InvalidValueError("moves are made from Buttons")
    left_out = frozenset(leave_out)
    if not all(isinstance(name, str) for name in left_out):
        raise InvalidValueError("leave_out names buttons")
    pressable = tuple(b for b in given if b.name not in left_out)
    if together is not None and not isinstance(together, Together):
        raise InvalidValueError("what buttons do together must be a Together")
    options = [Option.hold("nothing", (), frames)]
    options += [Option.hold(f"hold {b.name}", (b,), frames) for b in pressable]
    if not pairs:
        return tuple(options)
    # A moment that didn't answer to the pad teaches nothing: no button did something alone
    # there, so no pair is left out, and such a result names no set that adds something.
    for a, b in itertools.combinations(pressable, 2):
        if together is not None and _wasted(together, a, b):
            continue
        options.append(Option.hold(f"hold {a.name}+{b.name}", (a, b), frames))
    if together is not None:
        known = {b.name for b in pressable}
        for names in together.adding():
            if len(names) > 2 and known.issuperset(names):
                chosen = tuple(b for b in pressable if b.name in names)
                options.append(
                    Option.hold("hold " + "+".join(b.name for b in chosen), chosen, frames)
                )
    return tuple(options)


def _wasted(learned: Together, a: Button, b: Button) -> bool:
    """Both buttons did something alone, and held together they were shown to add nothing."""
    alone = (learned.of((a.name,)), learned.of((b.name,)))
    pair = learned.of((a.name, b.name))
    return (
        pair is not None
        and pair.adds is False
        and all(one is not None and one.adds is True for one in alone)
    )


def learned_together(notebook: Notebook) -> Together | None:
    """What the lab itself confirmed about buttons held together, if it is in the notebook."""
    finding = notebook.get(TOGETHER)
    if finding is None or finding.imported or finding.confidence is not Confidence.CONFIRMED:
        return None
    try:
        return Together.from_finding(finding)
    except InvalidValueError as exc:  # said, and the moves are then the ones for nothing known
        LOG.warning("What buttons do together can't be read from the notebook: %s", exc)
        return None


@dataclass(frozen=True, slots=True)
class HitGuard:
    """Health may go down only while ``kind`` had one of the ``allowed`` values the frame before."""

    health: Watched
    kind: Watched
    allowed: tuple[int, ...]

    def broken(self, records: Sequence[FrameRecord]) -> bool:
        for a, b in itertools.pairwise(records):
            before, after, kind = (
                _value(a, self.health),
                _value(b, self.health),
                _value(a, self.kind),
            )
            if before is None or after is None or kind is None:
                continue
            if after < before and kind not in self.allowed:
                return True
        return False


@dataclass(frozen=True, slots=True)
class StageGuard:
    """Bonus stages played for real, read as the referee reads it.

    The stage an input was pressed in is ``progress`` on the frame before. In a bonus stage
    (a key of ``bonus``), holding one of its skip buttons breaks it, and so does nothing
    pressed for more than ``frames`` frames in a row; the count starts again on entering one.
    """

    progress: Watched
    bonus: Mapping[int, frozenset[str]]  # each bonus stage's value: the buttons that skip it
    frames: int

    def __post_init__(self) -> None:
        if not isinstance(self.progress, Watched):
            raise InvalidValueError("progress must be Watched")
        if not isinstance(self.bonus, Mapping) or not all(
            isinstance(v, int)
            and not isinstance(v, bool)
            and isinstance(k, frozenset)
            and all(isinstance(b, str) for b in k)
            for v, k in self.bonus.items()
        ):
            raise InvalidValueError("bonus must map stage values to frozensets of button names")
        if isinstance(self.frames, bool) or not isinstance(self.frames, int) or self.frames < 1:
            raise InvalidValueError("frames must be a whole number of at least 1")

    def idle_after(self, records: Sequence[FrameRecord], idle: int = 0) -> int | None:
        """The count of idle frames in a bonus stage after these records, starting from
        ``idle``; None if they break the rule."""
        for a, b in itertools.pairwise(records):
            stage = _value(a, self.progress)
            skips = self.bonus.get(stage) if stage is not None else None
            if skips is None:
                idle = 0
                continue
            held = {x.name for x in b.inputs}
            if held & skips:
                return None
            idle = 0 if held else idle + 1
            if idle > self.frames:
                return None
        return idle

    def describe(self) -> str:
        stages = ", ".join(
            f"{v} (skipped by {' or '.join(sorted(k))})" if k else str(v)
            for v, k in sorted(self.bonus.items())
        )
        return (
            f"plays the stages at {self.progress.subject} {stages} for real: never more than "
            f"{self.frames} frames with nothing pressed, and no skips"
        )


@dataclass(frozen=True, slots=True)
class WayAim:
    """A particular way to do well at: the measure at each moment, higher or lower.

    Read as the referee reads it: on the frame before each moment ``when`` goes up, or before
    each new press of ``button``; with ``other``, the distance between the two values.
    """

    measure: Watched
    higher: bool
    other: Watched | None = None
    when: Watched | None = None
    button: str | None = None

    def __post_init__(self) -> None:
        if (self.when is None) == (self.button is None):
            raise InvalidValueError("a way's moment is a value going up or a button pressed")

    def _moment(self, a: FrameRecord, b: FrameRecord) -> bool:
        if self.button is not None:
            pressed = {x.name for x in b.inputs} - {x.name for x in a.inputs}
            return self.button in pressed
        assert self.when is not None
        before, after = _value(a, self.when), _value(b, self.when)
        return before is not None and after is not None and after > before

    def score(self, records: Sequence[FrameRecord]) -> float:
        """The moments in these frames, each worth more the better it was done."""
        total = 0.0
        for a, b in itertools.pairwise(records):
            if not self._moment(a, b):
                continue
            value = _value(a, self.measure)
            other = _value(a, self.other) if self.other is not None else None
            if value is None or (self.other is not None and other is None):
                continue
            measured = abs(value - other) if other is not None else value
            # Every moment counts for something, so the way never stops the deed itself;
            # how it was done decides how much.
            total += measured if self.higher else self.top - measured
        return total

    @property
    def top(self) -> int:
        """The most the measure can be (a distance between two such values too)."""
        return (1 << (8 * self.measure.size)) - 1

    def describe(self) -> str:
        what = (
            self.measure.subject
            if self.other is None
            else f"the distance from {self.measure.subject} to {self.other.subject}"
        )
        moment = (
            f"{self.button} is pressed"
            if self.button is not None
            else f"{self.when.subject if self.when is not None else ''} goes up"
        )
        return f"aims to keep {what} {'high' if self.higher else 'low'} each time {moment}"


@dataclass(frozen=True, slots=True)
class Aims:
    """What the player aims for, from the challenge and the notebook."""

    guards: tuple[tuple[Watched, Guard], ...]  # never broken in any future it takes
    progress: Watched | None  # the end-of-level value
    keep: tuple[Watched, ...]  # values it tries not to lose though no rule protects them
    explore: tuple[tuple[str, int], ...]  # (region, address) moved by buttons, and beside them
    stages: tuple[Watched, ...] = ()  # progress values: novelty is judged stage by stage
    # Only certain hits: health may go down only while the kind value was allowed the frame
    # before (as the referee checks); never broken in any future it takes.
    hits: HitGuard | None = None
    way: WayAim | None = None  # a particular way: the score it tries to make good
    for_real: StageGuard | None = None  # bonus stages played for real; never broken

    def describe(self) -> tuple[str, ...]:
        verbs = {Guard.NEVER_DOWN: "go down", Guard.NEVER_CHANGES: "change"}
        lines = [f"never lets {w.subject} {verbs[g]}" for w, g in self.guards]
        if self.hits is not None:
            allowed = " or ".join(str(v) for v in self.hits.allowed)
            lines.append(
                f"lets {self.hits.health.subject} go down only while {self.hits.kind.subject} "
                f"is {allowed}"
            )
        if self.for_real is not None:
            lines.append(self.for_real.describe())
        if self.progress is not None:
            lines.append(f"aims to raise {self.progress.subject} (the end of a level)")
        if self.way is not None:
            lines.append(self.way.describe())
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
    places = value_places(notebook)
    stages = tuple(
        watched_at(subject, places[subject])
        for subject in sorted(
            f.subject.removeprefix("progress: ")
            for f in notebook
            if f.subject.startswith("progress: ") and usable(f)
        )
        if subject in places
    )
    return Aims(
        tuple(guards),
        progress,
        keep,
        tuple(sorted(explore)),
        stages,
        _hit_guard(challenge, notebook),
        _way_aim(challenge, notebook),
        _stage_guard(challenge, notebook),
    )


def _stage_guard(challenge: Challenge, notebook: Notebook) -> StageGuard | None:
    rule = challenge.rule(RuleKind.FOR_REAL)
    if rule is None or rule.frames is None:
        return None
    level = notebook.get(END_OF_LEVEL)
    place = first_details(level) if level is not None else None
    bonus = bonus_stages(notebook)
    if place is None or "region" not in place or not bonus:
        return None  # nothing to keep to, or the referee says why it can't be judged
    progress = watched_at(str(place.get("value_subject", "progress")), place)
    skips = {value: frozenset(names) for value, (_, names) in bonus.items()}
    return StageGuard(progress, skips, rule.frames)


def _way_aim(challenge: Challenge, notebook: Notebook) -> WayAim | None:
    rule = challenge.rule(RuleKind.WAY)
    way = rule.way if rule is not None else None
    if way is None:
        return None
    known = known_values(notebook)
    if any(v not in known for v in way.values):
        return None  # the score will say what can't be measured
    return WayAim(
        watched_at(way.measure, known[way.measure]),
        way.better is Better.HIGHER,
        None if way.apart_from is None else watched_at(way.apart_from, known[way.apart_from]),
        None if way.button is not None else watched_at(way.when, known[way.when]),
        way.button,
    )


def _hit_guard(challenge: Challenge, notebook: Notebook) -> HitGuard | None:
    rule = challenge.rule(RuleKind.ONLY_HITS)
    if rule is None or rule.hits is None or rule.allowed is None:
        return None
    health = watch_role(notebook, Role.HEALTH)
    finding = notebook.get(rule.hits)
    place = hit_kind_place(finding) if finding is not None else None
    if health is None or place is None:
        return None  # the referee says why it can't be judged
    return HitGuard(health, watched_at(rule.place, place), rule.allowed)


def _value(record: FrameRecord, watched: Watched) -> int | None:
    data = record.memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        return None
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")


class PlayerAI:
    """A counted-run player: thinks ahead at the start of every move, then plays it.

    After a full search has chosen a move, it carries that move on (T-705) while holding it
    again still goes well: it imagines that one line over the same horizon (``depth`` moves),
    with the same guards, from the very state it plays from, and holds the move without a full
    search when the line breaks nothing and scores at least ``CARRY_SHARE`` of the full
    search's best (which must be above 0). At most ``carry_most`` moves are carried in a row,
    and a play rule's move is never carried. Otherwise it runs the full search.

    With a ``policy`` (the network trained in practice, T-734), when no move is carried it
    imagines the network's most likely move from this very state, as one line over the same
    horizon with the same guards, and plays that move without a full search under the carry's
    own conditions: the last full search's best was above 0, the line breaks nothing and scores
    at least ``CARRY_SHARE`` of that best, and fewer than ``carry_most`` moves (carried or the
    network's, counted together) have been played since the last full search. Otherwise it
    searches as without one, so a move that is safe but goes nowhere can't be played for ever.
    Without a policy every choice is exactly as before.
    """

    def __init__(
        self,
        adapter: EmulatorAdapter,
        notebook: Notebook,
        challenge: Challenge,
        *,
        settings: PlayerSettings | None = None,
        book: RuleBook | None = None,
        aims: Aims | None = None,
        policy: Network | None = None,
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
            adapter.capabilities.buttons,
            self.settings.move_frames,
            pairs=self.settings.pairs,
            together=learned_together(notebook),
            leave_out=stop_buttons(notebook),
        )
        self.left_out = stop_buttons(notebook)  # never held by any move (T-731 Part B)
        self._explored = frozenset(self.aims.explore)
        self.seen: Counter[tuple[str, int, int, int, tuple[int, ...]]] = (
            Counter()
        )  # how often each was seen
        self.queue: list[frozenset[Button]] = []
        self.idle = 0  # frames in a row with nothing pressed in a bonus stage, so far
        self._last: FrameRecord | None = None
        self.thoughts = 0  # full searches made
        self.carried = 0  # moves carried since the last full search
        self.carries = 0  # all moves carried so far
        self._last_choice: Option | None = None  # the last full search's move, to carry on
        self._last_best: float | None = None  # the last full search's best score
        self.stopped: str | None = None
        self.policy = policy
        self.policy_moves = 0  # moves the network chose and the player played
        self._sight: ObservationSpec | None = None  # how the network sees the game
        self._last_action: int | None = None  # the network's number for the last move played
        if policy is not None:
            self._sight = _policy_sight(policy, self.options)

    def __call__(self, record: FrameRecord) -> Iterable[Button] | None:
        self._see(record)
        if not self.queue:
            carried = self._carry()
            if carried is not None:
                self._played(carried)
                self.queue = list(carried.steps)
                return self.queue.pop(0)
            chosen = self._network_move()
            if chosen is not None:
                self.policy_moves += 1
                self._played(chosen)
                self.queue = list(chosen.steps)
                return self.queue.pop(0)
            options = self.options + self._rule_moves(record)
            plan = think_ahead(
                self.adapter,
                options,
                self._evaluate,
                depth=self.settings.depth,
                beam=self.settings.beam,
            )
            self.thoughts += 1
            self.carried = 0
            self._last_best = plan.score
            # A play rule's move is never carried on: only the player's own moves are.
            self._last_choice = plan.choice if plan.choice in self.options else None
            if plan.choice is None:
                self.stopped = f"no safe move: {plan.reason}"
                return None
            self._played(plan.choice)
            self.queue = list(plan.choice.steps)
        return self.queue.pop(0)

    def _played(self, option: Option) -> None:
        """The move about to be played, as the network's last action (when it has a policy)."""
        if self.policy is not None:
            names = self.policy.actions
            self._last_action = names.index(option.name) if option.name in names else None

    def _network_move(self) -> Option | None:
        """The network's most likely move, if imagining it over the same horizon, with the
        same guards, from this very state breaks nothing and goes as well as a carried move
        must, within the carry's bound (T-734)."""
        best = self._last_best
        if (
            self.policy is None
            or self._sight is None
            or best is None
            or best <= 0
            or self.carried >= self.settings.carry_most
        ):
            return None
        sight = self._sight
        seen = sight.observe(sight.read(self.adapter), self._last_action)
        name = self.policy.actions[self.policy.best(seen)]
        option = next(o for o in self.options if o.name == name)
        line = think_ahead(
            self.adapter, (option,), self._evaluate, depth=self.settings.depth, beam=1
        )
        if line.choice is None or line.score is None or line.score < CARRY_SHARE * best:
            return None  # its line breaks something or goes less well: search instead
        self.carried += 1  # counted with the carried moves, toward a full search
        return option

    def _carry(self) -> Option | None:
        """The last full search's move, if holding it again ``depth`` moves on still goes well:
        imagined over the same horizon, with the same guards, from this very state."""
        last, best = self._last_choice, self._last_best
        if (
            not self.settings.carry_on
            or last is None
            or best is None
            or best <= 0
            or self.carried >= self.settings.carry_most
        ):
            return None
        line = think_ahead(self.adapter, (last,), self._evaluate, depth=self.settings.depth, beam=1)
        if line.choice is None or line.score is None or line.score < CARRY_SHARE * best:
            return None
        self.carried += 1
        self.carries += 1
        return line.choice

    def _see(self, record: FrameRecord) -> None:
        self.seen.update(self._situation(record))
        guard = self.aims.for_real
        if guard is not None and self._last is not None:
            # The real run so far: thinking ahead starts from its count of idle frames.
            self.idle = guard.idle_after((self._last, record), self.idle) or 0
        self._last = record

    def _situation(self, record: FrameRecord) -> set[tuple[str, int, int, int, tuple[int, ...]]]:
        """Each explored byte with the explored byte after it (-1 if that one isn't explored),
        and the stage: the progress values (empty if none is known)."""
        keys = set()
        explored = self._explored
        stage = tuple(-1 if (v := _value(record, w)) is None else v for w in self.aims.stages)
        for region, address in self.aims.explore:
            data = record.memory.get(region)
            if data is None or address >= len(data):
                continue
            after = address + 1
            pair = data[after] if (region, after) in explored and after < len(data) else -1
            keys.add((region, address, data[address], pair, stage))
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
            if any(b in self.left_out for step in steps for b in step):
                continue  # it would hold a button that stops the game
            if all(b in names for step in steps for b in step):
                held = tuple(frozenset(names[b] for b in step) for step in steps)
                extra.append(Option(f"{rule.id}: {rule.prefer}", held))
        return tuple(extra)

    def _evaluate(self, records: Sequence[FrameRecord]) -> float | None:
        aims = self.aims
        if any(_breaks(records, watched, guard) for watched, guard in aims.guards):
            return None
        if aims.hits is not None and aims.hits.broken(records):
            return None
        if aims.for_real is not None and aims.for_real.idle_after(records, self.idle) is None:
            return None
        score = 0.0
        if aims.progress is not None:
            values = _values(records, aims.progress)
            if values:
                score += PROGRESS_WEIGHT * (values[-1] - values[0])
                # Sooner is better: otherwise a future that waits and then makes the same
                # progress scores as well (or better, by what it sees on the way), and the
                # player puts the progress off for ever.
                first = next((k for k, v in enumerate(values) if v > values[0]), None)
                if first is not None:
                    score -= PROGRESS_DELAY * first
        for watched in aims.keep:
            values = _values(records, watched)
            score -= KEEP_WEIGHT * sum(max(a - b, 0) for a, b in itertools.pairwise(values))
        if aims.way is not None:
            score += WAY_WEIGHT * aims.way.score(records)
        return score + NEW_VALUE_WEIGHT * self._novelty(records)

    def _novelty(self, records: Sequence[FrameRecord]) -> float:
        """One for each situation a future reaches that has never been seen. With ``revisits``
        on, situations seen before add a little, less the more often they have been (all of
        them together less than one new one), so when nothing in reach is new the least-visited
        way still wins: a long exploration doesn't stand still where everything has been seen.

        The situations are summed in their own sorted order (T-713): a set's order changes with
        the hash seed, and a sum of fractions in another order can differ in its last bit, which
        was enough to change which of two equally good futures was kept.
        """
        found: set[tuple[str, int, int, int, tuple[int, ...]]] = set()
        for record in records[1:]:
            found.update(self._situation(record))
        reached = sorted(found)  # (region, address, value, next value, stage): names each one
        new = sum(1 for k in reached if k not in self.seen)
        if not self.settings.revisits:
            return new
        old = [1 / (1 + self.seen[k]) for k in reached if k in self.seen]
        return new + (sum(old) / len(old) if old else 0.0) * REVISIT_SHARE


def _policy_sight(policy: Network, options: Sequence[Option]) -> ObservationSpec:
    """How the network sees the game, checked against the moves this player has."""
    if not isinstance(policy, Network):
        raise InvalidValueError(f"the policy must be a Network, got {policy!r}")
    data = policy.spec.get("observation")
    if not isinstance(data, Mapping):
        raise InvalidValueError("the network doesn't say how it sees the game")
    sight = ObservationSpec.from_data(data)
    if sight.names() != policy.inputs or sight.actions != policy.actions:
        raise InvalidValueError("the network's inputs don't match how it says it sees the game")
    names = {o.name for o in options}
    missing = [a for a in policy.actions if a not in names]
    if missing:
        raise InvalidValueError(f"the network chooses moves this player hasn't: {missing[0]!r}")
    return sight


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


def attempt(  # noqa: PLR0913 - the attempt's parts, each a keyword after the first four
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    challenge: Challenge,
    *,
    settings: AttemptSettings | None = None,
    start: StateHandle | None = None,
    book: RuleBook | None = None,
    store: GameStore | None = None,
    watch: Watch | None = None,
    say: Callable[[str], object] | None = None,
    policy: Network | None = None,
) -> AttemptReport:
    """Attempt a challenge in counted runs, thinking harder after each failure.

    Stops at the first pass proven by replay, when a run can't be judged (more thought
    won't change that), or after ``settings.tries`` attempts. Every attempt is kept in
    ``store``. ``watch(record)`` is told each real frame of every run and replay;
    ``say(line)`` each attempt's line as soon as it is made. If ``watch`` raises, the attempt
    stops there and the error goes to the caller: the unfinished run isn't judged or kept.
    ``policy``, the network trained in practice, guides each attempt's player (T-734); the
    runs are as honest as without it: cheats verified off, nothing written, replayed for
    proof.
    """
    plan = AttemptSettings() if settings is None else settings
    if not isinstance(plan, AttemptSettings):
        raise InvalidValueError("settings must be AttemptSettings")
    for told, what in ((watch, "watch"), (say, "say")):
        if told is not None and not callable(told):
            raise InvalidValueError(f"{what} must be a function")
    current = plan.player
    runs: list[CountedRun] = []
    lines: list[str] = []
    for number in range(1, plan.tries + 1):
        player = PlayerAI(adapter, notebook, challenge, settings=current, book=book, policy=policy)
        run = play_counted_run(
            adapter,
            engine,
            notebook,
            challenge,
            player,
            start=start,
            max_frames=plan.max_frames,
            watch=watch,
        )
        if run.passed:
            run = prove_counted_run(adapter, engine, notebook, run, watch=watch)
        if store is not None:
            save_counted_run(store, run)
        runs.append(run)
        line = (
            f"attempt {number} (looking {current.depth} moves ahead, keeping {current.beam}): "
            f"{run.verdict.outcome.value}: {run.verdict.reason}"
        )
        if run.passed and run.proof is not None:
            line += f"; replay: {run.proof.reason}"
        if run.verdict.score is not None:
            line += f"; score: {run.verdict.score.describe()}"
        if player.stopped is not None:
            line += f"; the player stopped ({player.stopped})"
        lines.append(line)
        if say is not None:
            say(line)
        if run.proven or run.verdict.outcome is Outcome.CANT_BE_JUDGED:
            break
        current = current.deeper()
    return AttemptReport(tuple(runs), tuple(lines))
