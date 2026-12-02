"""Thinking ahead with save states (DESIGN.md §3.4b).

Save the moment, try each option from it, look a few options deeper from the best few, then
load back and choose. Imagined futures are never part of the run: the game is put back at
exactly the moment it was in, every state made along the way is released, and nothing is
ever written. If anything writes while the lab is imagining, that is an error, not a result.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder
from ai_goblin_gamer.understanding import Goal, Watched


class WroteWhileThinkingError(GoblinError):
    """Memory was written while the lab was imagining futures."""


@dataclass(frozen=True, slots=True)
class Option:
    """One thing the player could do next: buttons held on each frame."""

    name: str
    steps: tuple[frozenset[Button], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidValueError("an option needs a name")
        if (
            not isinstance(self.steps, tuple)
            or not self.steps
            or not all(
                isinstance(s, frozenset) and all(isinstance(b, Button) for b in s)
                for s in self.steps
            )
        ):
            raise InvalidValueError(f"option {self.name!r} needs one or more frames of Buttons")

    @classmethod
    def hold(cls, name: str, buttons: Iterable[Button], frames: int) -> Option:
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise InvalidValueError(f"frames must be a positive whole number, got {frames!r}")
        return cls(name, (frozenset(buttons),) * frames)


# Judges an imagined path: its records start with the moment thought from. Higher is better;
# None means the path breaks something the player must not break, and it is dropped.
Evaluate = Callable[[Sequence[FrameRecord]], float | None]


@dataclass(frozen=True, slots=True)
class Future:
    """One imagined future: the options played from now, and what became of it."""

    line: tuple[str, ...]
    score: float | None  # None: it broke something the player must not break, and was dropped
    kept: bool  # it stayed among the best few at its depth (the beam)


@dataclass(frozen=True, slots=True)
class Plan:
    choice: Option | None  # None when every imagined future was dropped
    score: float | None
    line: tuple[str, ...]  # the best imagined sequence of options, first one chosen
    futures: int  # how many imagined futures were played
    reason: str
    tried: tuple[Future, ...] = ()  # every imagined future, in the order it was imagined


# Who is watching the lab's thoughts on each thread (show mode's thinking-ahead tree).
Listener = Callable[[Plan], object]
_watchers = threading.local()


@contextlib.contextmanager
def watching_thoughts(listener: Listener) -> Iterator[None]:
    """While open, tell ``listener`` every plan made on this thread, once the game is back
    where it was. Nested watchers: the innermost one listens until it closes."""
    if not callable(listener):
        raise InvalidValueError("a listener must be a function that takes a Plan")
    stack: list[Listener] = getattr(_watchers, "stack", [])
    _watchers.stack = stack
    stack.append(listener)
    try:
        yield
    finally:
        stack.pop()


def imagining() -> bool:
    """True while ``think_ahead`` on this thread is playing imagined futures: a frame played
    now is not part of the real timeline."""
    return getattr(_watchers, "imagining", 0) > 0


@contextlib.contextmanager
def _imagining() -> Iterator[None]:
    _watchers.imagining = getattr(_watchers, "imagining", 0) + 1
    try:
        yield
    finally:
        _watchers.imagining -= 1


def _tell(plan: Plan) -> Plan:
    stack: list[Listener] = getattr(_watchers, "stack", [])
    if stack:
        stack[-1](plan)
    return plan


@dataclass(slots=True)
class _Node:
    line: tuple[Option, ...]
    records: list[FrameRecord]
    score: float
    state: StateHandle | None = None
    tried: int = -1  # where this future is in the search's list of every future tried


def _check(options: Sequence[Option], depth: int, beam: int) -> None:
    if not options or not all(isinstance(o, Option) for o in options):
        raise InvalidValueError("give at least one Option")
    if len({o.name for o in options}) != len(options):
        raise InvalidValueError("option names must be different")
    for value, what in ((depth, "depth"), (beam, "beam")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise InvalidValueError(f"{what} must be a whole number of at least 1")


def _play(adapter: EmulatorAdapter, regions: list[str], option: Option) -> list[FrameRecord]:
    recorder = Recorder(adapter, regions, screen=False)
    recorder.start()
    return [recorder.step(held) for held in option.steps]


class _Search:
    def __init__(
        self,
        adapter: EmulatorAdapter,
        regions: list[str],
        options: Sequence[Option],
        evaluate: Evaluate,
        beam: int,
    ) -> None:
        self.adapter, self.regions, self.options = adapter, regions, options
        self.evaluate, self.beam = evaluate, beam
        self.made: list[StateHandle] = []
        self.futures = 0
        self.tried: list[Future] = []

    def run(self, root: _Node, depth: int) -> _Node | None:
        frontier = [root]
        for level in range(depth):
            children = self._expand(frontier, keep_states=level < depth - 1)
            if not children:
                return None
            frontier = children
        return frontier[0]

    def _expand(self, frontier: list[_Node], *, keep_states: bool) -> list[_Node]:
        children: list[_Node] = []
        for node in frontier:
            for option in self.options:
                assert node.state is not None
                self.adapter.load_state(node.state)
                records = node.records + _play(self.adapter, self.regions, option)
                self.futures += 1
                score = self.evaluate(records)
                line = tuple(o.name for o in (*node.line, option))
                self.tried.append(Future(line, None if score is None else float(score), False))
                if score is None:
                    continue
                child = _Node(
                    (*node.line, option), records, float(score), tried=len(self.tried) - 1
                )
                if keep_states:
                    child.state = self.adapter.save_state()
                    self.made.append(child.state)
                children.append(child)
        children.sort(key=lambda c: -c.score)  # stable: earlier options win ties
        for kept in children[: self.beam]:
            self.tried[kept.tried] = replace(self.tried[kept.tried], kept=True)
        for dropped in children[self.beam :]:
            if dropped.state is not None:
                self.adapter.release_state(dropped.state)
                self.made.remove(dropped.state)
        # The parents' states are no longer needed once their children exist.
        for node in frontier:
            if node.state is not None and node.state in self.made:
                self.adapter.release_state(node.state)
                self.made.remove(node.state)
        return children[: self.beam]


def think_ahead(
    adapter: EmulatorAdapter,
    options: Sequence[Option],
    evaluate: Evaluate,
    *,
    depth: int = 2,
    beam: int = 3,
) -> Plan:
    """Imagine futures from now and choose the first option of the best one.

    Each level plays every option from each of the ``beam`` best futures so far; ``depth``
    levels in all. The game is put back exactly where it was.
    """
    _check(options, depth, beam)
    if not callable(evaluate):
        raise InvalidValueError("evaluate must be a function of the imagined records")
    caps = adapter.capabilities
    for needed in (
        Capability.SAVE_STATES,
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
    ):
        caps.require(needed)
    regions = [r.name for r in caps.regions if r.writable] or [r.name for r in caps.regions]
    writes = len(adapter.write_log)
    with _imagining():  # from the first save until the game is put back
        here = adapter.save_state()
        now = Recorder(adapter, regions, screen=False).start()
        search = _Search(adapter, regions, options, evaluate, beam)
        try:
            best = search.run(_Node((), [now], 0.0, here), depth)
        finally:
            adapter.load_state(here)
            for state in (*search.made, here):
                adapter.release_state(state)
    futures, tried = search.futures, tuple(search.tried)
    if len(adapter.write_log) != writes:
        raise WroteWhileThinkingError(
            f"{len(adapter.write_log) - writes} memory write(s) happened while imagining futures"
        )
    if best is None:
        return _tell(Plan(None, None, (), futures, "every imagined future broke something", tried))
    return _tell(
        Plan(
            best.line[0],
            best.score,
            tuple(o.name for o in best.line),
            futures,
            f"imagined {futures} futures; the best went {' then '.join(o.name for o in best.line)}",
            tried,
        )
    )


# --- building an evaluation from what the lab knows ------------------------------------------


class Guard(Enum):
    NEVER_DOWN = "never goes down"
    NEVER_CHANGES = "never changes"


@dataclass(frozen=True, slots=True)
class Aim:
    watched: Watched
    goal: Goal
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class Scorer:
    """An evaluation: guarded values must hold; aims add up, weighted."""

    aims: tuple[Aim, ...] = ()
    guards: tuple[tuple[Watched, Guard], ...] = field(default=())

    def __post_init__(self) -> None:
        if not all(isinstance(a, Aim) for a in self.aims):
            raise InvalidValueError("aims must be Aims")
        if not all(isinstance(w, Watched) and isinstance(g, Guard) for w, g in self.guards):
            raise InvalidValueError("guards must be (Watched, Guard) pairs")
        if not self.aims and not self.guards:
            raise InvalidValueError("a scorer needs at least one aim or guard")

    def __call__(self, records: Sequence[FrameRecord]) -> float | None:
        for watched, guard in self.guards:
            values = [_value(r, watched) for r in records]
            pairs = list(itertools.pairwise(values))
            if guard is Guard.NEVER_DOWN and any(b < a for a, b in pairs):
                return None
            if guard is Guard.NEVER_CHANGES and any(b != a for a, b in pairs):
                return None
        score = 0.0
        for aim in self.aims:
            values = [_value(r, aim.watched) for r in records]
            if aim.goal is Goal.RAISE:
                score += aim.weight * (values[-1] - values[0])
            elif aim.goal is Goal.LOWER:
                score += aim.weight * (values[0] - values[-1])
            else:
                drops = sum(max(a - b, 0) for a, b in itertools.pairwise(values))
                score -= aim.weight * drops
        return score


def _value(record: FrameRecord, watched: Watched) -> int:
    data = record.memory.get(watched.region)
    if data is None or watched.address + watched.size > len(data):
        raise InvalidValueError(f"{watched.subject} isn't in the recorded memory")
    raw = data[watched.address : watched.address + watched.size]
    return int.from_bytes(raw, "big" if watched.order == "big" else "little")
