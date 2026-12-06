"""Measurements and lab tests (DESIGN.md §3.2 "Measuring", §3.4a).

From each saved moment the lab plays each action twice and follows one value frame by
frame: how much it changed, how many frames until it first changed, and whether it went down
or up. Moments that play differently twice are left out, never turned into numbers. Every
result is a finding whose evidence is the experiments themselves.

Asked to (``still``, T-729), it also notices a game that stood still: over the last
``STILL_FRAMES`` frames an action played, it counts the bytes of the watched value's whole
memory area that changed from one frame to the next, and an action whose count is less than
``STILL_SHARE`` of doing nothing's from the same moment made the game stand still (a pause, say).
Doing nothing is never marked, and nothing is marked when doing nothing changes no byte.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.core import Button, Capability, InvalidValueError
from ai_goblin_gamer.observation.experiments import Experiment, consistent
from ai_goblin_gamer.observation.recording import Recording
from ai_goblin_gamer.understanding.events import value_series
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.notebook import Notebook
from ai_goblin_gamer.understanding.roles import Role, role_place

MEASURE = "measure"
MEASURED = "measured: "  # the start of each measurement's subject
STILL_FRAMES = 10  # the last frames an action played, over which changing bytes are counted
STILL_SHARE = 0.25  # fewer changing bytes than this share of doing nothing's: the game stood still


@dataclass(frozen=True, slots=True)
class Watched:
    """A value the lab follows: its name in the notebook and where it is in memory."""

    subject: str
    region: str
    address: int
    size: int = 1
    order: str | None = None  # "big" for big end first; little end first otherwise

    def __post_init__(self) -> None:
        for text, what in ((self.subject, "subject"), (self.region, "region")):
            if not isinstance(text, str) or not text.strip():
                raise InvalidValueError(f"a watched value's {what} must be non-empty text")
        for number, what, least in ((self.address, "address", 0), (self.size, "size", 1)):
            if isinstance(number, bool) or not isinstance(number, int) or number < least:
                raise InvalidValueError(f"{what} must be a whole number of at least {least}")
        if self.order not in (None, "big", "little"):
            raise InvalidValueError(f"order must be None, 'big' or 'little', got {self.order!r}")


def watch_role(notebook: Notebook, role: Role) -> Watched | None:
    """The named value for a role (health, lives...), if the lab has named it."""
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    named = role_place(notebook, role)
    if named is None:
        return None
    subject, place, _ = named
    return watched_at(subject, place)


def watched_at(subject: str, place: Mapping[str, Any]) -> Watched:
    """A watched value from a finding's place details (region, address, size, order)."""
    try:
        order = place.get("order")
        return Watched(
            subject,
            place["region"],
            place["address"],
            place.get("size", 1),
            order if isinstance(order, str) else None,
        )
    except KeyError as exc:
        raise InvalidValueError(f"that place doesn't say where the value is ({exc})") from exc


@dataclass(frozen=True, slots=True)
class MomentResult:
    """What one action did from one moment (both plays the same)."""

    state: str
    before: int
    after: int
    first_change: int | None  # frames after the start, or None if it never changed
    went_down: bool
    went_up: bool
    with_cheats: bool
    stood_still: bool = False  # the game stood still while it played (T-729; ``still`` only)
    # Asked to look (``still``): bytes of the area that changed over the last frames played,
    # and the same count for doing nothing from the same moment; None when not asked.
    changing: int | None = None
    changing_idle: int | None = None

    @property
    def change(self) -> int:
        return self.after - self.before


@dataclass(frozen=True, slots=True)
class ActionResult:
    action: str
    frames: int  # the action's frames plus the frames followed afterwards
    moments: tuple[MomentResult, ...]
    unsteady: tuple[str, ...]  # moments whose two plays differed
    finding: Finding | None

    @property
    def measured(self) -> bool:
        return bool(self.moments)

    @property
    def changes(self) -> tuple[int, ...]:
        return tuple(m.change for m in self.moments)

    @property
    def times_down(self) -> int:
        return sum(m.went_down for m in self.moments)

    @property
    def times_up(self) -> int:
        return sum(m.went_up for m in self.moments)

    def summary(self) -> str:
        if not self.moments:
            return f"{self.action}: couldn't be measured (every moment played differently twice)"
        n = len(self.moments)
        text = (
            f"{self.action}: changed by {min(self.changes)} to {max(self.changes)}; "
            f"went down {self.times_down} of {n}, up {self.times_up} of {n}"
        )
        if self.unsteady:
            text += f"; {len(self.unsteady)} unsteady moment(s) left out"
        return text


@dataclass(frozen=True, slots=True)
class LabTest:
    question: str
    watched: Watched
    results: tuple[ActionResult, ...]

    def result(self, action: str) -> ActionResult:
        for result in self.results:
            if result.action == action:
                return result
        raise InvalidValueError(f"no action named {action!r} in this lab test")

    def lines(self) -> tuple[str, ...]:
        """Short lines for a console panel."""
        return (f"lab test: {self.question}", *(r.summary() for r in self.results))


Steps = Sequence[Iterable[Button]]


def _check(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    watched: Watched,
    moments: Sequence[StateHandle],
    actions: Mapping[str, Steps],
    follow: int,
) -> dict[str, tuple[frozenset[Button], ...]]:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(watched, Watched):
        raise InvalidValueError(f"expected a Watched value, got {watched!r}")
    caps = adapter.capabilities
    for needed in (Capability.SAVE_STATES, Capability.INPUT, Capability.FRAME_ADVANCE):
        caps.require(needed)
    caps.require(Capability.READ_MEMORY)
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")
    caps.region(watched.region).check_range(watched.address, watched.size)
    if not moments or not all(isinstance(m, StateHandle) for m in moments):
        raise InvalidValueError("give at least one moment, each a save state")
    if not isinstance(actions, Mapping) or not actions:
        raise InvalidValueError("give at least one action")
    if isinstance(follow, bool) or not isinstance(follow, int) or follow < 0:
        raise InvalidValueError(f"follow must be a whole number of frames, got {follow!r}")
    return {name: _action(name, steps) for name, steps in actions.items()}


def _action(name: object, steps: object) -> tuple[frozenset[Button], ...]:
    if not isinstance(name, str) or not name.strip():
        raise InvalidValueError("each action needs a name")
    if isinstance(steps, str | bytes) or not isinstance(steps, Iterable):
        raise InvalidValueError(f"action {name!r}: give one set of buttons per frame")
    held = []
    for step in steps:
        if isinstance(step, Button | str) or not isinstance(step, Iterable):
            raise InvalidValueError(f"action {name!r}: each frame holds a set of buttons")
        buttons = frozenset(step)
        if not all(isinstance(b, Button) for b in buttons):
            raise InvalidValueError(f"action {name!r}: hold only Buttons")
        held.append(buttons)
    if not held:
        raise InvalidValueError(f"action {name!r} has no frames")
    return tuple(held)


def changing_bytes(recording: Recording, region: str, frames: int = STILL_FRAMES) -> int:
    """How many bytes of the area changed from one frame to the next over the last ``frames``
    frames of the recording, each byte counted once."""
    values = recording.values(region)[-(frames + 1) :]
    return int((values[1:] != values[:-1]).any(axis=0).sum())


def _moment(
    adapter: EmulatorAdapter, watched: Watched, moment: StateHandle, steps: tuple[Any, ...]
) -> tuple[MomentResult, Recording] | None:
    dirty = not adapter.state_history(moment).clean
    experiment = Experiment(adapter, [watched.region], screen=False, start=moment, keep=False)
    trials = tuple(experiment.run(steps, "measure") for _ in range(2))
    if not consistent(trials):
        return None
    series = value_series(
        trials[0].recording, watched.region, watched.address, watched.size, watched.order
    )
    before = int(series[0])
    changed = [i for i in range(1, len(series)) if int(series[i]) != before]
    result = MomentResult(
        moment.id,
        before,
        int(series[-1]),
        changed[0] if changed else None,
        bool((series[1:] < series[:-1]).any()),
        bool((series[1:] > series[:-1]).any()),
        dirty or any(t.written_to for t in trials),
    )
    return result, trials[0].recording


def _idle_count(
    adapter: EmulatorAdapter, watched: Watched, moment: StateHandle, frames: int
) -> int:
    """Doing nothing's count of changing bytes from ``moment`` over ``frames`` frames."""
    experiment = Experiment(adapter, [watched.region], screen=False, start=moment, keep=False)
    played = experiment.run([frozenset[Button]()] * frames, "measure: doing nothing")
    return changing_bytes(played.recording, watched.region)


def _looked(result: MomentResult, changing: int, idle: int, *, doing_nothing: bool) -> MomentResult:
    """The result with the counts, marked when the game stood still (never for doing
    nothing, nor when doing nothing changes no byte)."""
    still = not doing_nothing and idle > 0 and changing < STILL_SHARE * idle
    return replace(result, stood_still=still, changing=changing, changing_idle=idle)


def _finding(
    action: str, watched: Watched, frames: int, results: Sequence[MomentResult]
) -> Finding:
    changes = [m.change for m in results]
    n = len(results)
    average = sum(changes) / n
    firsts = [m.first_change for m in results if m.first_change is not None]
    first = (
        f"it first changed after {min(firsts)} frame(s)"
        if firsts
        else f"it never changed within {frames} frames"
    )
    claim = (
        f"from {n} moment{'s' * (n != 1)}, {action} changed {watched.subject} by "
        f"{min(changes)} to {max(changes)} (average {average:g}); it went down "
        f"{sum(m.went_down for m in results)} of {n} times and up "
        f"{sum(m.went_up for m in results)} of {n}; {first}"
    )
    evidence = tuple(
        Evidence(
            EvidenceKind.EXPERIMENT,
            f"from save state {m.state}, {action} played twice the same way: "
            f"{watched.subject} went from {m.before} to {m.after}",
            trials=2,
            state=m.state,
            with_cheats=m.with_cheats,
            details={
                "check": MEASURE,
                "action": action,
                "value_subject": watched.subject,
                "region": watched.region,
                "address": watched.address,
                "size": watched.size,
                "order": watched.order,
                "frames": frames,
                "before": m.before,
                "after": m.after,
                "first_change": m.first_change,
                "went_down": m.went_down,
                "went_up": m.went_up,
            },
        )
        for m in results
    )
    level = Confidence.CONFIRMED if n >= 2 else Confidence.HIGH
    return Finding(f"{MEASURED}{action} on {watched.subject}", claim, level, evidence)


def run_lab_test(
    adapter: EmulatorAdapter,
    notebook: Notebook,
    watched: Watched,
    moments: Sequence[StateHandle],
    actions: Mapping[str, Steps],
    *,
    follow: int = 0,
    question: str | None = None,
    still: bool = False,
) -> LabTest:
    """Play each action from each moment and measure the watched value; record findings.

    With ``still``, each moment's result also says whether the game stood still while the
    action played (see the module's notes). The game is put back where it was. The lab never
    writes memory here.
    """
    prepared = _check(adapter, notebook, watched, moments, actions, follow)
    if question is not None and (not isinstance(question, str) or not question.strip()):
        raise InvalidValueError("a lab test's question must be non-empty text")
    if not isinstance(still, bool):
        raise InvalidValueError(f"still must be True or False, got {still!r}")
    here = adapter.save_state()
    results = []
    idle: dict[tuple[str, int], int] = {}  # doing nothing's count, by moment and frames
    try:
        for name, held in prepared.items():
            steps = held + (frozenset(),) * follow
            doing_nothing = not any(steps)
            measured, unsteady = [], []
            for moment in moments:
                played = _moment(adapter, watched, moment, steps)
                if played is None:
                    unsteady.append(moment.id)
                    continue
                result, recording = played
                if still:
                    changing = changing_bytes(recording, watched.region)
                    key = (moment.id, len(steps))
                    if doing_nothing:
                        idle.setdefault(key, changing)
                    elif key not in idle:
                        idle[key] = _idle_count(adapter, watched, moment, len(steps))
                    result = _looked(result, changing, idle[key], doing_nothing=doing_nothing)
                measured.append(result)
            finding = (
                notebook.record(_finding(name, watched, len(steps), measured)) if measured else None
            )
            results.append(
                ActionResult(name, len(steps), tuple(measured), tuple(unsteady), finding)
            )
    finally:
        adapter.load_state(here)
    asked = question or f"what each action does to {watched.subject}"
    return LabTest(asked, watched, tuple(results))
