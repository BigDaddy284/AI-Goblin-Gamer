"""Controlled experiments from a save state (DESIGN.md §3.2, "Measuring").

Save the game's state, play one variation, observe, load the state and repeat. The harness
itself never writes memory; any write that happens during a trial is kept with the trial so
later stages can mark what was found with cheats.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle, WriteRecord
from ai_goblin_gamer.core import AdapterError, Button, Capability, Frame, InvalidValueError
from ai_goblin_gamer.observation.memory_changes import ByteChange, diff_memory
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording

Inputs = tuple[frozenset[Button], ...]


def _inputs(steps: Iterable[Iterable[Button]]) -> Inputs:
    if isinstance(steps, str | bytes):
        raise InvalidValueError("inputs must be a sequence of button sets, one per frame")
    out = []
    for step in steps:
        if isinstance(step, Button):
            raise InvalidValueError("each step must be a collection of buttons, not one button")
        held = frozenset(step)
        if not all(isinstance(b, Button) for b in held):
            raise InvalidValueError(
                f"each step must hold only Button values, got {sorted(map(repr, held))}"
            )
        out.append(held)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class Trial:
    """One play-through of a variation from the experiment's start state."""

    label: str
    inputs: Inputs
    recording: Recording
    writes: tuple[WriteRecord, ...]

    @property
    def start(self) -> FrameRecord:
        return self.recording.records[0]

    @property
    def end(self) -> FrameRecord:
        return self.recording.records[-1]

    @property
    def written_to(self) -> bool:
        """True if any memory write happened while this trial ran."""
        return bool(self.writes)


def same_outcome(a: Trial, b: Trial) -> bool:
    """True if two trials saw identical memory and screens on every frame."""
    ra, rb = a.recording.records, b.recording.records
    return len(ra) == len(rb) and all(
        x.frame == y.frame and dict(x.memory) == dict(y.memory) and x.screen == y.screen
        for x, y in zip(ra, rb, strict=True)
    )


def differences(a: Trial, b: Trial, step: int = -1) -> tuple[ByteChange, ...]:
    """Bytes that differ between two trials after the same number of steps (default: the end).

    ``before`` is trial ``a``'s value and ``after`` is trial ``b``'s.
    """
    if isinstance(step, bool) or not isinstance(step, int):
        raise InvalidValueError(f"step must be an integer, got {step!r}")
    ra, rb = a.recording.records, b.recording.records
    index = step if step >= 0 else min(len(ra), len(rb)) + step
    if not 0 <= index < min(len(ra), len(rb)):
        raise InvalidValueError(f"step {step} is outside both trials")
    return diff_memory(ra[index].memory, rb[index].memory)


class Experiment:
    """Repeatable trials from one start state."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        regions: Iterable[str] | None = None,
        *,
        screen: bool | None = None,
        start: StateHandle | None = None,
        screen_every: int = 1,
        keep: bool = True,
    ) -> None:
        adapter.capabilities.require(Capability.SAVE_STATES)
        if start is not None and not isinstance(start, StateHandle):
            raise InvalidValueError(f"start must be a StateHandle, got {start!r}")
        if not isinstance(keep, bool):
            raise InvalidValueError("keep must be True or False")
        # Validates regions, screen, screen_every and the other capabilities up front.
        Recorder(adapter, regions, screen=screen, screen_every=screen_every)
        self._adapter = adapter
        self._regions = None if regions is None else tuple(regions)
        self._screen = screen
        self._screen_every = screen_every
        self._keep = keep
        self._owns_start = start is None
        self._closed = False
        self.start = adapter.save_state() if start is None else start
        self._start_frame: Frame | None = None
        self._start_memory: dict[str, bytes] | None = None
        self._trials: list[Trial] = []

    @property
    def trials(self) -> tuple[Trial, ...]:
        return tuple(self._trials)

    def restore(self) -> None:
        """Put the game back at the start state."""
        self._adapter.load_state(self.start)

    def close(self) -> None:
        """Put the game back at the start and let go of the start state, if this made it.

        A start state given by the caller stays theirs. Closing twice does nothing more.
        """
        if self._closed:
            return
        self.restore()
        self._closed = True
        if self._owns_start:
            self._adapter.release_state(self.start)

    def run(self, steps: Iterable[Iterable[Button]], label: str = "") -> Trial:
        """Load the start state, play ``steps`` (one button set per frame) and record it all.

        The game is left where the trial ended; call ``restore()`` to go back.
        """
        if not isinstance(label, str):
            raise InvalidValueError("label must be a string")
        inputs = _inputs(steps)
        self.restore()
        writes_before = len(self._adapter.write_log)
        recorder = Recorder(
            self._adapter, self._regions, screen=self._screen, screen_every=self._screen_every
        )
        baseline = recorder.start()
        self._check_start(baseline)
        for held in inputs:
            recorder.step(held)
        writes = self._adapter.write_log.records[writes_before:]
        trial = Trial(label, inputs, recorder.recording, writes)
        if self._keep:
            self._trials.append(trial)
        return trial

    def repeat(
        self, steps: Iterable[Iterable[Button]], times: int, label: str = ""
    ) -> tuple[Trial, ...]:
        """Run the same steps ``times`` times."""
        if isinstance(times, bool) or not isinstance(times, int) or times < 1:
            raise InvalidValueError(f"times must be a positive integer, got {times!r}")
        inputs = _inputs(steps)
        return tuple(self.run(inputs, label) for _ in range(times))

    def vary(self, variants: Mapping[str, Iterable[Iterable[Button]]]) -> dict[str, Trial]:
        """Run each named variation once from the start state."""
        if not variants:
            raise InvalidValueError("give at least one variation")
        prepared = {name: _inputs(steps) for name, steps in variants.items()}
        return {name: self.run(inputs, name) for name, inputs in prepared.items()}

    def _check_start(self, baseline: FrameRecord) -> None:
        memory = dict(baseline.memory)
        if self._start_frame is None:
            self._start_frame, self._start_memory = baseline.frame, memory
            return
        if baseline.frame != self._start_frame:
            raise AdapterError(
                f"loading the start state put the game at frame {baseline.frame.number}, "
                f"not {self._start_frame.number}; trials would not be comparable"
            )
        if memory != self._start_memory:
            raise AdapterError(
                "loading the start state did not restore the same memory; "
                "trials would not be comparable"
            )


def consistent(trials: Sequence[Trial]) -> bool:
    """True if every trial saw exactly the same thing (needs at least two)."""
    if len(trials) < 2:
        raise InvalidValueError("consistency needs at least two trials")
    return all(same_outcome(trials[0], t) for t in trials[1:])
