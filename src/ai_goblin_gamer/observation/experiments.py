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
UNSTEADY_READS = 3  # rereads that tell a byte that changes on its own from one not restored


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


@dataclass(frozen=True, slots=True)
class Noise:
    """What differed between replays of the same inputs from the same state.

    A deterministic game replays exactly, so anything here changed on its own: bytes that read
    differently each time, or a picture the emulator doesn't draw the same way twice.
    """

    addresses: frozenset[tuple[str, int]] = frozenset()  # (region, address)
    screen: bool = False

    def __bool__(self) -> bool:
        return bool(self.addresses) or self.screen


NO_NOISE = Noise()


def _memory_equal(
    a: Mapping[str, bytes], b: Mapping[str, bytes], ignore: frozenset[tuple[str, int]]
) -> bool:
    if dict(a) == dict(b):
        return True
    if not ignore or a.keys() != b.keys() or any(len(a[r]) != len(b[r]) for r in a):
        return False
    return all((change.region, change.address) in ignore for change in diff_memory(a, b))


def same_outcome(a: Trial, b: Trial, ignore: Noise = NO_NOISE) -> bool:
    """True if two trials saw the same memory and screens on every frame.

    The picture at the moment the state was loaded is not compared: an emulator may still show
    the last frame it drew until it draws again. Memory there is compared (and checked when the
    state is loaded). What ``ignore`` holds is set aside.
    """
    if not isinstance(ignore, Noise):
        raise InvalidValueError(f"ignore must be a Noise, got {ignore!r}")
    ra, rb = a.recording.records, b.recording.records
    return len(ra) == len(rb) and all(
        x.frame == y.frame
        and _memory_equal(x.memory, y.memory, ignore.addresses)
        and (index == 0 or ignore.screen or x.screen == y.screen)
        for index, (x, y) in enumerate(zip(ra, rb, strict=True))
    )


def noise(trials: Sequence[Trial]) -> Noise:
    """What differed between replays of the same inputs, on any frame after loading.

    Bytes are compared on every frame, the start included; the picture from the first frame
    played on (see ``same_outcome``).
    """
    if len(trials) < 2:
        raise InvalidValueError("noise needs at least two replays")
    first = trials[0]
    if any(t.inputs != first.inputs for t in trials[1:]):
        raise InvalidValueError("noise is measured only between replays of the same inputs")
    found: set[tuple[str, int]] = set()
    screen = False
    for other in trials[1:]:
        ra, rb = first.recording.records, other.recording.records
        if len(ra) != len(rb):
            raise InvalidValueError("replays of the same inputs recorded different lengths")
        for index, (x, y) in enumerate(zip(ra, rb, strict=True)):
            found.update((c.region, c.address) for c in diff_memory(x.memory, y.memory))
            if index > 0 and x.screen != y.screen:
                screen = True
    return Noise(frozenset(found), screen)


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
        if self._start_frame is None or self._start_memory is None:
            self._start_frame, self._start_memory = baseline.frame, memory
            return
        if baseline.frame != self._start_frame:
            raise AdapterError(
                f"loading the start state put the game at frame {baseline.frame.number}, "
                f"not {self._start_frame.number}; trials would not be comparable"
            )
        if memory == self._start_memory:
            return
        missed = {(c.region, c.address) for c in diff_memory(self._start_memory, memory)}
        # Bytes that read differently at the same moment change on their own; the rest weren't
        # restored, and trials from this state can't be compared.
        kept = sorted(missed - self._unsteady(memory, missed))
        if kept:
            region, address = kept[0]
            raise AdapterError(
                f"loading the start state did not restore the same memory ({len(kept)} "
                f"byte{'s' if len(kept) != 1 else ''}, first {region} 0x{address:04X}); "
                "trials would not be comparable"
            )

    def _unsteady(
        self, memory: Mapping[str, bytes], among: set[tuple[str, int]]
    ) -> set[tuple[str, int]]:
        """Which of ``among`` read differently when read again, with no frame in between."""
        found: set[tuple[str, int]] = set()
        for _ in range(UNSTEADY_READS):
            for region in sorted({r for r, _ in among}):
                again = self._adapter.read_memory(region, 0, len(memory[region]))
                found.update(
                    (region, a) for r, a in among if r == region and again[a] != memory[region][a]
                )
        return found


def consistent(trials: Sequence[Trial], ignore: Noise = NO_NOISE) -> bool:
    """True if every trial saw the same thing, outside what ``ignore`` sets aside (needs two)."""
    if len(trials) < 2:
        raise InvalidValueError("consistency needs at least two trials")
    return all(same_outcome(trials[0], t, ignore) for t in trials[1:])
