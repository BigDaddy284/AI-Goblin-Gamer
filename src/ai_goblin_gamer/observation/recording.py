"""Per-frame recording of inputs, memory and screen (DESIGN.md §3.1)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeVar, cast

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capability,
    CapabilityError,
    Frame,
    GameId,
    InvalidValueError,
)

_K = TypeVar("_K")


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """What was held during a frame, and the memory and screen once it finished.

    The baseline record (taken before any step) has no inputs.
    """

    frame: Frame
    inputs: frozenset[Button]
    memory: Mapping[str, bytes]
    screen: ScreenImage | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame, Frame):
            raise InvalidValueError("frame must be a Frame")
        if not isinstance(self.inputs, frozenset) or not all(
            isinstance(b, Button) for b in self.inputs
        ):
            raise InvalidValueError("inputs must be a frozenset of Button")
        if not all(isinstance(k, str) and isinstance(v, bytes) for k, v in self.memory.items()):
            raise InvalidValueError("memory must map region names to bytes")
        if self.screen is not None and not isinstance(self.screen, ScreenImage):
            raise InvalidValueError("screen must be a ScreenImage or None")
        object.__setattr__(self, "memory", MappingProxyType(dict(self.memory)))

    @classmethod
    def _from_adapter(
        cls,
        frame: Frame,
        inputs: frozenset[Button],
        memory: dict[str, bytes],
        screen: ScreenImage | None,
    ) -> FrameRecord:
        """A record of what the adapter has just checked and given (its frame, the buttons it
        took, the bytes and screen it returned), made without checking them again: the
        recorder's own path, once a frame (T-736, step 3's speed). ``memory`` is a new dict
        that nothing else holds."""
        record = object.__new__(cls)
        object.__setattr__(record, "frame", frame)
        object.__setattr__(record, "inputs", inputs)
        object.__setattr__(record, "memory", MappingProxyType(memory))
        object.__setattr__(record, "screen", screen)
        return record


def _stacked(records: Sequence[FrameRecord], region: str) -> npt.NDArray[np.uint8]:
    """The area's bytes at every record, one row per record (read-only)."""
    values: npt.NDArray[np.uint8] = np.stack(
        [np.frombuffer(r.memory[region], dtype=np.uint8) for r in records]
    )
    values.flags.writeable = False
    return values


@dataclass
class Recording:
    """An unbroken run of frame records from one game."""

    game: GameId
    regions: tuple[str, ...]
    _records: list[FrameRecord] = field(default_factory=list, repr=False)
    _values: dict[str, npt.NDArray[np.uint8]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _kept: dict[tuple[str, str], object] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def kept(self, key: tuple[str, str], make: Callable[[], _K]) -> _K:
        """``make()``, worked out once and kept until a record is appended (T-736, step 3's
        speed: a play looked through after each stretch looks again at the recordings it
        already looked through). ``key`` names what is kept, by whom: (module, what)."""
        if key not in self._kept:
            self._kept[key] = make()
        return cast("_K", self._kept[key])

    @property
    def records(self) -> tuple[FrameRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def inputs(self) -> tuple[frozenset[Button], ...]:
        """The inputs of every step after the baseline, in order."""
        return tuple(r.inputs for r in self._records[1:])

    def values(self, region: str) -> npt.NDArray[np.uint8]:
        """The area's bytes at every record, one row per record (T-729).

        Made once and kept until a record is appended; the array is read-only, so every
        caller can share it.
        """
        if region not in self.regions:
            raise InvalidValueError(f"region {region!r} was not recorded")
        if not self._records:
            raise InvalidValueError("the recording is empty")
        found = self._values.get(region)
        if found is None:
            found = self._values[region] = _stacked(self._records, region)
        return found

    def _append(self, record: FrameRecord) -> None:
        if self._records:
            last = self._records[-1].frame.number
            if record.frame.number != last + 1:
                raise AdapterError(
                    f"the timeline jumped from frame {last} to "
                    f"{record.frame.number}; a recording must be unbroken"
                )
        self._records.append(record)
        self._values.clear()  # made again from every record when next asked
        self._kept.clear()


class Recorder:
    """Drives the game one frame at a time and records each frame."""

    def __init__(
        self,
        adapter: EmulatorAdapter,
        regions: Iterable[str] | None = None,
        *,
        screen: bool | None = None,
        screen_every: int = 1,
    ) -> None:
        caps = adapter.capabilities
        caps.require(Capability.FRAME_ADVANCE)
        caps.require(Capability.INPUT)
        names = tuple(r.name for r in caps.regions) if regions is None else tuple(regions)
        if names:
            caps.require(Capability.READ_MEMORY)
        for name in names:
            caps.region(name)  # raises for unknown regions
        if len(set(names)) != len(names):
            raise InvalidValueError(f"regions listed twice: {names}")
        if screen is True and not caps.supports(Capability.SCREEN):
            raise CapabilityError(
                Capability.SCREEN, "The connected emulator can't capture the screen."
            )
        if isinstance(screen_every, bool) or not isinstance(screen_every, int) or screen_every <= 0:
            raise InvalidValueError(
                f"screen_every must be a positive integer, got {screen_every!r}"
            )
        self._adapter = adapter
        self._regions = names
        self._sizes = {name: caps.region(name).size for name in names}  # looked up once
        self._screen = caps.supports(Capability.SCREEN) if screen is None else screen
        self._screen_every = screen_every
        self._recording: Recording | None = None

    @property
    def recording(self) -> Recording:
        if self._recording is None:
            raise InvalidValueError("the recorder has not started")
        return self._recording

    def start(self) -> FrameRecord:
        """Record the current state as the baseline of a new recording."""
        self._recording = Recording(self._adapter.game_id(), self._regions)
        return self._capture(frozenset())

    def step(self, buttons: Iterable[Button] = ()) -> FrameRecord:
        """Hold ``buttons`` for one frame, advance, and record the result."""
        if self._recording is None:
            raise InvalidValueError("call start() before step()")
        held = frozenset(buttons)
        # The last record itself, not a copy of them all (T-736, step 3's speed).
        last = self._recording._records[-1].frame
        current = self._adapter.current_frame()
        if current != last:
            raise AdapterError(
                f"the emulator is at frame {current.number}, but the recording is at "
                f"{last.number}; the timeline jumped behind the recorder's back"
            )
        self._adapter.set_buttons(held)
        reached = self._adapter.advance_frames(1)
        return self._capture(held, reached)

    def hold(self, buttons: Iterable[Button], frames: int) -> FrameRecord:
        """Hold ``buttons`` for ``frames`` frames, recording each: as ``step`` that many times
        with the same buttons, but the buttons are set and the frame checked once, at the
        start, against the frame the adapter last gave if nothing has moved the game since
        (T-736, step 3's speed). The last record is returned."""
        if self._recording is None:
            raise InvalidValueError("call start() before hold()")
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise InvalidValueError(f"frames must be a positive integer, got {frames!r}")
        held = frozenset(buttons)
        last = self._recording._records[-1].frame
        # the frame the adapter last gave, where nothing has moved the game since (T-736)
        current = self._adapter.known_frame
        if current is None:
            current = self._adapter.current_frame()
        if current != last:
            raise AdapterError(
                f"the emulator is at frame {current.number}, but the recording is at "
                f"{last.number}; the timeline jumped behind the recorder's back"
            )
        self._adapter.set_buttons(held)
        record = self._recording._records[-1]
        for _ in range(frames):
            record = self._capture(held, self._adapter.advance_frames(1))
        return record

    def _capture(self, held: frozenset[Button], frame: Frame | None = None) -> FrameRecord:
        """Record the moment; ``frame`` is where the emulator is, when just told by it."""
        recording = self.recording
        checked = frame is not None
        if frame is None:
            frame = self._adapter.current_frame()
        memory = {
            name: self._adapter.read_memory(name, 0, size) for name, size in self._sizes.items()
        }
        screen = None
        if self._screen and len(recording) % self._screen_every == 0:
            screen = self._adapter.screen()
        if checked:  # all given by the adapter, which checked it (T-736, step 3's speed)
            record = FrameRecord._from_adapter(frame, held, memory, screen)
        else:
            record = FrameRecord(frame, held, memory, screen)
        recording._append(record)
        return record
