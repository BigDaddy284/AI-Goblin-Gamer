"""Per-frame recording of inputs, memory and screen (DESIGN.md §3.1)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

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
            expected = self._records[-1].frame.advance(1)
            if record.frame != expected:
                raise AdapterError(
                    f"the timeline jumped from frame {self._records[-1].frame.number} to "
                    f"{record.frame.number}; a recording must be unbroken"
                )
        self._records.append(record)
        self._values.clear()  # made again from every record when next asked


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
        expected = self._recording.records[-1].frame.advance(1)
        current = self._adapter.current_frame()
        if current.advance(1) != expected:
            raise AdapterError(
                f"the emulator is at frame {current.number}, but the recording is at "
                f"{expected.number - 1}; the timeline jumped behind the recorder's back"
            )
        self._adapter.set_buttons(held)
        self._adapter.advance_frames(1)
        return self._capture(held)

    def _capture(self, held: frozenset[Button]) -> FrameRecord:
        recording = self.recording
        frame = self._adapter.current_frame()
        memory = {
            name: self._adapter.read_memory(name, 0, self._adapter.capabilities.region(name).size)
            for name in self._regions
        }
        screen = None
        if self._screen and len(recording) % self._screen_every == 0:
            screen = self._adapter.screen()
        record = FrameRecord(frame, held, memory, screen)
        recording._append(record)
        return record
