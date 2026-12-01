"""The common emulator adapter interface (DESIGN.md §5).

``EmulatorAdapter`` is a template: its public methods check the connection, the emulator's
capabilities, address ranges and inputs, and log every memory write, before handing the raw
operation to a protected ``_do_*`` method that a concrete adapter implements. Concrete adapters
therefore cannot skip a check or a log entry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar

from ai_goblin_gamer.core import (
    AdapterError,
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    GoblinError,
    InvalidValueError,
    NotConnectedError,
)

MIN_SPEED_PERCENT = 1
MAX_SPEED_PERCENT = 6400

_T = TypeVar("_T")


def _require_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidValueError(f"{what} must be an integer, got {value!r}")
    if value <= 0:
        raise InvalidValueError(f"{what} must be positive, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class WriteRecord:
    """One attempted memory write: when, where, what, and which cheat asked for it."""

    frame: Frame
    region: str
    address: int
    data: bytes
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.frame, Frame):
            raise InvalidValueError(f"frame must be a Frame, got {self.frame!r}")
        if not isinstance(self.region, str) or not self.region:
            raise InvalidValueError("region must be a non-empty string")
        if isinstance(self.address, bool) or not isinstance(self.address, int):
            raise InvalidValueError(f"address must be an integer, got {self.address!r}")
        if self.address < 0:
            raise InvalidValueError(f"address must not be negative, got {self.address}")
        if not isinstance(self.data, bytes) or not self.data:
            raise InvalidValueError("data must be non-empty bytes")
        if not isinstance(self.source, str) or not self.source.strip():
            raise InvalidValueError("source must name who asked for the write")


class WriteLog:
    """Append-only log of every memory write attempted through an adapter."""

    __slots__ = ("_records",)

    def __init__(self) -> None:
        self._records: list[WriteRecord] = []

    def _append(self, record: WriteRecord) -> None:
        if not isinstance(record, WriteRecord):
            raise InvalidValueError(f"expected a WriteRecord, got {record!r}")
        self._records.append(record)

    @property
    def records(self) -> tuple[WriteRecord, ...]:
        return tuple(self._records)

    @property
    def is_clean(self) -> bool:
        """True only if no write has ever been attempted."""
        return not self._records

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True, slots=True)
class ScreenImage:
    """A captured frame of the game screen, as packed 8-bit RGB rows."""

    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        _require_positive_int(self.width, "screen width")
        _require_positive_int(self.height, "screen height")
        if not isinstance(self.pixels, bytes):
            raise InvalidValueError("pixels must be bytes")
        expected = self.width * self.height * 3
        if len(self.pixels) != expected:
            raise InvalidValueError(
                f"a {self.width}x{self.height} RGB image needs {expected} bytes, "
                f"got {len(self.pixels)}"
            )


@dataclass(frozen=True, slots=True)
class StateHandle:
    """An opaque reference to a save state held by the emulator."""

    id: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise InvalidValueError("a state handle needs a non-empty id")


class EmulatorAdapter(ABC):
    """Base class for every emulator adapter. Subclasses implement only the ``_do_*`` methods."""

    def __init__(self) -> None:
        self._capabilities: Capabilities | None = None
        self._write_log = WriteLog()

    # --- connection -----------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._capabilities is not None

    def connect(self) -> Capabilities:
        if self._capabilities is not None:
            raise AdapterError("already connected")
        caps = self._call(self._do_connect)
        if not isinstance(caps, Capabilities):
            self._call(self._do_disconnect)
            raise AdapterError(f"emulator reported invalid capabilities: {caps!r}")
        self._capabilities = caps
        return caps

    def disconnect(self) -> None:
        if self._capabilities is None:
            return
        self._capabilities = None
        self._call(self._do_disconnect)

    @property
    def capabilities(self) -> Capabilities:
        if self._capabilities is None:
            raise NotConnectedError("not connected to an emulator")
        return self._capabilities

    def _require(self, capability: Capability) -> Capabilities:
        caps = self.capabilities
        caps.require(capability)
        return caps

    # --- identity and frames --------------------------------------------------------------

    def game_id(self) -> GameId:
        self.capabilities  # noqa: B018 - connection check
        game = self._call(self._do_game_id)
        if not isinstance(game, GameId):
            raise AdapterError(f"emulator reported an invalid game id: {game!r}")
        return game

    def current_frame(self) -> Frame:
        self.capabilities  # noqa: B018 - connection check
        frame = self._call(self._do_current_frame)
        if not isinstance(frame, Frame):
            raise AdapterError(f"emulator reported an invalid frame: {frame!r}")
        return frame

    def advance_frames(self, count: int = 1) -> Frame:
        self._require(Capability.FRAME_ADVANCE)
        count = _require_positive_int(count, "frame count")
        self._call(lambda: self._do_advance_frames(count))
        return self.current_frame()

    def set_speed(self, percent: int) -> None:
        self._require(Capability.SPEED)
        percent = _require_positive_int(percent, "speed")
        if not MIN_SPEED_PERCENT <= percent <= MAX_SPEED_PERCENT:
            raise InvalidValueError(
                f"speed must be {MIN_SPEED_PERCENT}-{MAX_SPEED_PERCENT}%, got {percent}"
            )
        self._call(lambda: self._do_set_speed(percent))

    # --- memory ---------------------------------------------------------------------------

    def read_memory(self, region: str, address: int, length: int) -> bytes:
        caps = self._require(Capability.READ_MEMORY)
        caps.region(region).check_range(address, length)
        data = self._call(lambda: self._do_read_memory(region, address, length))
        if not isinstance(data, bytes) or len(data) != length:
            raise AdapterError(
                f"emulator returned {len(data) if isinstance(data, bytes) else data!r} "
                f"for a {length}-byte read"
            )
        return data

    def write_memory(
        self, region: str, address: int, data: bytes | bytearray, *, source: str
    ) -> WriteRecord:
        """Write bytes into the running game's memory. For the cheat system only.

        The write is logged before the emulator is asked to perform it, so even a write that
        fails part-way leaves the session marked as written to.
        """
        caps = self._require(Capability.WRITE_MEMORY)
        if not isinstance(data, bytes | bytearray) or not data:
            raise InvalidValueError("data must be non-empty bytes")
        payload = bytes(data)
        mem = caps.region(region)
        if not mem.writable:
            raise InvalidValueError(f"memory region {region!r} is not writable")
        mem.check_range(address, len(payload))
        record = WriteRecord(self.current_frame(), region, address, payload, source)
        self._write_log._append(record)
        self._call(lambda: self._do_write_memory(region, address, payload))
        return record

    @property
    def write_log(self) -> WriteLog:
        return self._write_log

    # --- screen and input -----------------------------------------------------------------

    def screen(self) -> ScreenImage:
        self._require(Capability.SCREEN)
        image = self._call(self._do_screen)
        if not isinstance(image, ScreenImage):
            raise AdapterError(f"emulator returned an invalid screen: {image!r}")
        return image

    def set_buttons(self, pressed: Iterable[Button]) -> None:
        """Hold exactly these buttons for the coming frames; an empty set releases all."""
        caps = self._require(Capability.INPUT)
        buttons = frozenset(pressed)
        for button in buttons:
            if not isinstance(button, Button):
                raise InvalidValueError(f"expected a Button, got {button!r}")
            if button not in caps.buttons:
                raise InvalidValueError(f"the emulator did not report a button {button.name!r}")
        self._call(lambda: self._do_set_buttons(buttons))

    # --- save states ----------------------------------------------------------------------

    def save_state(self) -> StateHandle:
        self._require(Capability.SAVE_STATES)
        handle = self._call(self._do_save_state)
        if not isinstance(handle, StateHandle):
            raise AdapterError(f"emulator returned an invalid state handle: {handle!r}")
        return handle

    def load_state(self, handle: StateHandle) -> None:
        self._require(Capability.SAVE_STATES)
        if not isinstance(handle, StateHandle):
            raise InvalidValueError(f"expected a StateHandle, got {handle!r}")
        self._call(lambda: self._do_load_state(handle))

    # --- backend --------------------------------------------------------------------------

    @staticmethod
    def _call(operation: Callable[[], _T]) -> _T:
        """Run a backend operation, turning unexpected exceptions into ``AdapterError``."""
        try:
            return operation()
        except GoblinError:
            raise
        except Exception as exc:
            raise AdapterError(f"emulator operation failed: {exc}") from exc

    @abstractmethod
    def _do_connect(self) -> Capabilities: ...

    @abstractmethod
    def _do_disconnect(self) -> None: ...

    @abstractmethod
    def _do_game_id(self) -> GameId: ...

    @abstractmethod
    def _do_current_frame(self) -> Frame: ...

    @abstractmethod
    def _do_advance_frames(self, count: int) -> None: ...

    @abstractmethod
    def _do_set_speed(self, percent: int) -> None: ...

    @abstractmethod
    def _do_read_memory(self, region: str, address: int, length: int) -> bytes: ...

    @abstractmethod
    def _do_write_memory(self, region: str, address: int, data: bytes) -> None: ...

    @abstractmethod
    def _do_screen(self) -> ScreenImage: ...

    @abstractmethod
    def _do_set_buttons(self, pressed: frozenset[Button]) -> None: ...

    @abstractmethod
    def _do_save_state(self) -> StateHandle: ...

    @abstractmethod
    def _do_load_state(self, handle: StateHandle) -> None: ...
