"""The common emulator adapter interface (DESIGN.md §5).

``EmulatorAdapter`` is a template: its public methods check the connection, the emulator's
capabilities, address ranges and inputs, and log every memory write, before handing the raw
operation to a protected ``_do_*`` method that a concrete adapter implements. Concrete adapters
therefore cannot skip a check or a log entry.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from ai_goblin_gamer.adapters.shift import camera_shift, grey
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
# The most frames one play step holds its buttons (T-760): a second of a 60 Hz game.
PLAY_STEP_MOST = 60

_T = TypeVar("_T")

# Told (the frame reached, how many frames were played) after every frame advance.
FrameWatcher = Callable[[Frame, int], object]


def _require_path(value: object) -> Path:
    if not isinstance(value, Path):
        raise InvalidValueError(f"a state file's path must be a Path, got {value!r}")
    return value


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

    @classmethod
    def _checked(
        cls, frame: Frame, region: str, address: int, data: bytes, source: str
    ) -> WriteRecord:
        """A record of a write whose parts ``write_memory`` has just checked (the frame from
        the adapter, the region and range against the emulator's, the bytes non-empty), made
        without checking them again; only ``source`` is checked here (T-736, step 3's speed:
        a hold cheat writes every frame)."""
        if not isinstance(source, str) or not source.strip():
            raise InvalidValueError("source must name who asked for the write")
        record = object.__new__(cls)
        object.__setattr__(record, "frame", frame)
        object.__setattr__(record, "region", region)
        object.__setattr__(record, "address", address)
        object.__setattr__(record, "data", data)
        object.__setattr__(record, "source", source)
        return record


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
class History:
    """What is known about how the game reached its current state (DESIGN.md §4.4, clean start).

    ``writes`` are the memory writes made on the way to this state: on the live timeline since
    the adapter connected, carried into a save state when it is saved, and brought back when
    it is loaded. ``from_power_on`` says the timeline starts at a power-on the lab performed
    (``EmulatorAdapter.power_on``); a state the game was already in when the lab connected
    has an unknown past, so it is False there.

    ``handed_over`` says the timeline starts at the moment the user handed the game over
    (``EmulatorAdapter.take_over``, T-751a): the user brought the game there with the
    emulator's own controls and the lab takes it from there. The lab can't know what happened
    before that moment (nothing it did, and nothing it can vouch for); it can know that it
    wrote nothing on this connection before it and writes nothing after it, so a state with
    no write since the hand-over is a clean start from the user's starting point. A history
    is never both from a power-on and handed over.
    """

    from_power_on: bool
    writes: tuple[WriteRecord, ...] = ()
    handed_over: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.from_power_on, bool):
            raise InvalidValueError("from_power_on must be True or False")
        if not isinstance(self.handed_over, bool):
            raise InvalidValueError("handed_over must be True or False")
        if self.from_power_on and self.handed_over:
            raise InvalidValueError(
                "a timeline starts at a power-on or at the user's hand-over, not both"
            )
        if not isinstance(self.writes, tuple) or not all(
            isinstance(w, WriteRecord) for w in self.writes
        ):
            raise InvalidValueError("writes must be a tuple of WriteRecord")

    @property
    def clean(self) -> bool:
        """True if nothing was ever written into the game on the way to this state."""
        return not self.writes

    @property
    def clean_start(self) -> bool:
        """True only if a counted challenge run may start here: from power-on or from the
        user's hand-over, never written."""
        return (self.from_power_on or self.handed_over) and self.clean

    @property
    def origin(self) -> str:
        """Where the timeline starts: "power-on", "the user's starting point" or "unknown"."""
        if self.from_power_on:
            return "power-on"
        if self.handed_over:
            return "the user's starting point"
        return "unknown"

    def with_write(self, record: WriteRecord) -> History:
        return History(self.from_power_on, (*self.writes, record), self.handed_over)

    def with_writes(self, records: Sequence[WriteRecord]) -> History:
        """This history with ``records`` added after its own writes, in order.

        Only the new records are checked: the earlier ones were checked when they were added,
        so a long run of writes costs no more than its own length (T-736, step 3's speed).
        """
        if not all(isinstance(r, WriteRecord) for r in records):
            raise InvalidValueError("writes must be WriteRecords")
        added = History(self.from_power_on, handed_over=self.handed_over)
        object.__setattr__(added, "writes", (*self.writes, *records))
        return added


@dataclass(frozen=True, slots=True)
class ScreenImage:
    """A captured frame of the game screen, as packed 8-bit RGB rows."""

    width: int
    height: int
    pixels: bytes
    # The small picture practice looks at (``adapters/small.py``), where the copy of the game
    # has made it already (T-816); None: whoever needs it makes it.
    small: Any = field(default=None, compare=False, repr=False)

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

    def moved_since(self, before: ScreenImage) -> tuple[int, int] | None:
        """How far the view moved from an earlier screen to this one, (right, down) in pixels;
        None where the pictures can't tell (``camera_shift``)."""
        return camera_shift(grey(before), grey(self))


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
        self._history_base = History(from_power_on=False)
        self._new_writes: list[WriteRecord] = []  # writes made since ``_history_base`` (T-736)
        self._history = History(from_power_on=False)
        self._state_histories: dict[str, History] = {}
        self._frame_hooks: list[Callable[[], None]] = []
        self._watcher: FrameWatcher | None = None
        self._state_loads = 0
        self._patience = 0.0
        self._left_out: tuple[str, ...] = ()
        # The frame the emulator last said the game is at, kept until something that can move
        # the game on is asked of it (an advance, a load, a power-on, a connection): a write
        # logged and a recording carrying on use it instead of asking again (T-736).
        self._known_frame: Frame | None = None
        self._handed_over = False  # the user handed the game over on this connection (T-751a)

    # --- connection -----------------------------------------------------------------------

    @property
    def patience(self) -> float:
        """Seconds to go on waiting, past the usual wait, for an emulator that has gone quiet
        with its connection still open (it can be held up, by a menu left open in it, say).
        None by default; long work sets it for as long as it runs. Adapters with no link to
        go quiet take no notice."""
        return self._patience

    @patience.setter
    def patience(self, seconds: float) -> None:
        ok = isinstance(seconds, int | float) and not isinstance(seconds, bool)
        if not ok or not math.isfinite(seconds) or seconds < 0:
            raise InvalidValueError(f"patience must be seconds, 0 or more, got {seconds!r}")
        self._patience = float(seconds)

    @property
    def is_connected(self) -> bool:
        return self._capabilities is not None

    @property
    def link_lost(self) -> bool:
        """Whether the emulator has gone since ``connect``: every further call will fail."""
        return False

    def connect(self) -> Capabilities:
        if self._capabilities is not None:
            raise AdapterError("already connected")
        self._known_frame = None
        caps = self._call(self._do_connect)
        if not isinstance(caps, Capabilities):
            self._call(self._do_disconnect)
            raise AdapterError(f"emulator reported invalid capabilities: {caps!r}")
        self._capabilities = caps
        self._left_out = ()  # a new connection starts with every region again
        # Whatever happened before this connection is unknown, and states from an earlier
        # connection can't be vouched for.
        self._history = History(from_power_on=False)
        self._state_histories = {}
        self._frame_hooks = []  # nothing from an earlier connection keeps running
        self._watcher = None
        self._state_loads = 0
        self._handed_over = False
        return caps

    def disconnect(self) -> None:
        if self._capabilities is None:
            return
        self._capabilities = None
        self._left_out = ()
        self._known_frame = None
        self._call(self._do_disconnect)

    @property
    def capabilities(self) -> Capabilities:
        if self._capabilities is None:
            raise NotConnectedError("not connected to an emulator")
        return self._capabilities

    def leave_out(self, names: Iterable[str]) -> None:
        """Leave these memory regions out of everything the lab watches (T-704).

        From then on the connected adapter's ``capabilities`` have no region of these names (the
        same supported set and buttons, the remaining regions in order), and reading or writing
        one is refused as any unknown region is. Unknown names, or leaving out every region,
        are refused and nothing changes. A new connection starts with every region again.
        """
        caps = self.capabilities
        if isinstance(names, str) or not isinstance(names, Iterable):
            raise InvalidValueError(f"expected region names, got {names!r}")
        given = tuple(names)
        known = {r.name for r in caps.regions}
        for name in given:
            if not isinstance(name, str) or name not in known:
                raise InvalidValueError(
                    f"no memory region named {name!r} to leave out; the emulator reports "
                    f"{sorted(known)}"
                )
        listed = tuple(dict.fromkeys(given))
        remaining = tuple(r for r in caps.regions if r.name not in listed)
        if not remaining:
            raise InvalidValueError("every memory region can't be left out")
        if not listed:
            return
        self._capabilities = Capabilities(caps.supported, remaining, caps.buttons)
        self._left_out = (*self._left_out, *listed)

    @property
    def left_out(self) -> tuple[str, ...]:
        """The regions left out on this connection, in the order they were left out."""
        return self._left_out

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
        """The frame the game is at, asked of the emulator (and kept: ``known_frame``)."""
        self.capabilities  # noqa: B018 - connection check
        frame = self._call(self._do_current_frame)
        if not isinstance(frame, Frame):
            raise AdapterError(f"emulator reported an invalid frame: {frame!r}")
        self._known_frame = frame
        return frame

    @property
    def known_frame(self) -> Frame | None:
        """The frame the emulator last said the game is at (the one ``advance_frames`` or
        ``current_frame`` gave), or None once anything that can move the game on has been
        asked of it since (an advance, a load, a power-on, a connection). Lets a caller that
        needs the frame where nothing has moved use it instead of asking again (T-736)."""
        self.capabilities  # noqa: B018 - connection check
        return self._known_frame

    def advance_frames(self, count: int = 1) -> Frame:
        """Advance ``count`` frames. With frame hooks, each frame runs its hooks first."""
        self._require(Capability.FRAME_ADVANCE)
        count = _require_positive_int(count, "frame count")
        if not self._frame_hooks:
            self._known_frame = None
            self._call(self._do_advance_frames, count)
        else:
            for _ in range(count):
                for hook in tuple(self._frame_hooks):
                    hook()
                self._known_frame = None
                self._call(self._do_advance_frames, 1)
        frame = self.current_frame()
        if self._watcher is not None:
            self._watcher(frame, count)  # its error, a stop, reaches the caller as raised
        return frame

    # --- watching the frames go by ---------------------------------------------------------

    @property
    def frame_watcher(self) -> FrameWatcher | None:
        return self._watcher

    def watch_frames(self, watcher: FrameWatcher | None) -> None:
        """Tell ``watcher(frame, count)`` after every frame advance; None stops telling.

        One watcher at a time (the window's). It is told the frame reached and how many frames
        were played, the lab's experiments and imagined futures included. It only looks: it is
        not a frame hook, never runs before a frame, and is cleared on connect. If it raises,
        the advance has happened and the error goes to whoever advanced the frames.
        """
        if watcher is not None and not callable(watcher):
            raise InvalidValueError(f"a frame watcher must be callable, got {watcher!r}")
        self._watcher = watcher

    # --- frame hooks ----------------------------------------------------------------------

    @property
    def frame_hooks(self) -> tuple[Callable[[], None], ...]:
        """What runs before every frame (the cheat engine, while cheats are on)."""
        return tuple(self._frame_hooks)

    def add_frame_hook(self, hook: Callable[[], None]) -> None:
        self.capabilities  # noqa: B018 - raises NotConnectedError when not connected
        if not callable(hook):
            raise InvalidValueError(f"a frame hook must be callable, got {hook!r}")
        if hook in self._frame_hooks:
            raise InvalidValueError("that frame hook is already registered")
        self._frame_hooks.append(hook)

    def remove_frame_hook(self, hook: Callable[[], None]) -> bool:
        """Remove a hook; False if it wasn't registered."""
        if hook in self._frame_hooks:
            self._frame_hooks.remove(hook)
            return True
        return False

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
        data = self._call(self._do_read_memory, region, address, length)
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
        frame = self._known_frame if self._known_frame is not None else self.current_frame()
        record = WriteRecord._checked(frame, mem.name, address, payload, source)
        self._write_log._append(record)
        self._new_writes.append(record)  # added to the history when it is asked for
        self._call(self._do_write_memory, region, address, payload)
        return record

    @property
    def write_log(self) -> WriteLog:
        """Every write of this session. ``write_log.is_clean`` is the session's clean history."""
        return self._write_log

    @property
    def history(self) -> History:
        """The history of the game's current state: the live timeline's writes."""
        self.capabilities  # noqa: B018 - raises NotConnectedError when not connected
        return self._history

    def state_history(self, handle: StateHandle) -> History:
        """The history recorded with a save state made during this connection."""
        self.capabilities  # noqa: B018 - raises NotConnectedError when not connected
        return self._known_state(handle)

    def _known_state(self, handle: StateHandle) -> History:
        if not isinstance(handle, StateHandle):
            raise InvalidValueError(f"expected a StateHandle, got {handle!r}")
        history = self._state_histories.get(handle.id)
        if history is None:
            raise InvalidValueError(
                f"save state {handle.id!r} was not made during this connection, "
                "so its history is unknown"
            )
        return history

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
        self._call(self._do_set_buttons, buttons)

    def play_step(self, pressed: Iterable[Button], frames: int) -> ScreenImage:
        """Hold exactly ``pressed`` for ``frames`` frames (1 to ``PLAY_STEP_MOST``), then give
        the screen of the last of them (T-760). The game is left exactly where ``set_buttons``,
        ``advance_frames`` and ``screen`` would leave it; an adapter may do it in one request."""
        caps = self._require(Capability.INPUT)
        self._require(Capability.FRAME_ADVANCE)
        self._require(Capability.SCREEN)
        frames = _require_positive_int(frames, "frame count")
        if frames > PLAY_STEP_MOST:
            raise InvalidValueError(f"a play step is at most {PLAY_STEP_MOST} frames, got {frames}")
        buttons = frozenset(pressed)
        for button in buttons:
            if not isinstance(button, Button):
                raise InvalidValueError(f"expected a Button, got {button!r}")
            if button not in caps.buttons:
                raise InvalidValueError(f"the emulator did not report a button {button.name!r}")
        if self._frame_hooks:  # the hooks run before each frame: the plain way
            self.set_buttons(buttons)
            self.advance_frames(frames)
            return self.screen()
        self._known_frame = None
        image = self._call(self._do_play_step, buttons, frames)
        if not isinstance(image, ScreenImage):
            raise AdapterError(f"emulator returned an invalid screen: {image!r}")
        if self._watcher is not None:
            self._watcher(self.current_frame(), frames)
        return image

    # --- save states ----------------------------------------------------------------------

    def save_state(self) -> StateHandle:
        self._require(Capability.SAVE_STATES)
        handle = self._call(self._do_save_state)
        if not isinstance(handle, StateHandle):
            raise AdapterError(f"emulator returned an invalid state handle: {handle!r}")
        self._state_histories[handle.id] = self._history
        return handle

    def load_state(self, handle: StateHandle) -> None:
        self._require(Capability.SAVE_STATES)
        target = self._known_state(handle)
        self._known_frame = None
        try:
            self._call(lambda: self._do_load_state(handle))
        except BaseException:
            # A failed load may have left the game anywhere between the two states, so it
            # carries both histories' writes and no claim to a power-on start.
            merged = self._history.writes + tuple(
                w for w in target.writes if not any(w is mine for mine in self._history.writes)
            )
            self._history = History(from_power_on=False, writes=merged)
            raise
        self._history = target
        self._state_loads += 1

    def save_state_file(self, path: Path) -> None:
        """Have the emulator save this moment to a file at ``path`` (T-761), so another copy
        of the emulator can start from it. The lab names the path and reads nothing of the
        file. Refused, with nothing asked of the emulator, when memory was written on the way
        to this moment: a file is only ever a clean moment."""
        self._require(Capability.STATE_FILES)
        path = _require_path(path)
        if self._history.writes:
            raise InvalidValueError("memory was written on the way to this moment")
        self._call(self._do_save_state_file, path)

    def load_state_file(self, path: Path) -> None:
        """Have the emulator load the moment it saved at ``path`` (``save_state_file``, this
        connection or another). It counts as a state load. The moment is the user's starting
        point brought here: a clean start, and from then on the lab does not power the game
        on. If the emulator fails, the timeline claims no start (its writes are kept)."""
        self._require(Capability.STATE_FILES)
        path = _require_path(path)
        self._known_frame = None
        try:
            self._call(self._do_load_state_file, path)
        except BaseException:
            self._history = History(from_power_on=False, writes=self._history.writes)
            raise
        self._history = History(from_power_on=False, handed_over=True)
        self._handed_over = True
        self._state_loads += 1

    @property
    def state_loads(self) -> int:
        """How many save states have been loaded on this connection (thinking ahead counts)."""
        return self._state_loads

    def release_state(self, handle: StateHandle) -> None:
        """Let the emulator free a save state the lab no longer needs.

        The game, the timeline and the write log are untouched. Afterwards the state is
        unknown: loading or releasing it again is refused. If the emulator fails, the lab
        forgets the state anyway (it can't trust it any more) and the error is raised.
        """
        self._require(Capability.SAVE_STATES)
        self._known_state(handle)
        try:
            self._call(lambda: self._do_release_state(handle))
        finally:
            del self._state_histories[handle.id]

    # --- power-on and the hand-over ---------------------------------------------------------

    def power_on(self) -> None:
        """Restart the game with the emulator's own reset: a clean start (DESIGN.md §3.5).

        Frame hooks keep running; anything they write afterwards is logged as always. Refused
        once the user has handed the game over on this connection (``take_over``): the lab
        never powers on a game the user brought to its starting moment (CLAUDE.md §6).
        """
        self._require(Capability.POWER_ON)
        if self._handed_over:
            raise InvalidValueError(
                "the game was handed over by the user: the lab does not power it on"
            )
        self._known_frame = None
        try:
            self._call(self._do_power_on)
        except BaseException:
            # The game may or may not have restarted: its past is unknown.
            self._history = History(from_power_on=False, writes=self._history.writes)
            raise
        self._history = History(from_power_on=True)

    @property
    def handed_over(self) -> bool:
        """Has the user handed the game over on this connection (``take_over``)? False again
        at every ``connect``."""
        return self._handed_over

    def take_over(self) -> None:
        """The user has handed the game over (T-751a, CLAUDE.md §6): the emulator is stopped
        where it is, and the live timeline starts here, a clean start from the user's starting
        point. From then on the lab does not power the game on (``power_on`` is refused) on
        this connection.

        Refused, with nothing changed and nothing asked of the emulator, if memory was written
        on the live timeline (the moment would not be the user's alone) or a frame hook is
        running (it could write). If the emulator fails, the error is raised and the timeline
        claims no start (its writes are kept). Taking over again is allowed under the same
        conditions.
        """
        self.capabilities  # noqa: B018 - raises NotConnectedError when not connected
        history = self._history
        if history.writes:
            raise InvalidValueError("memory was written on this connection before the hand-over")
        if self._frame_hooks:
            raise InvalidValueError("a frame hook is running")
        self._known_frame = None
        try:
            self._call(self._do_take_over)
        except BaseException:
            self._history = History(from_power_on=False, writes=history.writes)
            raise
        self._history = History(from_power_on=False, handed_over=True)
        self._handed_over = True

    # --- the live timeline's history -------------------------------------------------------

    @property
    def _history(self) -> History:
        """The live timeline's history. Writes are kept in a list as they come and added to it
        only when it is asked for (a save state, a load, ``history``): adding each write to a
        new tuple as it came made a long play with a cheat on slower with every frame it
        played (T-736, step 3's speed)."""
        if self._new_writes:
            self._history_base = self._history_base.with_writes(self._new_writes)
            self._new_writes = []
        return self._history_base

    @_history.setter
    def _history(self, history: History) -> None:
        self._history_base = history
        self._new_writes = []

    # --- backend --------------------------------------------------------------------------

    @staticmethod
    def _call(operation: Callable[..., _T], *args: object) -> _T:
        """Run a backend operation with ``args``, turning unexpected exceptions into
        ``AdapterError``. (The arguments are passed, not closed over, so no function is made
        for each call: T-736, step 3's speed.)"""
        try:
            return operation(*args)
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

    def _do_save_state_file(self, path: Path) -> None:
        raise AdapterError("this emulator adapter does not save states to files")

    def _do_load_state_file(self, path: Path) -> None:
        raise AdapterError("this emulator adapter does not load states from files")

    def _do_play_step(self, pressed: frozenset[Button], frames: int) -> ScreenImage:
        """The three requests one after another; an adapter with a quicker way overrides it."""
        self._do_set_buttons(pressed)
        self._do_advance_frames(frames)
        return self._do_screen()

    @abstractmethod
    def _do_set_buttons(self, pressed: frozenset[Button]) -> None: ...

    @abstractmethod
    def _do_save_state(self) -> StateHandle: ...

    @abstractmethod
    def _do_load_state(self, handle: StateHandle) -> None: ...

    def _do_release_state(self, handle: StateHandle) -> None:  # noqa: B027 (optional)
        """Free the state. The default keeps it in the emulator (only the lab forgets it)."""

    def _do_take_over(self) -> None:  # noqa: B027 (optional)
        """Stop the emulator where the user left the game. The default does nothing: an
        emulator that runs only when the lab asks it to is stopped already."""

    def _do_power_on(self) -> None:
        """Restart the game. Adapters that report ``POWER_ON`` must override this."""
        raise AdapterError("this adapter reports power-on but doesn't implement it")


@dataclass(frozen=True, slots=True)
class PassedState:
    """A save state on its way from one copy of a game to another (T-824): what the emulator
    needs of it, which the lab doesn't look into, and what the lab knows of it."""

    contents: bytes = field(repr=False)
    frame: Frame
    history: History
    game: GameId


class SharesStates(EmulatorAdapter):
    """An adapter whose save states can be passed to another connection to the same game
    (T-824). A state's history goes with it: a moment that was written to on the way stays
    one, whichever copy it is loaded in."""

    def give_state(self, handle: StateHandle) -> PassedState:
        """The save state, for another copy to take in. The game and the state stay as they
        were."""
        self._require(Capability.SAVE_STATES)
        history = self._known_state(handle)
        contents, frame = self._call(self._do_give_state, handle)
        return PassedState(contents, frame, history, self.game_id())

    def take_state(self, passed: PassedState) -> StateHandle:
        """Keep a save state that another copy gave: a state of this connection from now on,
        to be loaded and released like any other. The game stays where it was."""
        self._require(Capability.SAVE_STATES)
        if not isinstance(passed, PassedState):
            raise InvalidValueError(f"expected a PassedState, got {passed!r}")
        if passed.game != self.game_id():
            raise InvalidValueError("the state is one of another game")
        handle: StateHandle = self._call(self._do_take_state, passed.contents, passed.frame)
        self._state_histories[handle.id] = passed.history
        return handle

    @abstractmethod
    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]: ...

    @abstractmethod
    def _do_take_state(self, contents: bytes, frame: Frame) -> StateHandle: ...
