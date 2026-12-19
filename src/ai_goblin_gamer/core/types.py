"""Shared value types. Every type validates on construction, so an invalid instance never exists.

Nothing here knows about any particular emulator or game: buttons and memory regions are
whatever the connected emulator reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from ai_goblin_gamer.core.errors import CapabilityError, InvalidValueError

_MAX_NAME_LENGTH = 64


def _require_int(value: object, what: str) -> int:
    # bool is an int subclass; True as a frame number or size is always a bug.
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidValueError(f"{what} must be an integer, got {value!r}")
    return value


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise InvalidValueError(f"{what} must be a string, got {value!r}")
    if not value.strip():
        raise InvalidValueError(f"{what} must not be empty")
    if value != value.strip():
        raise InvalidValueError(f"{what} must not start or end with whitespace: {value!r}")
    if any(not ch.isprintable() for ch in value):
        raise InvalidValueError(f"{what} must not contain control characters: {value!r}")
    if len(value) > _MAX_NAME_LENGTH:
        raise InvalidValueError(f"{what} must be at most {_MAX_NAME_LENGTH} characters")
    return value


@dataclass(frozen=True, slots=True)
class Button:
    """A controller button, named exactly as the emulator reports it."""

    name: str

    def __post_init__(self) -> None:
        _require_name(self.name, "button name")

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True, order=True)
class Frame:
    """A frame number on a timeline, counted from 0."""

    number: int

    def __post_init__(self) -> None:
        if _require_int(self.number, "frame number") < 0:
            raise InvalidValueError(f"frame number must not be negative, got {self.number}")

    def advance(self, frames: int) -> Frame:
        """The frame ``frames`` later (or earlier, if negative)."""
        return Frame(self.number + _require_int(frames, "frame count"))

    def frames_since(self, earlier: Frame) -> int:
        """How many frames lie between ``earlier`` and this frame (negative if it is later)."""
        if not isinstance(earlier, Frame):
            raise InvalidValueError(f"expected a Frame, got {earlier!r}")
        return self.number - earlier.number


@dataclass(frozen=True, slots=True)
class MemoryRegion:
    """A block of memory the emulator exposes, such as main RAM."""

    name: str
    size: int
    writable: bool = False

    def __post_init__(self) -> None:
        _require_name(self.name, "memory region name")
        if _require_int(self.size, "memory region size") <= 0:
            raise InvalidValueError(f"memory region size must be positive, got {self.size}")
        if not isinstance(self.writable, bool):
            raise InvalidValueError(f"writable must be True or False, got {self.writable!r}")

    def contains(self, address: int) -> bool:
        address = _require_int(address, "address")
        return 0 <= address < self.size

    def check_range(self, address: int, length: int) -> None:
        """Raise unless ``length`` bytes starting at ``address`` all lie inside the region."""
        address = _require_int(address, "address")
        length = _require_int(length, "length")
        if length <= 0:
            raise InvalidValueError(f"length must be positive, got {length}")
        if address < 0 or address + length > self.size:
            raise InvalidValueError(
                f"{length} byte(s) at {address:#x} fall outside region {self.name!r} "
                f"(size {self.size:#x})"
            )


# Hex digest length for each supported fingerprint algorithm.
HASH_HEX_LENGTHS: dict[str, int] = {"crc32": 8, "md5": 32, "sha1": 40, "sha256": 64}

_SYSTEM_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_HEX_PATTERN = re.compile(r"[0-9a-f]+")


@dataclass(frozen=True, slots=True)
class GameId:
    """Identifies a game by its system and a hash of the loaded game (its fingerprint)."""

    system: str
    algorithm: str
    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.system, str) or not _SYSTEM_PATTERN.fullmatch(self.system):
            raise InvalidValueError(
                "system must be 1-32 letters, digits, '-' or '_', starting with a letter or "
                f"digit, got {self.system!r}"
            )
        if not isinstance(self.algorithm, str) or self.algorithm not in HASH_HEX_LENGTHS:
            raise InvalidValueError(
                f"hash algorithm must be one of {sorted(HASH_HEX_LENGTHS)}, got {self.algorithm!r}"
            )
        if not isinstance(self.digest, str):
            raise InvalidValueError(f"digest must be a string, got {self.digest!r}")
        digest = self.digest.lower()
        if not _HEX_PATTERN.fullmatch(digest):
            raise InvalidValueError(f"digest must be hexadecimal, got {self.digest!r}")
        expected = HASH_HEX_LENGTHS[self.algorithm]
        if len(digest) != expected:
            raise InvalidValueError(
                f"a {self.algorithm} digest has {expected} hex digits, got {len(digest)}"
            )
        object.__setattr__(self, "digest", digest)

    @property
    def key(self) -> str:
        """A stable identifier that is safe as a file name on Windows and Linux."""
        return f"{self.system}-{self.algorithm}-{self.digest}"


class Capability(Enum):
    """Something an emulator adapter may or may not be able to do."""

    READ_MEMORY = "read memory"
    WRITE_MEMORY = "write memory"
    SCREEN = "capture the screen"
    INPUT = "press buttons"
    FRAME_ADVANCE = "advance frames"
    SPEED = "control speed"
    SAVE_STATES = "save and load states"
    POWER_ON = "power on (restart) the game"
    STATE_FILES = "save a state to a file and load it"


@dataclass(frozen=True, slots=True)
class Capabilities:
    """What a connected emulator reports it can do, with its memory regions and buttons."""

    supported: frozenset[Capability]
    regions: tuple[MemoryRegion, ...] = ()
    buttons: tuple[Button, ...] = ()
    _regions_by_name: dict[str, MemoryRegion] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.supported, frozenset) or not all(
            isinstance(c, Capability) for c in self.supported
        ):
            raise InvalidValueError("supported must be a frozenset of Capability")
        if not isinstance(self.regions, tuple) or not all(
            isinstance(r, MemoryRegion) for r in self.regions
        ):
            raise InvalidValueError("regions must be a tuple of MemoryRegion")
        if not isinstance(self.buttons, tuple) or not all(
            isinstance(b, Button) for b in self.buttons
        ):
            raise InvalidValueError("buttons must be a tuple of Button")

        names = [r.name for r in self.regions]
        if len(set(names)) != len(names):
            raise InvalidValueError(f"duplicate memory region names: {names}")
        if len(set(self.buttons)) != len(self.buttons):
            raise InvalidValueError(f"duplicate buttons: {[b.name for b in self.buttons]}")
        if Capability.READ_MEMORY in self.supported and not self.regions:
            raise InvalidValueError("an emulator that can read memory must report a region")
        if Capability.INPUT in self.supported and not self.buttons:
            raise InvalidValueError("an emulator that can press buttons must report a button")
        writable = [r.name for r in self.regions if r.writable]
        if writable and Capability.WRITE_MEMORY not in self.supported:
            raise InvalidValueError(
                f"regions {writable} are writable but the emulator cannot write memory"
            )
        object.__setattr__(self, "_regions_by_name", {r.name: r for r in self.regions})

    def supports(self, capability: Capability) -> bool:
        return capability in self.supported

    def require(self, capability: Capability) -> None:
        """Raise ``CapabilityError`` with a plain explanation unless ``capability`` is supported."""
        if capability not in self.supported:
            raise CapabilityError(capability, f"The connected emulator can't {capability.value}.")

    def missing(self) -> tuple[Capability, ...]:
        """Capabilities this emulator lacks, in declaration order."""
        return tuple(c for c in Capability if c not in self.supported)

    def region(self, name: str) -> MemoryRegion:
        try:
            return self._regions_by_name[name]
        except KeyError:
            known = sorted(self._regions_by_name)
            raise InvalidValueError(
                f"no memory region named {name!r}; the emulator reports {known}"
            ) from None
