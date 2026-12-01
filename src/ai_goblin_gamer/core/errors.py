"""The lab's error hierarchy. Every error the lab raises on purpose is a ``GoblinError``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_goblin_gamer.core.types import Capability


class GoblinError(Exception):
    """Base class for every error the lab raises on purpose."""


class InvalidValueError(GoblinError, ValueError):
    """A value was outside what a type or operation accepts."""


class AdapterError(GoblinError):
    """The emulator adapter failed or the emulator misbehaved."""


class NotConnectedError(AdapterError):
    """An operation needed a connected emulator, and there was none."""


class StorageError(GoblinError):
    """A notebook or other lab file couldn't be read or written, or is damaged."""


class NetworkBlockedError(GoblinError):
    """The lab tried to reach something other than this computer. Always a defect."""


class CapabilityError(GoblinError):
    """The connected emulator cannot do something the lab asked for."""

    def __init__(self, capability: Capability, message: str) -> None:
        super().__init__(message)
        self.capability = capability
