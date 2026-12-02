"""The cheat engine: the only code that writes game memory (CLAUDE.md §5, DESIGN.md §3.4).

Set-once cheats are written once; hold and lock cheats are written before every frame, by a
frame hook on the adapter, so they apply however the game is advanced. Every write goes
through the adapter's logged write path under the name ``cheat:<id>``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.cheats.model import Cheat, CheatStatus
from ai_goblin_gamer.core import Capability, CapabilityError, Frame, GoblinError, InvalidValueError

Listener = Callable[[bool], None]


class CheatsOnError(GoblinError):
    """Cheats were expected to be off and verified off, and they weren't."""


@dataclass(frozen=True, slots=True)
class CheatsOff:
    """Proof that every cheat was switched off: the frame and how many writes the log held."""

    frame: Frame
    writes: int


class CheatEngine:
    def __init__(self, adapter: EmulatorAdapter) -> None:
        if not adapter.capabilities.supports(Capability.WRITE_MEMORY):
            raise CapabilityError(
                Capability.WRITE_MEMORY,
                "No cheats on this emulator: it can't write the game's memory.",
            )
        self._adapter = adapter
        self._active: dict[str, Cheat] = {}
        self._listeners: list[Listener] = []
        self._was_on = False

    # --- state --------------------------------------------------------------------------

    def _sync(self) -> None:
        """If the adapter dropped our hook (a reconnect), nothing of ours is running."""
        if self._active and self._hook not in self._adapter.frame_hooks:
            self._active.clear()
            self._notify()

    @property
    def active(self) -> tuple[Cheat, ...]:
        self._sync()
        return tuple(self._active.values())

    @property
    def any_on(self) -> bool:
        return bool(self.active)

    def serves(self, adapter: EmulatorAdapter) -> bool:
        """Whether this engine switches cheats on this connection."""
        return adapter is self._adapter

    def add_listener(self, listener: Listener) -> None:
        """``listener(any_on)`` is called whenever cheats go from off to on or back."""
        if not callable(listener):
            raise InvalidValueError("a listener must be callable")
        self._listeners.append(listener)

    def _notify(self) -> None:
        now = bool(self._active)
        if now != self._was_on:
            self._was_on = now
            for listener in tuple(self._listeners):
                listener(now)

    # --- switching ----------------------------------------------------------------------

    def switch_on(self, cheat: Cheat) -> None:
        if not isinstance(cheat, Cheat):
            raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
        if cheat.status is CheatStatus.FAILED:
            raise InvalidValueError(f"cheat {cheat.id!r} failed its test and isn't used")
        region = self._adapter.capabilities.region(cheat.region)
        if not region.writable:
            raise InvalidValueError(f"memory region {cheat.region!r} can't be written")
        region.check_range(cheat.address, len(cheat.data))
        self._sync()
        self._write(cheat)
        if cheat.kind.every_frame:
            self._active[cheat.id] = cheat
            if self._hook not in self._adapter.frame_hooks:
                self._adapter.add_frame_hook(self._hook)
        self._notify()

    def switch_off(self, cheat_id: str) -> bool:
        """Stop a hold or lock cheat; False if it wasn't on."""
        self._sync()
        removed = self._active.pop(cheat_id, None) is not None
        if not self._active:
            self._adapter.remove_frame_hook(self._hook)
        self._notify()
        return removed

    def all_off(self) -> CheatsOff:
        """Stop every cheat and return proof of when it happened."""
        self._active.clear()
        self._adapter.remove_frame_hook(self._hook)
        self._notify()
        return CheatsOff(self._adapter.current_frame(), len(self._adapter.write_log))

    def verify_off(self, proof: CheatsOff) -> None:
        """Raise ``CheatsOnError`` unless cheats are off and nothing was written since ``proof``."""
        if not isinstance(proof, CheatsOff):
            raise InvalidValueError(f"expected a CheatsOff proof, got {proof!r}")
        problems = []
        if self._active:
            problems.append(f"{len(self._active)} cheat(s) still on")
        if self._adapter.frame_hooks:
            problems.append("something still runs before every frame")
        written = len(self._adapter.write_log) - proof.writes
        if written:
            problems.append(f"{written} memory write(s) since the cheats were switched off")
        if problems:
            raise CheatsOnError("Cheats are not verified off: " + "; ".join(problems) + ".")

    # --- writing ------------------------------------------------------------------------

    def _hook(self) -> None:
        for cheat in tuple(self._active.values()):
            self._write(cheat)

    def _write(self, cheat: Cheat) -> None:
        self._adapter.write_memory(
            cheat.region, cheat.address, cheat.data, source=f"cheat:{cheat.id}"
        )
