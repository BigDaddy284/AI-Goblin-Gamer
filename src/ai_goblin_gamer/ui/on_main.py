"""Run a function on the window's thread, whichever thread asks (A-019).

The cheats engine tells its listeners from the thread that switched a cheat, and a counted
run switches every cheat off from the lab's worker thread. Qt widgets may only be touched
from the window's thread, so listeners that update widgets go through ``OnMain``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from PySide6.QtCore import QObject, Signal, Slot

from ai_goblin_gamer.core import InvalidValueError

T = TypeVar("T")


class _Relay(QObject):
    called = Signal(object)

    def __init__(self, fn: Callable[[object], object]) -> None:
        super().__init__()
        self._fn = fn
        # Auto connection to the relay's own slot: direct on the thread the relay lives on,
        # queued from any other.
        self.called.connect(self._run)

    @Slot(object)
    def _run(self, value: object) -> None:
        self._fn(value)


class OnMain(Generic[T]):
    """``on_main(value)`` runs ``fn(value)`` on the thread this was made on.

    Called on that thread, ``fn`` runs at once; called from any other thread, it runs there
    as soon as that thread's event loop gets to it. Make it on the window's thread.
    """

    def __init__(self, fn: Callable[[T], object]) -> None:
        if not callable(fn):
            raise InvalidValueError(f"expected a function, got {fn!r}")
        self._relay = _Relay(fn)  # type: ignore[arg-type]  # fn takes what __call__ is given

    def __call__(self, value: T) -> None:
        self._relay.called.emit(value)
