"""OnMain: a function that runs on the window's thread whichever thread calls it."""

from __future__ import annotations

import threading

import pytest
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.on_main import OnMain


def test_on_its_own_thread_it_runs_at_once(qapp: QApplication) -> None:
    seen: list[tuple[int, threading.Thread]] = []
    on_main: OnMain[int] = OnMain(lambda value: seen.append((value, threading.current_thread())))
    on_main(1)
    assert seen == [(1, threading.main_thread())]


def test_from_another_thread_it_runs_later_on_the_window_thread(qapp: QApplication) -> None:
    seen: list[tuple[int, threading.Thread]] = []
    on_main: OnMain[int] = OnMain(lambda value: seen.append((value, threading.current_thread())))

    def work() -> None:
        on_main(2)
        on_main(3)

    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert seen == []  # not on the worker
    qapp.processEvents()
    assert seen == [(2, threading.main_thread()), (3, threading.main_thread())]  # in order


def test_only_functions(qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError):
        OnMain("not a function")  # type: ignore[arg-type]
