"""Shared fixtures. One conftest for the whole suite (mypy needs unique module names)."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Callable, Iterator

import pytest
from fake_bridge import Behaviour, FakeBridge
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.ui.main_window import MainWindow

Pair = tuple[BizHawkAdapter, FakeBridge]


@pytest.fixture(autouse=True)
def _app_log_restored() -> Iterator[None]:
    """A test that runs the window or a check sets up the app's log (T-623a); put it back, so
    no handler outlives the test (and the output stream it captured)."""
    log = logging.getLogger("ai_goblin_gamer")
    handlers, level = list(log.handlers), log.level
    yield
    for handler in [h for h in log.handlers if h not in handlers]:
        log.removeHandler(handler)
    log.setLevel(level)


@pytest.fixture(autouse=True)
def _windows_let_go() -> Iterator[None]:
    """The windows a test leaves are closed and deleted after it. Left, they pile up through
    the run (over 700 by the test of 20,000 findings, two still with timers going), and one
    clean-up of Python's memory then holds that test's window for seconds on a slow machine."""
    app = QApplication.instance()
    before = app.topLevelWidgets() if isinstance(app, QApplication) else []
    yield
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    for widget in app.topLevelWidgets():
        if widget not in before and widget.parent() is None:
            widget.close()
            widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    return app


@pytest.fixture
def window(qapp: QApplication) -> Iterator[MainWindow]:
    win = MainWindow()
    win.show()
    yield win
    win.close()


@pytest.fixture
def make_pair() -> Iterator[Callable[..., Pair]]:
    made: list[Pair] = []

    def make(behaviour: Behaviour | None = None, *, connect: bool = True, **kwargs: object) -> Pair:
        adapter = BizHawkAdapter(port=0, accept_timeout=5, reply_timeout=0.5)
        port = adapter.start_listening()
        bridge = FakeBridge(port, behaviour, **kwargs).start()  # type: ignore[arg-type]
        made.append((adapter, bridge))
        if connect:
            adapter.connect()
        return adapter, bridge

    yield make
    for adapter, bridge in made:
        adapter.close()
        bridge.stop()
