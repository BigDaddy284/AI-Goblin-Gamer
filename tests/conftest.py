"""Shared fixtures. One conftest for the whole suite (mypy needs unique module names)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Callable, Iterator

import pytest
from fake_bridge import Behaviour, FakeBridge
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.ui.main_window import MainWindow

Pair = tuple[BizHawkAdapter, FakeBridge]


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
        adapter.disconnect()
        adapter._close_sockets()
        bridge.stop()
