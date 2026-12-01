from __future__ import annotations

import socket
import time
from collections.abc import Callable, Iterator

import pytest
from mock_emuhawk import MockEmuHawk
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.adapters.bizhawk import BizHawkAdapter
from ai_goblin_gamer.core import Button, Capability
from ai_goblin_gamer.ui.game_view import NO_ADAPTER_TEXT, NO_SCREEN_TEXT, GameView, to_qimage
from ai_goblin_gamer.ui.main_window import MainWindow
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui


def as_bytes(image: QImage) -> bytes:
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    return bytes(converted.constBits())


@pytest.fixture
def made() -> list[PracticeAdapter]:
    return []


def factory_for(made: list[PracticeAdapter], **kwargs: object) -> Callable[[], EmulatorAdapter]:
    def make() -> EmulatorAdapter:
        adapter = PracticeAdapter(**kwargs)  # type: ignore[arg-type]
        made.append(adapter)
        return adapter

    return make


@pytest.fixture
def statuses() -> list[str]:
    return []


@pytest.fixture
def view_with(
    qapp: QApplication, statuses: list[str]
) -> Iterator[Callable[[Callable[[], EmulatorAdapter] | None], GameView]]:
    views: list[GameView] = []

    def build(factory: Callable[[], EmulatorAdapter] | None) -> GameView:
        view = GameView(factory, on_status=statuses.append)
        view.resize(640, 480)
        view.show()
        views.append(view)
        return view

    yield build
    for view in views:
        view.disconnect_emulator()
        view.close()


def test_to_qimage_pixel_exact(qapp: QApplication) -> None:
    pixels = bytearray(4 * 3 * 3)
    pixels[0:3] = bytes([255, 0, 0])  # (0, 0) red
    pixels[(1 * 4 + 3) * 3 : (1 * 4 + 3) * 3 + 3] = bytes([0, 255, 0])  # (3, 1) green
    pixels[-3:] = bytes([0, 0, 255])  # (3, 2) blue
    image = to_qimage(ScreenImage(4, 3, bytes(pixels)))
    assert (image.width(), image.height()) == (4, 3)
    assert image.pixelColor(0, 0) == QColor(255, 0, 0)
    assert image.pixelColor(3, 1) == QColor(0, 255, 0)
    assert image.pixelColor(3, 2) == QColor(0, 0, 255)
    assert image.pixelColor(1, 1) == QColor(0, 0, 0)


def test_no_adapter(view_with: Callable[..., GameView]) -> None:
    view = view_with(None)
    assert not view.connect_button.isEnabled()
    assert not view.disconnect_button.isEnabled()
    assert view.info_label.text() == NO_ADAPTER_TEXT
    view.connect_emulator()
    assert view.adapter is None


def test_connect_shows_live_screen(
    view_with: Callable[..., GameView], made: list[PracticeAdapter], statuses: list[str]
) -> None:
    view = view_with(factory_for(made, seed=3))
    view.connect_emulator()
    adapter = made[0]
    assert view.adapter is adapter
    assert statuses[-1] == "Connected to PRACTICE game"
    assert "PRACTICE" in view.info_label.text()
    assert adapter.game_id().digest[:12] in view.info_label.text()
    assert not view.connect_button.isEnabled()
    assert view.disconnect_button.isEnabled()
    assert view.timer.isActive()
    assert view.last_image is not None
    assert as_bytes(view.last_image) == adapter.screen().pixels
    assert not view.screen_label.pixmap().isNull()


def test_screen_updates_as_game_moves(
    view_with: Callable[..., GameView], made: list[PracticeAdapter]
) -> None:
    view = view_with(factory_for(made))
    view.connect_emulator()
    assert view.last_image is not None
    before = as_bytes(view.last_image)
    adapter = made[0]
    adapter.set_buttons([Button("Start")])
    adapter.advance_frames(2)
    view.refresh()
    assert view.last_image is not None
    after = as_bytes(view.last_image)
    assert after != before
    assert after == adapter.screen().pixels


def test_missing_capabilities_listed(
    view_with: Callable[..., GameView], made: list[PracticeAdapter]
) -> None:
    caps = frozenset(Capability) - {Capability.WRITE_MEMORY}
    view = view_with(factory_for(made, capabilities=caps))
    view.connect_emulator()
    assert "can't write memory" in view.info_label.text()


def test_full_emulator_lists_nothing_missing(
    view_with: Callable[..., GameView], made: list[PracticeAdapter]
) -> None:
    view = view_with(factory_for(made))
    view.connect_emulator()
    assert "can't" not in view.info_label.text()


def test_no_screen_capability(
    view_with: Callable[..., GameView], made: list[PracticeAdapter]
) -> None:
    caps = frozenset(Capability) - {Capability.SCREEN}
    view = view_with(factory_for(made, capabilities=caps))
    view.connect_emulator()
    assert view.adapter is not None
    assert view.screen_label.text() == NO_SCREEN_TEXT
    assert view.last_image is None
    assert not view.timer.isActive()


def test_connect_failure(
    view_with: Callable[..., GameView], made: list[PracticeAdapter], statuses: list[str]
) -> None:
    def failing() -> EmulatorAdapter:
        adapter = PracticeAdapter()
        adapter.inject("connect")
        made.append(adapter)
        return adapter

    view = view_with(failing)
    view.connect_emulator()
    assert view.adapter is None
    assert statuses[-1].startswith("Couldn't connect:")
    assert "injected fault" in statuses[-1]
    assert view.connect_button.isEnabled()
    assert not view.disconnect_button.isEnabled()
    assert not made[0].is_connected


def test_crash_during_refresh(
    view_with: Callable[..., GameView], made: list[PracticeAdapter], statuses: list[str]
) -> None:
    view = view_with(factory_for(made))
    view.connect_emulator()
    made[0].crash()
    view.refresh()
    assert view.adapter is None
    assert not made[0].is_connected
    assert statuses[-1].startswith("Lost connection to the emulator:")
    assert not view.timer.isActive()
    assert view.connect_button.isEnabled()
    assert not view.disconnect_button.isEnabled()
    assert view.last_image is None


def test_disconnect(
    view_with: Callable[..., GameView], made: list[PracticeAdapter], statuses: list[str]
) -> None:
    view = view_with(factory_for(made))
    view.connect_emulator()
    view.disconnect_emulator()
    assert statuses[-1] == "Not connected"
    assert view.adapter is None
    assert not made[0].is_connected
    assert not view.timer.isActive()
    assert view.last_image is None
    assert view.screen_label.pixmap().isNull()


def test_window_closes_connection(qapp: QApplication, made: list[PracticeAdapter]) -> None:
    window = MainWindow(factory_for(made))
    window.show()
    window.game_view.connect_emulator()
    assert window.statusBar().currentMessage() == "Connected to PRACTICE game"
    window.close()
    assert not made[0].is_connected


# --- BizHawk: waiting for EmuHawk to dial in ----------------------------------------------


def _bizhawk_factory(made: list[BizHawkAdapter]) -> Callable[[], EmulatorAdapter]:
    def make() -> EmulatorAdapter:
        adapter = BizHawkAdapter(port=0, accept_timeout=2, reply_timeout=2)
        made.append(adapter)
        return adapter

    return make


def _pump_until(qapp: QApplication, view: GameView, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        view.check_waiting()
        qapp.processEvents()
        time.sleep(0.01)


def test_waits_without_blocking_then_connects(
    qapp: QApplication, view_with: Callable[..., GameView], statuses: list[str]
) -> None:
    made: list[BizHawkAdapter] = []
    view = view_with(_bizhawk_factory(made))
    started = time.monotonic()
    view.connect_emulator()
    assert time.monotonic() - started < 0.5
    adapter = made[0]
    assert view.adapter is None
    assert view.waiting is adapter
    assert statuses[-1] == "Waiting for EmuHawk"
    assert f"--socket_port={adapter.port}" in view.info_label.text()
    assert "goblin_bridge.lua" in view.info_label.text()
    assert view.wait_timer.isActive()
    assert not view.connect_button.isEnabled()
    assert view.disconnect_button.isEnabled()
    emuhawk = MockEmuHawk(adapter.port).start()
    try:
        _pump_until(qapp, view, lambda: view.adapter is not None)
        assert view.adapter is adapter
        assert statuses[-1] == "Connected to PRACTICE game"
        assert view.last_image is not None
        assert as_bytes(view.last_image) == emuhawk.game.render()
        assert not view.wait_timer.isActive()
    finally:
        view.disconnect_emulator()
        emuhawk.stop()


def test_cancel_while_waiting_closes_port(
    view_with: Callable[..., GameView], statuses: list[str]
) -> None:
    made: list[BizHawkAdapter] = []
    view = view_with(_bizhawk_factory(made))
    view.connect_emulator()
    view.disconnect_emulator()
    assert view.waiting is None
    assert statuses[-1] == "Not connected"
    assert not view.wait_timer.isActive()
    assert made[0]._server is None  # the listening port is closed
    assert made[0].poll_bridge() is False


def test_emuhawk_closed_shows_lost_connection(
    qapp: QApplication, view_with: Callable[..., GameView], statuses: list[str]
) -> None:
    made: list[BizHawkAdapter] = []
    view = view_with(_bizhawk_factory(made))
    view.connect_emulator()
    emuhawk = MockEmuHawk(made[0].port).start()
    try:
        _pump_until(qapp, view, lambda: view.adapter is not None)
        emuhawk.vanish()
        view.refresh()
        assert view.adapter is None
        assert statuses[-1].startswith("Lost connection to the emulator:")
    finally:
        emuhawk.stop()


def test_port_in_use(view_with: Callable[..., GameView], statuses: list[str]) -> None:
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    try:
        view = view_with(lambda: BizHawkAdapter(port=port))
        view.connect_emulator()
        assert view.waiting is None
        assert statuses[-1].startswith("Couldn't listen for the emulator")
    finally:
        blocker.close()
