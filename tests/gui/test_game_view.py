from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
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
