"""The Game tab: connect to the emulator and watch the live game screen."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.core import Capability, GoblinError

REFRESH_MS = 50
NO_ADAPTER_TEXT = "No emulator connection is available yet."
NO_SCREEN_TEXT = "This emulator can't capture the screen."


def to_qimage(image: ScreenImage) -> QImage:
    """Convert a captured screen to a QImage that owns its pixels."""
    qimage = QImage(
        image.pixels, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888
    )
    return qimage.copy()


class GameView(QWidget):
    """Shows the live game. Offers Connect and Disconnect; never game controls."""

    def __init__(
        self,
        adapter_factory: Callable[[], EmulatorAdapter] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._factory = adapter_factory
        self._on_status = on_status or (lambda _message: None)
        self.adapter: EmulatorAdapter | None = None
        self.last_image: QImage | None = None

        self.connect_button = QPushButton("Connect")
        self.disconnect_button = QPushButton("Disconnect")
        self.connect_button.clicked.connect(self.connect_emulator)
        self.disconnect_button.clicked.connect(self.disconnect_emulator)

        self.screen_label = QLabel()
        self.screen_label.setObjectName("gameScreen")
        self.screen_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen_label.setMinimumSize(320, 240)
        self.info_label = QLabel()
        self.info_label.setObjectName("gameInfo")
        self.info_label.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addWidget(self.connect_button)
        buttons.addWidget(self.disconnect_button)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.screen_label, stretch=1)
        layout.addWidget(self.info_label)

        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)

        self._show_disconnected("Not connected")
        if self._factory is None:
            self.info_label.setText(NO_ADAPTER_TEXT)

    # --- actions --------------------------------------------------------------------------

    def connect_emulator(self) -> None:
        if self._factory is None or self.adapter is not None:
            return
        adapter = self._factory()
        try:
            caps = adapter.connect()
            game = adapter.game_id()
        except GoblinError as exc:
            adapter.disconnect()
            self._show_disconnected(f"Couldn't connect: {exc}")
            return
        self.adapter = adapter
        missing = [c.value for c in caps.missing()]
        lines = [f"Game: {game.system}, fingerprint {game.digest[:12]}"]
        if missing:
            lines.append("This emulator can't " + ", ".join(missing) + ".")
        self.info_label.setText("\n".join(lines))
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(True)
        self._on_status(f"Connected to {game.system} game")
        self.refresh()
        if self.adapter is not None and caps.supports(Capability.SCREEN):
            self.timer.start()

    def disconnect_emulator(self) -> None:
        self._release()
        self._show_disconnected("Not connected")

    def refresh(self) -> None:
        adapter = self.adapter
        if adapter is None:
            return
        if not adapter.capabilities.supports(Capability.SCREEN):
            self.screen_label.clear()
            self.screen_label.setText(NO_SCREEN_TEXT)
            self.last_image = None
            return
        try:
            image = adapter.screen()
        except GoblinError as exc:
            self._release()
            self._show_disconnected(f"Lost connection to the emulator: {exc}")
            return
        self.last_image = to_qimage(image)
        pixmap = QPixmap.fromImage(self.last_image)
        target = self.screen_label.size()
        self.screen_label.setPixmap(
            pixmap.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )

    # --- helpers --------------------------------------------------------------------------

    def _release(self) -> None:
        self.timer.stop()
        adapter, self.adapter = self.adapter, None
        if adapter is not None:
            with contextlib.suppress(GoblinError):  # already gone; nothing more to release
                adapter.disconnect()

    def _show_disconnected(self, message: str) -> None:
        self.last_image = None
        self.screen_label.clear()
        self.info_label.setText("" if self._factory is not None else NO_ADAPTER_TEXT)
        self.connect_button.setEnabled(self._factory is not None)
        self.disconnect_button.setEnabled(False)
        self._on_status(message)
