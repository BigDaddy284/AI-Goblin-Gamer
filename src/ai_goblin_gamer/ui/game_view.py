"""The Game tab: connect to the emulator and watch the live game screen."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage
from ai_goblin_gamer.core import Capability, GoblinError
from ai_goblin_gamer.ui.emuhawk import Launcher

# The screen is asked for four times a second while the lab is not at work (T-751c): while the
# user plays, EmuHawk's bridge looks for a request only on every 12th wake, so each can wait
# about 100 ms, and asking more often only holds the user's game up.
REFRESH_MS = 250
WAIT_POLL_MS = 100
BRIDGE_SCRIPT = "goblin_bridge.lua"
NO_ADAPTER_TEXT = "No emulator connection is available yet."
NO_SCREEN_TEXT = "This emulator can't capture the screen."
START_EMUHAWK = "Start EmuHawk"
CHANGE_EMUHAWK = "Change where EmuHawk is"
STARTED_TEXT = (
    "EmuHawk is starting. Open your game in EmuHawk (File > Open ROM). "
    "The app connects by itself once the game is running."
)
OPEN_A_GAME_TEXT = (
    "EmuHawk is open. Open your game in it (File > Open ROM); "
    "the app connects by itself once the game is running."
)
NOT_CHOSEN_TEXT = "EmuHawk wasn't started: no EmuHawk.exe was chosen."
ALREADY_CONNECTED_TEXT = "EmuHawk is already connected."
OPEN_STATUS = "EmuHawk is open: waiting for a game"


@runtime_checkable
class WaitsForEmulator(Protocol):
    """An adapter the emulator dials into (BizHawk): the lab listens, then waits."""

    def start_listening(self) -> int: ...

    def poll_bridge(self) -> bool: ...

    def close(self) -> None: ...


def waiting_text(port: int, launcher: bool = False) -> str:
    if launcher:
        return (
            f"Waiting for EmuHawk on port {port}.\n"
            f"Press {START_EMUHAWK}. The first time, it asks where EmuHawk.exe is."
        )
    return (
        f"Waiting for EmuHawk on port {port}.\n"
        f"Start EmuHawk with --socket_ip=127.0.0.1 --socket_port={port}, "
        f"then open {BRIDGE_SCRIPT} in its Lua Console (Tools > Lua Console)."
    )


def to_qimage(image: ScreenImage) -> QImage:
    """Convert a captured screen to a QImage that owns its pixels."""
    qimage = QImage(
        image.pixels, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888
    )
    return qimage.copy()


def show_screen(label: QLabel, image: object) -> None:
    """Show a captured screen in ``label``, scaled to fit (anything else changes nothing)."""
    if isinstance(image, ScreenImage):
        pixmap = QPixmap.fromImage(to_qimage(image))
        label.setPixmap(
            pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )


class GameView(QWidget):
    """Shows the live game. Offers Connect and Disconnect; never game controls."""

    def __init__(
        self,
        adapter_factory: Callable[[], EmulatorAdapter] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_connection: Callable[[EmulatorAdapter | None], None] | None = None,
        launcher: Launcher | None = None,
    ) -> None:
        """``launcher``: how to find and start EmuHawk (None: no Start EmuHawk button)."""
        super().__init__()
        self._factory = adapter_factory
        self.launcher = launcher
        self._said_open = False  # "EmuHawk is open, open a game" has been said
        self._on_status = on_status or (lambda _message: None)
        # Told the adapter once connected, and None once the connection has gone.
        self._on_connection = on_connection or (lambda _adapter: None)
        self.adapter: EmulatorAdapter | None = None
        self.waiting: EmulatorAdapter | None = None
        self.last_image: QImage | None = None
        self.paused = False  # the lab is playing: the view leaves the emulator alone

        self.connect_button = QPushButton("Connect")
        self.disconnect_button = QPushButton("Disconnect")
        self.connect_button.clicked.connect(self.connect_emulator)
        self.disconnect_button.clicked.connect(self.disconnect_emulator)
        self.start_emuhawk_button = QPushButton(START_EMUHAWK)
        self.change_emuhawk_button = QPushButton(CHANGE_EMUHAWK)
        self.start_emuhawk_button.clicked.connect(self.start_emuhawk)
        self.change_emuhawk_button.clicked.connect(self.change_emuhawk)
        for button in (self.start_emuhawk_button, self.change_emuhawk_button):
            button.setVisible(launcher is not None)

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
        buttons.addWidget(self.start_emuhawk_button)
        buttons.addWidget(self.change_emuhawk_button)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.screen_label, stretch=1)
        layout.addWidget(self.info_label)

        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)
        self.wait_timer = QTimer(self)
        self.wait_timer.setInterval(WAIT_POLL_MS)
        self.wait_timer.timeout.connect(self.check_waiting)

        self._show_disconnected("Not connected")
        if self._factory is None:
            self.info_label.setText(NO_ADAPTER_TEXT)

    # --- actions --------------------------------------------------------------------------

    def connect_emulator(self) -> None:
        if (
            self._factory is None
            or self.paused
            or self.adapter is not None
            or self.waiting is not None
        ):
            return
        adapter = self._factory()
        if isinstance(adapter, WaitsForEmulator):
            try:
                port = adapter.start_listening()
            except OSError as exc:
                adapter.close()
                self._show_disconnected(f"Couldn't listen for the emulator: {exc}")
                return
            self.waiting = adapter
            self._said_open = False
            self.info_label.setText(waiting_text(port, self.launcher is not None))
            self.connect_button.setEnabled(False)
            self.disconnect_button.setEnabled(True)
            self._on_status("Waiting for EmuHawk")
            self.wait_timer.start()
            return
        self._finish_connect(adapter)

    def check_waiting(self) -> None:
        """Called by the wait timer: connect once the emulator has dialled in. Never blocks."""
        adapter = self.waiting
        if adapter is None or not isinstance(adapter, WaitsForEmulator):
            self.wait_timer.stop()
            return
        if adapter.poll_bridge():
            self.wait_timer.stop()
            self.waiting = None
            self._finish_connect(adapter)
        elif getattr(adapter, "dialled_in", False) and not self._said_open:
            self._said_open = True  # EmuHawk is there; its script greets once a game is open
            self.info_label.setText(OPEN_A_GAME_TEXT)
            self._on_status(OPEN_STATUS)

    def start_emuhawk(self) -> None:
        """Start EmuHawk for the user, listening first: it only dials in as it starts."""
        if self.launcher is None or self.paused:
            return
        if self.adapter is not None:
            self.info_label.setText(ALREADY_CONNECTED_TEXT)
            return
        self.connect_emulator()  # does nothing if already listening
        waiting = self.waiting
        if waiting is None or not isinstance(waiting, WaitsForEmulator):
            return  # couldn't listen: the reason is already shown
        if getattr(waiting, "dialled_in", False):
            self.info_label.setText(OPEN_A_GAME_TEXT)  # one is open already: no second one
            return
        try:
            exe = self.launcher.launch(waiting.start_listening())
        except (GoblinError, OSError) as exc:
            self.info_label.setText(f"Couldn't start EmuHawk: {exc}")
            return
        self.info_label.setText(NOT_CHOSEN_TEXT if exe is None else STARTED_TEXT)

    def change_emuhawk(self) -> None:
        """Ask where EmuHawk.exe is, even if one is remembered. Starts nothing."""
        if self.launcher is None:
            return
        try:
            exe = self.launcher.exe(ask=True)
        except (GoblinError, OSError) as exc:
            self.info_label.setText(f"That can't be used: {exc}")
            return
        if exe is not None:
            self.info_label.setText(f"EmuHawk will be started from {exe}")

    def _finish_connect(self, adapter: EmulatorAdapter) -> None:
        try:
            caps = adapter.connect()
            game = adapter.game_id()
        except GoblinError as exc:
            adapter.disconnect()
            if isinstance(adapter, WaitsForEmulator):
                adapter.close()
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
        self._on_connection(adapter)
        self.refresh()
        if self.adapter is not None and caps.supports(Capability.SCREEN):
            self.timer.start()

    def disconnect_emulator(self) -> None:
        self._release()
        self._show_disconnected("Not connected")

    def pause(self) -> None:
        """Leave the emulator alone while the lab plays: no screen reads, no connecting."""
        self.paused = True
        self.timer.stop()
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(False)

    def resume(self) -> None:
        """Watch the game again after the lab has played."""
        if not self.paused:
            return
        self.paused = False
        if self.adapter is None:
            self._show_disconnected("Not connected")
            return
        self.disconnect_button.setEnabled(True)
        self.refresh()
        if self.adapter is not None and self.adapter.capabilities.supports(Capability.SCREEN):
            self.timer.start()

    def refresh(self) -> None:
        adapter = self.adapter
        if adapter is None or self.paused:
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
        self.wait_timer.stop()
        was = self.adapter
        for adapter in (self.adapter, self.waiting):
            if adapter is None:
                continue
            with contextlib.suppress(GoblinError):  # already gone; nothing more to release
                adapter.disconnect()
            if isinstance(adapter, WaitsForEmulator):
                adapter.close()
        self.adapter = None
        self.waiting = None
        if was is not None:
            self._on_connection(None)

    def _show_disconnected(self, message: str) -> None:
        self.last_image = None
        self.screen_label.clear()
        self.info_label.setText("" if self._factory is not None else NO_ADAPTER_TEXT)
        self.connect_button.setEnabled(self._factory is not None)
        self.disconnect_button.setEnabled(False)
        self._on_status(message)
