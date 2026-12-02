"""The main window: Game, Map, Cheats, Challenges and Notebook (DESIGN.md §6)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QLabel, QMainWindow, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.challenges import Challenge
from ai_goblin_gamer.cheats import Cheat, CheatEngine
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import AttemptJob, AttemptView
from ai_goblin_gamer.ui.challenge_builder import ChallengeBuilder
from ai_goblin_gamer.ui.cheats_view import CheatsView
from ai_goblin_gamer.ui.game_view import GameView
from ai_goblin_gamer.ui.lab_worker import LabWorker
from ai_goblin_gamer.ui.map_view import MapView
from ai_goblin_gamer.ui.notebook_view import NotebookView
from ai_goblin_gamer.ui.on_main import OnMain
from ai_goblin_gamer.ui.runs_view import ReplayParts, RunsView
from ai_goblin_gamer.understanding import Notebook

WINDOW_TITLE = "AI Goblin Gamer"
CHEATS_BANNER_TEXT = "CHEATS ARE ON"
CLOSE_WAIT_S = 30.0  # how long closing waits for the lab to stop playing

# Why the lab can't start an attempt yet, in plain words.
NEED_CONNECTION = "connect to the emulator first"
NEED_NOTEBOOK = "the lab hasn't learned anything about this game yet"
NEED_ENGINE = "the lab can't switch cheats off on this connection, so no run can count"
NEED_CHALLENGE = "set a challenge first"

# (tab name, what will appear there), in DESIGN.md §6 order.
TABS: tuple[tuple[str, str], ...] = (
    ("Game", "The live game screen and what the lab is doing right now will appear here."),
    ("Map", "What the lab has learned about the game, grouped, with how sure it is of each."),
    ("Cheats", "The cheats the lab has made for itself, each with an on/off switch."),
    (
        "Challenges",
        "Set a challenge, watch the lab attempt it, and see the verdict it can prove.",
    ),
    ("Notebook", "Every finding the lab has made, with the evidence behind it."),
)


def _placeholder(text: str) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    label = QLabel(text)
    label.setObjectName("placeholder")
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(label)
    return page


class MainWindow(QMainWindow):
    """The app's main window. Shows what the lab does; never offers game controls."""

    def __init__(self, adapter_factory: Callable[[], EmulatorAdapter] | None = None) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1100, 720)
        self._built = False  # the Game tab reports its status while it is being made

        self.cheats_banner = QLabel(CHEATS_BANNER_TEXT)
        self.cheats_banner.setObjectName("cheatsBanner")
        self.cheats_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cheats_banner.setStyleSheet(
            "background: #c62828; color: white; font-weight: bold; font-size: 16pt; padding: 6px;"
        )
        self.cheats_banner.hide()

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        self.game_view = GameView(adapter_factory, on_status=self._game_status)
        self.map_view = MapView()
        self.cheats_view = CheatsView()
        self.challenge_builder = ChallengeBuilder(on_set=lambda _challenge: self.refresh_attempt())
        self.challenge_builder.set_button.clicked.connect(self.refresh_attempt)
        self.worker = LabWorker()  # attempts and replays: one at a time (A-019)
        self.worker.busy_changed.connect(self._lab_busy)
        self.attempt_view = AttemptView(worker=self.worker)
        self.runs_view = RunsView(worker=self.worker)
        self.notebook_view = NotebookView()
        self.engine: CheatEngine | None = None
        self.notebook: Notebook | None = None
        self.store: GameStore | None = None
        playing = QSplitter(Qt.Orientation.Vertical)
        playing.addWidget(self.attempt_view)
        playing.addWidget(self.runs_view)
        challenges = QSplitter(Qt.Orientation.Horizontal)
        challenges.setObjectName("challengesTab")
        challenges.addWidget(self.challenge_builder)
        challenges.addWidget(playing)
        views: dict[str, QWidget] = {
            "Game": self.game_view,
            "Map": self.map_view,
            "Cheats": self.cheats_view,
            "Challenges": challenges,
            "Notebook": self.notebook_view,
        }
        for name, text in TABS:
            self.tabs.addTab(views.get(name) or _placeholder(text), name)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.cheats_banner)
        layout.addWidget(self.tabs)
        self.setCentralWidget(central)
        self._built = True
        self.refresh_attempt()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        if self.worker.busy:  # stop the lab first; it is using the connection
            self.worker.stop()
            self.worker.wait(CLOSE_WAIT_S)
            self.game_view.paused = False
        if self.game_view.adapter is not None or self.game_view.waiting is not None:
            self.game_view.disconnect_emulator()
        super().closeEvent(event)

    def set_cheats_active(self, active: bool) -> None:
        """Show or hide the unmissable cheats banner."""
        if not isinstance(active, bool):
            raise InvalidValueError(f"active must be True or False, got {active!r}")
        self.cheats_banner.setVisible(active)

    def show_notebook(self, notebook: Notebook | None) -> None:
        """Show the game's notebook in the Map and Notebook tabs, and offer challenges from it
        (None: no notebook yet)."""
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        self.notebook = notebook
        self.map_view.show_notebook(notebook)
        self.challenge_builder.show_notebook(notebook)
        self.notebook_view.show_notebook(notebook)
        self.refresh_attempt()

    def show_cheats(self, cheats: Iterable[Cheat], notebook: Notebook | None = None) -> None:
        """Show the lab's cheats in the Cheats tab."""
        self.cheats_view.show_cheats(cheats, notebook)

    def attach_engine(self, engine: CheatEngine | None) -> None:
        """Cheats are switched through this engine, and the banner shows whenever any are on.

        None: not connected; nothing can be switched and the banner goes.
        """
        if engine is not None and not isinstance(engine, CheatEngine):
            raise InvalidValueError(f"expected a CheatEngine or None, got {engine!r}")
        self.engine = engine
        if engine is not None:
            # A run switches cheats off from the lab's thread: the banner changes on this one.
            changed: OnMain[bool] = OnMain(lambda on: self._engine_changed(engine, on))
            engine.add_listener(changed)
        self.cheats_view.attach_engine(engine)
        self.set_cheats_active(engine is not None and engine.any_on)
        self.refresh_attempt()

    def attach_store(self, store: GameStore | None) -> None:
        """Keep every attempt in this store (None: attempts aren't kept)."""
        if store is not None and not isinstance(store, GameStore):
            raise InvalidValueError(f"expected a GameStore or None, got {store!r}")
        self.store = store
        self.runs_view.show_runs(store)
        self.refresh_attempt()

    def refresh_attempt(self) -> None:
        """Offer Start and Replay when the lab is ready for them, or say why not."""
        adapter = self.game_view.adapter
        challenge = self.challenge_builder.challenge
        engine, notebook = self.engine, self.notebook
        if adapter is None:
            reason = NEED_CONNECTION
        elif notebook is None:
            reason = NEED_NOTEBOOK
        elif engine is None or not engine.serves(adapter):
            reason = NEED_ENGINE
        else:
            self.runs_view.set_ready(ReplayParts(adapter, engine, notebook))
            if isinstance(challenge, Challenge):
                job = AttemptJob(adapter, engine, notebook, challenge, store=self.store)
                self.attempt_view.set_ready(job)
            else:
                self.attempt_view.set_ready(None, NEED_CHALLENGE)
            return
        self.runs_view.set_ready(None, reason)
        self.attempt_view.set_ready(None, reason)

    def _game_status(self, message: str) -> None:
        self.statusBar().showMessage(message)
        if self._built:
            self.refresh_attempt()  # connected or disconnected

    def _lab_busy(self, busy: bool) -> None:
        """While the lab plays, nothing else in the window touches the emulator."""
        if busy:
            self.game_view.pause()
        else:
            self.game_view.resume()
            self.runs_view.show_runs(self.store)  # an attempt keeps its runs
        self.cheats_view.setEnabled(not busy)
        self.challenge_builder.setEnabled(not busy)

    def _engine_changed(self, engine: CheatEngine, on: bool) -> None:
        if engine is self.engine:  # an engine no longer attached changes nothing here
            self.set_cheats_active(on)

    def tab_names(self) -> tuple[str, ...]:
        return tuple(self.tabs.tabText(i) for i in range(self.tabs.count()))
