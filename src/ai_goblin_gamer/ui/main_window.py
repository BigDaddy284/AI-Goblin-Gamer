"""The main window: Game, Map, Cheats, Challenges and Notebook (DESIGN.md §6)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QLabel, QMainWindow, QSplitter, QTabWidget, QVBoxLayout, QWidget

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.challenges import Challenge, save_counted_run
from ai_goblin_gamer.cheats import Cheat, CheatEngine, load_cheats, save_cheats
from ai_goblin_gamer.core import Capability, GameId, GoblinError, InvalidValueError
from ai_goblin_gamer.player.demonstration import Demonstration, DemoSettings
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.ui.attempt_view import AttemptJob, AttemptView
from ai_goblin_gamer.ui.challenge_builder import ChallengeBuilder
from ai_goblin_gamer.ui.cheats_view import CheatsView
from ai_goblin_gamer.ui.emuhawk import Launcher
from ai_goblin_gamer.ui.game_view import GameView
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.lab_worker import LabWorker
from ai_goblin_gamer.ui.map_view import MapView
from ai_goblin_gamer.ui.notebook_view import NotebookView
from ai_goblin_gamer.ui.on_main import OnMain
from ai_goblin_gamer.ui.runs_view import ReplayParts, RunsView
from ai_goblin_gamer.ui.sections import MENU, Sections, recall, remember
from ai_goblin_gamer.understanding import Finding, Notebook

WINDOW_TITLE = "AI Goblin Gamer"
CHEATS_BANNER_TEXT = "CHEATS ARE ON"
CLOSE_WAIT_S = 30.0  # how long closing waits for the lab to stop playing

# Why the lab can't start an attempt yet, in plain words.
NEED_CONNECTION = "connect to the emulator first"
NEED_NOTEBOOK = "the lab hasn't learned anything about this game yet"
NEED_ENGINE = "the lab can't switch cheats off on this connection, so no run can count"
NEED_CHALLENGE = "set a challenge first"
NEED_START = "hand the game over first (Game tab: Take over from here)"

# Said when the lab's result came after the link had gone and the game's file had been closed.
KEPT_THOUGH_LOST = "The link to the emulator was lost; what the lab learned is kept for this game."
NOT_KEPT = "What the lab learned couldn't be kept: "


@dataclass
class _Keeping:
    """The notebook the running lab job's findings join as they are recorded, and the lab's
    own finding last taken for each subject."""

    notebook: Notebook
    taken: dict[str, Finding] = field(default_factory=dict)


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


VIDEOS = "videos"  # the folder in the app's data folder where show-mode videos are kept


class MainWindow(QMainWindow):
    """The app's main window. Shows what the lab does; never offers game controls."""

    # The last demonstration's starting point (T-751e): every attempt starts from it. It lasts
    # while the connection does; the window never asks for a power-on.
    start: StateHandle | None = None

    def __init__(
        self,
        adapter_factory: Callable[[], EmulatorAdapter] | None = None,
        store_folder: Path | None = None,
        demo_settings: DemoSettings | None = None,
        *,
        launcher: Launcher | None = None,
        listen_at_once: bool = False,
        layout_file: Path | None = None,
    ) -> None:
        """``store_folder``: where each game's notebook, cheats and runs are kept (None: not
        kept). ``demo_settings``: how long the lab's demonstration plays (None: its defaults).
        ``launcher``: how to find and start EmuHawk (None: no Start EmuHawk button).
        ``listen_at_once``: start waiting for the emulator as the window is made.
        ``layout_file``: where the window's size and the Game tab's arrangement are
        remembered between runs of the app (None: they aren't).
        """
        super().__init__()
        if store_folder is not None and not isinstance(store_folder, Path):
            raise InvalidValueError(f"expected a folder Path or None, got {store_folder!r}")
        if layout_file is not None and not isinstance(layout_file, Path):
            raise InvalidValueError(f"expected a file Path or None, got {layout_file!r}")
        self.store_folder = store_folder
        self.layout_file = layout_file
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
        self.game_view = GameView(
            adapter_factory,
            on_status=self._game_status,
            on_connection=self._connection,
            launcher=launcher,
        )
        self.map_view = MapView()
        self.cheats_view = CheatsView()
        self.challenge_builder = ChallengeBuilder(on_set=lambda _challenge: self.refresh_attempt())
        self.challenge_builder.set_button.clicked.connect(self.refresh_attempt)
        self.worker = LabWorker()  # attempts and replays: one at a time (A-019)
        self.worker.busy_changed.connect(self._lab_busy)
        self.attempt_view = AttemptView(worker=self.worker)
        self.runs_view = RunsView(worker=self.worker)
        self.lab_view = LabView(
            self.worker,
            screen=self.game_view.screen_label,
            on_result=self._lab_result,
            on_findings=self._lab_findings,
            kept=lambda: self.notebook,
            store=lambda: self.store,  # T-734: the network is kept beside the notebook
            settings=demo_settings,
            lay_out_sections=False,  # they are panels of the Game tab
        )
        self.lab_view.set_ready(None, NEED_CONNECTION)
        if store_folder is not None:  # show-mode videos are kept beside each game's notebook
            self.lab_view.set_videos_folder(store_folder / VIDEOS)
        self.notebook_view = NotebookView()
        self.engine: CheatEngine | None = None
        self.notebook: Notebook | None = None
        self.store: GameStore | None = None
        self._keeping: _Keeping | None = None  # where the lab job's findings go as they come
        self.cheats: tuple[Cheat, ...] = ()  # the cheats shown in the Cheats tab
        self._build_tabs()

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.cheats_banner)
        layout.addWidget(self.tabs)
        self.setCentralWidget(central)
        self._built = True
        self.refresh_attempt()
        if layout_file is not None:
            recall(layout_file, self, self.sections)
        if listen_at_once:
            self.game_view.connect_emulator()

    def _build_tabs(self) -> None:
        playing = QSplitter(Qt.Orientation.Vertical)
        playing.addWidget(self.attempt_view)
        playing.addWidget(self.runs_view)
        # The screen and the lab's own lines stay in the middle; everything else the lab shows
        # is a panel around them that can be resized, moved, pulled out and hidden (T-629b).
        middle = QWidget()
        middle.setObjectName("gameSeen")
        seen = QVBoxLayout(middle)
        seen.setContentsMargins(0, 0, 0, 0)
        seen.addWidget(self.game_view, stretch=1)
        seen.addWidget(self.lab_view)
        self.sections = Sections(middle, self.lab_view.sections())
        self.sections.setObjectName("gameTab")
        self.sections_menu = self.menuBar().addMenu(MENU)
        self.sections.fill(self.sections_menu)
        challenges = QSplitter(Qt.Orientation.Horizontal)
        challenges.setObjectName("challengesTab")
        challenges.addWidget(self.challenge_builder)
        challenges.addWidget(playing)
        views: dict[str, QWidget] = {
            "Game": self.sections,
            "Map": self.map_view,
            "Cheats": self.cheats_view,
            "Challenges": challenges,
            "Notebook": self.notebook_view,
        }
        for name, text in TABS:
            self.tabs.addTab(views.get(name) or _placeholder(text), name)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        if self.worker.busy:  # stop the lab first; it is using the connection
            self.worker.stop()
            self.worker.wait(CLOSE_WAIT_S)
            self.game_view.paused = False
            # What the lab said last hasn't been heard yet: hear it, so that the findings it
            # had just recorded are kept before the game's file is closed.
            QCoreApplication.sendPostedEvents(self.lab_view, QEvent.Type.MetaCall)
        self.lab_view.end_video()  # a video still being recorded is finished, so it can be read
        if self.game_view.adapter is not None or self.game_view.waiting is not None:
            self.game_view.disconnect_emulator()
        self._close_store()
        if self.layout_file is not None:
            remember(self.layout_file, self, self.sections)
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
        listed = tuple(cheats)
        self.cheats_view.show_cheats(listed, notebook)
        self.cheats = listed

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
            if not isinstance(challenge, Challenge):
                self.attempt_view.set_ready(None, NEED_CHALLENGE)
            elif self.start is None:
                self.attempt_view.set_ready(None, NEED_START)
            else:
                job = AttemptJob(
                    adapter, engine, notebook, challenge, store=self.store, start=self.start
                )
                self.attempt_view.set_ready(job)
            return
        self.runs_view.set_ready(None, reason)
        self.attempt_view.set_ready(None, reason)

    # --- the connected game ---------------------------------------------------------------

    def _connection(self, adapter: EmulatorAdapter | None) -> None:
        """A game connected (or gone): open what is kept for it, and its cheats engine."""
        self.start = None  # a starting point lasts while its connection does (T-751e)
        if adapter is None:
            self.lab_view.set_ready(None, NEED_CONNECTION)
            self.attach_engine(None)
            self._close_store()
            self.show_notebook(None)
            self.show_cheats(())
            return
        if self.store_folder is not None:
            self._open_store(adapter)
        writes = adapter.capabilities.supports(Capability.WRITE_MEMORY)
        self.attach_engine(CheatEngine(adapter) if writes else None)
        self.lab_view.set_ready(adapter)

    def _open_store(self, adapter: EmulatorAdapter) -> None:
        assert self.store_folder is not None
        try:
            store = GameStore(self.store_folder, adapter.game_id())
        except GoblinError as error:
            self.statusBar().showMessage(f"What the lab knows can't be kept: {error}")
            return
        try:
            loaded = Notebook.load(store)
            kept = loaded if len(loaded) else None  # nothing kept yet: nothing learned yet
            cheats = load_cheats(store)
        except GoblinError as error:
            self.statusBar().showMessage(f"What was kept for this game can't be read: {error}")
            kept, cheats = None, ()
        self.attach_store(store)
        self.show_notebook(kept)
        self.show_cheats(cheats, kept)

    def _close_store(self) -> None:
        store = self.store
        self.attach_store(None)
        if store is not None:
            store.close()

    def _lab_findings(self, findings: tuple[Finding, ...], game: GameId) -> None:
        """A batch of findings the lab has just recorded joins what the window knows of that
        game and is written to the game's file at once, in one transaction (T-712): however the
        lab's work ends, it is kept."""
        keeping = self._keeping
        if keeping is None or keeping.notebook.game != game:
            held = self.notebook
            keeping = _Keeping(held if held is not None and held.game == game else Notebook(game))
            self._keeping = keeping
        for finding in findings:
            keeping.notebook.record(finding)
            keeping.taken[finding.subject] = finding
        store = self.store
        if store is None:
            return  # nowhere to keep them
        try:  # a file that is another game's refuses them: the game was changed in the emulator
            keeping.notebook.save_findings(store, [f.subject for f in findings])
        except GoblinError as error:  # said once for the batch
            self.statusBar().showMessage(f"{NOT_KEPT}{error}")

    def _lab_result(self, result: Demonstration) -> None:
        """What the lab's demonstration learned joins what the window shows, and is kept.
        The starting point it saved is where the Challenges tab's attempts start (T-751e)."""
        if self.game_view.adapter is not None:  # the link gone: its starting point went too
            self.start = result.start
            self.refresh_attempt()
        learned = result.notebook
        if learned is None:
            return
        keeping = self._keeping
        notebook = self.notebook  # what the lab recorded has joined it already, as it came
        changed = False  # since the views were shown it, as the job ended (T-712)
        if notebook is None or notebook.game != learned.game:
            notebook, changed = learned, True
        else:
            taken = keeping.taken if keeping is not None else {}
            for finding in learned:  # its newer findings stand; the rest are kept
                if taken.get(finding.subject) != finding:  # the others joined as they came
                    notebook.record(finding)
                    changed = True
        cheats = {c.id: c for c in self.cheats}
        if result.cheat is not None:
            cheats[result.cheat.id] = result.cheat
        if changed:  # otherwise the views show it already: rebuilt once at a job's end, not twice
            self.show_notebook(notebook)
        self.show_cheats(cheats.values(), notebook)
        store = self.store
        if store is not None:
            self._keep(store, notebook, result, whole=True)
            self.runs_view.show_runs(store)
        elif self.store_folder is not None and self.game_view.adapter is None:
            # The worker is free before its result is heard, and by then the window had found
            # the link gone and closed the game's file: open it again for what was learned.
            try:
                with GameStore(self.store_folder, notebook.game) as again:
                    kept = self._keep(again, notebook, result, whole=False)
            except GoblinError as error:
                self.statusBar().showMessage(f"{NOT_KEPT}{error}")
                return
            if kept:
                self.statusBar().showMessage(KEPT_THOUGH_LOST)

    def _keep(
        self, store: GameStore, notebook: Notebook, result: Demonstration, *, whole: bool
    ) -> bool:
        """Write the notebook, the cheats and the result's counted runs. ``whole``: the window
        holds everything kept for the game, and the file is made to hold just that; otherwise
        (the window was emptied when the link went) nothing in the file is dropped."""
        try:
            if whole:
                notebook.save(store)
                save_cheats(store, self.cheats)
            else:
                for finding in notebook:
                    notebook.save_finding(store, finding.subject)
                cheats = {c.id: c for c in load_cheats(store)} | {c.id: c for c in self.cheats}
                save_cheats(store, cheats.values())
            for run in (result.run, result.cheated):
                if run is not None:
                    save_counted_run(store, run)
        except GoblinError as error:
            self.statusBar().showMessage(f"{NOT_KEPT}{error}")
            return False
        return True

    def _game_status(self, message: str) -> None:
        self.statusBar().showMessage(message)
        if self._built:
            self.refresh_attempt()  # connected or disconnected

    def _lab_busy(self, busy: bool) -> None:
        """While the lab plays, nothing else in the window touches the emulator."""
        if busy:
            self._keeping = None  # a new job's findings join the notebook the window holds now
            self.game_view.pause()
        else:
            self.game_view.resume()
            self.runs_view.show_runs(self.store)  # an attempt keeps its runs
            keeping = self._keeping
            if keeping is not None:
                # However the lab's work ended, with the link gone too (the tabs were emptied
                # just now, on finding that out): they show what it had learned by then.
                self.show_notebook(keeping.notebook)
        self.cheats_view.setEnabled(not busy)
        self.challenge_builder.setEnabled(not busy)

    def _engine_changed(self, engine: CheatEngine, on: bool) -> None:
        if engine is self.engine:  # an engine no longer attached changes nothing here
            self.set_cheats_active(on)

    def tab_names(self) -> tuple[str, ...]:
        return tuple(self.tabs.tabText(i) for i in range(self.tabs.count()))
