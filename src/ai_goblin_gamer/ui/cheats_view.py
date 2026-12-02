"""The Cheats tab: the cheats the lab made, each with an on/off switch (DESIGN.md §6).

Every switch goes through the cheat engine, the only way memory is written; this view never
writes. A failed cheat can't be switched on. The window's banner follows the engine.
"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.cheats import Cheat, CheatEngine, CheatKind, CheatStatus
from ai_goblin_gamer.core import GoblinError, InvalidValueError
from ai_goblin_gamer.ui.on_main import OnMain
from ai_goblin_gamer.ui.wording import Wording
from ai_goblin_gamer.understanding import Notebook

NO_CHEATS = "The lab hasn't made any cheats for this game yet."
NOT_CONNECTED = "Not connected: cheats can only be switched on a connected game."
CONNECTED = "Switching a cheat on writes to the game's memory every frame until it is off."
COLUMNS = ("Cheat", "Made from", "Used", "Test", "Switch")
SWITCH = 4
STATUS = {
    CheatStatus.UNTESTED: "Not tested yet",
    CheatStatus.WORKS: "Works",
    CheatStatus.FAILED: "Failed its test",
}
USED = {
    CheatKind.HOLD: "held every frame",
    CheatKind.LOCK: "locked every frame",
    CheatKind.SET_ONCE: "set once",
}


class CheatsView(QWidget):
    """Each cheat in plain words, its test result and its switch."""

    def __init__(self) -> None:
        super().__init__()
        self.cheats: tuple[Cheat, ...] = ()
        self.engine: CheatEngine | None = None
        self.wording: Wording | None = None
        self.switches: dict[str, QCheckBox | QPushButton] = {}

        self.message = QLabel(NO_CHEATS)
        self.message.setObjectName("placeholder")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status = QLabel(NOT_CONNECTED)
        self.status.setObjectName("cheatsStatus")
        self.status.setWordWrap(True)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("cheats")
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.currentCellChanged.connect(lambda *_: self._show_details())

        self.show_details = QCheckBox("Show details")
        self.show_details.setObjectName("showCheatDetails")
        self.show_details.toggled.connect(lambda *_: self._show_details())
        self.details = QPlainTextEdit()
        self.details.setObjectName("cheatDetails")
        self.details.setReadOnly(True)
        self.details.hide()

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.status)
        layout.addWidget(self.table)
        layout.addWidget(self.show_details)
        layout.addWidget(self.details)
        self._refresh()

    # --- what is shown ----------------------------------------------------------------------

    def show_cheats(self, cheats: Iterable[Cheat], notebook: Notebook | None = None) -> None:
        """Show these cheats; the notebook (if given) names the values in plain words."""
        listed = tuple(cheats)
        if not all(isinstance(c, Cheat) for c in listed):
            raise InvalidValueError("show_cheats takes Cheats")
        if len({c.id for c in listed}) != len(listed):
            raise InvalidValueError("each cheat is listed once")
        if notebook is not None and not isinstance(notebook, Notebook):
            raise InvalidValueError(f"expected a Notebook or None, got {notebook!r}")
        self.cheats = listed
        self.wording = Wording(notebook) if notebook is not None else None
        self._refresh()

    def attach_engine(self, engine: CheatEngine | None) -> None:
        """Switch cheats through this engine (None: not connected, nothing can be switched)."""
        if engine is not None and not isinstance(engine, CheatEngine):
            raise InvalidValueError(f"expected a CheatEngine or None, got {engine!r}")
        self.engine = engine
        if engine is not None:
            # The engine keeps its listeners; the switches always show the attached engine.
            # A run switches cheats off from the lab's thread: the switches change on this one.
            synced: OnMain[bool] = OnMain(lambda _on: self._sync())
            engine.add_listener(synced)
        self._refresh()

    def _plain(self, text: str) -> str:
        return self.wording.plain(text) if self.wording is not None else text

    def _refresh(self) -> None:
        for old in self.switches.values():  # gone now, not when Qt gets round to it
            old.setParent(None)
            old.deleteLater()
        self.table.setRowCount(0)
        self.switches = {}
        self.message.setVisible(not self.cheats)
        self.table.setVisible(bool(self.cheats))
        self.show_details.setVisible(bool(self.cheats))
        self.status.setText(NOT_CONNECTED if self.engine is None else CONNECTED)
        for row, cheat in enumerate(self.cheats):
            self.table.insertRow(row)
            made_from = self._plain(cheat.finding.removeprefix("role: "))
            texts = (
                self._plain(cheat.description),
                made_from,
                USED[cheat.kind],
                STATUS[cheat.status],
            )
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(row, column, item)
            switch = self._switch(cheat)
            self.switches[cheat.id] = switch
            self.table.setCellWidget(row, SWITCH, switch)
        self.table.resizeColumnsToContents()
        self._sync()
        self._show_details()

    def _switch(self, cheat: Cheat) -> QCheckBox | QPushButton:
        switch: QCheckBox | QPushButton
        if cheat.kind is CheatKind.SET_ONCE:
            switch = QPushButton("Set once")
            switch.clicked.connect(lambda: self._set_once(cheat))
        else:
            switch = QCheckBox("On")
            switch.toggled.connect(lambda on: self._toggle(cheat, on))
        if cheat.status is CheatStatus.FAILED:
            switch.setEnabled(False)
            switch.setToolTip("This cheat failed its test, so the lab doesn't use it.")
        elif self.engine is None:
            switch.setEnabled(False)
            switch.setToolTip(NOT_CONNECTED)
        return switch

    # --- switching ----------------------------------------------------------------------------

    def _toggle(self, cheat: Cheat, on: bool) -> None:
        engine = self.engine
        if engine is None:  # pragma: no cover - the switch is disabled without an engine
            return
        try:
            if on:
                engine.switch_on(cheat)
            else:
                engine.switch_off(cheat.id)
        except GoblinError as error:
            self.status.setText(f"Couldn't switch {cheat.id}: {error}")
        self._sync()

    def _set_once(self, cheat: Cheat) -> None:
        engine = self.engine
        if engine is None:  # pragma: no cover - the button is disabled without an engine
            return
        try:
            engine.switch_on(cheat)  # written once; nothing stays on
            self.status.setText(f"{self._plain(cheat.description)}: set once.")
        except GoblinError as error:
            self.status.setText(f"Couldn't set {cheat.id}: {error}")

    def _sync(self) -> None:
        """Every switch shows what the engine has on."""
        on = {c.id for c in self.engine.active} if self.engine is not None else set()
        for cheat_id, switch in self.switches.items():
            if isinstance(switch, QCheckBox):
                switch.blockSignals(True)
                switch.setChecked(cheat_id in on)
                switch.blockSignals(False)

    def sync(self) -> None:
        """Bring the switches up to date with the engine (after the lab switched cheats)."""
        self._sync()

    # --- details ------------------------------------------------------------------------------

    def selected(self) -> Cheat | None:
        row = self.table.currentRow()
        return self.cheats[row] if 0 <= row < len(self.cheats) else None

    def _show_details(self) -> None:
        cheat = self.selected()
        visible = self.show_details.isChecked() and cheat is not None
        self.details.setVisible(visible)
        if cheat is None:
            self.details.clear()
            return
        lines = [
            f"id: {cheat.id}",
            f"kind: {cheat.kind.value}",
            f"writes: {cheat.data.hex(' ')} at {cheat.region} 0x{cheat.address:04X}",
            f"made from: {cheat.finding}",
            f"description: {cheat.description}",
            f"status: {cheat.status.value}",
        ]
        for number, evidence in enumerate(cheat.test_evidence, start=1):
            verdict = "for" if evidence.supports else "against"
            lines.append(f"test {number} ({verdict}, {evidence.trials} trials): {evidence.summary}")
        self.details.setPlainText("\n".join(lines))

    # --- for tests ----------------------------------------------------------------------------

    def rows(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            tuple(
                (item.text() if (item := self.table.item(r, c)) is not None else "")
                for c in range(SWITCH)
            )
            for r in range(self.table.rowCount())
        )
