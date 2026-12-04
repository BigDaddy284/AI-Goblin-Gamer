"""The game's memory on screen (DESIGN.md §6.1): one page in hex, the named values coloured.

Sixteen bytes to a row with each row's address; the values the lab has named are coloured and
listed in a legend by plain name and place; the bytes that changed since the last look are bold.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QShowEvent,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.memory_grid import ROW_BYTES, Grid

NAMED_COLOURS = ("#e53935", "#1e88e5", "#43a047", "#fb8c00", "#8e24aa", "#00897b")
NAMED_TEXT = QColor("#ffffff")
CHANGED_BACK = QColor("#fff59d")
UNREAD = "--"
WIDEST = "WW"  # wider than any two hex digits in any font: the room a cell is given
# What can change the room a number needs: the view is measured again when one of these arrives.
REMEASURE_ON = (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.PaletteChange)
TITLE = "The game's memory"
NOTHING_YET = "No memory looked at yet."
CANT_READ_PAGE = "This page of memory couldn't be read just now."
NO_MEMORY = "This emulator can't read memory, so there is no memory to show."


def named_colour(index: int) -> QColor:
    """The colour of the ``index``-th named value on the page."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise InvalidValueError(f"index must be a whole number >= 0, got {index!r}")
    return QColor(NAMED_COLOURS[index % len(NAMED_COLOURS)])


class MemoryGridView(QWidget):
    """One page of the game's memory, kept up to date with ``show_grid``."""

    _made = False  # True once built: a change of font, style or palette is measured from then

    def __init__(self) -> None:
        super().__init__()
        self.grid: Grid | None = None
        # What each cell shows now (text, colour, changed): only cells that differ are touched,
        # so a page of memory twenty times a second costs the window little.
        self._shown: dict[int, tuple[str, str | None, bool]] = {}
        self._labels: tuple[str, ...] = ()
        self.title = QLabel(TITLE)
        self.title.setObjectName("memoryTitle")
        self.note = QLabel(NOTHING_YET)
        self.note.setObjectName("memoryNote")
        self.note.setWordWrap(True)
        self.table = QTableWidget(0, ROW_BYTES)
        self.table.setObjectName("memoryGrid")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        # A number is never replaced by "…", whatever the width (T-701).
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.table.setHorizontalHeaderLabels([f"{c:X}" for c in range(ROW_BYTES)])
        fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.table.setFont(fixed)
        # Fixed sizes: resizing to contents on every look costs far too much. The width of the
        # columns and of the row labels is worked out when a page's cells are made, when the
        # view is shown, and when its font, style or palette changes (``_fit``), not per look.
        metrics = QFontMetrics(fixed)
        across = self.table.horizontalHeader()
        across.setMinimumSectionSize(1)
        across.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        down = self.table.verticalHeader()
        down.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        down.setDefaultSectionSize(metrics.height() + 4)
        # One cell holding the widest number, measured by the table's own delegate.
        self._probe = QStandardItemModel(1, 1)
        probe = QStandardItem(WIDEST)
        probe.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self._probe.setItem(0, 0, probe)
        self.legend = QListWidget()
        self.legend.setObjectName("memoryLegend")
        self.legend.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.legend.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.note)
        self.stack.addWidget(self.table)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.stack, stretch=3)
        layout.addWidget(self.legend, stretch=1)
        self._made = True

    # --- the room a number needs ---------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._fit()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event.type() in REMEASURE_ON and self._made:
            self._fit()

    def _fit(self) -> None:
        """Make every column as wide as the table's own delegate says a cell needs for the
        widest number in bold (a byte that just changed), and as its header label needs; then
        the row labels (``_fit_labels``). The room a style takes inside a
        cell differs from one Windows to the next, and so can the font, the style and the
        palette while the window is open: the width is worked out again whenever they change."""
        across = self.table.horizontalHeader()
        grid_line = 1 if self.table.showGrid() else 0  # the cell is the column less its line
        wide = self._cell_width() + grid_line
        for column in range(self.table.columnCount()):
            wide = max(wide, across.sectionSizeFromContents(column).width())
        across.setDefaultSectionSize(wide)
        self._fit_labels()

    def _fit_labels(self) -> None:
        """Make the row labels as wide as the widest of them needs, by the header's own size
        hint for each label."""
        rows = self.table.rowCount()
        if rows:
            down = self.table.verticalHeader()
            down.setFixedWidth(max(down.sectionSizeFromContents(r).width() for r in range(rows)))

    def _cell_width(self) -> int:
        """The width the table's delegate says a cell needs for the widest number in bold."""
        option = QStyleOptionViewItem()
        self.table.initViewItemOption(option)
        bold = QFont(self.table.font())
        bold.setBold(True)
        option.font = bold
        option.fontMetrics = QFontMetrics(bold)
        probe = self._probe.item(0, 0)
        probe.setFont(bold)
        return self.table.itemDelegate().sizeHint(option, probe.index()).width()

    # --- what to show -------------------------------------------------------------------------

    def clear(self) -> None:
        """Nothing looked at yet."""
        self._say(NOTHING_YET)

    def show_unreadable(self) -> None:
        """The emulator can't read memory."""
        self._say(NO_MEMORY)

    def _say(self, text: str) -> None:
        self.grid = None
        self.note.setText(text)
        self.stack.setCurrentWidget(self.note)
        self.legend.clear()
        self.table.setRowCount(0)  # every cell goes, so each is made and shown afresh
        self._labels = ()

    def show_grid(self, grid: Grid) -> None:
        """Show one look at the page."""
        if not isinstance(grid, Grid):
            raise InvalidValueError(f"expected a Grid, got {grid!r}")
        self.grid = grid
        page = grid.page
        self.title.setText(f"{TITLE}: {page.region} 0x{page.start:04X}-0x{page.end - 1:04X}")
        rows = (page.size + ROW_BYTES - 1) // ROW_BYTES
        made = self.table.rowCount() != rows
        if made:
            self.table.setRowCount(rows)
        labels = tuple(f"0x{page.start + r * ROW_BYTES:04X}" for r in range(rows))
        if labels != self._labels:
            self.table.setVerticalHeaderLabels(list(labels))
            self._labels = labels
            if not made:  # another page of as many rows: only its labels are measured again
                self._fit_labels()
        if made:
            self._fit()
        colour_at = self._colours(grid)
        bold = QFont(self.table.font())
        bold.setBold(True)
        for offset in range(rows * ROW_BYTES):
            self._cell(grid, offset, colour_at.get(offset), bold)
        self.stack.setCurrentWidget(self.table)
        self._legend(grid)

    def _colours(self, grid: Grid) -> dict[int, QColor]:
        colour_at: dict[int, QColor] = {}
        for index, named in enumerate(grid.named):
            for offset in range(named.offset, named.offset + named.size):
                colour_at.setdefault(offset, named_colour(index))
        return colour_at

    def _cell(self, grid: Grid, offset: int, colour: QColor | None, bold: QFont) -> None:
        if offset >= grid.page.size:
            text = ""
        elif grid.data is None:
            text = UNREAD
        else:
            text = f"{grid.data[offset]:02X}"
        changed = offset in grid.changed
        state = (text, None if colour is None else colour.name(), changed)
        row, column = divmod(offset, ROW_BYTES)
        item = self.table.item(row, column)
        if item is not None and self._shown.get(offset) == state:
            return
        self._shown[offset] = state
        if item is None:
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, column, item)
        item.setText(text)
        item.setFont(bold if changed else self.table.font())
        if colour is not None:
            item.setBackground(QBrush(colour))
            item.setForeground(QBrush(NAMED_TEXT))
        else:
            item.setBackground(QBrush(CHANGED_BACK) if changed else QBrush())
            item.setForeground(QBrush())

    def _legend(self, grid: Grid) -> None:
        wanted = ([CANT_READ_PAGE] if grid.data is None else []) + [
            f"{n.name}: {n.place}" for n in grid.named
        ]
        if list(self.legend_texts()) == wanted:
            return
        self.legend.clear()
        if grid.data is None:
            self.legend.addItem(CANT_READ_PAGE)
        for index, named in enumerate(grid.named):
            item = QListWidgetItem(f"{named.name}: {named.place}")
            item.setBackground(QBrush(named_colour(index)))
            item.setForeground(QBrush(NAMED_TEXT))
            self.legend.addItem(item)

    # --- reading back (tests and recordings) --------------------------------------------------

    def cell_text(self, offset: int) -> str:
        item = self.table.item(*divmod(offset, ROW_BYTES))
        return "" if item is None else item.text()

    def cell_colour(self, offset: int) -> QColor | None:
        """The named value's colour at ``offset``; None for a byte no value names."""
        item = self.table.item(*divmod(offset, ROW_BYTES))
        if item is None or item.background().style() == Qt.BrushStyle.NoBrush:
            return None
        colour = item.background().color()
        return None if colour == CHANGED_BACK else colour

    def is_marked_changed(self, offset: int) -> bool:
        item = self.table.item(*divmod(offset, ROW_BYTES))
        return item is not None and item.font().bold()

    def row_labels(self) -> tuple[str, ...]:
        out = []
        for r in range(self.table.rowCount()):
            header = self.table.verticalHeaderItem(r)
            out.append("" if header is None else header.text())
        return tuple(out)

    def legend_texts(self) -> tuple[str, ...]:
        return tuple(
            item.text() for i in range(self.legend.count()) if (item := self.legend.item(i))
        )

    @property
    def showing_grid(self) -> bool:
        return self.stack.currentWidget() is self.table
