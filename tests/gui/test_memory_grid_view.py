"""The game's memory on screen (T-611): a page in hex, the named values coloured and listed."""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator, Sequence

import pytest
from hand_over import bring_to_play
from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QPalette,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QApplication,
    QProxyStyle,
    QStyle,
    QStyleFactory,
    QStyleOption,
    QStyleOptionViewItem,
    QTableWidget,
    QWidget,
)
from qt_wait import wait_until

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.observation.recording import FrameRecord
from ai_goblin_gamer.player import Option, Plan, think_ahead
from ai_goblin_gamer.player.thinking import imagining
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.lab_worker import LabJob, LabWorker, Say, Watch
from ai_goblin_gamer.ui.main_window import MainWindow
from ai_goblin_gamer.ui.memory_grid import ROW_BYTES, Grid, GridPage, MemoryWatch, Named
from ai_goblin_gamer.ui.memory_grid_view import (
    CANT_READ_PAGE,
    CHANGED_BACK,
    NO_MEMORY,
    NOTHING_YET,
    UNREAD,
    MemoryGridView,
    named_colour,
)
from ai_goblin_gamer.ui.vision import Vision
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

PAGE = GridPage("RAM", 0x0100, 256)
DATA = bytes(range(256))
NAMED = (Named("health", "RAM 0x0193", 0x93, 1), Named("score", "RAM 0x01A0-0x01A1", 0xA0, 2))


def test_a_page_in_hex_sixteen_to_a_row(qapp: QApplication) -> None:
    view = MemoryGridView()
    assert not view.showing_grid
    assert view.note.text() == NOTHING_YET
    view.show_grid(Grid(PAGE, DATA))
    assert view.showing_grid
    assert view.table.columnCount() == 16
    assert view.row_labels() == tuple(f"0x{0x0100 + 16 * r:04X}" for r in range(16))
    assert [view.cell_text(o) for o in (0, 0x0F, 0x10, 0xFF)] == ["00", "0F", "10", "FF"]
    assert view.title.text().endswith("RAM 0x0100-0x01FF")
    assert view.legend_texts() == ()
    assert all(view.cell_colour(o) is None for o in range(256))


def test_named_values_are_coloured_and_listed(qapp: QApplication) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA, NAMED))
    assert view.legend_texts() == ("health: RAM 0x0193", "score: RAM 0x01A0-0x01A1")
    assert view.cell_colour(0x93) == named_colour(0)
    assert view.cell_colour(0xA0) == view.cell_colour(0xA1) == named_colour(1)  # every byte
    assert named_colour(0) != named_colour(1)
    named = {0x93, 0xA0, 0xA1}
    assert all(view.cell_colour(o) is None for o in range(256) if o not in named)
    legend = view.legend.item(1)
    assert legend is not None
    assert legend.background().color() == named_colour(1)
    view.show_grid(Grid(PAGE, DATA))  # named no longer: the colours go
    assert view.cell_colour(0x93) is None
    assert view.legend_texts() == ()


def test_changed_bytes_are_marked(qapp: QApplication) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA, NAMED, frozenset({0x05, 0x93})))
    assert view.is_marked_changed(0x05)
    assert view.is_marked_changed(0x93)  # a named byte that changed keeps its colour
    assert view.cell_colour(0x93) == named_colour(0)
    assert not view.is_marked_changed(0x06)
    marked, plain = view.table.item(0, 5), view.table.item(0, 6)
    assert marked is not None
    assert plain is not None
    assert marked.background().color() == CHANGED_BACK
    assert plain.background().style() == Qt.BrushStyle.NoBrush
    view.show_grid(Grid(PAGE, DATA, NAMED))
    assert not view.is_marked_changed(0x05)
    assert marked.background().style() == Qt.BrushStyle.NoBrush  # no longer changed


def test_a_short_page_and_a_page_that_cant_be_read(qapp: QApplication) -> None:
    view = MemoryGridView()
    short = GridPage("Cart", 0, 20)
    view.show_grid(Grid(short, bytes(20)))
    assert view.row_labels() == ("0x0000", "0x0010")
    assert view.cell_text(19) == "00"
    assert view.cell_text(20) == ""  # past the region's end
    view.show_grid(Grid(PAGE, None, NAMED))
    assert view.cell_text(0) == UNREAD
    assert view.legend_texts()[0] == CANT_READ_PAGE
    assert view.legend_texts()[1:] == ("health: RAM 0x0193", "score: RAM 0x01A0-0x01A1")


def test_no_memory_and_nothing_yet(qapp: QApplication) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA, NAMED))
    view.show_unreadable()
    assert not view.showing_grid
    assert view.note.text() == NO_MEMORY
    assert view.legend_texts() == ()
    assert view.grid is None
    view.clear()
    assert view.note.text() == NOTHING_YET


def test_the_lab_view_shows_the_grid_it_is_sent(qapp: QApplication) -> None:
    view = LabView()
    grid = Grid(PAGE, DATA, NAMED)
    view._on_vision(Vision((), None, grid))
    assert view.memory.grid == grid
    view._on_vision(Vision((), None, None))  # nothing new: the last grid stays
    assert view.memory.grid == grid
    blind = PracticeAdapter(6, frozenset(Capability) - {Capability.READ_MEMORY})
    blind.connect()
    view.set_ready(blind)
    assert view.start()
    assert view.memory.note.text() == NO_MEMORY
    view.stop()
    wait_until(qapp, lambda: not view.busy)
    game = PracticeAdapter(6)
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert view.memory.grid is None  # a new start: nothing looked at yet
    assert view.memory.note.text() == NOTHING_YET
    view.stop()
    wait_until(qapp, lambda: not view.busy)


def test_a_look_costs_the_window_little(qapp: QApplication) -> None:
    """Twenty looks a second while the lab plays: each must leave the window time to spare."""
    view = MemoryGridView()
    view.resize(500, 500)
    view.show()
    looks = 100
    began = time.perf_counter()
    for n in range(looks):
        data = bytes((b + n) % 256 if b % 5 == 0 else b for b in range(256))
        view.show_grid(Grid(PAGE, data, NAMED, frozenset(range(0, 256, 5))))
        qapp.processEvents()
    each = (time.perf_counter() - began) / looks
    assert each < 0.015
    assert view.cell_text(5) == f"{(5 + looks - 1) % 256:02X}"


def test_only_what_changed_is_redrawn(qapp: QApplication) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA, NAMED))
    cells: list[int] = []
    view.table.model().dataChanged.connect(lambda *_: cells.append(1))
    first = view.legend.item(0)
    view.show_grid(Grid(PAGE, DATA, NAMED))  # the same look again
    assert cells == []
    assert view.legend.item(0) is first  # the legend is left as it is
    view.show_grid(Grid(PAGE, bytes([0xEE]) + DATA[1:], NAMED))
    assert cells  # one byte changed: its cell is redrawn
    assert view.cell_text(0) == "EE"
    assert view.legend.item(0) is first


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError):
        MemoryGridView().show_grid("a grid")  # type: ignore[arg-type]
    for index in (-1, 1.5, True):
        with pytest.raises(InvalidValueError):
            named_colour(index)  # type: ignore[arg-type]


# --- T-629a: every cell is wide enough for its number -----------------------------------------


def narrow_columns(view: MemoryGridView) -> list[int]:
    """The columns narrower than the view itself says their cells need (shown as "…")."""
    table = view.table
    return [c for c in range(16) if table.columnWidth(c) < table.sizeHintForColumn(c)]


class RoomyStyle(QProxyStyle):
    """A style that puts ``more`` pixels of margin on each side of a cell's text, as some
    Windows styles do."""

    def __init__(self, more: int) -> None:
        super().__init__()
        self.more = more

    def pixelMetric(  # noqa: N802 - Qt override
        self,
        metric: QStyle.PixelMetric,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
    ) -> int:
        plain = super().pixelMetric(metric, option, widget)
        if metric == QStyle.PixelMetric.PM_FocusFrameHMargin:
            return plain + self.more
        return plain


def test_no_cell_is_too_narrow_for_its_number_plain_or_bold(qapp: QApplication) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, bytes([0xFF]) * 256))
    assert narrow_columns(view) == []
    view.show_grid(Grid(PAGE, DATA, (), frozenset(range(256))))  # every byte just changed
    assert all(view.is_marked_changed(o) for o in range(256))
    assert narrow_columns(view) == []
    assert len({view.table.columnWidth(c) for c in range(16)}) == 1  # all the same width


def test_a_font_that_isnt_fixed_width_still_fits_bytes_that_just_changed(
    qapp: QApplication,
) -> None:
    view = MemoryGridView()
    view.table.setFont(qapp.font())  # the window's own font, where letters differ in width
    view.show_grid(Grid(PAGE, bytes([0x11]) * 256))  # the cells are made plain
    view.show_grid(Grid(PAGE, DATA, (), frozenset(range(256))))  # then every one is bold
    assert all(view.is_marked_changed(o) for o in range(256))
    assert narrow_columns(view) == []


def test_a_style_that_needs_more_room_in_a_cell_gets_wider_columns(qapp: QApplication) -> None:
    """The user's screenshot of 0.1.0rc5: every cell read "…" on their Windows."""
    plain = MemoryGridView()
    plain.show_grid(Grid(PAGE, DATA))
    roomy = MemoryGridView()
    style = RoomyStyle(12)
    roomy.table.setStyle(style)
    roomy.show_grid(Grid(PAGE, DATA, (), frozenset(range(256))))
    assert narrow_columns(roomy) == []
    # 12 more pixels on each side of the text: the columns are wider by as much.
    assert roomy.table.columnWidth(0) >= plain.table.columnWidth(0) + 24
    roomy.table.setStyle(qapp.style())  # the test's style goes before the view does


def test_a_page_that_couldnt_be_read_at_first_still_leaves_room_for_numbers(
    qapp: QApplication,
) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, None))  # the cells are made showing no numbers
    assert view.cell_text(0) == UNREAD
    view.show_grid(Grid(PAGE, DATA, (), frozenset(range(256))))
    assert view.cell_text(0xFF) == "FF"
    assert narrow_columns(view) == []


def test_the_width_is_worked_out_when_the_cells_are_made_not_on_every_look(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA))
    asked: list[int] = []
    fit = view._fit

    def counted() -> None:
        asked.append(1)
        fit()

    monkeypatch.setattr(view, "_fit", counted)
    for value in range(10):
        view.show_grid(Grid(PAGE, bytes([value]) * 256, (), frozenset(range(256))))
    view.show_grid(Grid(PAGE, DATA))
    assert asked == []  # a look costs what it did
    view.clear()
    view.show_grid(Grid(PAGE, DATA))  # the cells are made anew: measured once more
    assert len(asked) == 1
    assert view.cell_text(0) == "00"  # and the cell used for measuring shows its own number
    assert not view.is_marked_changed(0)


# --- T-701: the numbers show on the user's PC, in the real window, at any size ----------------

WRAM = GridPage("WRAM", 0x0000, 256)  # the page of the user's screenshot of 0.1.0rc7


def dark_palette() -> QPalette:
    """A dark palette like the user's Windows: light text on dark cells."""
    palette = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, "#202020"),
        (QPalette.ColorRole.WindowText, "#ffffff"),
        (QPalette.ColorRole.Base, "#1c1c1c"),
        (QPalette.ColorRole.AlternateBase, "#2b2b2b"),
        (QPalette.ColorRole.Text, "#ffffff"),
        (QPalette.ColorRole.Button, "#2d2d2d"),
        (QPalette.ColorRole.ButtonText, "#ffffff"),
        (QPalette.ColorRole.Highlight, "#0078d4"),
    ):
        palette.setColor(role, QColor(colour))
    return palette


def use_style(qapp: QApplication, style: str | QStyle) -> None:
    """Choose the application's style. Windows and views left by earlier tests are collected
    first: Qt goes through every widget when the style changes, and Python code it calls on the
    way must not delete widgets from under it."""
    gc.collect()
    qapp.setStyle(style)


@pytest.fixture
def looks(qapp: QApplication) -> Iterator[QApplication]:
    """The application's style, palette and font are put back as they were after the test."""
    style, palette, font = qapp.style().name(), QPalette(qapp.palette()), QFont(qapp.font())
    gc.collect()  # as for a style: a new palette or font goes through every widget too
    yield qapp
    gc.collect()
    qapp.setFont(font)
    qapp.setPalette(palette)
    use_style(qapp, style)
    settle(qapp)


def settle(qapp: QApplication) -> None:
    for _ in range(3):
        qapp.processEvents()


def needs(table: QTableWidget, row: int, column: int) -> int:
    """The width the table's own delegate says the cell needs for its text in bold."""
    item = table.item(row, column)
    assert item is not None
    option = QStyleOptionViewItem()
    table.initViewItemOption(option)
    bold = QFont(item.font())
    bold.setBold(True)
    option.font = bold
    option.fontMetrics = QFontMetrics(bold)
    return table.itemDelegate().sizeHint(option, table.model().index(row, column)).width()


def squeezed(view: MemoryGridView) -> list[tuple[int, int, int]]:
    """Every cell narrower than its number needs in bold: (offset, width, needed)."""
    table = view.table
    out = []
    for offset in range(256):
        row, column = divmod(offset, ROW_BYTES)
        have = table.visualRect(table.model().index(row, column)).width()
        need = needs(table, row, column)
        if have < need:
            out.append((offset, have, need))
    return out


def cut_labels(view: MemoryGridView) -> list[tuple[str, int, int]]:
    """Every row label wider than the row header shows: (label, width, needed)."""
    down = view.table.verticalHeader()
    out = []
    for row, label in enumerate(view.row_labels()):
        need = down.sectionSizeFromContents(row).width()
        if down.width() < need:
            out.append((label, down.width(), need))
    return out


def open_window(qapp: QApplication) -> MainWindow:
    """The real main window, shown, with a page of 256 bytes that all just changed (bold)."""
    window = MainWindow()
    window.show()
    settle(qapp)
    window.lab_view._on_vision(Vision((), None, Grid(WRAM, DATA, (), frozenset(range(256)))))
    settle(qapp)
    assert window.lab_view.memory.showing_grid
    return window


def test_every_cell_fits_its_number_in_the_window_under_every_style_dark(
    looks: QApplication,
) -> None:
    """T1 (AC 1): each style Qt offers here, a dark palette, the real window."""
    failed: dict[str, object] = {}
    styles = QStyleFactory.keys()
    assert styles
    for key in styles:
        use_style(looks, key)
        looks.setPalette(dark_palette())
        window = open_window(looks)
        view = window.lab_view.memory
        if short := squeezed(view):
            failed[key] = short[:3]
        if cut := cut_labels(view):
            failed[f"{key} rows"] = cut[:3]
        window.close()
    assert failed == {}


def test_the_numbers_are_never_replaced_by_dots(qapp: QApplication) -> None:
    """T2 (AC 1)."""
    assert MemoryGridView().table.textElideMode() == Qt.TextElideMode.ElideNone


class RoomierStyle(RoomyStyle):
    """Like ``RoomyStyle``, with more room around a header's label as well."""

    def pixelMetric(  # noqa: N802 - Qt override
        self,
        metric: QStyle.PixelMetric,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
    ) -> int:
        plain = super().pixelMetric(metric, option, widget)
        if metric == QStyle.PixelMetric.PM_HeaderMargin:
            return plain + self.more
        return plain


def count_fits(view: MemoryGridView, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Each time the view works out its widths, one more entry."""
    fits: list[int] = []
    fit = view._fit

    def counted() -> None:
        fits.append(1)
        fit()

    monkeypatch.setattr(view, "_fit", counted)
    return fits


def test_a_larger_application_font_keeps_every_number_whole(
    looks: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3 (AC 2): the application's font made 14 pt while the window is open."""
    looks.setPalette(dark_palette())
    window = open_window(looks)
    view = window.lab_view.memory
    fits = count_fits(view, monkeypatch)
    shown = view.grid
    bigger = QFont(looks.font())
    bigger.setPointSize(14)
    gc.collect()
    looks.setFont(bigger)
    settle(looks)
    assert view.grid is shown  # no new look at the page
    assert fits  # the widths were worked out again
    assert squeezed(view) == []
    assert cut_labels(view) == []
    window.close()


def test_a_new_style_while_the_window_is_open_moves_the_columns(
    looks: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4 (AC 2): every style Qt offers here, and one that needs more room, chosen while the
    window is open; the columns and the row labels follow without a new look."""
    looks.setPalette(dark_palette())
    window = open_window(looks)
    view = window.lab_view.memory
    fits = count_fits(view, monkeypatch)
    failed: dict[str, object] = {}
    for key in [*QStyleFactory.keys(), "roomy"]:
        before = view.table.columnWidth(0)
        labels_before = view.table.verticalHeader().width()
        use_style(looks, RoomierStyle(12) if key == "roomy" else key)
        settle(looks)
        if short := squeezed(view):
            failed[key] = short[:3]
        if cut := cut_labels(view):
            failed[f"{key} rows"] = cut[:3]
        if key == "roomy":
            # 12 more pixels on each side of a number and of a label: the room follows.
            assert view.table.columnWidth(0) >= before + 24
            assert view.table.verticalHeader().width() >= labels_before + 24
    assert failed == {}
    assert len(fits) >= len(QStyleFactory.keys()) + 1
    window.close()


def test_floating_narrow_or_hidden_and_shown_the_numbers_stay_whole(
    looks: QApplication,
) -> None:
    """T5 (AC 3)."""
    looks.setPalette(dark_palette())
    window = open_window(looks)
    view = window.lab_view.memory
    panel = window.sections.panels["memory"]
    width = view.table.columnWidth(0)
    # Out in a window of its own.
    panel.setFloating(True)
    settle(looks)
    assert panel.isFloating()
    assert squeezed(view) == []
    panel.setFloating(False)
    settle(looks)
    # Docked in a narrow column: the table scrolls sideways, the cells keep their width.
    window.resize(600, window.height())
    settle(looks)
    assert window.width() <= max(600, window.minimumSizeHint().width())  # as narrow as it goes
    table = view.table
    assert table.viewport().width() < ROW_BYTES * width  # too narrow for the whole row
    assert table.horizontalScrollBar().maximum() > 0  # so it scrolls
    assert {table.columnWidth(c) for c in range(ROW_BYTES)} == {width}
    assert squeezed(view) == []
    # Hidden and shown again; while hidden the table's font was made larger, which nothing
    # but the showing tells the view.
    window.sections.show_section("memory", False)
    settle(looks)
    assert not view.isVisible()
    larger = QFont(table.font())
    larger.setPointSize(larger.pointSize() + 8)
    table.setFont(larger)
    window.sections.show_section("memory", True)
    settle(looks)
    assert view.isVisible()
    assert table.columnWidth(0) > width
    assert squeezed(view) == []
    window.close()


def test_a_change_made_before_the_panel_is_first_shown_is_measured_when_it_is(
    qapp: QApplication,
) -> None:
    """Moment (b): the table's own style changes while the view has never been shown (the view
    isn't told); showing the view works the widths out again."""
    view = MemoryGridView()
    view.show_grid(Grid(PAGE, DATA, (), frozenset(range(256))))
    before = view.table.columnWidth(0)
    style = RoomyStyle(12)
    view.table.setStyle(style)
    try:
        view.resize(600, 500)
        view.show()
        settle(qapp)
        assert view.table.columnWidth(0) >= before + 24
        assert squeezed(view) == []
    finally:
        view.close()
        view.table.setStyle(qapp.style())  # the test's style goes before the view does


def test_every_row_label_shows_whole(looks: QApplication) -> None:
    """T6 (AC 4): under each style, dark, in the real window, "0x00F0" and every other label."""
    failed: dict[str, object] = {}
    styles = QStyleFactory.keys()
    assert styles
    for key in styles:
        use_style(looks, key)
        looks.setPalette(dark_palette())
        window = open_window(looks)
        view = window.lab_view.memory
        assert view.row_labels()[-1] == "0x00F0"
        if cut := cut_labels(view):
            failed[key] = cut
        window.close()
    assert failed == {}


def test_two_looks_at_the_same_rows_measure_once(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T7 (AC 5)."""
    view = MemoryGridView()
    fits = count_fits(view, monkeypatch)
    view.show_grid(Grid(WRAM, DATA))
    view.show_grid(Grid(WRAM, bytes(reversed(DATA)), (), frozenset(range(256))))
    assert len(fits) == 1
    # Another page of as many rows: its row labels are measured, the columns are not.
    view.show_grid(Grid(GridPage("WRAM", 0x7F00, 256), DATA))
    assert len(fits) == 1
    assert view.row_labels()[-1] == "0x7FF0"
    assert cut_labels(view) == []


def test_a_page_that_couldnt_be_read_still_says_so_in_the_window(looks: QApplication) -> None:
    """T8 (AC 6)."""
    looks.setPalette(dark_palette())
    window = open_window(looks)
    view = window.lab_view.memory
    window.lab_view._on_vision(Vision((), None, Grid(WRAM, None)))
    settle(looks)
    assert [view.cell_text(o) for o in range(256)] == [UNREAD] * 256
    assert view.legend_texts() == (CANT_READ_PAGE,)
    assert squeezed(view) == []
    window.close()


def test_the_columns_leave_room_for_the_widest_number_in_bold(qapp: QApplication) -> None:
    """Step 4's rule: a cell is at least as wide as the delegate says "WW" needs in bold. The
    font is a large one in which bold letters are wider than plain ones, the window's own if it
    is such a font, else the first such font this machine has (on CI's Windows the window's own
    font draws bold and plain alike); with one, measuring in plain would leave cells too narrow.
    """
    view = MemoryGridView()
    table = view.table
    model = QStandardItemModel(1, 1)
    widest = QStandardItem("WW")
    widest.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    model.setItem(0, 0, widest)

    def hint(bold: bool) -> int:
        font = QFont(table.font())
        font.setBold(bold)
        widest.setFont(font)
        option = QStyleOptionViewItem()
        table.initViewItemOption(option)
        return table.itemDelegate().sizeHint(option, widest.index()).width()

    def large(family: str) -> QFont:
        font = QFont(family)
        font.setPointSize(24)  # large, so the difference is whole pixels in any such font
        return font

    for family in [qapp.font().family(), *QFontDatabase.families()]:
        table.setFont(large(family))
        if hint(True) > hint(False):  # this font tells bold from plain
            break
    else:
        table.setFont(large(qapp.font().family()))
    view.show_grid(Grid(PAGE, DATA))  # the cells are made, and measured, in that font
    assert table.visualRect(table.model().index(0, 0)).width() >= hint(True)


# --- T-718: while nothing is named, the page where memory changes, in the window ------------


class Changing(EmulatorAdapter):
    """A scripted emulator defined here, nothing in it any real game's: "Still" is every byte
    FF and never changes; in "Busy" the bytes at 0x0300-0x030F go up by one every frame. It
    has save states (of both regions and the frame) and power-on, so the lab can work on it."""

    def __init__(self) -> None:
        super().__init__()
        self.regions = (MemoryRegion("Still", 0x0800), MemoryRegion("Busy", 0x0800))
        self.memory = {"Still": bytearray([0xFF]) * 0x0800, "Busy": bytearray(0x0800)}
        self.frame = 0
        self.states: dict[str, tuple[bytes, bytes, int]] = {}

    def _do_connect(self) -> Capabilities:
        return Capabilities(frozenset(Capability), self.regions, (Button("A"), Button("B")))

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GameId("TEST", "crc32", "00000718")

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_advance_frames(self, count: int) -> None:
        busy = self.memory["Busy"]
        for _ in range(count):
            self.frame += 1
            for a in range(0x0300, 0x0310):
                busy[a] = (busy[a] + 1) % 256

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        return bytes(self.memory[region][address : address + length])

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.memory[region][address : address + len(data)] = data

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        pass

    def _do_save_state(self) -> StateHandle:
        handle = StateHandle(f"s{len(self.states)}")
        self.states[handle.id] = (
            bytes(self.memory["Still"]),
            bytes(self.memory["Busy"]),
            self.frame,
        )
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        still, busy, self.frame = self.states[handle.id]
        self.memory["Still"][:], self.memory["Busy"][:] = still, busy

    def _do_release_state(self, handle: StateHandle) -> None:
        self.states.pop(handle.id, None)

    def _do_power_on(self) -> None:
        self.memory["Still"][:] = bytes([0xFF]) * 0x0800
        self.memory["Busy"][:] = bytes(0x0800)
        self.frame = 0


class Seconds:
    """The worker's clock in the test: each time it is asked, a second has gone by."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


BUSY = GridPage("Busy", 0x0300, 256)


def test_t7_the_lab_view_shows_the_page_where_memory_changes(qapp: QApplication) -> None:
    """T7 (AC 7): the lab's demonstration on the scripted emulator, through the real worker
    (whose clock the memory panel's surveys go by): before anything is named the panel shows
    the busy page, its changing bytes marked."""
    worker = LabWorker(update_ms=0, clock=Seconds())
    view = LabView(worker)
    game = Changing()
    game.connect()
    shown: list[GridPage] = []
    worker_job = view._job

    def job() -> LabJob:
        made = worker_job()
        made.vision.connect(
            lambda v: shown.append(v.memory.page) if isinstance(v, Vision) and v.memory else None
        )
        return made

    view._job = job  # type: ignore[method-assign]
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()

    def marked() -> bool:
        grid = view.memory.grid
        return grid is not None and grid.page == BUSY and bool(grid.changed)

    wait_until(qapp, marked)
    view.stop()
    wait_until(qapp, lambda: not view.busy)
    grid = view.memory.grid
    assert grid is not None
    assert grid.named == ()  # nothing named yet: the page was found by reading
    assert shown[0] == GridPage("Still", 0, 256)  # the first look: nothing known yet
    assert BUSY in shown
    memory = view.memory
    assert memory.title.text().endswith("Busy 0x0300-0x03FF")
    assert memory.row_labels()[0] == "0x0300"
    marked_now = {o for o in range(256) if memory.is_marked_changed(o)}
    assert marked_now == set(grid.changed)
    assert marked_now <= set(range(16))  # only the bytes that change are marked
    assert not any(memory.is_marked_changed(o) for o in range(16, 256))


def test_no_survey_while_the_lab_imagines(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-718 step 4: the panel is looked at, and memory surveyed, for real frames only; while
    the lab imagines futures, no survey, however much time goes by."""
    surveys: list[bool] = []  # for each survey: was the lab imagining?
    survey = MemoryWatch._survey

    def noted(self: MemoryWatch, listed: tuple[MemoryRegion, ...]) -> None:
        surveys.append(imagining())
        survey(self, listed)

    monkeypatch.setattr(MemoryWatch, "_survey", noted)
    worker = LabWorker(update_ms=0, clock=Seconds())  # a survey would be due at every look
    game = Changing()
    game.connect()
    wait = Option.hold("wait", [], 4)
    plans: list[Plan] = []

    def work(watch: Watch, _say: Say) -> None:
        game.watch_frames(watch.frames)
        try:
            game.advance_frames(1)  # real
            plans.append(think_ahead(game, [wait, Option.hold("press", [Button("A")], 4)], score))
            game.advance_frames(2)  # real
        finally:
            game.watch_frames(None)

    job = LabJob()
    grids: list[Grid] = []
    job.vision.connect(lambda v: grids.append(v.memory) if v.memory else None)
    ends: list[str] = []
    job.finished.connect(lambda _r: ends.append("finished"))
    job.failed.connect(lambda e: ends.append(f"failed: {e}"))
    worker.start(job, game, work)
    wait_until(qapp, lambda: bool(ends))
    assert ends == ["finished"]
    assert plans[0].futures > 0  # it did imagine
    assert surveys  # the real frames were surveyed
    assert not any(surveys)  # never while imagining
    assert len(surveys) == len(grids) == 2  # one look for each real update (1 frame, then 2)


def score(records: Sequence[FrameRecord]) -> float | None:
    return float(len(records))
