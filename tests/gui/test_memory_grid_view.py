"""The game's memory on screen (T-611): a page in hex, the named values coloured and listed."""

from __future__ import annotations

import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleOption, QWidget
from qt_wait import wait_until

from ai_goblin_gamer.core import Capability, InvalidValueError
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.memory_grid import Grid, GridPage, Named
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
    hint = view.table.sizeHintForColumn

    def counted(column: int) -> int:
        asked.append(column)
        return hint(column)

    monkeypatch.setattr(view.table, "sizeHintForColumn", counted)
    for value in range(10):
        view.show_grid(Grid(PAGE, bytes([value]) * 256, (), frozenset(range(256))))
    view.show_grid(Grid(PAGE, DATA))
    assert asked == []  # a look costs what it did
    view.clear()
    view.show_grid(Grid(PAGE, DATA))  # the cells are made anew: measured once more
    assert len(asked) == 1
    assert view.cell_text(0) == "00"  # and the cell used for measuring shows its own number
    assert not view.is_marked_changed(0)
