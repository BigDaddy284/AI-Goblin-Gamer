"""AI vision on screen (T-610): readouts and the speed badge drawn into the screen image."""

from __future__ import annotations

import pytest
from hand_over import bring_to_play
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel
from qt_wait import wait_until

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.lab_view import LabView
from ai_goblin_gamer.ui.vision import Readout, Vision
from ai_goblin_gamer.ui.vision_view import CANT_READ_TEXT, paint_vision, show_vision
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui

GREEN = QColor(30, 160, 60)
W, H = 512, 480


def plain(width: int = W, height: int = H) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(GREEN)
    return image


def readout(name: str, address: int = 0x10) -> Readout:
    return Readout(name, f"RAM 0x{address:04X}", "RAM", address, 1, "little")


def changed(before: QImage, after: QImage, x0: int, y0: int, x1: int, y1: int) -> int:
    """How many pixels in the box from (x0, y0) to (x1, y1) differ."""
    return sum(
        before.pixel(x, y) != after.pixel(x, y) for x in range(x0, x1, 2) for y in range(y0, y1, 2)
    )


def drawn_rows(before: QImage, after: QImage, x0: int, x1: int) -> int:
    """The lowest row with a changed pixel between x0 and x1."""
    rows = [y for y in range(after.height()) if changed(before, after, x0, y, x1, y + 1)]
    return max(rows, default=-1)


def test_readouts_go_down_the_left_edge_and_the_badge_top_right(qapp: QApplication) -> None:
    image = plain()
    vision = Vision(((readout("health"), 3), (readout("lives", 0x11), 2)), speed=4.0)
    out = paint_vision(image, vision)
    assert (out.width(), out.height()) == (W, H)
    assert changed(image, out, 0, 0, W // 3, H // 6) > 0  # the readouts
    assert changed(image, out, W * 3 // 4, 0, W, H // 12) > 0  # the badge
    assert changed(image, out, 0, H // 2, W, H) == 0  # the rest of the game is left clear
    assert changed(image, out, W // 3, H // 12, W * 3 // 4, H // 2) == 0
    assert image.pixelColor(5, 5) == GREEN  # the screen itself is not drawn on


def test_nothing_to_show_draws_nothing(qapp: QApplication) -> None:
    image = plain()
    for vision in (Vision(), Vision((), speed=1.0), Vision((), speed=None)):
        assert changed(image, paint_vision(image, vision), 0, 0, W, H) == 0


def test_the_badge_alone_and_readouts_alone(qapp: QApplication) -> None:
    image = plain()
    badge = paint_vision(image, Vision((), speed=300.0))
    assert changed(image, badge, 0, 0, W // 2, H) == 0
    assert changed(image, badge, W * 3 // 4, 0, W, H // 12) > 0
    readouts = paint_vision(image, Vision(((readout("health"), 3),), speed=1.0))
    assert changed(image, readouts, W // 2, 0, W, H) == 0
    assert changed(image, readouts, 0, 0, W // 4, H // 12) > 0


def test_each_readout_takes_a_row_and_a_few_stay_small(qapp: QApplication) -> None:
    image = plain()
    one = paint_vision(image, Vision(((readout("a"), 1),)))
    six = paint_vision(image, Vision(tuple((readout(f"v{n}", n), n) for n in range(6))))
    assert drawn_rows(image, six, 0, W // 3) > drawn_rows(image, one, 0, W // 3) * 5
    assert drawn_rows(image, six, 0, W // 3) < H // 2  # six readouts cover under half the height


def test_a_value_that_cant_be_read_is_drawn_in_its_own_colour(qapp: QApplication) -> None:
    image = plain()
    unread = paint_vision(image, Vision(((readout("health"), None),)))
    read = paint_vision(image, Vision(((readout("health"), 3),)))

    def orange(out: QImage) -> int:
        return sum(
            out.pixelColor(x, y) == CANT_READ_TEXT for x in range(W // 2) for y in range(H // 8)
        )

    assert orange(unread) > 0
    assert orange(read) == 0


def test_the_text_scales_with_the_screen(qapp: QApplication) -> None:
    vision = Vision(((readout("health"), 3),))
    small, large = plain(256, 240), plain(1024, 960)
    assert drawn_rows(large, paint_vision(large, vision), 0, 300) > 2 * drawn_rows(
        small, paint_vision(small, vision), 0, 150
    )


def test_show_vision_scales_the_screen_and_draws_on_it(qapp: QApplication) -> None:
    label = QLabel()
    label.resize(W, H)
    screen = ScreenImage(256, 240, bytes([30, 160, 60]) * (256 * 240))
    show_vision(label, screen, None)
    bare = label.pixmap().toImage()
    assert (bare.width(), bare.height()) == (W, H)
    show_vision(label, screen, Vision(((readout("health"), 3),), speed=2.0))
    seen = label.pixmap().toImage()
    assert (seen.width(), seen.height()) == (W, H)
    assert changed(bare, seen, 0, 0, W, H // 6) > 0
    assert changed(bare, seen, 0, H // 2, W, H) == 0
    show_vision(label, "not a screen", Vision())  # changes nothing
    assert label.pixmap().toImage() == seen
    tiny = QLabel()
    tiny.resize(0, 0)
    show_vision(tiny, screen, None)  # no size yet: the screen as it is
    assert tiny.pixmap().width() == 256


def test_a_card_goes_across_the_bottom(qapp: QApplication) -> None:
    """T-613b: show mode's newest card is drawn across the bottom, leaving the top clear."""
    image = plain()
    out = paint_vision(image, Vision(), "AI discovery #1: Health: it goes down when hit")
    assert changed(image, out, 0, H * 3 // 4, W, H) > 0
    assert changed(image, out, 0, 0, W, H // 2) == 0
    assert out.pixelColor(W // 2, H - 2) == GREEN  # a margin is left under it
    long = paint_vision(image, Vision(), " ".join(["a long card that wraps"] * 12))
    top = [y for y in range(H) if changed(image, long, W // 4, y, W * 3 // 4, y + 1)]
    short = [y for y in range(H) if changed(image, out, W // 4, y, W * 3 // 4, y + 1)]
    assert min(top) < min(short)  # a longer card wraps onto more lines
    assert max(top) < H  # and stays on the screen
    both = paint_vision(image, Vision(((readout("health"), 3),), speed=4.0), "AI decision #1: go")
    assert changed(image, both, 0, 0, W // 3, H // 12) > 0  # readouts and card together
    assert changed(image, both, 0, H * 3 // 4, W, H) > 0


def test_show_vision_draws_a_card_without_a_vision(qapp: QApplication) -> None:
    label = QLabel()
    label.resize(W, H)
    screen = ScreenImage(256, 240, bytes([30, 160, 60]) * (256 * 240))
    show_vision(label, screen, None)
    bare = label.pixmap().toImage()
    show_vision(label, screen, None, "AI decision #1: turn every cheat off")
    seen = label.pixmap().toImage()
    assert changed(bare, seen, 0, H * 3 // 4, W, H) > 0
    assert changed(bare, seen, 0, 0, W, H // 2) == 0


def test_the_lab_view_paints_what_the_lab_sees(qapp: QApplication) -> None:
    view = LabView()
    view.screen_label.resize(W, H)
    screen = ScreenImage(256, 240, bytes([30, 160, 60]) * (256 * 240))
    vision = Vision(((readout("health"), 3),), speed=2.0)
    view._on_vision(vision)
    view._on_vision("not a vision")  # ignored
    assert view.vision == vision
    view._on_frame(10, 10, screen)
    expected = QLabel()
    expected.resize(W, H)
    show_vision(expected, screen, vision)
    assert view.screen_label.pixmap().toImage() == expected.pixmap().toImage()
    game = PracticeAdapter(13)
    game.connect()
    view.set_ready(game)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert view.vision is None  # a new start sees nothing yet
    view.stop()
    wait_until(qapp, lambda: not view.busy)


def test_invalid_input_is_refused(qapp: QApplication) -> None:
    with pytest.raises(InvalidValueError):
        paint_vision("an image", Vision())  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        paint_vision(QImage(), Vision())
    with pytest.raises(InvalidValueError):
        paint_vision(plain(), "a vision")  # type: ignore[arg-type]
    for card in ("", "   ", 5):
        with pytest.raises(InvalidValueError):
            paint_vision(plain(), Vision(), card)  # type: ignore[arg-type]
