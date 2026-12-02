"""AI vision on screen (DESIGN.md §6.1): readouts and the speed badge drawn into the image.

They are drawn into the screen image itself, along its edges, so whatever shows or records the
screen carries them (T-620).
"""

from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QLabel

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.game_view import to_qimage
from ai_goblin_gamer.ui.vision import Vision

READOUT_BACK = QColor(0, 0, 0, 170)
READOUT_TEXT = QColor("#ffffff")
CANT_READ_TEXT = QColor("#ffb74d")
BADGE_BACK = QColor(198, 40, 40, 220)
BADGE_TEXT = QColor("#ffffff")
CARD_BACK = QColor(25, 25, 60, 215)
CARD_TEXT = QColor("#ffffff")
SMALLEST_FONT_PX = 9
FONT_SHARE = 30  # the text is about 1/30 of the image's height


def _font(height: int) -> QFont:
    font = QFont()
    font.setPixelSize(max(SMALLEST_FONT_PX, height // FONT_SHARE))
    font.setBold(True)
    return font


def _box(painter: QPainter, rect: QRect, back: QColor, text: str, colour: QColor) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(back)
    radius = rect.height() / 4
    painter.drawRoundedRect(QRectF(rect), radius, radius)
    painter.setPen(colour)
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def _card(painter: QPainter, out: QImage, text: str, pad: int) -> None:
    """The card across the bottom, wrapped onto as many lines as it needs."""
    width = out.width() - 2 * pad
    flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
    inner = QRect(0, 0, width - 2 * pad, out.height())
    needed = painter.boundingRect(inner, flags, text).height() + 2 * pad
    rect = QRect(pad, out.height() - needed - pad, width, needed)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(CARD_BACK)
    painter.drawRoundedRect(QRectF(rect), pad, pad)
    painter.setPen(CARD_TEXT)
    painter.drawText(rect.adjusted(pad, pad, -pad, -pad), flags, text)


def paint_vision(image: QImage, vision: Vision, card: str | None = None) -> QImage:
    """A copy of ``image`` with the readouts down its left edge, the badge top right, and a
    card (show mode's newest discovery or decision) across the bottom."""
    if not isinstance(image, QImage) or image.isNull():
        raise InvalidValueError(f"expected a QImage, got {image!r}")
    if not isinstance(vision, Vision):
        raise InvalidValueError(f"expected a Vision, got {vision!r}")
    if card is not None and (not isinstance(card, str) or not card.strip()):
        raise InvalidValueError("a card to draw is text")
    out = image.convertToFormat(QImage.Format.Format_RGB32)
    texts, badge = vision.texts(), vision.badge
    if not texts and badge is None and card is None:
        return out
    painter = QPainter(out)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = _font(out.height())
        painter.setFont(font)
        metrics = QFontMetrics(font)
        pad = max(2, metrics.height() // 4)
        line = metrics.height() + pad
        y = pad
        for text, (_readout, value) in zip(texts, vision.values, strict=True):
            width = metrics.horizontalAdvance(text) + 2 * pad
            colour = CANT_READ_TEXT if value is None else READOUT_TEXT
            _box(painter, QRect(pad, y, width, line), READOUT_BACK, text, colour)
            y += line + pad
        if badge is not None:
            width = metrics.horizontalAdvance(badge) + 2 * pad
            rect = QRect(out.width() - width - pad, pad, width, line)
            _box(painter, rect, BADGE_BACK, badge, BADGE_TEXT)
        if card is not None:
            _card(painter, out, card, pad)
    finally:
        painter.end()
    return out


def show_vision(
    label: QLabel, image: object, vision: Vision | None, card: str | None = None
) -> None:
    """Show a captured screen in ``label``, scaled to fit, with what the lab sees drawn in.

    Anything but a captured screen changes nothing.
    """
    if not isinstance(image, ScreenImage):
        return
    scaled = to_qimage(image).scaled(
        label.size(),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )
    if scaled.isNull():  # a label with no size yet
        scaled = to_qimage(image)
    if vision is None and card is None:
        shown = scaled
    else:
        shown = paint_vision(scaled, vision or Vision(), card)
    label.setPixmap(QPixmap.fromImage(shown))
