"""Recording show mode to a video (DESIGN.md §6.1; T-620b; A-022).

The recorder grabs a widget (the whole window) a few times a second on the window's thread and
writes each picture as a frame of a Motion JPEG AVI file (``ui/avi.py``). The video's size is
fixed when recording starts; a window resized later is fitted inside it, never stretched. The
video keeps the clock's time: when the window is too busy to grab on time, the picture it does
grab stands in for the moments it missed, so a minute of the lab is a minute of video.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject, QPoint, Qt, QTimer, Slot
from PySide6.QtGui import QColor, QImage, QImageWriter, QPainter
from PySide6.QtWidgets import QWidget

from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.ui.avi import MOST_FPS, MOST_PIXELS, PART_LIMIT, AviWriter

FPS = 8
MOST_WIDTH = 1280
QUALITY = 75  # JPEG quality, 0 to 100
BACKGROUND = QColor("black")  # around a picture fitted into the video


def video_size(width: int, height: int, most_width: int = MOST_WIDTH) -> tuple[int, int]:
    """The video's size for a widget this size: no wider than ``most_width``, even numbers."""
    for number, name in ((width, "width"), (height, "height"), (most_width, "most_width")):
        if isinstance(number, bool) or not isinstance(number, int) or not number >= 1:
            raise InvalidValueError(f"{name} must be a whole number of at least 1")
    if most_width > MOST_PIXELS:
        raise InvalidValueError(f"most_width must be at most {MOST_PIXELS}")
    if width > most_width:
        width, height = most_width, max(1, round(height * most_width / width))
    height = min(height, MOST_PIXELS)
    return max(2, width - width % 2), max(2, height - height % 2)


def fitted(image: QImage, width: int, height: int) -> QImage:
    """The picture scaled to fit inside width x height, kept in shape, centred on black."""
    if not isinstance(image, QImage) or image.isNull():
        raise InvalidValueError("expected a picture")
    frame = QImage(width, height, QImage.Format.Format_RGB32)
    frame.fill(BACKGROUND)
    scaled = image.scaled(
        width,
        height,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    painter = QPainter(frame)
    try:
        painter.drawImage(
            QPoint((width - scaled.width()) // 2, (height - scaled.height()) // 2), scaled
        )
    finally:
        painter.end()
    return frame


def jpeg_bytes(image: QImage, quality: int = QUALITY) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QImageWriter(buffer, QByteArray(b"jpg"))
    writer.setQuality(quality)
    if not writer.write(image):
        raise InvalidValueError(f"the picture couldn't be saved as a JPEG: {writer.errorString()}")
    return bytes(buffer.data().data())


def video_name(game: GameId, when: datetime) -> str:
    """ "PRACTICE-d2f4b357-20261202-131500.avi": the game and when recording began."""
    if not isinstance(game, GameId):
        raise InvalidValueError(f"expected a GameId, got {game!r}")
    if not isinstance(when, datetime):
        raise InvalidValueError(f"expected a datetime, got {when!r}")
    return f"{game.system}-{game.digest[:8]}-{when:%Y%m%d-%H%M%S}.avi"


def free_path(folder: Path, name: str) -> Path:
    """``folder / name``, or "name_2.avi", "name_3.avi"... if that is taken (a long video's
    later parts are "name-2.avi"..., so the two never meet)."""
    if not isinstance(folder, Path) or not isinstance(name, str) or not name.endswith(".avi"):
        raise InvalidValueError("expected a folder Path and a name ending .avi")
    stem = name.removesuffix(".avi")
    path, number = folder / name, 2
    while path.exists():
        path, number = folder / f"{stem}_{number}.avi", number + 1
    return path


class ShowRecorder(QObject):
    """Records a widget to a video while it is told to."""

    def __init__(
        self,
        widget: QWidget,
        *,
        fps: int = FPS,
        most_width: int = MOST_WIDTH,
        on_error: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        part_limit: int = PART_LIMIT,
    ) -> None:
        super().__init__()
        if not isinstance(widget, QWidget):
            raise InvalidValueError(f"expected a widget, got {widget!r}")
        if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= MOST_FPS:
            raise InvalidValueError(f"fps must be a whole number from 1 to {MOST_FPS}")
        video_size(2, 2, most_width)  # checks most_width
        if on_error is not None and not callable(on_error):
            raise InvalidValueError("on_error must be a function that takes the reason")
        if not callable(clock):
            raise InvalidValueError("clock must be a function that gives seconds")
        self.clock = clock
        self.part_limit = part_limit  # checked by the video file when recording starts
        self._began = 0.0
        self.widget, self.fps, self.most_width, self.on_error = widget, fps, most_width, on_error
        self.size: tuple[int, int] | None = None
        self.error: str | None = None
        self.paths: tuple[Path, ...] = ()  # the last recording's files
        self._video: AviWriter | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(1000 // fps)
        self._timer.timeout.connect(self._tick)

    @property
    def recording(self) -> bool:
        return self._video is not None

    @property
    def frames(self) -> int:
        return self._video.frames if self._video is not None else 0

    def start(self, path: Path) -> None:
        """Begin a new video at ``path`` (which must not be there yet) with the widget as it is."""
        if self.recording:
            raise InvalidValueError("already recording; stop first")
        width, height = video_size(self.widget.width(), self.widget.height(), self.most_width)
        self._video = AviWriter(path, width, height, self.fps, part_limit=self.part_limit)
        self.size, self.error, self.paths = (width, height), None, (path,)
        self._began = self.clock()
        self._timer.start()
        self._tick()

    def stop(self, hold_s: float = 0.0) -> tuple[Path, ...]:
        """Finish the video, the last picture held for ``hold_s`` seconds. The files written."""
        if isinstance(hold_s, bool) or not isinstance(hold_s, int | float) or not hold_s >= 0:
            raise InvalidValueError("hold_s must be a number of seconds >= 0")
        video = self._video
        if video is None:
            return self.paths
        self._timer.stop()
        try:
            frame = self._grab()
            for _ in range(max(1, self._owed(video)) + round(hold_s * self.fps)):
                video.add(frame)
        except (OSError, InvalidValueError) as error:
            self.error = f"{type(error).__name__}: {error}"
        finally:
            self._finish()
        return self.paths

    def _owed(self, video: AviWriter) -> int:
        """Frames owed by now: one for each moment since the last frame, missed ones too."""
        return int((self.clock() - self._began) * self.fps) + 1 - video.frames

    def _grab(self) -> bytes:
        assert self.size is not None
        return jpeg_bytes(fitted(self.widget.grab().toImage(), *self.size))

    @Slot()
    def _tick(self) -> None:
        video = self._video
        if video is None:
            return
        owed = self._owed(video)
        if owed < 1:
            return  # early: the last frame still stands for now
        try:
            frame = self._grab()
            for _ in range(owed):
                video.add(frame)
        except (OSError, InvalidValueError) as error:  # recording stops; the lab goes on
            self._timer.stop()
            self.error = f"{type(error).__name__}: {error}"
            self._finish()
            if self.on_error is not None:
                self.on_error(self.error)

    def _finish(self) -> None:
        video, self._video = self._video, None
        if video is not None:
            try:
                video.close()
            except OSError as error:
                self.error = self.error or f"{type(error).__name__}: {error}"
            self.paths = tuple(video.paths)
