"""Recording show mode to a video (T-620b): the widget as it was, read back with Qt's own
JPEG decoder (not the writer's code)."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QWidget
from qt_wait import wait_until

from ai_goblin_gamer.core import GameId, InvalidValueError
from ai_goblin_gamer.ui.avi import AviWriter, read_avi
from ai_goblin_gamer.ui.show_recorder import (
    ShowRecorder,
    fitted,
    free_path,
    jpeg_bytes,
    video_name,
    video_size,
)

pytestmark = pytest.mark.gui

RED, BLUE = QColor(200, 30, 30), QColor(30, 30, 200)


def painted(colour: QColor, width: int = 320, height: int = 240) -> QWidget:
    widget = QWidget()
    widget.setStyleSheet(f"background: {colour.name()};")
    widget.setAutoFillBackground(True)
    widget.resize(width, height)
    widget.show()
    return widget


def decoded(frame: bytes) -> QImage:
    image = QImage.fromData(frame)  # Qt's own decoder, told nothing
    assert not image.isNull()
    return image


def near(colour: QColor, expected: QColor, slack: int = 24) -> bool:
    return all(
        abs(a - b) <= slack
        for a, b in zip(
            (colour.red(), colour.green(), colour.blue()),
            (expected.red(), expected.green(), expected.blue()),
            strict=True,
        )
    )


def recolour(widget: QWidget, colour: QColor) -> None:
    widget.setStyleSheet(f"background: {colour.name()};")
    widget.update()


def test_frames_at_the_rate_showing_the_widget_as_it_changed(
    qapp: QApplication, tmp_path: Path
) -> None:
    widget = painted(RED)
    recorder = ShowRecorder(widget, fps=20)
    path = tmp_path / "show.avi"
    began = time.monotonic()
    recorder.start(path)
    assert recorder.recording
    assert recorder.size == (320, 240)
    wait_until(qapp, lambda: recorder.frames >= 6)
    recolour(widget, BLUE)
    wait_until(qapp, lambda: recorder.frames >= 12)
    seconds = time.monotonic() - began
    paths = recorder.stop()
    assert not recorder.recording
    assert paths == (path,)
    video = read_avi(path)
    assert (video.width, video.height, video.fps) == (320, 240, 20)
    stopped = time.monotonic() - began
    # the clock's time: a frame for each moment, and the last picture as it stopped
    assert seconds * 20 - 1 <= len(video.frames) <= 2 + stopped * 20
    colours = [decoded(f).pixelColor(160, 120) for f in video.frames]
    assert near(colours[0], RED)
    assert near(colours[-1], BLUE)
    firsts = [n for n, c in enumerate(colours) if near(c, BLUE)]
    assert all(near(c, RED) for c in colours[: firsts[0]])  # red, then blue from then on
    assert all(near(c, BLUE) for c in colours[firsts[0] :])
    assert recorder.error is None


def test_a_wide_window_is_scaled_down_and_a_resized_one_fitted(
    qapp: QApplication, tmp_path: Path
) -> None:
    widget = painted(RED, 641, 301)
    recorder = ShowRecorder(widget, most_width=320)
    path = tmp_path / "wide.avi"
    recorder.start(path)
    assert recorder.size == (320, 150)  # scaled to fit, in even numbers
    widget.resize(301, 301)  # now square: fitted inside, black either side
    wait_until(qapp, lambda: widget.width() == 301)
    recorder.stop()
    video = read_avi(path)
    assert (video.width, video.height) == (320, 150)
    last = decoded(video.frames[-1])
    assert (last.width(), last.height()) == (320, 150)
    assert near(last.pixelColor(160, 75), RED)
    assert near(last.pixelColor(5, 75), QColor("black"))  # not stretched
    assert near(last.pixelColor(314, 75), QColor("black"))


def test_the_video_keeps_the_clocks_time_and_holds_the_end(
    qapp: QApplication, tmp_path: Path
) -> None:
    now = [0.0]
    widget = painted(RED)
    recorder = ShowRecorder(widget, fps=10, clock=lambda: now[0])
    path = tmp_path / "held.avi"
    recorder.start(path)
    assert recorder.frames == 1  # the first moment
    for _ in range(5):
        qapp.processEvents()
        time.sleep(0.12)  # the timer comes round, but no time has passed on the clock
    qapp.processEvents()
    assert recorder.frames == 1
    recolour(widget, BLUE)
    now[0] = 1.0  # a second later, the window too busy to grab in between
    wait_until(qapp, lambda: recorder.frames > 1)
    assert recorder.frames == 11  # the picture grabbed then stands for the moments missed
    now[0] = 1.25  # stopped before the timer came round again
    recorder.stop(hold_s=1.5)
    video = read_avi(path)
    assert len(video.frames) == 11 + 2 + 15  # the moments owed, then 1.5 s of the last
    assert near(decoded(video.frames[0]).pixelColor(10, 10), RED)
    assert len(set(video.frames[1:11])) == 1  # one picture, repeated
    assert near(decoded(video.frames[1]).pixelColor(10, 10), BLUE)
    held = video.frames[-17:]
    assert len(set(held)) == 1
    assert near(decoded(held[0]).pixelColor(10, 10), BLUE)


def test_a_long_recording_lists_every_part(qapp: QApplication, tmp_path: Path) -> None:
    recorder = ShowRecorder(painted(RED), fps=20, part_limit=4000)
    path = tmp_path / "long.avi"
    recorder.start(path)
    wait_until(qapp, lambda: recorder.frames >= 12)
    paths = recorder.stop()
    assert len(paths) > 1
    assert paths[0] == path
    assert sum(len(read_avi(p).frames) for p in paths) >= 13
    assert recorder.paths == paths


def test_quality_is_a_jpegs_own(qapp: QApplication) -> None:
    image = painted(RED).grab().toImage()
    painter_image = image.copy()
    for x in range(0, image.width(), 3):
        for y in range(0, image.height(), 5):
            painter_image.setPixelColor(x, y, QColor((x * 7) % 256, (y * 13) % 256, 90))
    rough, fine = jpeg_bytes(painter_image, 10), jpeg_bytes(painter_image, 95)
    assert len(rough) < len(fine) / 2
    assert decoded(rough).size() == decoded(fine).size() == image.size()


def test_a_failure_part_way_stops_the_recording_and_keeps_what_it_had(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = painted(RED)
    heard: list[str] = []
    recorder = ShowRecorder(widget, fps=20, on_error=heard.append)
    path = tmp_path / "full.avi"
    recorder.start(path)
    wait_until(qapp, lambda: recorder.frames >= 3)
    added = AviWriter.add

    def disk_full(self: AviWriter, jpeg: bytes) -> None:
        if self.frames >= 4:
            raise OSError("no space left on the disk")
        added(self, jpeg)

    monkeypatch.setattr(AviWriter, "add", disk_full)
    errors: list[object] = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: errors.append(a))
    wait_until(qapp, lambda: not recorder.recording)
    assert heard == ["OSError: no space left on the disk"]
    assert recorder.error == heard[0]
    assert errors == []  # nothing escaped into the window
    timer = recorder.findChild(QTimer)
    assert timer is not None
    assert not timer.isActive()  # nothing more is grabbed
    assert len(read_avi(path).frames) == 4  # finished, with what it had
    assert recorder.stop() == (path,)  # stopping afterwards does nothing more
    assert heard == ["OSError: no space left on the disk"]


def test_a_failure_while_stopping_is_said(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = ShowRecorder(painted(RED))
    path = tmp_path / "stop.avi"
    recorder.start(path)

    def disk_full(_self: AviWriter, _jpeg: bytes) -> None:
        raise OSError("no space left on the disk")

    monkeypatch.setattr(AviWriter, "add", disk_full)
    assert recorder.stop(hold_s=1) == (path,)
    assert recorder.error == "OSError: no space left on the disk"
    assert len(read_avi(path).frames) == 1  # the first picture, finished


def test_start_twice_is_refused_and_a_new_start_is_a_new_file(
    qapp: QApplication, tmp_path: Path
) -> None:
    recorder = ShowRecorder(painted(RED))
    assert recorder.stop() == ()  # nothing recorded yet: nothing to do
    first = tmp_path / "one.avi"
    recorder.start(first)
    with pytest.raises(InvalidValueError, match="already recording"):
        recorder.start(tmp_path / "two.avi")
    recorder.stop()
    timer = recorder.findChild(QTimer)
    assert timer is not None
    assert not timer.isActive()  # nothing grabbed once stopped
    with pytest.raises(InvalidValueError, match="already there"):
        recorder.start(first)  # never over another
    assert not recorder.recording
    second = tmp_path / "two.avi"
    recorder.start(second)
    recorder.stop()
    assert len(read_avi(first).frames) >= 2
    assert len(read_avi(second).frames) >= 2


def test_names() -> None:
    game = GameId("NES", "sha1", "d2f4b3570ad3" + "0" * 28)  # a long fingerprint, shortened
    when = datetime(2026, 12, 2, 13, 5, 9)
    assert video_name(game, when) == "NES-d2f4b357-20261202-130509.avi"


def test_a_name_already_taken_gets_a_number(tmp_path: Path) -> None:
    assert free_path(tmp_path, "a.avi") == tmp_path / "a.avi"
    (tmp_path / "a.avi").write_bytes(b"")
    (tmp_path / "a-2.avi").write_bytes(b"")  # the earlier video's second part
    assert free_path(tmp_path, "a.avi") == tmp_path / "a_2.avi"
    (tmp_path / "a_2.avi").write_bytes(b"")
    assert free_path(tmp_path, "a.avi") == tmp_path / "a_3.avi"


@pytest.mark.parametrize(
    ("size", "most", "expected"),
    [
        ((320, 240), 1280, (320, 240)),
        ((321, 241), 1280, (320, 240)),  # even numbers
        ((2560, 1600), 1280, (1280, 800)),
        ((1, 1), 1280, (2, 2)),
        ((5000, 3), 1000, (1000, 2)),
        ((100, 20000), 1280, (100, 16384)),  # no taller than a video may be
    ],
)
def test_video_size(size: tuple[int, int], most: int, expected: tuple[int, int]) -> None:
    assert video_size(*size, most) == expected


BAD: Any = "nonsense"


@pytest.mark.parametrize(
    "call",
    [
        lambda: ShowRecorder(BAD),
        lambda: ShowRecorder(QWidget(), fps=0),
        lambda: ShowRecorder(QWidget(), fps=121),
        lambda: ShowRecorder(QWidget(), most_width=0),
        lambda: ShowRecorder(QWidget(), on_error=BAD),
        lambda: ShowRecorder(QWidget(), clock=BAD),
        lambda: ShowRecorder(QWidget()).stop(hold_s=-1),
        lambda: ShowRecorder(QWidget()).stop(hold_s=BAD),
        lambda: video_size(0, 10),
        lambda: video_size(10, 10, 20000),
        lambda: video_name(BAD, datetime(2026, 1, 1)),
        lambda: video_name(GameId("NES", "crc32", "d2f4b357"), BAD),
        lambda: free_path(BAD, "a.avi"),
        lambda: free_path(Path("."), "a.mp4"),
        lambda: fitted(QImage(), 10, 10),
        lambda: fitted(BAD, 10, 10),
    ],
)
def test_invalid_input_is_refused(qapp: QApplication, call: Any) -> None:
    with pytest.raises(InvalidValueError):
        call()
