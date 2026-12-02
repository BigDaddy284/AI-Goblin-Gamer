"""The lab view's record switch (T-620b), with the lab's job played by hand."""

from __future__ import annotations

import functools
from datetime import datetime
from pathlib import Path

import pytest
from by_hand import ByHand, Clock
from PySide6.QtWidgets import QApplication
from qt_wait import wait_until

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.avi import AviWriter, read_avi
from ai_goblin_gamer.ui.lab_view import (
    NO_VIDEOS_FOLDER,
    NOT_RECORDED,
    RECORDING,
    RECORDING_STOPPED,
    VIDEO_SAVED,
    LabView,
)
from practice_adapter import PracticeAdapter

pytestmark = pytest.mark.gui


@pytest.fixture
def lab(qapp: QApplication) -> tuple[LabView, ByHand]:
    worker = ByHand()
    view = LabView(worker, clock=Clock())
    view.now = lambda: datetime(2026, 12, 2, 13, 5, 9)
    game = PracticeAdapter(3)
    game.connect()
    view.set_ready(game)
    view.show()
    return view, worker


def test_the_switch_needs_a_folder(lab: tuple[LabView, ByHand], tmp_path: Path) -> None:
    view, _ = lab
    assert not view.record_box.isEnabled()
    assert view.record_box.toolTip() == NO_VIDEOS_FOLDER
    view.set_videos_folder(tmp_path / "videos")
    assert view.record_box.isEnabled()
    assert view.record_box.toolTip() == f"Kept in {tmp_path / 'videos'}"
    view.record_box.setChecked(True)
    view.set_videos_folder(None)
    assert not view.record_box.isEnabled()
    assert not view.record_box.isChecked()  # nowhere to keep it, so it's off
    assert view.record_box.toolTip() == NO_VIDEOS_FOLDER
    with pytest.raises(InvalidValueError):
        view.set_videos_folder("videos")  # type: ignore[arg-type]


def test_switched_off_nothing_is_recorded(lab: tuple[LabView, ByHand], tmp_path: Path) -> None:
    view, worker = lab
    view.set_videos_folder(tmp_path / "videos")
    assert view.start()
    assert view.recorder is None
    assert view.video_label.text() == ""
    assert view.running is not None
    view.running.stopped.emit()
    worker.end()
    assert not (tmp_path / "videos").exists()  # not even the folder


def test_recording_follows_the_lab_and_a_new_start_is_a_new_file(
    qapp: QApplication, lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = lab
    folder = tmp_path / "videos"
    view.set_videos_folder(folder)
    view.record_box.setChecked(True)
    paths: list[Path] = []
    for _ in range(2):
        assert view.start()
        recorder = view.recorder
        assert recorder is not None
        assert recorder.recording
        (path,) = recorder.paths
        assert view.video_label.text() == f"{RECORDING}{path}"
        wait_until(qapp, functools.partial(lambda r: r.frames >= 2, recorder))
        assert view.running is not None
        view.running.stopped.emit()  # the lab stopped: so did the video
        worker.end()
        assert view.recorder is None
        assert not recorder.recording
        assert view.video_label.text() == f"{VIDEO_SAVED}{path}"
        paths.append(path)
    assert all(p.parent == folder for p in paths)
    assert paths[1] != paths[0]  # the same second: a new name, never over the first
    assert paths[1].name == paths[0].name.removesuffix(".avi") + "_2.avi"
    for path in paths:
        assert len(read_avi(path).frames) >= 2


def test_a_video_that_cant_be_started_doesnt_stop_the_lab(
    lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = lab
    blocked = tmp_path / "a file"
    blocked.write_text("not a folder")
    view.set_videos_folder(blocked)
    view.record_box.setChecked(True)
    assert view.start()
    assert view.busy  # the lab runs anyway
    assert view.recorder is None
    assert view.video_label.text().startswith(NOT_RECORDED)
    assert view.running is not None
    view.running.stopped.emit()
    worker.end()
    assert view.video_label.text().startswith(NOT_RECORDED)  # still says why


def test_a_video_that_fails_part_way_says_so_and_keeps_what_it_had(
    qapp: QApplication,
    lab: tuple[LabView, ByHand],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view, worker = lab
    view.set_videos_folder(tmp_path / "videos")
    view.record_box.setChecked(True)
    assert view.start()
    recorder = view.recorder
    assert recorder is not None
    (path,) = recorder.paths
    wait_until(qapp, lambda: recorder.frames >= 2)

    def disk_full(_self: AviWriter, _jpeg: bytes) -> None:
        raise OSError("no space left on the disk")

    monkeypatch.setattr(AviWriter, "add", disk_full)
    wait_until(qapp, lambda: view.recorder is None)
    assert view.busy  # the lab carries on
    assert view.video_label.text() == (
        f"{RECORDING_STOPPED}OSError: no space left on the disk. What was recorded: {path}"
    )
    assert len(read_avi(path).frames) >= 2
    assert view.running is not None
    view.running.stopped.emit()
    worker.end()
    assert view.video_label.text().startswith(RECORDING_STOPPED)  # still says so
