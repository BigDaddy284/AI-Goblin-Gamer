"""The lab view's record switch (T-620b), with the lab's job played by hand."""

from __future__ import annotations

import functools
import time
from datetime import datetime
from pathlib import Path

import pytest
from by_hand import ByHand, Clock
from hand_over import bring_to_play
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from qt_wait import wait_until

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.ui.avi import AviWriter, read_avi
from ai_goblin_gamer.ui.end_card import EndCard
from ai_goblin_gamer.ui.lab_view import (
    END_HOLD_S,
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
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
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
        bring_to_play(view.adapter)  # T-751b: the test stands in for the user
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
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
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
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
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


# --- the video goes on through the end card (T-627) -------------------------------------------

CARD = EndCard("finish the first level", 500, 0)
# Windows counts a timer's time in clock ticks of up to 15.6 ms, so by a finer clock even a
# precise timer can be most of a tick early (seen in CI: 741.5 ms for 750).
TIMER_MS = 20


def recording(lab: tuple[LabView, ByHand], folder: Path, hold: float) -> tuple[LabView, ByHand]:
    view, worker = lab
    view.set_videos_folder(folder)
    view.record_box.setChecked(True)
    view.end_hold_s = hold
    return view, worker


def ended_with_the_card(qapp: QApplication, view: LabView, worker: ByHand) -> tuple[int, float]:
    """The lab ends with the end card showing. The frames the video had by then, and when
    (just before, by the finest clock: the hold is timed from the lab's end)."""
    recorder = view.recorder
    assert recorder is not None
    wait_until(qapp, lambda: recorder.frames >= 2)
    view.end_card.show_card(CARD)
    assert view.running is not None
    when = time.perf_counter()
    view.running.stopped.emit()
    worker.end()
    return recorder.frames, when


def test_the_hold_is_three_seconds_on_one_precise_timer(lab: tuple[LabView, ByHand]) -> None:
    view, _ = lab
    assert view.end_hold_s == END_HOLD_S == 3.0
    assert view.ending.isSingleShot()
    assert view.ending.timerType() == Qt.TimerType.PreciseTimer  # a coarse one may be early
    assert not view.ending.isActive()


def test_with_the_end_card_the_video_goes_on_then_ends_by_itself(
    qapp: QApplication, lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = recording(lab, tmp_path / "videos", 0.75)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    recorder = view.recorder
    assert recorder is not None
    (path,) = recorder.paths
    at_end, began = ended_with_the_card(qapp, view, worker)
    assert not view.busy
    assert view.recorder is recorder  # still recording: the window with the end card
    assert recorder.recording
    assert view.ending.isActive()
    assert view.ending.interval() == 750
    assert view.video_label.text() == f"{RECORDING}{path}"
    wait_until(qapp, lambda: view.recorder is None)
    assert time.perf_counter() - began >= 0.75 - TIMER_MS / 1000  # not before the hold is over
    assert not recorder.recording
    assert not view.ending.isActive()
    assert view.video_label.text() == f"{VIDEO_SAVED}{path}"
    video = read_avi(path)
    assert len(video.frames) - at_end >= int(0.75 * video.fps) - 1  # pictures of that time
    view.end_video()  # nothing recording now: nothing changes
    assert view.video_label.text() == f"{VIDEO_SAVED}{path}"


def test_no_hold_asked_for_ends_at_once_even_with_the_card(
    qapp: QApplication, lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = recording(lab, tmp_path / "videos", 0)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    recorder = view.recorder
    assert recorder is not None
    ended_with_the_card(qapp, view, worker)
    assert view.recorder is None
    assert not view.ending.isActive()
    assert len(read_avi(recorder.paths[0]).frames) >= 2


def test_a_new_start_during_the_hold_ends_that_video_first(
    qapp: QApplication, lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = recording(lab, tmp_path / "videos", 60)
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    first = view.recorder
    assert first is not None
    at_end, _ = ended_with_the_card(qapp, view, worker)
    assert first.recording
    assert view.ending.isActive()
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    assert not first.recording  # ended, and whole
    assert len(read_avi(first.paths[0]).frames) >= at_end
    second = view.recorder
    assert second is not None
    assert second is not first
    assert second.recording
    assert second.paths != first.paths
    assert not view.ending.isActive()  # the old hold is not left to end the new video
    assert view.end_card.card is None
    assert view.video_label.text() == f"{RECORDING}{second.paths[0]}"
    assert view.running is not None
    view.running.stopped.emit()  # no end card this time: ended at once
    worker.end()
    assert view.recorder is None
    assert len(read_avi(second.paths[0]).frames) >= 1


def test_ending_the_video_during_the_hold(
    qapp: QApplication, lab: tuple[LabView, ByHand], tmp_path: Path
) -> None:
    view, worker = recording(lab, tmp_path / "videos", 60)
    view.end_video()  # nothing recording: nothing happens
    assert view.video_label.text() == ""
    bring_to_play(view.adapter)  # T-751b: the test stands in for the user
    assert view.start()
    recorder = view.recorder
    assert recorder is not None
    ended_with_the_card(qapp, view, worker)
    view.end_video()  # as closing the window does
    assert view.recorder is None
    assert not recorder.recording
    assert not view.ending.isActive()
    assert view.video_label.text() == f"{VIDEO_SAVED}{recorder.paths[0]}"
    assert len(read_avi(recorder.paths[0]).frames) >= 2
