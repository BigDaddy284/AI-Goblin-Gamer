"""The frame watcher (T-607a): the window follows every frame the lab plays."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, InvalidValueError
from practice_adapter import PracticeAdapter


class StopError(Exception):
    pass


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(2)
    a.connect()
    return a


def watched(adapter: PracticeAdapter) -> list[tuple[Frame, int]]:
    told: list[tuple[Frame, int]] = []
    adapter.watch_frames(lambda frame, count: told.append((frame, count)))
    return told


def test_told_after_every_advance_with_the_frame_and_count(adapter: PracticeAdapter) -> None:
    told = watched(adapter)
    assert adapter.frame_watcher is not None
    adapter.advance_frames(3)
    state = adapter.save_state()
    adapter.advance_frames(2)  # an imagined future is told too
    adapter.load_state(state)
    adapter.power_on()  # a restart plays no frames
    adapter.advance_frames()
    assert told == [(Frame(3), 3), (Frame(5), 2), (Frame(1), 1)]


def test_watching_changes_nothing(adapter: PracticeAdapter) -> None:
    other = PracticeAdapter(2)
    other.connect()
    watched(adapter)
    for game in (adapter, other):
        game.power_on()
        game.set_buttons([game.capabilities.buttons[0]])
        game.advance_frames(40)
        game.write_memory("RAM", 0, b"\x01", source="test")
        game.advance_frames(20)
    regions = [r.name for r in adapter.capabilities.regions]
    assert [adapter.read_memory(r, 0, 16) for r in regions] == [
        other.read_memory(r, 0, 16) for r in regions
    ]
    assert adapter.current_frame() == other.current_frame()
    assert len(adapter.write_log) == len(other.write_log)
    assert adapter.history.clean_start == other.history.clean_start


def test_with_frame_hooks_it_is_told_once_per_advance(adapter: PracticeAdapter) -> None:
    hooked: list[int] = []
    adapter.add_frame_hook(lambda: hooked.append(1))
    told = watched(adapter)
    adapter.advance_frames(4)
    assert hooked == [1, 1, 1, 1]
    assert told == [(Frame(4), 4)]
    assert adapter.frame_hooks != ()
    adapter.remove_frame_hook(adapter.frame_hooks[0])
    assert adapter.frame_hooks == ()  # the watcher isn't one


def test_a_watcher_that_raises_reaches_the_caller_as_raised(adapter: PracticeAdapter) -> None:
    def stop(frame: Frame, _count: int) -> None:
        if frame.number >= 10:
            raise StopError

    adapter.watch_frames(stop)
    adapter.advance_frames(9)
    with pytest.raises(StopError):
        adapter.advance_frames(2)
    assert adapter.current_frame() == Frame(11)  # the advance itself happened


def test_one_at_a_time_none_removes_and_a_new_connection_has_none(
    adapter: PracticeAdapter,
) -> None:
    first = watched(adapter)
    second = watched(adapter)  # replaces the first
    adapter.advance_frames()
    assert first == []
    assert second == [(Frame(1), 1)]
    adapter.watch_frames(None)
    assert adapter.frame_watcher is None
    adapter.advance_frames()
    assert second == [(Frame(1), 1)]
    third = watched(adapter)
    adapter.disconnect()
    adapter.connect()
    assert adapter.frame_watcher is None
    adapter.advance_frames()
    assert third == []


def test_a_watcher_must_be_a_function(adapter: PracticeAdapter) -> None:
    with pytest.raises(InvalidValueError):
        adapter.watch_frames("watch")  # type: ignore[arg-type]
    assert adapter.frame_watcher is None
