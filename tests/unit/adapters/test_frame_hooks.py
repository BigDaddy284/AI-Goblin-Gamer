from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Frame, InvalidValueError, NotConnectedError
from practice_adapter import PracticeAdapter


@pytest.fixture
def adapter() -> PracticeAdapter:
    a = PracticeAdapter(2)
    a.connect()
    return a


def test_hooks_run_before_every_frame_in_order(adapter: PracticeAdapter) -> None:
    seen: list[tuple[str, int]] = []
    adapter.add_frame_hook(lambda: seen.append(("first", adapter.current_frame().number)))
    adapter.add_frame_hook(lambda: seen.append(("second", adapter.current_frame().number)))
    assert adapter.advance_frames(3) == Frame(3)
    assert seen == [
        ("first", 0),
        ("second", 0),
        ("first", 1),
        ("second", 1),
        ("first", 2),
        ("second", 2),
    ]


def test_without_hooks_frames_advance_in_one_call(adapter: PracticeAdapter) -> None:
    calls: list[int] = []
    original = adapter._do_advance_frames

    def counting(count: int) -> None:
        calls.append(count)
        original(count)

    adapter._do_advance_frames = counting  # type: ignore[method-assign]
    adapter.advance_frames(5)
    assert calls == [5]
    adapter.add_frame_hook(lambda: None)
    adapter.advance_frames(3)
    assert calls == [5, 1, 1, 1]


def test_add_and_remove(adapter: PracticeAdapter) -> None:
    def hook() -> None:
        pass

    adapter.add_frame_hook(hook)
    assert adapter.frame_hooks == (hook,)
    with pytest.raises(InvalidValueError):
        adapter.add_frame_hook(hook)
    with pytest.raises(InvalidValueError):
        adapter.add_frame_hook("hook")  # type: ignore[arg-type]
    assert adapter.remove_frame_hook(hook)
    assert not adapter.remove_frame_hook(hook)
    assert len(adapter.frame_hooks) == 0


def test_hook_removing_itself_mid_advance(adapter: PracticeAdapter) -> None:
    runs: list[int] = []

    def once() -> None:
        runs.append(1)
        adapter.remove_frame_hook(once)

    adapter.add_frame_hook(once)
    adapter.advance_frames(4)
    assert runs == [1]


def test_hooks_cleared_on_connect(adapter: PracticeAdapter) -> None:
    adapter.add_frame_hook(lambda: None)
    adapter.disconnect()
    with pytest.raises(NotConnectedError):
        adapter.add_frame_hook(lambda: None)
    adapter.connect()
    assert adapter.frame_hooks == ()


def test_hook_errors_propagate(adapter: PracticeAdapter) -> None:
    def broken() -> None:
        raise InvalidValueError("hook failed")

    adapter.add_frame_hook(broken)
    with pytest.raises(InvalidValueError, match="hook failed"):
        adapter.advance_frames(2)
    assert adapter.current_frame() == Frame(0)
