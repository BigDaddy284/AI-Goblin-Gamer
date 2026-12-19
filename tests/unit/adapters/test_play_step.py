"""T-760: the practice step on the adapter interface (hooks, the watcher, what it refuses)."""

from __future__ import annotations

from ai_goblin_gamer.core import Frame
from practice_adapter import PracticeAdapter


def test_frame_hooks_run_before_every_frame_of_a_play_step() -> None:
    adapter = PracticeAdapter(seed=3)
    adapter.connect()
    seen: list[int] = []
    adapter.add_frame_hook(lambda: seen.append(adapter.current_frame().number))
    start = adapter.current_frame().number
    adapter.play_step((), 4)
    assert seen == [start, start + 1, start + 2, start + 3]


def test_the_frame_watcher_is_told_of_a_play_step() -> None:
    adapter = PracticeAdapter(seed=3)
    adapter.connect()
    told: list[tuple[Frame, int]] = []
    adapter.watch_frames(lambda frame, count: told.append((frame, count)))
    start = adapter.current_frame().number
    adapter.play_step((), 7)
    assert told == [(Frame(start + 7), 7)]


def test_a_play_step_holds_only_the_buttons_given() -> None:
    held, plain = PracticeAdapter(seed=3), PracticeAdapter(seed=3)
    held.connect()
    plain.connect()
    button = sorted(held.capabilities.buttons, key=lambda b: b.name)[0]
    held.set_buttons([button])  # held from before: the step must let go of it
    held.play_step((), 10)
    plain.play_step((), 10)
    assert held.screen() == plain.screen()
