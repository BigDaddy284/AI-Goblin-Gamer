"""T-824: a moment one practice copy kept can be passed to another. The engine is a made-up
one (``made_engine``), each copy a program of its own."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from made_engine import COMMAND, GAME, start_file

from ai_goblin_gamer.adapters import SharesStates, StateHandle
from ai_goblin_gamer.adapters.engine import EngineAdapter
from ai_goblin_gamer.adapters.nes_engine import RAM_SIZE
from ai_goblin_gamer.core import AdapterError, Button, GameId, InvalidValueError

RIGHT = Button("P1 Right")


def new_copy(folder: Path) -> EngineAdapter:
    path = folder / "game.nes"
    path.write_bytes(GAME)
    adapter = EngineAdapter(Path("good"), path, command=COMMAND)
    adapter.connect()
    return adapter


@pytest.fixture
def one(tmp_path: Path) -> Iterator[EngineAdapter]:
    adapter = new_copy(tmp_path)
    yield adapter
    adapter.close()


@pytest.fixture
def other(tmp_path: Path) -> Iterator[EngineAdapter]:
    adapter = new_copy(tmp_path)
    yield adapter
    adapter.close()


def now(adapter: EngineAdapter) -> tuple[object, ...]:
    screen = adapter.screen()
    assert screen.small is not None
    return (
        adapter.current_frame(),
        adapter.read_memory("RAM", 0, RAM_SIZE),
        screen.pixels,
        screen.small.tobytes(),
    )


def test_another_copy_goes_on_from_the_moment_as_the_first_would(
    one: EngineAdapter, other: EngineAdapter
) -> None:
    assert isinstance(one, SharesStates)
    one.play_step({RIGHT}, 9)
    kept, there = one.save_state(), now(one)
    given = one.give_state(kept)
    assert now(one) == there  # giving leaves the game where it was
    other.play_step({RIGHT}, 30)
    before = now(other)
    taken = other.take_state(given)
    assert now(other) == before  # taking in is not loading
    other.load_state(taken)
    assert now(other) == there
    one.play_step({RIGHT}, 5)
    other.play_step({RIGHT}, 5)
    assert now(other) == now(one)


def test_a_taken_state_is_a_kept_state_of_its_own(one: EngineAdapter, other: EngineAdapter) -> None:
    kept = one.save_state()
    given = one.give_state(kept)
    first, second = other.take_state(given), other.take_state(given)
    one.release_state(kept)
    other.release_state(first)
    with pytest.raises(InvalidValueError):
        other.load_state(first)
    other.load_state(second)
    assert now(other) == now(one)
    again = one.take_state(given)  # also back to where it came from
    one.load_state(again)


def test_the_history_comes_with_it(
    one: EngineAdapter, other: EngineAdapter, tmp_path: Path
) -> None:
    unknown = one.give_state(one.save_state())
    one.load_state_file(start_file(tmp_path / "start.State"))
    clean = one.give_state(one.save_state())
    other.load_state(other.take_state(clean))
    assert other.history == one.history
    assert other.history.clean_start
    other.load_state(other.take_state(unknown))
    assert not other.history.clean_start


def test_what_is_no_passed_state_of_this_game_is_refused(
    one: EngineAdapter, other: EngineAdapter
) -> None:
    kept = one.save_state()
    with pytest.raises(InvalidValueError):
        other.give_state(kept)  # not made there
    with pytest.raises(InvalidValueError):
        one.give_state(StateHandle("engine-99"))
    with pytest.raises(InvalidValueError):
        other.take_state(kept)  # type: ignore[arg-type]
    given = one.give_state(kept)
    with pytest.raises(InvalidValueError):
        other.take_state(replace(given, game=GameId("NES", "sha1", "0" * 40)))


@pytest.mark.parametrize("contents", [b"", b"\x01", b"\xff\xff\xff\xff", b"\x04\0\0\0abcd"])
def test_a_broken_state_is_an_error_and_the_copy_lives_on(
    one: EngineAdapter, other: EngineAdapter, contents: bytes
) -> None:
    given = replace(one.give_state(one.save_state()), contents=contents)
    with pytest.raises(AdapterError):
        other.take_state(given)
    other.play_step({RIGHT}, 4)
