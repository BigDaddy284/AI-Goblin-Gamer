"""T-786: the lab learns from its own best tries (self-imitation). A try's steps that turned
out better than the lab expected are remembered, and the learner is moved towards them again
later, so that a rare success (one try in a thousand past a hard jump, in the user's game) is
not lost among the failures."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.self_imitation import Memory

LAYERS, SIDE = 12, 84


Parts = tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.int64],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.bool_],
]


def rollout(rewards: list[list[float]], values: list[list[float]], ends: list[list[bool]]) -> Parts:
    """(steps, copies) arrays; each step's picture is filled with its step number and copy."""
    r = np.array(rewards, np.float32)
    steps, copies = r.shape
    seen = np.zeros((steps, copies, LAYERS, SIDE, SIDE), np.uint8)
    for t in range(steps):
        for n in range(copies):
            seen[t, n] = 10 * n + t
    moves = np.arange(steps * copies, dtype=np.int64).reshape(steps, copies) % 5
    return seen, moves, r, np.array(values, np.float32), np.array(ends, bool)


def test_a_finished_try_leaves_the_steps_that_beat_what_was_expected() -> None:
    memory = Memory(10, gamma=0.5)
    # returns from the end back: 4, 2, 1; expected 0, 5, 0: the middle step did worse.
    memory.add(*rollout([[0.0], [0.0], [4.0]], [[0.0], [5.0], [0.0]], [[False], [False], [True]]))
    assert len(memory) == 2
    pictures, moves, returns, _ = memory.sample(np.random.default_rng(0), 50)
    assert sorted({int(p[0, 0, 0]) for p in pictures}) == [0, 2]
    assert sorted(set(returns.tolist())) == [1.0, 4.0]
    assert set(moves.tolist()) == {0, 2}


def test_a_try_is_remembered_only_once_it_has_ended_even_across_rollouts() -> None:
    memory = Memory(10, gamma=1.0)
    memory.add(*rollout([[1.0], [1.0]], [[0.0], [0.0]], [[False], [False]]))
    assert len(memory) == 0
    memory.add(*rollout([[1.0]], [[0.0]], [[True]]))
    assert len(memory) == 3
    returns = memory.sample(np.random.default_rng(0), 100)[2]
    assert sorted(set(returns.tolist())) == [1.0, 2.0, 3.0]


def test_each_copy_keeps_its_own_try() -> None:
    memory = Memory(10, gamma=1.0)
    memory.add(*rollout([[1.0, 0.0]], [[0.0, 0.0]], [[True, False]]))
    assert len(memory) == 1
    memory.add(*rollout([[2.0, 3.0]], [[0.0, 0.0]], [[False, True]]))
    assert len(memory) == 3  # copy 1's try: 0 then 3, so both its steps returned 3
    returns = sorted(memory.sample(np.random.default_rng(1), 100)[2].tolist())
    assert set(returns) == {1.0, 3.0}


def test_when_full_a_bigger_surprise_takes_the_place_of_the_smallest() -> None:
    memory = Memory(2, gamma=0.0)
    memory.add(*rollout([[1.0], [2.0]], [[0.0], [0.0]], [[True], [True]]))
    memory.add(*rollout([[5.0]], [[0.0]], [[True]]))  # in place of the 1
    memory.add(*rollout([[1.5]], [[0.0]], [[True]]))  # smaller than both: not kept
    assert len(memory) == 2
    assert set(memory.sample(np.random.default_rng(0), 50)[2].tolist()) == {2.0, 5.0}


def test_a_step_learnt_since_makes_way_for_a_new_one() -> None:
    memory = Memory(1, gamma=0.0)
    memory.add(*rollout([[5.0]], [[0.0]], [[True]]))
    *_, kept = memory.sample(np.random.default_rng(0), 1)
    memory.reprioritise(kept, np.array([0.0], np.float32))  # the lab now expects as much
    memory.add(*rollout([[1.0]], [[0.0]], [[True]]))
    assert memory.sample(np.random.default_rng(0), 5)[2].tolist() == [1.0] * 5


def test_copies_coming_and_going_drop_their_unfinished_tries() -> None:
    memory = Memory(10, gamma=1.0)
    memory.add(*rollout([[1.0, 1.0, 1.0]], [[0.0] * 3], [[False] * 3]))
    memory.add(*rollout([[1.0, 1.0]], [[0.0] * 2], [[True, True]]))
    assert len(memory) == 2  # only the steps of the new rollout: the unfinished were dropped


def test_an_empty_memory_gives_nothing_to_learn_from() -> None:
    memory = Memory(5, gamma=0.9)
    assert len(memory) == 0
    pictures, moves, returns, kept = memory.sample(np.random.default_rng(0), 4)
    assert pictures.shape == (0, LAYERS, SIDE, SIDE)
    assert moves.shape == returns.shape == kept.shape == (0,)


@pytest.mark.parametrize("settings", [{"capacity": 0}, {"gamma": 1.5}, {"gamma": -0.1}])
def test_settings_that_make_no_sense_are_refused(settings: dict[str, float]) -> None:
    values = {"capacity": 5, "gamma": 0.9, **settings}
    with pytest.raises(InvalidValueError):
        Memory(values["capacity"], gamma=values["gamma"])  # type: ignore[arg-type]


def test_only_the_last_steps_of_a_long_try_are_looked_back_over() -> None:
    # A copy's unfinished try is held in memory; only its last ``look_back`` steps are, so
    # twelve copies on long tries do not fill the computer's memory.
    memory = Memory(100, gamma=1.0, look_back=3)
    memory.add(*rollout([[1.0]] * 5, [[0.0]] * 5, [[False]] * 4 + [[True]]))
    assert len(memory) == 3
    assert sorted(set(memory.sample(np.random.default_rng(0), 60)[2].tolist())) == [1.0, 2.0, 3.0]


def test_a_remembered_picture_is_a_copy_not_a_view_of_the_rollout() -> None:
    memory = Memory(5, gamma=1.0)
    parts = rollout([[1.0]], [[0.0]], [[True]])
    memory.add(*parts)
    parts[0][:] = 99
    assert int(memory.sample(np.random.default_rng(0), 1)[0][0, 0, 0, 0]) == 0


@pytest.mark.parametrize("look_back", [0, 2.5, True])
def test_a_look_back_that_makes_no_sense_is_refused(look_back: object) -> None:
    with pytest.raises(InvalidValueError, match="look_back"):
        Memory(5, gamma=0.9, look_back=look_back)  # type: ignore[arg-type]


def test_unfinished_tries_can_be_forgotten() -> None:
    # T-786 review: when the farm drops a rollout (a copy failed and was started again), the
    # copies' unfinished tries no longer join up with what comes next, so they are dropped.
    memory = Memory(10, gamma=1.0)
    memory.add(*rollout([[1.0]], [[0.0]], [[False]]))
    memory.drop_open()
    memory.add(*rollout([[1.0]], [[0.0]], [[True]]))
    assert len(memory) == 1
    assert memory.sample(np.random.default_rng(0), 5)[2].tolist() == [1.0] * 5
