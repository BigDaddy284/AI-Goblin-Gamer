"""T-828: the best ways the search found, and the learner that follows them."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

import ai_goblin_gamer.player.learner as learner_module
from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.learner import Learner, Rollout
from ai_goblin_gamer.player.policy import Policy
from ai_goblin_gamer.player.ways import Way, Ways

SIDE = 84


def way(moves: list[int], worth: float = 1.0, shade: int = 0, search: int = 0) -> Way:
    """Its picture before move n is filled with ``shade`` + 10 n + the colour's number."""
    pictures = np.zeros((len(moves), 3, SIDE, SIDE), np.uint8)
    for n in range(len(moves)):
        for colour in range(3):
            pictures[n, colour] = shade + 10 * n + colour
    return Way(pictures, np.array(moves, np.int64), worth, search)


def test_the_learner_sees_the_last_four_pictures_the_first_standing_in_before_there_are_four() -> (
    None
):
    seen = way([0, 1, 2, 3, 4]).seen(np.array([0, 1, 4]))
    assert seen.shape == (3, 12, SIDE, SIDE)
    shades = [[int(layer[0, 0]) for layer in picture] for picture in seen]
    assert shades[0] == [0, 1, 2] * 4
    assert shades[1] == [0, 1, 2] * 3 + [10, 11, 12]
    assert shades[2] == [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]


def test_the_best_few_are_held_one_of_each_search() -> None:
    ways = Ways(2)
    fair, good = way([1], 2.0, search=1), way([2], 3.0, search=2)
    poor, best = way([3], 1.0, search=3), way([4], 4.0, search=4)
    assert ways.add(fair)
    assert ways.add(good)
    assert not ways.wants(1.0, 3)
    assert not ways.add(poor)
    assert ways.wants(4.0, 4)
    assert ways.add(best)
    assert list(ways.best) == [best, good]
    further = way([2, 2], 3.5, search=2)  # the same search, further on: in its place
    assert not ways.add(way([2], 2.5, search=2))
    assert ways.add(further)
    assert list(ways.best) == [best, further]
    assert len(ways) == 2


def test_moves_are_drawn_from_every_way_with_what_was_seen_before_them() -> None:
    ways = Ways()
    ways.add(way([5, 6], 2.0))
    ways.add(way([7, 8, 9], 1.0, shade=100, search=1))
    seen, moves = ways.sample(np.random.default_rng(0), 200)
    assert (seen.shape, moves.shape) == ((200, 12, SIDE, SIDE), (200,))
    pairs = {(int(picture[-3, 0, 0]), int(move)) for picture, move in zip(seen, moves, strict=True)}
    assert pairs == {(0, 5), (10, 6), (100, 7), (110, 8), (120, 9)}


def test_a_draw_may_miss_a_short_way() -> None:
    ways = Ways()
    ways.add(way([5] * 25, 2.0))
    ways.add(way([7], 1.0, search=1))
    for seed in range(20):
        seen, moves = ways.sample(np.random.default_rng(seed), 2)
        assert (seen.shape, moves.shape) == ((2, 12, SIDE, SIDE), (2,))


def test_what_is_no_way_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        Way(np.zeros((2, 3, SIDE, SIDE), np.uint8), np.zeros(3, np.int64), 1.0)
    with pytest.raises(InvalidValueError):
        Way(np.zeros((0, 3, SIDE, SIDE), np.uint8), np.zeros(0, np.int64), 1.0)
    with pytest.raises(InvalidValueError):
        Ways().add("a way")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Ways(0)
    with pytest.raises(InvalidValueError):
        Ways().sample(np.random.default_rng(0), 1)


def rollout(policy: Policy, rng: np.random.Generator) -> Rollout:
    seen = rng.integers(0, 256, (4, 2, 12, SIDE, SIDE), np.uint8)
    flat = seen.reshape(-1, 12, SIDE, SIDE)
    moves, log_probs, values = policy.act(flat)
    return Rollout(
        seen,
        moves.reshape(4, 2),
        log_probs.reshape(4, 2),
        values.reshape(4, 2),
        np.zeros((4, 2), np.float32),
        np.zeros((4, 2), bool),
        seen[-1],
    )


def chances(policy: Policy, a_way: Way) -> npt.NDArray[np.float64]:
    at = np.arange(len(a_way.moves))
    return np.exp(policy.log_chance(a_way.seen(at), a_way.moves).astype(np.float64))


def test_a_learner_with_a_way_to_follow_comes_to_make_its_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(learner_module, "FOLLOW_BATCH", 16)  # quicker
    learner = Learner(Policy(5, seed=1), seed=1)
    a_way = way([3, 0, 4, 1])
    assert float(np.max(chances(learner.policy, a_way))) < 0.5
    learner.ways.add(a_way)
    rng = np.random.default_rng(2)
    for _ in range(40):  # an update follows it by itself
        learner.update(rollout(learner.policy, rng))
    assert float(np.min(chances(learner.policy, a_way))) > 0.6


def test_without_a_way_the_learner_learns_as_before() -> None:
    one, other = (Learner(Policy(5, seed=1), seed=1) for _ in range(2))
    rng = np.random.default_rng(2)
    played = rollout(one.policy, rng)
    one.update(played)
    other.follow()  # nothing to follow: nothing happens, not a draw of its luck either
    other.update(played)
    for mine, its in zip(one.policy.net.parameters(), other.policy.net.parameters(), strict=True):
        assert bool((mine == its).all())
