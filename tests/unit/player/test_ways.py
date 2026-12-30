"""T-828: the best ways the search found, one of each search."""

from __future__ import annotations

import pytest
from spike_game import MAP, Spikes

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.ways import Way, Ways


def moment() -> Moment:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset()
    return env.moment()


def test_the_best_few_are_held_one_of_each_search() -> None:
    ways = Ways(2)
    fair, good, poor, best = (Way((), w, n) for n, w in ((1, 2.0), (2, 3.0), (3, 1.0), (4, 4.0)))
    assert ways.add(fair)
    assert ways.add(good)
    assert not ways.wants(1.0, 3)
    assert not ways.add(poor)
    assert ways.wants(4.0, 4)
    assert ways.add(best)
    assert list(ways.best) == [best, good]
    further = Way((), 3.5, 2)  # the same search, further on: in its place
    assert not ways.add(Way((), 2.5, 2))
    assert ways.add(further)
    assert list(ways.best) == [best, further]
    assert len(ways) == 2


def test_the_moments_are_those_of_every_way() -> None:
    one, two, three = moment(), moment(), moment()
    ways = Ways()
    assert not ways.moments
    ways.add(Way((one,), 1.0, 1))
    ways.add(Way((two, three), 2.0, 2))
    assert ways.moments == (two, three, one)


def test_what_is_no_way_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        Ways().add("a way")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        Ways(0)
