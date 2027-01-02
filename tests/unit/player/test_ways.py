"""T-828: the best ways the search found, one of each search."""

from __future__ import annotations

from dataclasses import replace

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


def test_floors_on_which_nothing_was_gained_are_not_counted_to_the_user() -> None:
    """T-857: a game may show a scene between two floors, which is a place to the lab too."""
    at = [replace(moment(), progress=far) for far in (0.0, 50.0, 90.0, 90.0, 140.0, 180.0)]

    def way(hurt_by: tuple[float, ...]) -> Way:
        return Way((), 1.0, floor=at[-1], came_by=tuple(at[:-1]), hurt_by=hurt_by)

    assert (way((0.0,) * 6).unhurt, way((0.0,) * 6).walked) == (5, 4)
    hit_on_the_fourth = way((0.0, 0.0, 0.0, 0.0, 0.5, 0.5))
    assert (hit_on_the_fourth.unhurt, hit_on_the_fourth.walked) == (3, 2)
    assert way(()).walked == 0  # its health is not known
    # Floors by the game's own number, and no ground known: nobody can say.
    still = tuple(replace(at[0], progress=0.0) for _ in range(3))
    flat = Way((), 1.0, floor=still[-1], came_by=still[:-1], hurt_by=(0.0,) * 3)
    assert (flat.unhurt, flat.walked) == (2, None)
    assert replace(flat, far=5.0).walked == 0  # those two were scenes, and then it got on
    assert Way((), 1.0).walked == 0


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
