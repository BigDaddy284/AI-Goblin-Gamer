"""T-802: a game whose value map says nothing of how far along it is. The lab finds the byte
that counts the view's place by watching the picture, and practice pays for new ground by it.
The game here is made up for the test (a view sliding over a big room), and so is its map."""

from __future__ import annotations

from typing import Any

import pytest
from line_game import MAP, Line
from room_game import LIVES, MIRROR, ROOM_MAP, VIEW_X, VIEW_Y, Rooms

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.practice_env import (
    GROUND_RUN,
    GROUND_SEARCH,
    GROUND_SELDOM,
    GROUND_WATCH,
    LIFE_REWARD,
    SPOT_EVERY,
    Attempt,
    PracticeEnv,
    gained,
)
from ai_goblin_gamer.understanding.ground import GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap

STEP = 8  # Right slides the view 2 a frame, and a step holds a move for 4 frames


def teach(finder: GroundFinder, rounds: int = 4, **kind: Any) -> None:
    """Show the finder a made-up room's view moving and resting, as a copy at practice would."""
    game = Rooms(**kind)
    game.connect()
    path = finder.path()
    for held in (["P1 Right"], [], ["P1 Left"], [], ["P1 Down"], [], ["P1 Up"], []) * rounds:
        for _ in range(20):
            before, shown = game.read_memory("RAM", 0, finder.size), game.shown
            game.set_buttons(frozenset(b for b in game.capabilities.buttons if b.name in held))
            game.advance_frames(4)
            moved = (game.shown[0] - shown[0], game.shown[1] - shown[1])
            path.watch(moved, before, game.read_memory("RAM", 0, finder.size))


def room(finder: GroundFinder | None = None, **settings: Any) -> tuple[PracticeEnv, Rooms]:
    kind = {k: settings.pop(k) for k in ("still", "backwards") if k in settings}
    game = Rooms(**kind)
    game.connect()
    game.take_over()
    settings.setdefault("idle_steps", 10_000)
    env = PracticeEnv(game, ROOM_MAP, game.save_state(), ground=finder, **settings)
    env.reset()
    return env, game


def taught(**settings: Any) -> tuple[PracticeEnv, Rooms]:
    finder = GroundFinder(64)
    teach(finder, **{k: settings[k] for k in ("backwards",) if k in settings})
    return room(finder, **settings)


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def rewards(env: PracticeEnv, steps: int, *names: str) -> list[float]:
    return [env.step(move(env, *names))[1] for _ in range(steps)]


def test_until_the_ground_is_found_nothing_is_paid_for_it() -> None:
    env, _ = room()
    assert rewards(env, 10, "Right") == [0.0] * 10
    assert env.ground == (None, None)


def test_new_ground_is_paid_an_eighth_a_step_of_the_view() -> None:
    env, _ = taught()
    assert rewards(env, 5, "Right") == [STEP / 8] * 5
    along, up_down = env.ground
    assert along is not None
    assert up_down is not None
    assert (along.address, up_down.address) == (VIEW_X, VIEW_Y)


def test_going_back_over_old_ground_pays_nothing_and_costs_nothing() -> None:
    env, _ = taught()
    rewards(env, 5, "Right")
    assert rewards(env, 5, "Left") == [0.0] * 5
    assert rewards(env, 5, "Right") == [0.0] * 5
    assert rewards(env, 1, "Right") == [STEP / 8]


def test_what_was_given_up_is_known_until_it_is_won_back() -> None:
    env, _ = taught()
    assert env.behind == 0
    rewards(env, 5, "Right")
    rewards(env, 2, "Down")
    assert env.behind == 0
    rewards(env, 3, "Left")
    assert env.behind == 3 * STEP / 8  # as new ground is paid
    rewards(env, 1, "Up")
    assert env.behind == (3 * STEP + 4) / 8  # each way apart
    rewards(env, 3, "Right")
    rewards(env, 1, "Down")
    assert env.behind == 0


def test_a_way_on_that_leads_back_first_is_no_ground_given_up() -> None:
    """Stairs, or floors to and fro: what is new on them pays at once, wherever it is."""
    env, _ = taught()
    rewards(env, 5, "Right")
    rewards(env, 5, "Left")
    assert env.behind == 5 * STEP / 8
    assert rewards(env, 1, "Down") == [4 / 8]
    assert env.behind == 0  # from here on the way is measured
    rewards(env, 1, "Right")
    assert env.behind == STEP / 8


def test_past_the_start_new_ground_begins_the_other_way_too() -> None:
    env, _ = taught()
    rewards(env, 5, "Right")
    rewards(env, 9, "Left")
    assert env.behind == STEP / 8  # one more, and it is new


def test_ground_given_up_weighs_as_much_as_new_ground_pays_there() -> None:
    env, _ = taught()
    rewards(env, 5, "Right")
    rewards(env, 2, "Left")
    env._here.share = 0.5
    assert env.behind == 2 * STEP / 8 / 2
    env._here.placed = [False, True]  # where that is, is not known just now
    assert env.behind == 0


def test_where_no_ground_is_found_nothing_is_given_up() -> None:
    env, _ = room()
    rewards(env, 5, "Right")
    rewards(env, 3, "Left")
    assert env.behind == 0


def test_ground_the_other_way_from_the_start_counts_as_well() -> None:
    env, _ = taught()
    assert rewards(env, 3, "Left") == [STEP / 8] * 3
    assert rewards(env, 6, "Right") == [0.0] * 6  # back at the start and on to as far that way
    assert rewards(env, 1, "Right") == [STEP / 8]


def test_up_and_down_is_paid_beside_left_and_right() -> None:
    env, _ = taught()
    assert rewards(env, 2, "Down") == [4 / 8] * 2
    assert rewards(env, 1, "Right") == [STEP / 8]


def test_a_game_that_counts_its_view_backwards_is_paid_the_same() -> None:
    env, _ = taught(backwards=True)
    along = env.ground[0]
    assert along is not None
    assert (along.address, along.sign) == (MIRROR, -1)
    assert rewards(env, 3, "Right") == [STEP / 8] * 3
    assert rewards(env, 3, "Left") == [0.0] * 3


def test_the_ground_gained_is_told_with_the_try() -> None:
    env, _ = taught(max_steps=6)
    rewards(env, 5, "Right")
    _, _, done, attempt = env.step(move(env, "Left"))
    assert done is True
    assert attempt is not None
    assert attempt.progress == 5 * STEP
    assert env.progress == 0.0  # the next try has begun


def test_new_ground_keeps_a_try_going_and_none_lets_it_end() -> None:
    env, _ = taught(idle_steps=5)
    results = [env.step(move(env, "Right")) for _ in range(12)]
    assert not any(done for _, _, done, _ in results)
    results = [env.step(move(env)) for _ in range(5)]
    assert [done for _, _, done, _ in results] == [False] * 4 + [True]


def test_a_jump_of_more_than_64_is_not_ground() -> None:
    env, game = taught()
    rewards(env, 2, "Right")
    game.x += 100  # the game puts the view somewhere else
    assert rewards(env, 1, "Right") == [0.0]
    assert rewards(env, 1, "Right") == [STEP / 8]


def lose_a_life(env: PracticeEnv, game: Rooms) -> None:
    lives = game.ram[LIVES]
    for _ in range(40):
        done = env.step(move(env, "B"))[2]
        if done:
            assert game.ram[LIVES] == lives  # the next try began at a kept moment
            return
    raise AssertionError("the figure never got across")


def test_a_try_from_a_trouble_spot_is_paid_for_ground_beyond_where_the_spot_had_been() -> None:
    env, game = taught(seed=3)
    rewards(env, 3 * SPOT_EVERY + 10, "Right")  # moments at 20, 40 and 60 steps
    lose_a_life(env, game)
    assert env.spots == 1  # the moment at 40 steps: 30 before ground was last gained
    spot_x = game.x
    assert spot_x == 600 + 2 * SPOT_EVERY * STEP
    assert rewards(env, 4, "Left") == [0.0] * 4
    assert rewards(env, 4, "Right") == [0.0] * 4
    assert rewards(env, 2, "Right") == [STEP / 8] * 2


def test_a_spot_kept_before_the_ground_was_found_pays_nothing_for_ground() -> None:
    finder = GroundFinder(64)
    env, game = room(finder, seed=3)
    for _ in range(3 * SPOT_EVERY + 10):
        env.step(move(env, "A", "Right"))  # the score gained makes the death leave a spot
    lose_a_life(env, game)
    assert env.spots == 1
    teach(finder)  # found while a try from the spot is under way
    lose_a_life(env, game)  # the next try begins at the spot again, the ground now known
    assert env.ground[0] is not None
    assert game.x == 600 + 2 * SPOT_EVERY * STEP
    assert rewards(env, 3, "Right") == [0.0] * 3  # but where the spot was is not


def test_what_is_found_is_taken_up_when_the_next_try_begins() -> None:
    finder = GroundFinder(64)
    env, _ = room(finder, max_steps=6)
    teach(finder)
    assert rewards(env, 6, "Right") == [0.0] * 6  # the try under way stays as it began
    assert env.ground[0] is not None
    assert rewards(env, 2, "Right") == [STEP / 8] * 2


def test_the_lab_finds_the_ground_by_watching_its_own_practice() -> None:
    env, _ = room(max_steps=10_000)
    assert GROUND_RUN * 4 == GROUND_WATCH
    for _ in range(40):
        rewards(env, 20, "Right")
        rewards(env, 20)
        rewards(env, 20, "Left")
        rewards(env, 20)
    finder_says = env.finder.counters()[0] if env.finder is not None else None
    assert finder_says is not None
    assert finder_says.address == VIEW_X
    assert finder_says.agreed == finder_says.moving


def test_one_step_in_four_is_watched_in_runs_and_then_far_fewer() -> None:
    finder = GroundFinder(64)
    env, _ = room(finder, max_steps=100_000)
    rewards(env, 10 * GROUND_WATCH, "Right")
    assert finder.watched == 10 * GROUND_RUN
    teach(finder, rounds=GROUND_SEARCH // 160 + 1, still=True)  # long looked, nothing found
    watched = finder.watched
    assert watched >= GROUND_SEARCH
    rewards(env, 2 * GROUND_SELDOM, "Right")
    assert finder.watched - watched == 2 * GROUND_RUN


def test_once_both_ways_are_found_far_fewer_steps_are_watched_and_still_some() -> None:
    """Was: nothing more is watched (T-802). A find that stops keeping step could then never
    be let go, however wrong (T-807, from the fresh review)."""
    env, _ = taught(max_steps=100_000)
    assert env.finder is not None
    watched = env.finder.watched
    rewards(env, 2 * GROUND_SELDOM, "Right")
    assert env.finder.watched == watched + 2 * GROUND_RUN


def test_copies_share_what_one_of_them_found() -> None:
    finder = GroundFinder(64)
    first, _ = room(finder, max_steps=10_000)
    second, _ = room(finder, max_steps=4)
    for _ in range(40):
        rewards(first, 20, "Right")
        rewards(first, 20)
        rewards(first, 20, "Left")
        rewards(first, 20)
    rewards(second, 4)  # its try ends, and the next takes up what the first copy found
    assert rewards(second, 2, "Right") == [STEP / 8] * 2


def test_a_room_whose_view_never_moves_has_no_ground_to_find() -> None:
    env, _ = room(still=True, max_steps=10_000)
    for _ in range(40):
        rewards(env, 20, "Right")
        rewards(env, 20)
    assert env.finder is not None
    assert env.finder.watched >= 10 * GROUND_RUN
    assert env.finder.counters() == (None, None)
    assert env.ground == (None, None)


def test_a_map_with_its_own_ground_is_left_to_it() -> None:
    game = Line()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset()
    assert env.finder is None
    assert env.ground == (None, None)
    assert env.step(move(env, "Right"))[1] == 1.0  # the map's own ground, as before


def test_a_picture_too_small_to_tell_finds_nothing_and_breaks_nothing() -> None:
    values = {k: v for k, v in MAP.values.items() if k != "xscrollLo"}
    no_ground = ValueMap(values=values, reward={}, done=MAP.done)
    game = Line()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, no_ground, game.save_state(), idle_steps=10_000)
    env.reset()
    assert rewards(env, 3 * GROUND_WATCH, "Right") == [0.0] * (3 * GROUND_WATCH)
    assert env.finder is not None
    assert env.finder.watched == 0  # the picture could not tell, so nothing was learnt from it


def test_practice_with_found_ground_never_writes_memory() -> None:
    env, game = taught()
    rewards(env, 3 * SPOT_EVERY + 10, "Right")
    lose_a_life(env, game)
    rewards(env, 10, "Right")
    assert game.wrote is False


def test_a_finder_for_another_size_of_memory_is_refused() -> None:
    game = Rooms()
    game.connect()
    game.take_over()
    with pytest.raises(InvalidValueError):
        PracticeEnv(game, ROOM_MAP, game.save_state(), ground=GroundFinder(32))
    with pytest.raises(InvalidValueError):
        PracticeEnv(game, ROOM_MAP, game.save_state(), ground="a finder")  # type: ignore[arg-type]


# T-809: found ground is paid in full in every game. Was (T-806): paid by the share of tries in
# which the game's own values paid nothing, so not at all in a game with points. That taught
# the user's learner to stand near the start and gather points; a learner paid in full from
# its first minute got four times as far.


def scoring_try(env: PracticeEnv) -> None:
    """One try from the start with points in it, ended by a lost life."""
    env.step(move(env, "A"))
    while not env.step(move(env, "B"))[2]:
        pass


def test_a_try_after_many_that_scored_is_still_paid_in_full_for_ground() -> None:
    env, _ = taught(spots=False)
    for _ in range(5):
        scoring_try(env)
    assert rewards(env, 3, "Right") == [STEP / 8] * 3
    assert env.progress == 3 * STEP


def test_ground_and_points_of_one_step_are_both_paid() -> None:
    env, _ = taught(spots=False)
    scoring_try(env)
    points = rewards(env, 1, "A")[0]
    assert points > 0
    assert rewards(env, 1, "A", "Right") == [pytest.approx(points + STEP / 8)]


def test_ground_alone_keeps_a_try_going_in_a_game_with_points() -> None:
    env, _ = taught(spots=False, idle_steps=12)
    scoring_try(env)
    assert not any(env.step(move(env, "Right"))[2] for _ in range(30))


# T-807: from the fresh review.


def test_no_found_ground_is_paid_on_the_step_a_go_is_lost() -> None:
    """A game may put its view back as a life goes. Further from the start than the try had
    been, that would be paid as ground, and the lost life would cost less than it should."""
    env, game = taught(spots=False)
    rewards(env, 2, "Right")
    lives = game.ram[LIVES]
    before = env.progress

    def lose_a_life_and_put_the_view_back(count: int) -> None:
        Rooms._do_advance_frames(game, count)
        game.x -= 40
        game._count()
        game.ram[LIVES] = lives - 1

    game._do_advance_frames = lose_a_life_and_put_the_view_back  # type: ignore[method-assign]
    _, reward, done, attempt = env.step(move(env))
    assert done
    assert reward == LIFE_REWARD
    assert attempt is not None
    assert attempt.progress > before  # counted with the try as it was before


# T-810: how a try is counted: by how far it got, where the lab found the ground for it.


def test_a_try_with_the_ground_found_says_so_and_is_counted_by_how_far_it_got() -> None:
    env, _ = taught(max_steps=6)
    rewards(env, 5, "A", "Right")
    attempt = env.step(move(env))[3]
    assert attempt is not None
    assert attempt.ground == (VIEW_X, VIEW_Y)  # the bytes its distance was counted by
    assert attempt.score > 0
    assert gained(attempt, ROOM_MAP, (VIEW_X, VIEW_Y)) == (5.0 * STEP, True)


def test_a_try_counted_by_a_find_that_was_let_go_is_counted_by_its_points() -> None:
    """From the fresh review: a distance by a byte the lab no longer goes by says nothing."""
    attempt = Attempt(900.0, 50.0, 50, 0, lost_life=True, ground=(VIEW_X, VIEW_Y))
    assert gained(attempt, ROOM_MAP, (VIEW_X,)) == (50.0, False)
    assert gained(attempt, ROOM_MAP, ()) == (50.0, False)
    attempt = Attempt(900.0, 50.0, 50, 0, lost_life=True, ground=(VIEW_X,))
    assert gained(attempt, ROOM_MAP, (VIEW_X, VIEW_Y)) == (900.0, True)


def test_a_try_begun_before_anything_was_found_is_counted_by_its_points() -> None:
    env, _ = room(max_steps=6)
    rewards(env, 5, "A", "Right")
    attempt = env.step(move(env))[3]
    assert attempt is not None
    assert attempt.ground == ()
    assert gained(attempt, ROOM_MAP, (VIEW_X, VIEW_Y)) == (attempt.score, False)


def test_a_try_by_the_maps_own_ground_is_counted_by_it_as_before() -> None:
    attempt = Attempt(30.0, 500.0, 50, 0, lost_life=True)
    assert gained(attempt, MAP, ()) == (30.0, False)
