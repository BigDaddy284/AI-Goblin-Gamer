"""T-831: a floor that was got through is worked over, back from its end, for fewer hits. The
corridor is made up (``spike_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from spike_game import DOOR_EVERY, FULL, HEALTH, LEVEL, MAP, NOBODY, Spikes

import ai_goblin_gamer.player.backwards as backwards_module
import ai_goblin_gamer.player.search as search_module
from ai_goblin_gamer.player.backwards import Backwards
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv, _CountOff
from ai_goblin_gamer.player.rounds import Choose, Reached
from ai_goblin_gamer.player.search import HEALTH_WORTH, Search, worth
from ai_goblin_gamer.understanding.value_maps import ValueSpec

SCORE = 0x18
STEPS = DOOR_EVERY // 8  # moves from one door to the next: 32, the last one short of it


@pytest.fixture(autouse=True)
def _a_short_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backwards_module, "BACK_STEP", 4)  # one is only 33 moves long


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(seed: int = 0, game: Spikes | None = None) -> PracticeEnv:
    game = Spikes() if game is None else game
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state(), seed=seed)
    env.reset(at_start=True, idle=0)
    return env


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def plays(env: PracticeEnv) -> Choose:
    """A policy that knows the spikes and the doors. It goes by the picture alone, so what comes
    of a round does not hang on which copy asks first."""
    jump, open_it = move(env, *OVER), move(env, *UP)
    return lambda seen, heat: open_it if int(seen[-3].max()) == DOOR_EVERY - 2 else jump


def way(env: PracticeEnv, begin: Reached, *names: tuple[str, ...]) -> Reached:
    env.go_to(begin.moment)
    paid = begin.paid + sum(env.explore(move(env, *held))[1] for held in names)
    return Reached(env.moment(), paid, 7, begin.number)


WALK, OVER, UP = ("Right",), ("A", "Right"), ("Up",)
BLIND = (*[WALK] * 19, *[OVER] * (STEPS - 19), UP)  # into the first two spikes, not the others


def test_what_was_lost_on_the_way_is_counted() -> None:
    env = copy_of()
    for _ in range(12):
        env.explore(move(env, *WALK))
    assert env.moment().hurt == pytest.approx(16 / 24)
    held = env.moment()
    for _ in range(STEPS - 12):
        env.explore(move(env, *OVER))
    env.explore(move(env, *UP))
    assert env.health == 1.0  # full again, and still it was lost
    assert env.moment().hurt == pytest.approx(16 / 24)
    env.reset(at_start=True, idle=0)
    assert env.moment().hurt == 0
    env.go_to(held)
    assert env.moment().hurt == held.hurt


def scored() -> tuple[Spikes, PracticeEnv]:
    game = Spikes()
    env = copy_of(game=game)
    env._map = replace(
        MAP, values={**MAP.values, "score": ValueSpec(SCORE, "|u1")}, reward={"score": 1.0}
    )
    env.reset(at_start=True, idle=0)
    return game, env


def lost(game: Spikes, env: PracticeEnv, *moves: tuple[int, int]) -> list[float]:
    """The health lost so far, of 24, after each move that takes so much and gives points."""
    seen = []
    for health, points in moves:
        game.ram[HEALTH] -= health
        game.ram[SCORE] += points
        env.explore(0)
        seen.append(round(env.moment().hurt * 24, 6))
    return seen


def test_health_that_is_counted_off_for_points_is_no_hit() -> None:
    """A game does that at a level's end, bit by bit. (Was: any that went with points was none.)"""
    game, env = scored()
    # What it is shows after a few moves; what was held against the way till then is taken back.
    assert lost(game, env, *[(2, 5)] * 7) == [2, 4, 6, 0, 0, 0, 0]
    held = env.moment()
    game.ram[HEALTH] = 0  # all of it: so it was counted off
    assert lost(game, env, (0, 5), (0, 0), (0, 0)) == [0, 0, 0]
    game, env = scored()
    # also where the points come a move after
    assert lost(game, env, (2, 0), (2, 5), (2, 5), (2, 5), (2, 5), (2, 5))[-1] == 0
    env.go_to(held)
    assert lost(game, env, (2, 5), (2, 5), (6, 5)) == [0, 0, 0]
    game.ram[HEALTH] = 24  # full again, in the next place
    assert lost(game, env, (0, 0), (0, 0), (0, 0), (0, 0), (4, 0))[-1] == 4  # and then a hit


def test_what_stops_before_all_is_gone_was_no_count_off() -> None:
    """Whoever is held, or burns, and gets points all the while is being hit."""
    game, env = scored()
    assert lost(game, env, *[(2, 5)] * 5) == [2, 4, 6, 0, 0]
    assert lost(game, env, (0, 5), (0, 5), (0, 5)) == [0, 10, 10]
    assert lost(game, env, (2, 5)) == [12]


def test_points_got_before_do_not_let_off_the_hits_that_follow() -> None:
    game, env = scored()
    assert lost(game, env, *[(1, 5)] * 12)[-1] == 0
    assert lost(game, env, *[(2, 0)] * 4) == [0, 2, 4, 6]


class HitsBack(Spikes):
    """Whoever opens the door without having been hit is hit in that move, which gives points."""

    def _do_advance_frames(self, count: int) -> None:
        level, whole = self.ram[LEVEL], self.ram[HEALTH] == FULL
        super()._do_advance_frames(count)
        if self.ram[LEVEL] > level and whole:
            self.ram[HEALTH] -= 16
            self.ram[SCORE] += 5


def test_a_way_is_never_changed_for_a_worse_one(pool: ThreadPoolExecutor) -> None:
    """The hit that comes with points in the last move is one too, though it is not sure yet."""
    envs = [copy_of(seed, HitsBack()) for seed in range(4)]
    for env in envs:
        env._map = replace(
            MAP,
            values={**MAP.values, "score": ValueSpec(SCORE, "|u1")},
            reward={**MAP.reward, "score": 1.0},
        )
        env.reset(at_start=True, idle=0)
    begin = Reached(envs[0].moment(), 0.0, 1)
    end = way(envs[0], begin, *[WALK] * 5, *[OVER] * (STEPS - 5), UP)
    assert end.moment.passed == 1
    assert end.moment.hurt == pytest.approx(8 / 24)
    back, choose, rounds = Backwards(begin, end, seed=1), plays(envs[0]), 0
    while not back.over:
        back.round(envs, choose, pool)
        assert back.best.moment.hurt <= end.moment.hurt
        rounds += 1
        assert rounds < 40


class Burns(Spikes):
    """B gives points, and burns. The door leaves the health as it is."""

    def _do_advance_frames(self, count: int) -> None:
        level, health = self.ram[LEVEL], self.ram[HEALTH]
        super()._do_advance_frames(count)
        if self.ram[LEVEL] > level:
            self.ram[HEALTH] = health
        if any(b.name.endswith("B") for b in self.held) and self.ram[HEALTH] > 2:
            self.ram[HEALTH] -= 2
            self.ram[SCORE] += 5


def test_health_let_off_but_not_for_certain_makes_no_way_better(pool: ThreadPoolExecutor) -> None:
    env = copy_of(game=Burns())
    env._map = replace(
        MAP,
        values={**MAP.values, "score": ValueSpec(SCORE, "|u1")},
        reward={**MAP.reward, "score": 1.0},
    )
    env.reset(at_start=True, idle=0)
    begin = Reached(env.moment(), 0.0, 1)
    end = way(env, begin, *[WALK] * 5, *[OVER] * (STEPS - 5), UP)
    assert end.moment.hurt == end.moment.hurt_at_most == pytest.approx(8 / 24)
    back = Backwards(begin, end)
    back.round([env], plays(env), pool)
    back._along = [begin]
    # Six moves that burn, and through the door in the last of them.
    burning = way(env, begin, *[OVER] * (STEPS - 5), *[("B", "Right")] * 5, ("B", "Up"))
    held = burning.moment
    assert held.passed == 1
    assert held.hurt == 0
    assert held.hurt_at_most > end.moment.hurt
    job = replace(back._plan()[0], as_before=False, heat=1.0, stray=0.0)
    chosen = iter(held.moves[len(begin.moment.moves) :])
    waits = move(env, "Down")
    reached, _ = back._try(
        env, job, lambda seen, heat: next(chosen, waits), lambda: False, lambda: None
    )
    assert reached is None


def unsure(reached: Reached, let: float) -> Reached:
    """The same, with so much let off that may still turn out to be hits."""
    return replace(reached, moment=replace(reached.moment, off=_CountOff(let=let)))


def test_a_way_that_may_have_cost_more_is_worked_over_and_bettered(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of(seed) for seed in range(4)]
    begin = Reached(envs[0].moment(), 0.0, 1)
    end = way(envs[0], begin, *[WALK] * 5, *[OVER] * (STEPS - 5), UP)
    end = unsure(replace(end, moment=replace(end.moment, hurt=0.0)), 8 / 24)
    back, choose, rounds = Backwards(begin, end, seed=1), plays(envs[0]), 0
    while not back.over and rounds < 60:
        back.round(envs, choose, pool)
        rounds += 1
    assert back.best is not end
    assert back.best.moment.hurt_at_most == 0


def test_a_floor_is_judged_by_what_it_may_have_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_module, "FLOOR_TRIES", 3)
    begin = copy_of().moment()
    search = Search([begin])
    doubtful, fair = unsure(arrived(begin, 0.0), 0.8), arrived(begin, 0.2)
    search._arrived(doubtful)
    assert [r.moment for r in search.now] == [begin]  # searched again
    search._arrived(fair)
    assert search.now == (fair, doubtful)


def test_a_try_is_not_given_up_for_health_that_may_be_counted_off() -> None:
    game, env = scored()
    assert lost(game, env, (4, 0)) == [4]
    sure = []
    for health, points in ((0, 0), (0, 0), (2, 5), (2, 5), (0, 0), (0, 0), (1, 0)):
        lost(game, env, (health, points))
        sure.append(round(env.surely_hurt * 24, 6))
    assert sure == [4, 4, 4, 4, 4, 8, 9]


class CountsOff(Spikes):
    """The door opens once all the health left has been counted off, 4 a move, for points."""

    def _do_advance_frames(self, count: int) -> None:
        at_door = self.x % DOOR_EVERY == DOOR_EVERY - 2
        if at_door and self.ram[HEALTH] and any(b.name.endswith("Up") for b in self.held):
            self.ram[HEALTH] -= 4
            self.ram[SCORE] += 5
            self.frame += count
        else:
            super()._do_advance_frames(count)


def test_a_floor_that_ends_in_a_count_off_is_bettered_too(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed, CountsOff()) for seed in range(4)]
    for env in envs:
        env._map = replace(
            MAP,
            values={**MAP.values, "score": ValueSpec(SCORE, "|u1")},
            reward={**MAP.reward, "score": 1.0},
        )
        env.reset(at_start=True, idle=0)
    begin = Reached(envs[0].moment(), 0.0, 1)
    end = way(envs[0], begin, *[WALK] * 10, *[OVER] * (STEPS - 10), *[UP] * 5)
    assert end.moment.passed == 1
    assert end.moment.hurt == pytest.approx(8 / 24)  # one hit
    back, choose, rounds = Backwards(begin, end, seed=1), plays(envs[0]), 0
    while not back.over and rounds < 60:
        back.round(envs, choose, pool)
        rounds += 1
    assert back.best.moment.hurt == 0


def test_a_hit_that_comes_with_points_is_a_hit() -> None:
    """Someone beaten in the move that they hit back in. The search looked for such moves."""
    game, env = scored()
    assert lost(game, env, (9, 100), (0, 0), (0, 0), (2, 100)) == [9, 9, 9, 11]
    game, env = scored()  # held on to, which takes a little all the while
    assert lost(game, env, *[(1, 0)] * 3, (1, 50), *[(1, 0)] * 3)[-1] == 7


def test_the_way_is_worth_less_for_every_hit_on_it_also_those_healed_since() -> None:
    here = copy_of().moment()
    clean, hurt = Reached(here, 50.0), Reached(replace(here, hurt=0.5), 50.0)
    assert worth(clean) - worth(hurt) == pytest.approx(HEALTH_WORTH / 2)


def test_back_from_its_end_a_floor_is_got_through_without_a_hit(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(4)]
    begin = Reached(envs[0].moment(), 3.0, 1)
    end = way(envs[0], begin, *BLIND)
    assert end.moment.passed == 1
    assert end.moment.hurt == pytest.approx(16 / 24)
    back = Backwards(begin, end, seed=1)
    choose = plays(envs[0])
    rounds = 0
    while not back.over:
        assert back.round(envs, choose, pool) == []
        rounds += 1
        assert rounds < 60
    best = back.best
    assert best.moment.hurt == 0
    assert best.moment.passed == 1
    assert back.moves > 0
    # it is a way from the same beginning, move by move
    again = copy_of()
    paid = begin.paid
    for chosen in best.moment.moves:
        paid += again.explore(chosen)[1]
    assert again.moment().memory == best.moment.memory
    assert paid == pytest.approx(best.paid)


def test_a_way_without_a_hit_or_that_does_not_play_again_is_left_as_it_is(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of()]
    begin = Reached(envs[0].moment(), 0.0, 1)
    clean = way(envs[0], begin, *[OVER] * STEPS, UP)
    assert Backwards(begin, clean).over
    end = way(envs[0], begin, *BLIND)
    other = replace(end, moment=replace(end.moment, memory=b"another"))
    back = Backwards(begin, other)
    back.round(envs, lambda seen, heat: 0, pool)
    assert back.over
    assert back.best is other


def test_it_can_be_cut_and_goes_on_and_a_failed_copy_is_named(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(seed) for seed in range(2)]
    begin = Reached(envs[0].moment(), 0.0, 1)
    back = Backwards(begin, way(envs[0], begin, *BLIND), seed=2)
    choose = plays(envs[0])
    calls = 0
    while not back.over:
        before = back.moves
        assert (
            back.round(envs, choose, pool, enough=lambda b=before: back.moves > b)  # type: ignore[misc]
            == []
        )
        calls += 1
        assert calls < 5000
    assert back.best.moment.hurt == 0
    back = Backwards(begin, way(envs[0], begin, *BLIND), seed=2)
    envs[0]._adapter.broken = envs[1]._adapter.broken = True  # type: ignore[attr-defined]
    assert len(back.round(envs, choose, pool)) == 1  # the way is played by one
    assert not back.over
    moves = back.moves
    assert back.round([copy_of()], choose, pool, lambda: True) == []
    assert back.moves == moves  # told to stop


# --- the search goes floor by floor --------------------------------------------------------------


def arrived(moment: Moment, lost: float, moves: int = 3) -> Reached:
    further = replace(moment.here, passed=moment.here.passed + 1, sure=moment.here.sure + 1)
    return Reached(
        replace(moment, here=further, hurt=moment.hurt + lost, moves=moment.moves + (0,) * moves),
        10.0,
        5,
        0,
    )


def test_told_to_stop_or_cut_while_the_way_is_played(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    begin = Reached(envs[0].moment(), 0.0, 1)
    back = Backwards(begin, way(envs[0], begin, *BLIND))
    asked: list[int] = []

    def stop() -> bool:
        asked.append(1)
        return len(asked) > 10

    back.round(envs, plays(envs[0]), pool, stop)
    assert 0 < back.moves < 10
    calls = 0
    while back._to_play:  # cut at every moment kept, it goes on from there
        back.round(envs, plays(envs[0]), pool, enough=lambda: True)
        calls += 1
        assert calls < 20
    assert calls > 3
    assert back.moves < 10 + len(BLIND) + 1
    # the moments with nothing left to better are let go: from 96 on both hits have been taken
    assert [len(kept.moment.moves) for kept in back._along] == [0, 4, 8]


def test_of_the_ways_that_are_better_the_one_that_lost_least_is_taken() -> None:
    here = copy_of().moment()
    end = arrived(here, 0.9)
    back = Backwards(Reached(here, 0.0, 1), end)
    middle, least = arrived(here, 0.5), arrived(here, 0.2)
    back._judge([middle, least, arrived(here, 0.7)])
    assert back.best is least
    assert not back.over


def test_it_goes_back_in_longer_steps_when_nothing_is_better_and_not_for_ever() -> None:
    here = copy_of().moment()
    back = Backwards(Reached(here, 0.0, 1), arrived(here, 0.9))
    back._along = [Reached(here, 0.0, 1)] * 200
    left = []
    while not back.over:
        back._judge([])
        left.append(len(back._along))
    assert left[:4] == [199, 198, 196, 194]
    assert len(left) < 30
    back = Backwards(Reached(here, 0.0, 1), arrived(here, 0.9), most=1000)
    back.moves = 1000
    back._judge([arrived(here, 0.4)])
    assert back.over  # it has had its time; what it found stands
    assert back.best.moment.hurt == pytest.approx(0.4)


def test_a_try_with_no_health_left_has_not_got_there(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of()]
    begin = Reached(envs[0].moment(), 0.0, 1)
    back = Backwards(begin, way(envs[0], begin, *BLIND))
    back.round(envs, plays(envs[0]), pool)
    envs[0]._see_health = lambda: setattr(envs[0], "_health", 0.0)  # type: ignore[method-assign]
    back.best = replace(back.best, moment=replace(back.best.moment, hurt=9.0))
    job = replace(back._plan()[0], stray=0.0, as_before=False)
    assert back._try(envs[0], job, plays(envs[0]), lambda: False, lambda: None)[0] is None


def test_a_floor_got_through_with_hits_is_worked_over_and_gone_on_from(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of(seed) for seed in range(4)]
    walks, knows = move(envs[0], *WALK), plays(envs[0])
    # was: no foe known; now it would look for one before it works back (T-833)
    search = Search([env.moment() for env in envs], seed=3, foe=NOBODY)
    worked = 0
    for _ in range(400):
        before = search.moves
        # it finds its way by luck, walking into spikes; working back it plays well
        choose = knows if search.working_back else lambda seen, heat: walks
        search.round(envs, choose, pool)
        assert search.moves > before
        worked += search.working_back
        if search.best.moment.passed >= 3 and not search.working_back:
            break
    assert worked
    assert search.best.moment.passed >= 3
    assert search.best.moment.hurt == 0
    again = copy_of()
    paid = 0.0
    for chosen in search.best.moment.moves:
        _, pay, over = again.explore(chosen)
        paid += pay
        assert not over
    assert again.moment().memory == search.best.moment.memory
    assert paid == pytest.approx(search.best.paid)


def test_a_floor_still_full_of_hits_is_searched_again_and_the_best_way_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "FLOOR_TRIES", 3)
    begin = copy_of().moment()
    search = Search([begin])
    search.stuck = 4
    bad, better, worst = arrived(begin, 0.8), arrived(begin, 0.5), arrived(begin, 0.9)
    search._arrived(bad)
    assert search.best is bad  # to be seen at once, whatever is found later
    assert [r.moment for r in search.now] == [begin]  # from the floor's beginning again
    assert search.stuck == 0
    search._arrived(better)
    assert search.best is better
    search._arrived(worst)
    assert search.now == (better, bad, worst)
    assert search.best is better
    clean = arrived(better.moment, 0.1)
    search._arrived(clean)  # good enough at once
    assert search.now[0] is clean


def test_of_two_ways_the_one_that_got_a_place_further_is_taken() -> None:
    begin = copy_of().moment()
    search = Search([begin])
    near = arrived(begin, 0.3)
    far = arrived(arrived(begin, 0.4).moment, 0.4)
    search._arrived(near)
    search._arrived(far)
    search._arrived(near)
    assert search.best is far
    assert search.now[0] is far


def test_a_floor_that_is_not_got_through_again_is_gone_on_from_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(search_module, "AHEAD_MOST", 24)
    env = copy_of()
    search = Search([env.moment()])
    bad = way(env, search.now[0], *BLIND)
    search._arrived(bad)
    times = 0
    while search.now != (bad,):
        search._judge([])
        times += 1
        assert times <= search_module.GIVE_UP
    assert not search.over


def on_the_second_floor() -> tuple[Search, Reached]:
    begin = copy_of().moment()
    search, way_in = Search([begin], foe=NOBODY), arrived(begin, 0.0)
    search._arrived(way_in)
    assert search.now[0] is way_in
    return search, way_in


def gives_up(search: Search) -> None:
    """It gets a little further, and then nowhere for as often as it goes back."""
    further = replace(search.now[0], paid=search.now[0].paid + 50, number=77)
    search._judge([further])
    for _ in range(search_module.GIVE_UP):
        search._judge([])


def test_a_floor_it_is_stuck_on_is_begun_again_so_many_times() -> None:
    search, way_in = on_the_second_floor()
    for _ in range(search_module.AGAIN):
        gives_up(search)
        assert not search.over
        assert search.now == (way_in,)
        assert (search.stuck, search.ahead) == (0, search_module.ROUND_MOVES)
        assert search.best.paid == way_in.paid + 50  # what was found stays found
    gives_up(search)
    assert search.over


def test_a_floor_begun_again_can_still_be_gone_back_from() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search._judge([at(begin, 20.0 + 2 * n, memory=bytes([n])) for n in range(3)])
    search._judge([arrived(begin, 0.0), at(begin, 30.0, memory=b"beside")])
    for _ in range(search_module.AGAIN):  # every try from its beginning dies, every time
        assert search.now[0].moment.passed == 1
        for _ in range(search_module.GIVE_UP - 1):
            search._judge([])
        assert all(reached.moment.passed == 0 for reached in search.now)  # the floor before
        search._judge([])
        assert not search.over


def test_a_floor_searched_again_for_fewer_hits_stays_on_that_floor() -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)
    search._judge([at(begin, 20.0 + 2 * n, memory=bytes([n])) for n in range(3)])
    way_in = arrived(begin, 0.0)
    search._judge([way_in])
    search._arrived(arrived(way_in.moment, 0.5))
    for _ in range(search_module.GIVE_UP - 1):
        search._judge([])
        assert all(reached.moment.passed == 1 for reached in search.now)


def test_a_floor_may_be_got_through_the_second_time() -> None:
    search, way_in = on_the_second_floor()
    gives_up(search)
    won = arrived(way_in.moment, 0.0)
    search._judge([won])
    assert search.now[0] is won
    assert search.best is won


def test_every_floor_has_its_own_count_of_beginning_again() -> None:
    search, way_in = on_the_second_floor()
    for _ in range(search_module.AGAIN):
        gives_up(search)
    search._arrived(arrived(way_in.moment, 0.0))
    gives_up(search)
    assert not search.over


def test_on_the_first_floor_it_is_over_once_it_gives_up() -> None:
    search = Search([copy_of().moment()], foe=NOBODY)
    gives_up(search)
    assert search.over


def test_going_back_is_counted_by_the_floor_that_is_searched(pool: ThreadPoolExecutor) -> None:
    env = copy_of()
    search = Search([env.moment()])
    search._arrived(way(env, search.now[0], *BLIND))  # to be searched again
    search.stuck = 5
    jump = move(env, *OVER)
    search.round([env], lambda seen, heat: jump, pool)
    assert search.best.moment.passed == 1
    assert search.stuck == 0  # it is further on this floor than it was, if not than the best


def test_a_way_that_is_as_long_as_can_be_ends_the_searching_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    here = copy_of().moment()
    monkeypatch.setattr(search_module, "LONGEST", 1000)
    search = Search([here])
    bad = arrived(here, 0.8)
    search._arrived(bad)
    search._judge([at(here, 50.0, moves=(0,) * 1000)])
    assert search.now == (bad,)
    assert not search.over


def at(moment: Moment, paid: float, **now: object) -> Reached:
    return Reached(replace(moment, **now), paid, 99, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("worked_over", [False, True])
def test_a_beginning_that_is_already_lost_is_gone_back_from(worked_over: bool) -> None:
    begin = copy_of().moment()
    search = Search([begin], foe=NOBODY)  # was: none known (T-833, as above)
    before = [at(begin, 20.0 + 2 * n, memory=bytes([n])) for n in range(3)]
    search._judge(before)
    lost = arrived(begin, 0.2 if worked_over else 0.0)
    others = [at(begin, 30.0, memory=b"beside")]
    search._judge([lost, *others])
    if worked_over:
        assert search.working_back
        assert search._back is not None
        search._arrived(replace(lost, moment=replace(lost.moment, hurt=0.1)))
    assert not search.working_back
    assert search.now[0].moment.passed == 1
    for _ in range(search_module.GIVE_UP - 1):  # every try from there dies
        search._judge([])
    assert not search.over
    assert all(reached.moment.passed == 0 for reached in search.now)  # on the floor before


def test_a_floor_come_to_another_way_than_from_its_beginning_is_taken_as_it_is() -> None:
    begin = copy_of().moment()
    search = Search([begin])
    search._arrived(arrived(begin, 0.1))
    other = arrived(replace(arrived(begin, 0.2).moment, moves=(3, 3, 3)), 0.2)
    search._through(other)
    assert not search.working_back
    assert search.now[0] is other
