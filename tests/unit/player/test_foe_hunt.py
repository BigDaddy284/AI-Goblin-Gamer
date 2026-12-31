"""T-833: the tries that show which byte is the health of who bars the way, and a search that
goes by it. The game is made up (``foe_game``)."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from foe_game import FOE, FOE_FULL, SHOWN, Guards
from spike_game import DOOR_EVERY, FULL, HEALTH, LEVEL, MAP

import ai_goblin_gamer.player.foe_hunt as hunt_module
import ai_goblin_gamer.understanding.foe as foe_module
from ai_goblin_gamer.player.foe_hunt import FoeHunt
from ai_goblin_gamer.player.practice_env import HELD, NEXT_FOE, PracticeEnv
from ai_goblin_gamer.player.rounds import Choose, Reached
from ai_goblin_gamer.player.search import (
    FLOORS_BEFORE,
    FOE_WORTH,
    HEALTH_WORTH,
    Search,
    best_of,
    worth,
)
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.value_maps import ValueMap

KNOWN = FoeHealth(FOE, FOE_FULL, 10, 3, 3)
STEPS = DOOR_EVERY // 8  # moves to the first door


@pytest.fixture(autouse=True)
def _a_short_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The way to the first door is 32 moves, a fight there some ten."""
    monkeypatch.setattr(foe_module, "HOLD", 20)
    monkeypatch.setattr(foe_module, "STAND", 5)
    monkeypatch.setattr(foe_module, "NEAR", 8.0)
    monkeypatch.setattr(foe_module, "AFTER", 2)
    monkeypatch.setattr(hunt_module, "EVERY", 2)
    monkeypatch.setattr(hunt_module, "BEFORE", (1, 8))
    monkeypatch.setattr(hunt_module, "LONG", 40)


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(game: Guards | None = None, game_map: ValueMap = MAP) -> PracticeEnv:
    game = Guards() if game is None else game
    game.connect()
    game.take_over()
    env = PracticeEnv(game, game_map, game.save_state())
    env.reset(at_start=True, idle=0)
    return env


def move(env: PracticeEnv, *names: str) -> int:
    wanted = frozenset(f"P1 {name}" for name in names)
    return next(i for i, m in enumerate(env.moves) if {b.name for b in m} == wanted)


def plays(env: PracticeEnv, *at_door: str) -> Choose:
    """A policy that knows the spikes, and at a door does the same thing all the time."""
    jump, there = move(env, "A", "Right"), itertools.cycle([move(env, name) for name in at_door])
    return lambda seen, heat: next(there) if int(seen[-3].max()) == DOOR_EVERY - 2 else jump


def won(env: PracticeEnv, begin: Reached) -> Reached:
    """A way through the first door: it knows when to hit."""
    env.go_to(begin.moment)
    for _ in range(STEPS):
        env.explore(move(env, "A", "Right"))
    for n in range(STEPS, STEPS + 14):
        env.explore(move(env, "B") if n % 8 in (2, 3, 5) else move(env, "Down"))
    env.explore(move(env, "Up"))
    for _ in range(9):
        env.explore(move(env, "A", "Right"))
    assert env.passed == 1
    return Reached(env.moment(), 0.0, 1, 0)


def test_the_health_of_who_bars_the_way_is_found_from_one_way_through(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of() for _ in range(4)]
    begin = Reached(envs[0].moment(), 0.0)
    hunt = FoeHunt(begin, won(envs[0], begin), seed=1)
    choose = plays(envs[0], "B", "Up", "Down")
    while not hunt.over:
        assert hunt.round(envs, choose, pool) == []
    assert hunt.found is not None
    assert (hunt.found.address, hunt.found.full) == (FOE, FOE_FULL)
    assert hunt.moves > 1000


def test_a_hunt_is_cut_short_and_goes_on_and_outlives_a_broken_copy(
    pool: ThreadPoolExecutor,
) -> None:
    games = [Guards() for _ in range(3)]
    envs = [copy_of(game) for game in games]
    begin = Reached(envs[0].moment(), 0.0)
    hunt = FoeHunt(begin, won(envs[0], begin), seed=1)
    choose, calls = plays(envs[0], "B", "Up", "Down"), 0
    games[1].broken = True
    asked = itertools.count()
    while not hunt.over and calls < 3000:
        # cut short after every few tries
        failed = hunt.round(envs, choose, pool, enough=lambda: next(asked) % 7 == 6)
        assert failed in ([], [1])
        calls += 1
    assert calls > 10
    assert hunt.found is not None
    assert hunt.found.address == FOE
    told = FoeHunt(begin, won(envs[0], begin))
    told.round(envs, choose, pool, stop=lambda: True)
    assert (told.moves, told.over) == (0, False)


def test_where_nothing_came_down_there_is_no_hunt(pool: ThreadPoolExecutor) -> None:
    env = copy_of()
    begin = Reached(env.moment(), 0.0)
    env.explore(move(env, "Right"))
    hunt = FoeHunt(begin, Reached(env.moment(), 0.0))
    hunt.round([env], plays(env, "Up"), pool)
    assert (hunt.over, hunt.found) == (True, None)


def test_a_way_that_does_not_play_again_the_same_shows_nothing(pool: ThreadPoolExecutor) -> None:
    env = copy_of()
    begin = Reached(env.moment(), 0.0)
    end = won(env, begin)
    other = replace(end, moment=replace(end.moment, memory=bytes(64)))
    hunt = FoeHunt(begin, other)
    hunt.round([env], plays(env, "Up"), pool)
    assert (hunt.over, hunt.found) == (True, None)


# --- what was taken off them ------------------------------------------------------------------


def test_what_is_taken_off_a_foe_is_counted_once() -> None:
    game = Guards()
    env = copy_of(game)
    env.foe = KNOWN
    still = move(env, "Down")

    def left(health: int) -> float:
        game.ram[FOE] = health
        env.explore(still)
        return round(env.taken * FOE_FULL)

    assert [left(n) for n in (40, 32, 36, 32, 24)] == [0, 8, 8, 8, 16]  # one that heals
    held = env.moment()
    assert held.taken == pytest.approx(16 / 40)
    assert [left(n) for n in (0, 0, 40, 30)] == [40, 40, 40, 40]  # not twice in one place
    env.go_to(held)
    assert env.taken == pytest.approx(16 / 40)
    assert [left(n) for n in (20, 254)] == [20, 40]
    for _ in range(int(NEXT_FOE) // 8 + 1):
        env.explore(move(env, "A", "Right"))
    assert [left(n) for n in (40, 30)] == [40, 50]  # another, further on
    env.reset(at_start=True, idle=0)
    assert env.taken == 0


def shown(game: Guards, env: PracticeEnv, *healths: int) -> list[int]:
    """What has been taken off, of 40, after each move with this much health to be seen."""
    taken = []
    for health in healths:
        game.ram[FOE] = health
        env.explore(move(env, "Down"))
        taken.append(round(env.taken * FOE_FULL))
    return taken


def test_a_later_foe_may_have_more_or_less_health() -> None:
    game = Guards()
    env = copy_of(game)
    env.foe = KNOWN
    shown(game, env, 0)
    fills = shown(game, env, *range(0, 57, 8), *[56] * HELD)  # past the 40 that is known
    assert set(fills) == {0}
    assert shown(game, env, 50, 42, 0) == [6, 14, 56]
    env.reset(at_start=True, idle=0)
    assert shown(game, env, 40, 24, *[40] * HELD, 24) == [0] + [16] * (HELD + 2)  # it healed
    env.reset(at_start=True, idle=0)
    assert shown(game, env, *[28] * HELD, 20) == [0] * HELD + [8]


def test_a_number_that_is_no_health_pays_nothing() -> None:
    game = Guards()
    env = copy_of(game)
    env.foe = KNOWN
    shown(game, env, 0)
    assert set(shown(game, env, *range(39, 0, -3))) == {0}  # it never stands still
    env.reset(at_start=True, idle=0)
    shown(game, env, 0)
    assert set(shown(game, env, *[8] * (HELD + 5), 0)) == {0}  # too little to bar the way


def test_at_a_new_place_it_is_counted_anew(pool: ThreadPoolExecutor) -> None:
    """Else a way through a floor from before the byte was known is worth less than one after."""
    env = copy_of()
    begin = Reached(env.moment(), 0.0)
    before = won(env, begin)
    env.foe = KNOWN
    after = won(env, begin)
    assert before.moment.taken == after.moment.taken == 0
    assert worth(before) == worth(after)
    rough = replace(before, moment=replace(before.moment, hurt=0.95), paid=9.0)
    assert best_of([rough, after], 1) == [after]


def test_a_moment_from_before_it_was_known_counts_from_what_was_left_then() -> None:
    game = Guards()
    env = copy_of(game)
    game.ram[FOE] = 24
    env.explore(move(env, "Down"))
    held = env.moment()
    assert (held.foe, held.taken) == (None, 0.0)
    env.foe = KNOWN
    env.go_to(held)
    game.ram[FOE] = 16
    env.explore(move(env, "Down"))
    assert env.taken == pytest.approx(8 / 40)


def test_a_fight_is_worth_what_it_takes_off_less_what_it_costs() -> None:
    game = Guards()
    env = copy_of(game)
    env.foe = KNOWN
    env.explore(move(env, "Down"))
    before = worth(Reached(env.moment(), 0.0))
    game.ram[FOE], game.ram[HEALTH] = 20, 18  # half of theirs for a quarter of one's own
    env.explore(move(env, "Down"))
    after = env.moment()
    assert worth(Reached(after, 0.0)) - before == pytest.approx(FOE_WORTH / 2 - HEALTH_WORTH / 4)
    assert FOE_WORTH <= HEALTH_WORTH  # blow for blow gains nothing


# --- a search that goes by it -----------------------------------------------------------------


def test_a_foe_whose_health_is_seen_is_beaten(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of(Guards(open_on=(3, 4))) for _ in range(4)]  # two beats in eight
    search = Search([envs[0].moment()], seed=5, foe=KNOWN)
    choose = plays(envs[0], "Up", "Down")
    for _ in range(12):
        search.round(envs, choose, pool)
        if search.best.moment.passed:
            break
    assert search.best.moment.passed == 1


@pytest.mark.parametrize("known", [True, False])
def test_only_a_search_that_sees_its_health_goes_on_from_a_hit(
    pool: ThreadPoolExecutor, known: bool
) -> None:
    envs = [copy_of(Guards(open_on=(3,))) for _ in range(4)]  # one beat in eight
    search = Search([envs[0].moment()], seed=2, foe=KNOWN if known else None)
    choose = plays(envs[0], "Up", "Down")
    for _ in range(8):  # the first of them take no hit for it (T-835)
        search.round(envs, choose, pool)
        if search.best.moment.memory[FOE] < FOE_FULL:
            break
    assert (search.best.moment.memory[FOE] < FOE_FULL) is known


def test_a_search_finds_it_on_the_first_floor_and_goes_by_it(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of() for _ in range(4)]
    search = Search([envs[0].moment()], seed=3)
    choose = plays(envs[0], "B", "Up", "Down")
    hunted = 0
    for _ in range(200):
        search.round(envs, choose, pool)
        hunted += search.hunting
        if search.foe is not None and not search.working_back:
            break
    assert hunted
    assert search.foe is not None
    assert search.foe.address == FOE
    assert not search.hunting
    search.round(envs, choose, pool)
    assert all(env.foe == search.foe for env in envs)
    assert search.moves > 1000


def test_without_the_players_health_there_is_no_hunt(pool: ThreadPoolExecutor) -> None:
    values = {name: value for name, value in MAP.values.items() if name != "health"}
    envs = [copy_of(game_map=replace(MAP, values=values)) for _ in range(4)]
    assert envs[0].health is None
    search = Search([envs[0].moment()], seed=3)
    choose = plays(envs[0], "B", "Up", "Down")
    for _ in range(60):
        search.round(envs, choose, pool)
        assert not search.hunting
        if search.best.moment.passed:
            break
    assert search.best.moment.passed


def test_a_find_that_a_floor_is_got_through_without_is_let_go(pool: ThreadPoolExecutor) -> None:
    """It is hunted for again there. (SHOWN is the player's own health, as it is drawn.)"""
    envs = [copy_of() for _ in range(4)]
    wrong = FoeHealth(SHOWN, FULL * 2, 10, 3, 3)
    search = Search([envs[0].moment()], seed=3, foe=wrong)
    choose = plays(envs[0], "B", "Up", "Down")
    for _ in range(60):
        search.round(envs, choose, pool)
        if search.foe != wrong:
            break
    assert search.foe is None
    assert search.hunting


def test_one_that_was_beaten_or_not_touched_is_kept() -> None:
    game = Guards()
    env = copy_of(game)
    env.foe = KNOWN
    for healths, spared in (((40, 24, 0), False), ((40,), False), ((40, 24), True)):
        env.reset(at_start=True, idle=0)
        shown(game, env, *healths)
        game.ram[LEVEL] += 1
        while not env.passed:
            env.explore(move(env, "Down"))
            game.ram[FOE] = healths[-1]
        assert env.moment().spared is spared


def test_a_floor_is_hunted_on_once(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(foe_module, "PAST", 10_000)  # nothing is ever sure
    begun = []

    class Counted(FoeHunt):
        def __init__(self, begin: Reached, end: Reached, *, seed: int = 0) -> None:
            begun.append(begin.moment.passed)
            super().__init__(begin, end, seed=seed)

    monkeypatch.setattr("ai_goblin_gamer.player.search.FoeHunt", Counted)
    envs = [copy_of() for _ in range(4)]
    search = Search([envs[0].moment()], seed=3)
    choose = plays(envs[0], "B", "Up", "Down")
    for _ in range(120):
        search.round(envs, choose, pool)
        if search.best.moment.passed >= 2:
            break
    assert search.foe is None
    assert begun
    assert len(begun) == len(set(begun))


# --- a search that begins on a later floor (T-846) ------------------------------------------------


def test_a_search_that_begins_on_a_later_floor_hunts_on_the_one_before(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of() for _ in range(4)]
    first = envs[0].moment()
    second = won(envs[0], Reached(first, 0.0)).moment
    search = Search([second], seed=3, paid=7.0, came_by=[first])
    choose = plays(envs[0], "B", "Up", "Down")
    search.round(envs, choose, pool)
    assert search.hunting
    for _ in range(20):
        search.round(envs, choose, pool)
        if not search.hunting:
            break
    assert search.foe is not None
    assert search.foe.address == FOE
    assert search.best.moment is second  # it begins where it was to begin
    assert search.best.paid == 7.0


def test_with_nothing_found_there_it_looks_on_the_floor_before_that(
    pool: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun: list[int] = []

    class Nothing(FoeHunt):
        def __init__(self, begin: Reached, end: Reached, *, seed: int = 0) -> None:
            begun.append(begin.moment.passed)
            assert end.moment.passed == begin.moment.passed + 1
            super().__init__(begin, begin, seed=seed)  # nothing came down on such a way

    monkeypatch.setattr("ai_goblin_gamer.player.search.FoeHunt", Nothing)
    envs = [copy_of() for _ in range(4)]
    moments = [envs[0].moment()]
    for passed in range(FLOORS_BEFORE + 1):
        moments.append(replace(moments[0], here=replace(moments[0].here, sure=passed + 1)))
    search = Search([moments[-1]], seed=3, came_by=moments[:-1])
    choose = plays(envs[0], "Up", "Down")
    for _ in range(FLOORS_BEFORE + 3):
        search.round(envs, choose, pool)
    last = moments[-1].passed
    assert begun == [last - 1 - n for n in range(FLOORS_BEFORE)]
    assert not search.hunting
    assert search.moves > 0  # and then it searches
    assert search.nothing_on == set(begun)
    # A later search does not look there again.
    begun.clear()
    later = Search([moments[-1]], seed=3, came_by=moments[:-1], hunted={last - 1, last - 3})
    for _ in range(FLOORS_BEFORE + 3):
        later.round(envs, choose, pool)
    assert begun == [last - 2]


def test_one_that_knows_it_already_or_can_not_tell_does_not_hunt(pool: ThreadPoolExecutor) -> None:
    envs = [copy_of() for _ in range(4)]
    first = envs[0].moment()
    second = won(envs[0], Reached(first, 0.0)).moment
    choose = plays(envs[0], "Up", "Down")
    for search in (
        Search([second], foe=KNOWN, came_by=[first]),
        Search([replace(second, health=None)], came_by=[first]),
        Search([second]),
    ):
        search.round(envs, choose, pool)
        assert not search.hunting
