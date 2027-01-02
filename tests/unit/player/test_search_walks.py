"""T-863: where no ground is known the search first walks each way for a while. In many games the
view moves along only once the player has walked to the middle of it, which random presses
hardly ever do, and only a view that moves shows how a game counts its ground. The room is made
up (``room_game``)."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from room_game import ROOM_MAP, SIZE, VIEW_X, Rooms
from spike_game import MAP as SPIKES
from spike_game import NOBODY, Spikes

from ai_goblin_gamer.adapters import SharesStates, StateHandle
from ai_goblin_gamer.core import Frame
from ai_goblin_gamer.player.practice_env import PracticeEnv
from ai_goblin_gamer.player.search import MANY, ROUND_MOVES, TRIES, WALK, WORTH_AHEAD, Search
from ai_goblin_gamer.understanding.ground import GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueSpec

STEPS = 0x28  # how far the player is from the middle of the view
FAR = 120  # frames: as long as the 30 moves it takes to walk there


class Lane(Rooms, SharesStates):
    """The view moves only while the player walks on from the middle of it, and the player
    begins at its edge. Left takes the player back."""

    def _do_advance_frames(self, count: int) -> None:
        held = self.held
        for _ in range(count):
            names = {button.name.split()[-1] for button in held}
            steps = self.ram[STEPS] + ("Right" in names) - ("Left" in names)
            there = steps > FAR
            self.ram[STEPS] = min(max(steps, 0), FAR)
            self.held = held if there else frozenset()
            super()._do_advance_frames(1)
        self.held = held

    def _do_give_state(self, handle: StateHandle) -> tuple[bytes, Frame]:
        ram, frame, place, shown = self.states[handle.id]
        places = b"".join(n.to_bytes(4, "little") for n in (*place, *shown))
        return ram + places, Frame(frame)

    def _do_take_state(self, contents: bytes, frame: Frame) -> StateHandle:
        x, y, *shown = (
            int.from_bytes(contents[k : k + 4], "little") for k in range(SIZE, SIZE + 16, 4)
        )
        handle = self._do_save_state()
        self.states[handle.id] = (contents[:SIZE], frame.number, (x, y), (shown[0], shown[1]))
        return handle


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(finder: GroundFinder, **more: ValueSpec) -> PracticeEnv:
    game = Lane()
    game.connect()
    game.take_over()
    the_map = replace(ROOM_MAP, values={**ROOM_MAP.values, **more})
    env = PracticeEnv(game, the_map, game.save_state(), ground=finder)
    env.reset(idle=0)
    return env


def spikes() -> PracticeEnv:
    game = Spikes()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, SPIKES, game.save_state())
    env.reset(idle=0)
    return env


def move(env: PracticeEnv, name: str) -> int:
    return [{b.name for b in held} for held in env.moves].index({f"P1 {name}"})


def waits(seen: object, heat: float) -> int:
    return 0


def test_ground_that_shows_only_after_a_walk_is_found_by_walking(pool: ThreadPoolExecutor) -> None:
    finder = GroundFinder(SIZE)
    env = copy_of(finder)
    search = Search([env.moment()], foe=NOBODY)
    while finder.counters()[0] is None and search.moves < 6 * TRIES * WALK:
        search.round([env], waits, pool)
    found = finder.counters()[0]
    assert found is not None
    assert found.address == VIEW_X


def walked(search: Search, env: PracticeEnv) -> list[int]:
    search._see_what_there_is(env)
    return [job.walk for job in search._plan(TRIES) if job.walk is not None]


def test_it_walks_each_way_and_only_while_no_ground_is_known() -> None:
    env = copy_of(GroundFinder(SIZE))
    search = Search([env.moment()], foe=NOBODY)
    ways = [{b.name for b in env.moves[move]} for move in walked(search, env)]
    assert sorted(map(sorted, ways)) == [["P1 Down"], ["P1 Left"], ["P1 Right"], ["P1 Up"]]
    assert len(search._plan(TRIES)) == TRIES  # they are among the round's tries
    with_ground = copy_of(GroundFinder(SIZE), xscrollLo=ValueSpec(VIEW_X, "|u1"))
    assert walked(search, with_ground) == []


def test_the_first_screen_is_walked_out_of_once_the_ground_is_known(
    pool: ThreadPoolExecutor,
) -> None:
    env = copy_of(GroundFinder(SIZE), xscrollLo=ValueSpec(VIEW_X, "|u1"))
    search = Search([env.moment()], foe=NOBODY)
    while search.best.moment.progress < 100 and search.moves < 2 * MANY * TRIES * ROUND_MOVES:
        search.round([env], waits, pool)
    assert search.best.moment.progress >= 100
    assert search.ahead == ROUND_MOVES  # in the first rounds, before any longer look


def test_a_walk_that_is_hit_is_over_where_no_hit_is_let() -> None:
    env = spikes()
    search = Search([env.moment()], foe=NOBODY, clean=True)
    search._see_what_there_is(env)
    search.many = True
    right = next(job for job in search._plan(TRIES) if job.walk == move(env, "Right"))
    reached, played = search._try(env, right, waits, lambda: False, lambda: None)
    assert reached is None  # a spike stands in the way, which has to be jumped over
    assert played < WALK


def test_it_walks_again_once_hits_are_let() -> None:
    env = spikes()
    search = Search([env.moment()], foe=NOBODY, clean=True)
    search._see_what_there_is(env)
    search.many = True
    right = next(job for job in search._plan(TRIES) if job.walk == move(env, "Right"))
    search._try(env, right, waits, lambda: False, lambda: None)  # a hit ends it
    search.let_hits()
    search.many = True
    assert [job for job in search._plan(TRIES) if job.walk is not None]


def test_a_walk_gives_the_best_place_it_came_by_though_it_ends_badly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai_goblin_gamer.player.search.ROUND_MOVES", 8)  # one spike, or two
    env = spikes()
    search = Search([env.moment()], foe=NOBODY)
    search._see_what_there_is(env)
    search.many, search.ahead = True, WORTH_AHEAD  # as far as it looks before a hit is taken
    right = next(job for job in search._plan(TRIES) if job.walk == move(env, "Right"))
    reached, played = search._try(env, right, waits, lambda: False, lambda: None)
    assert played < WALK  # the third spike ends the go
    assert reached is not None
    assert reached.moment.progress == 64  # it has lost least there
    assert reached.moment.health


def test_a_hard_place_is_walked_from_once_each_way(pool: ThreadPoolExecutor) -> None:
    # The emulator does the same every time: another walk the same way shows nothing more.
    env = copy_of(GroundFinder(SIZE), xscrollLo=ValueSpec(VIEW_X, "|u1"))
    search = Search([env.moment()], foe=NOBODY)
    search._see_what_there_is(env)
    search.many = True
    jobs = [job for job in search._plan(TRIES) if job.walk is not None]
    assert len(jobs) == 4
    for job in jobs:
        search._try(env, job, waits, lambda: False, lambda: None)
    assert [job for job in search._plan(TRIES) if job.walk is not None] == []


def test_a_lab_that_has_long_looked_walks_no_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ai_goblin_gamer.player.practice_env.GROUND_SEARCH", 0)
    env = copy_of(GroundFinder(SIZE))
    assert walked(Search([env.moment()], foe=NOBODY), env) == []
