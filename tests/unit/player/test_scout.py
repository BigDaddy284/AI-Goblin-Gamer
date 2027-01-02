"""T-845: the search asks a graphics card for ways on, and goes by what a copy makes of them.
The corridor and the card are made up."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from made_card import EngineSpikes, MadeCard
from spike_game import LEVEL, MAP, NOBODY, Spikes, X

from ai_goblin_gamer.adapters.swift.swarm import Found
from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.player.practice_env import Picture, PracticeEnv
from ai_goblin_gamer.player.scout import (
    AGAIN,
    AGAIN_AFTER,
    EARLIER,
    KEPT_OF,
    LATE,
    LATE_BY,
    LONGER,
    MOVES_MOST,
    PAIRS_LEAST,
    PLACES,
    READY_MOST,
    SECONDS,
    Scout,
    Way,
    alike,
    kept,
)
from ai_goblin_gamer.player.search import (
    GIVE_UP,
    MANY,
    ROUND_MOVES,
    SCOUT_MORE,
    SCOUTED,
    TRIES,
    Reached,
    Search,
)
from ai_goblin_gamer.player.steered import FRAMES

GAME = Path("a game")


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(4) as pool:
        yield pool


def copy_of(kind: Callable[[], Spikes] = EngineSpikes) -> PracticeEnv:
    game = kind()
    game.connect()
    game.take_over()
    env = PracticeEnv(game, MAP, game.save_state())
    env.reset(at_start=True, idle=0)
    return env


def nothing(seen: Picture, heat: float) -> int:
    return 0


def searched(card: MadeCard, pool: ThreadPoolExecutor, rounds: int, **more: object) -> Search:
    envs = [copy_of() for _ in range(2)]
    scout = Scout(card, GAME)
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    for _ in range(rounds):
        search.round(envs, nothing, pool)
        if scout._readied is not None:
            scout._readied.result(30)
    scout.close()
    return search


def test_the_scouts_ways_are_gone_on_from(pool: ThreadPoolExecutor) -> None:
    card = MadeCard()
    search = searched(card, pool, 24)
    assert card.asked[:3] == ["open", "convert", "ends"]
    assert card.asked.count("beam") >= 2
    best = search.best.moment
    # Nobody who holds buttons at random gets over the spikes and through the doors so soon.
    assert best.passed >= 2
    assert best.hurt == 0


def test_it_looks_further_than_the_tries_do_and_longer_where_it_is_hard(
    pool: ThreadPoolExecutor,
) -> None:
    card = MadeCard()
    searched(card, pool, 12)
    assert card.depths[0] == SCOUTED * ROUND_MOVES
    assert max(card.seconds) in {SECONDS, SECONDS * LONGER}
    assert min(card.seconds) == SECONDS


def test_a_card_that_plays_the_game_another_way_is_not_asked(
    pool: ThreadPoolExecutor, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    card = MadeCard(other=X)
    search = searched(card, pool, 6)
    assert "beam" not in card.asked
    assert "is not used for this game" in caplog.text
    assert search.moves >= 5 * TRIES  # and it goes on without


def test_a_byte_that_nothing_is_judged_by_may_come_out_another_way(
    pool: ThreadPoolExecutor,
) -> None:
    card = MadeCard(other=0x300)
    searched(card, pool, 6)
    assert "beam" in card.asked


@pytest.mark.parametrize("at", ["open", "convert", "ends", "show", "beam"])
def test_a_card_that_fails_is_let_go_of_and_the_search_goes_on(
    pool: ThreadPoolExecutor, caplog: pytest.LogCaptureFixture, at: str
) -> None:
    caplog.set_level(logging.INFO)
    card = MadeCard(broken=at)
    search = searched(card, pool, 12)
    assert card.asked.count(at) == 1
    assert card.ended
    assert "goes on without the graphics card, for now: the driver fell over" in caplog.text
    assert search.moves >= 9 * TRIES


def test_copies_of_another_kind_are_no_use_to_a_card(pool: ThreadPoolExecutor) -> None:
    card, envs = MadeCard(), [copy_of(Spikes)]
    search = Search([envs[0].moment()], foe=NOBODY, scout=(scout := Scout(card, GAME)))
    for _ in range(3):
        search.round(envs, nothing, pool)
    scout.close()
    assert "beam" not in card.asked


def test_the_copies_go_on_trying_while_it_looks(pool: ThreadPoolExecutor) -> None:
    card, envs = MadeCard(), [copy_of() for _ in range(2)]
    scout = Scout(card, GAME)
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.round(envs, nothing, pool)
    while not scout.ready:
        search.round(envs, nothing, pool)
        assert scout._readied is not None
        scout._readied.result(30)
    card.go_on.clear()
    rounds, before = len(search._rounds), search.moves
    for _ in range(SCOUT_MORE + 3):
        search.round(envs, nothing, pool)
    assert search.moves - before >= SCOUT_MORE * TRIES * 10
    assert len(search._rounds) == rounds  # nothing is judged before its ways are there
    card.go_on.set()
    while scout.looking or search._jobs:
        search.round(envs, nothing, pool)
    assert search.best.moment.progress > 300
    scout.close()


def found_in_one(search: Search, envs: list[PracticeEnv], pool: ThreadPoolExecutor) -> int:
    """How many tries the round it is at is judged by."""
    judged, judge = [], search._judge

    def seen(found: list[Reached]) -> None:
        judged.append(len(found))
        judge(found)

    search._judge = seen  # type: ignore[method-assign]
    while not judged:
        search.round(envs, nothing, pool)
    search._judge = judge  # type: ignore[method-assign]
    return judged[0]


def judged_after(search: Search, envs: list[PracticeEnv], pool: ThreadPoolExecutor) -> int:
    """How many moves the round it is at takes until it is judged."""
    before = search.moves
    found_in_one(search, envs, pool)
    return search.moves - before


def test_a_round_is_over_as_soon_as_the_cards_ways_are_played(pool: ThreadPoolExecutor) -> None:
    # T-848: the card answers long before the copies are through with a long round's tries
    envs = [copy_of() for _ in range(4)]
    scout, _ = got_ready(MadeCard(), Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.many, search.ahead = True, 48
    assert judged_after(search, envs, pool) < TRIES * 48 / 2  # it was over 4 times TRIES * 48
    assert "1 of the 1 played" in scout.tell()
    scout.close()


class Empty(MadeCard):
    def beam(self, *given: Any, **how: Any) -> list[Found]:
        return []


@pytest.fixture
def no_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    """was: nothing. At a hard place some of the tries walk one way, into every spike (T-863)."""
    monkeypatch.setattr("ai_goblin_gamer.player.search.one_ways", lambda env: [])


@pytest.mark.usefixtures("no_walks")
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("useless", [False, True])
def test_with_no_way_that_comes_out_the_copies_make_all_their_tries(
    pool: ThreadPoolExecutor, useless: bool, many: bool
) -> None:
    # T-848: also those that were let go of as the answer came. Every way of the useless card's
    # ends the go; no try is long enough to.
    envs = [copy_of() for _ in range(4)]
    scout, _ = got_ready(MadeCard(useless=True) if useless else Empty(), Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.many, search.ahead = many, 19  # short of the third spike
    assert found_in_one(search, envs, pool) >= TRIES * (MANY if many else 1)
    assert search.stuck == 0
    scout.close()


@pytest.mark.usefixtures("no_walks")
def test_a_look_that_is_dropped_leaves_the_round_its_tries(pool: ThreadPoolExecutor) -> None:
    card, envs = MadeCard(), [copy_of() for _ in range(4)]
    scout, _ = got_ready(card, Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.many, search.ahead = True, 19
    card.go_on.clear()
    search.round(envs, nothing, pool, enough=lambda: bool(search._found))
    scout.pause()
    scout.resume()
    card.go_on.set()
    assert found_in_one(search, envs, pool) >= TRIES * MANY
    scout.close()


class Told(MadeCard):
    """Keeps which bytes tell one kind of moment from another, look by look."""

    def __init__(self) -> None:
        super().__init__()
        self.kinds: list[list[int]] = []

    def beam(self, ask: Any, *given: Any, **how: Any) -> list[Found]:
        self.kinds.append(ask["niche_at"][: ask["niches"]].tolist())
        return super().beam(ask, *given, **how)


def on_the_way(env: PracticeEnv) -> Reached:
    """Some way into the corridor, from where Left and Right both lead on."""
    env.reset(at_start=True, idle=0)
    right = next(k for k, held in enumerate(env.moves) if {b.name for b in held} == {"P1 Right"})
    for _ in range(5):
        env.explore(right)
    return Reached(env.moment(), 0.0)


def looked(scout: Scout, begin: Reached, env: PracticeEnv) -> None:
    scout.look([begin], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    assert scout.found(30)


def test_what_shows_the_players_place_is_found_afresh_for_each_look() -> None:
    # T-848: where a picture stops moving along, another byte shows it than did before
    card = Told()
    scout, env = got_ready(card, Clock())  # by tries from the wall, where Left leads nowhere
    looked(scout, on_the_way(env), env)
    assert card.kinds == [[X]]
    scout.close()


def test_what_showed_it_before_still_counts_where_nothing_does_now() -> None:
    card, env = Told(), copy_of()
    scout = Scout(card, GAME)
    begin = on_the_way(env)
    env.explore(0)
    scout.get_ready([(begin, Reached(env.moment(), 0.0))], env)
    assert scout._readied is not None
    scout._readied.result(30)
    env.reset(at_start=True, idle=0)
    looked(scout, Reached(env.moment(), 0.0), env)
    assert card.kinds == [[X]]
    scout.close()


def test_a_moment_the_card_cannot_play_on_from_says_nothing_of_the_place() -> None:
    class Halts(Told):
        def show(self, held: Any, pads: Any) -> Any:
            _, seen = super().show(held, pads)
            return np.full(len(held), FRAMES - 1), seen

    scout, env = got_ready(card := Halts(), Clock())
    looked(scout, on_the_way(env), env)
    assert card.kinds == [[]]
    scout.close()


def test_a_look_dropped_as_it_finds_the_place_is_never_begun() -> None:
    card, env = MadeCard(), copy_of()
    scout = Scout(card, GAME)
    show = card.show

    def dropped(held: Any, pads: Any) -> Any:
        scout.drop()
        return show(held, pads)

    card.show = dropped  # type: ignore[method-assign]
    scout.look([on_the_way(env)], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    scout._hand.submit(lambda: None).result(30)
    assert card.asked == ["show"]
    scout.close()


class Boasts(MadeCard):
    """Says of each of its ways that it got to a new place."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[list[int]] = []

    def beam(self, ask: Any, pads: Any, held: Any, ways: Any, **how: Any) -> list[Found]:
        self.seen.append(ways["seen"].tolist())
        found = super().beam(ask, pads, held, ways, **how)
        return [replace(way, sure=int(ways["sure"][way.begin]) + 1, through=True) for way in found]


def test_the_card_is_told_where_a_place_it_takes_for_new_is_none(pool: ThreadPoolExecutor) -> None:
    # T-848: it sees no picture, and takes one that goes dark and comes back for a new place
    card, envs = Boasts(), [copy_of()]
    scout, _ = got_ready(card, Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.ahead = 7  # so that the ways are too short to get to the door
    judged_after(search, envs, pool)
    assert search.best.moment.passed == 0
    judged_after(search, envs, pool)
    assert set(card.seen[0]) == {0}
    assert set(card.seen[1]) == {1}
    scout.close()


@pytest.mark.parametrize("last", [0, 1])
def test_where_a_way_did_get_to_a_new_place_the_card_goes_on_saying_so(last: int) -> None:
    card, env = Boasts(), copy_of()
    scout, _ = got_ready(card, Clock())
    here = env.moment()
    there = replace(here, here=replace(here.here, passed=1, sure=1))
    way = Way(Reached(here, 0.0), (0,), new=True)
    for end in [(there, here), (here, there)][last]:  # some of a look's ways get there
        scout.got_to(way, end)
    looked(scout, Reached(here, 0.0), env)
    looked(scout, Reached(there, 0.0), env)
    assert card.seen == [[0], [0]]
    scout.close()


def test_a_place_stays_seen_when_a_way_told_so_gets_further() -> None:
    card, env = Boasts(), copy_of()
    scout, _ = got_ready(card, Clock())
    here = env.moment()
    there = replace(here, here=replace(here.here, passed=1, sure=1))
    scout.got_to(Way(Reached(here, 0.0), (0,), new=True), here)
    scout.got_to(Way(Reached(here, 0.0), (0,)), there)  # through it, and to the next one
    looked(scout, Reached(here, 0.0), env)
    scout.forget_places()
    looked(scout, Reached(here, 0.0), env)
    assert card.seen == [[1], [0]]
    scout.close()


@pytest.mark.parametrize("more", [{"passed": 1}, {"between": True}])
def test_a_place_that_practice_is_not_sure_of_yet_is_not_said_to_be_seen(
    more: dict[str, Any],
) -> None:
    card, env = Boasts(), copy_of()
    scout, _ = got_ready(card, Clock())
    here = env.moment()
    not_yet = replace(here, here=replace(here.here, **more))
    scout.got_to(Way(Reached(here, 0.0), (0,), new=True), not_yet)
    looked(scout, Reached(here, 0.0), env)
    assert card.seen == [[0]]
    scout.close()


def test_ways_that_do_not_come_out_end_it(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    card = MadeCard()
    scout = Scout(card, GAME)
    scout.fits = True
    for n in range(KEPT_OF):
        assert scout.fits
        scout.came_out(n % 10 == 0)
    assert not scout.fits
    assert "did not come out" in caplog.text
    scout.close()


def test_it_is_shown_a_new_place_too(pool: ThreadPoolExecutor) -> None:
    card = MadeCard()
    search = searched(card, pool, 24)
    assert search.best.moment.passed >= 2
    assert card.asked.count("convert") >= 2


def test_a_look_that_is_dropped_is_stopped() -> None:
    card, env = MadeCard(), copy_of()
    scout = Scout(card, GAME)
    scout.fits = True
    card.go_on.clear()
    begin = Reached(env.moment(), 0.0)
    scout.look([begin], env, care=1.0, depth=8, worths=(1, 1, 1), foe=None)
    assert scout.looking
    assert scout.found() is None
    scout.drop()
    assert card.stopped
    assert not scout.looking
    assert scout.found() == []
    card.go_on.set()
    scout.close()


def test_a_moment_goes_over_without_its_picture() -> None:
    env = copy_of()
    moment = env.moment()
    state, memory = kept(moment)
    assert state == memory == moment.memory
    with pytest.raises(AdapterError):
        kept(replace(moment, state=replace(moment.state, contents=b"")))


def test_what_is_alike() -> None:
    here = np.zeros((4, 2048), np.uint8)
    there = here.copy()
    there[0, LEVEL] = 1  # what counts is another in one try
    there[:, 0x100:0x200] = 9  # and the stack says nothing
    plain, matters = alike(there, here, [LEVEL, X])
    assert plain == pytest.approx(1 - 1 / (4 * 1792))
    assert matters == 0.75


def test_a_look_dropped_before_it_began_is_never_begun() -> None:
    card, env = MadeCard(), copy_of()
    scout = Scout(card, GAME)
    held = threading.Event()
    scout._hand.submit(lambda: held.wait(30))  # the card is still busy with something else
    begin = Reached(env.moment(), 0.0)
    scout.look([begin], env, care=1.0, depth=4, worths=(1.0, 1.0, 1.0), foe=None)
    scout.drop()
    held.set()
    scout._hand.submit(lambda: None).result(30)
    assert card.asked == []


def test_it_tells_how_it_did_since_it_last_told(pool: ThreadPoolExecutor) -> None:
    card, env = MadeCard(), copy_of()
    scout = Scout(card, GAME)
    assert scout.tell() == ""
    begin = Reached(env.moment(), 0.0)
    for _ in range(2):
        scout.look([begin], env, care=1.0, depth=4, worths=(1.0, 1.0, 1.0), foe=None)
        assert len(scout.found(30) or []) == 1
    scout.came_out(True)
    scout.came_out(False)
    assert scout.tell() == (
        "The graphics card looked 2 times, at 1,234,000 frames a second (2,345,000 without "
        "the picking), and gave 2 ways; 1 of the 2 played did not end the go."
    )
    assert scout.tell() == ""
    scout.close()


# --- a card that hangs, and one that is wanted for something else ---------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


WORTHS = (1.0, 1.0, 1.0)


def tries_of(env: PracticeEnv, place: int = 0) -> list[tuple[Reached, Reached]]:
    """One try, as the copies make them; ``place``: said to be of that place."""
    env.reset(at_start=True, idle=0)
    begin = env.moment()
    for _ in range(3):
        env.explore(0)
    there = [
        Reached(replace(moment, here=replace(moment.here, sure=place)), 0.0)
        for moment in (begin, env.moment())
    ]
    return [(there[0], there[1])]


def got_ready(card: MadeCard, clock: Clock) -> tuple[Scout, PracticeEnv]:
    env = copy_of()
    scout = Scout(card, GAME, clock=clock)
    scout.get_ready(tries_of(env), env)
    assert scout._readied is not None
    scout._readied.result(30)
    assert scout.ready
    return scout, env


def test_a_look_that_is_never_answered_is_given_up_on(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    card.hangs = "beam"
    scout.look([Reached(env.moment(), 0.0)], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    clock.now = LATE * SECONDS + LATE_BY - 1
    assert scout.found() is None
    clock.now += 2
    assert scout.found() == []
    assert not scout.ready
    assert not scout.looking
    assert card.ended == 1
    assert "without the graphics card, for now: it did not answer" in caplog.text
    # and it is tried again some time later
    assert not scout.wants
    card.hangs = ""
    clock.now += AGAIN_AFTER
    assert scout.wants
    scout.get_ready(tries_of(env), env)
    assert scout._readied is not None
    scout._readied.result(30)
    assert scout.ready
    assert card.asked.count("open") == 2
    scout.close()


def test_getting_ready_that_never_ends_is_given_up_on() -> None:
    card, clock, env = MadeCard(), Clock(), copy_of()
    card.hangs = "convert"
    scout = Scout(card, GAME, clock=clock)
    scout.get_ready(tries_of(env), env)
    clock.now = READY_MOST - 1
    assert not scout.wants
    assert not scout.ready
    assert card.ended == 0
    clock.now += 2
    assert not scout.wants
    assert card.ended == 1
    assert not scout.ready
    clock.now += AGAIN_AFTER
    assert scout.wants
    scout.close()


def test_a_card_that_keeps_failing_is_left_alone() -> None:
    card, clock, env = MadeCard(broken="convert"), Clock(), copy_of()
    scout = Scout(card, GAME, clock=clock)
    times = 0
    while scout.wants:
        scout.get_ready(tries_of(env), env)
        assert scout._readied is not None
        scout._readied.result(30)
        times += 1
        clock.now += AGAIN_AFTER
    assert times == 1 + AGAIN
    scout.close()


def test_one_whose_ways_do_not_come_out_is_not_tried_again() -> None:
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    scout.look([Reached(env.moment(), 0.0)], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    for _ in range(KEPT_OF):
        scout.came_out(False)
    card.broken = "beam"
    scout.found(30)
    clock.now += 10 * AGAIN_AFTER
    assert not scout.wants
    assert not scout.ready
    scout.close()


def test_nothing_is_asked_while_it_is_paused() -> None:
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    asked = len(card.asked)
    scout.pause()
    assert not scout.ready
    assert not scout.wants
    scout.look([Reached(env.moment(), 0.0)], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    assert not scout.looking
    scout.get_ready(tries_of(env, 1), env)
    scout._hand.submit(lambda: None).result(30)
    assert len(card.asked) == asked
    scout.resume()
    assert scout.ready
    assert scout.wants_of(1)
    scout.close()


def test_pausing_breaks_off_getting_ready_and_it_is_made_ready_after() -> None:
    card, clock, env = MadeCard(), Clock(), copy_of()
    scout = Scout(card, GAME, clock=clock)
    begun, go_on, convert = threading.Event(), threading.Event(), card.convert

    def slow(held: object, pads: object) -> float:
        begun.set()
        assert go_on.wait(30)
        return convert(held, pads)  # type: ignore[arg-type]

    card.convert = slow  # type: ignore[method-assign]
    scout.get_ready(tries_of(env), env)
    assert begun.wait(30)
    scout.pause()
    go_on.set()
    assert scout._readied is not None
    scout._readied.result(30)
    assert card.asked == ["open", "convert"]  # the step it was at, and no further
    scout.resume()
    assert scout.wants
    scout.get_ready(tries_of(env), env)
    scout._readied.result(30)
    assert scout.ready
    assert not scout.wants
    # The same at a new place: it goes on as it was, and still wants to see that one.
    begun.clear()
    go_on.clear()
    scout.get_ready(tries_of(env, 1), env)
    assert begun.wait(30)
    scout.pause()
    go_on.set()
    scout._readied.result(30)
    scout.resume()
    assert scout.ready
    assert scout.wants_of(1)
    scout.close()


def test_what_waited_behind_a_question_never_answered_is_not_asked() -> None:
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    card.hangs = "beam"
    begin = Reached(env.moment(), 0.0)
    scout.look([begin], env, care=1.0, depth=4, worths=WORTHS, foe=None)
    while card.asked[-1] != "beam":
        time.sleep(0.005)
    scout.drop()
    old, asked = scout._hand, len(card.asked)
    scout.get_ready(tries_of(env, 1), env)
    clock.now = READY_MOST + 1
    assert not scout.ready
    assert scout._hand is not old
    done = threading.Event()
    old._queue.put(done.set)  # after what waited there: it is closed, but this is not asked
    time.sleep(0.2)
    assert len(card.asked) == asked
    scout.close()


def test_long_tries_are_shown_in_smaller_numbers() -> None:
    card, clock, env = MadeCard(), Clock(), copy_of()
    scout = Scout(card, GAME, clock=clock)
    long = [(a, replace(b, moment=replace(b.moment, moves=(0,) * 384))) for a, b in tries_of(env)]
    scout.get_ready(long * 64, env)
    assert scout._readied is not None
    scout._readied.result(60)
    assert PAIRS_LEAST <= card.shown[0] <= MOVES_MOST / 384
    scout.close()


def test_a_place_that_nobody_gets_out_of_alive_is_not_asked_about_again(
    pool: ThreadPoolExecutor,
) -> None:
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    search = Search([env.moment()], foe=NOBODY, scout=scout)
    (begin, end), (lost, _) = tries_of(env)[0], tries_of(env, 1)[0]
    search._rounds[-1] = [replace(begin, number=1), replace(lost, number=2)]
    for _ in range(3):
        search._show_scout([replace(end, number=3, parent=1)], [env])
        assert scout._readied
        scout._readied.result(30)
    assert card.asked.count("convert") == 1
    search._show_scout([replace(end, number=4, parent=2)], [env])  # and once one does
    assert scout._readied
    scout._readied.result(30)
    assert card.asked.count("convert") == 2
    scout.close()


def test_what_it_was_made_ready_for_before_is_part_of_it_again() -> None:
    card, clock = MadeCard(), Clock()
    scout, env = got_ready(card, clock)
    for place in range(1, PLACES + 3):
        scout.get_ready(tries_of(env, place) * 40, env)
        assert scout._readied is not None
        scout._readied.result(30)
        assert not scout.wants_of(place)
    assert card.shown[:3] == [1, 40 + 1, 40 + 1 + 20]  # every second
    assert card.shown[-1] <= 40 + PLACES * EARLIER
    assert scout.wants_of(0)  # and what is too long ago is forgotten
    scout.close()


# --- T-861: the card looks on while the learner has its turn -----------------------------------


def waiting(card: MadeCard, pool: ThreadPoolExecutor) -> tuple[Search, Scout, list[PracticeEnv]]:
    """A search whose card is at a look that is not over."""
    envs = [copy_of() for _ in range(2)]
    scout, _ = got_ready(card, Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    card.go_on.clear()
    search.round(envs, nothing, pool)
    assert scout.looking
    return search, scout, envs


def test_while_the_search_waits_the_card_has_all_that_time_for_one_look(
    pool: ThreadPoolExecutor,
) -> None:
    card = MadeCard()
    search, scout, envs = waiting(card, pool)
    search.look_meanwhile(envs[0], 60.0)
    assert scout.looking
    assert card.stopped  # the look it was at is given up for the longer one
    card.go_on.set()
    while scout.looking or search._jobs:
        search.round(envs, nothing, pool)
    assert card.seconds[-1] == 60.0
    assert search.best.moment.progress > 300  # and its ways are gone on from
    scout.close()


def test_a_look_that_would_take_longer_anyway_is_no_shorter_for_it(
    pool: ThreadPoolExecutor,
) -> None:
    card = MadeCard()
    search, scout, envs = waiting(card, pool)
    search.many = True
    search.look_meanwhile(envs[0], 20.0)
    card.go_on.set()
    while not scout.answered:
        time.sleep(0.005)
    assert card.seconds[-1] == SECONDS * LONGER
    scout.close()


def test_ways_that_wait_to_be_played_are_played_beside_those_of_the_long_look(
    pool: ThreadPoolExecutor,
) -> None:
    card = MadeCard()
    search, scout, envs = waiting(card, pool)
    card.go_on.set()
    while not scout.answered:
        time.sleep(0.005)
    search.look_meanwhile(envs[0], 60.0)
    while not scout.answered:
        time.sleep(0.005)
    assert card.seconds[-1] == 60.0
    found_in_one(search, envs, pool)
    assert "2 of the 2 played" in scout.tell()  # the made-up card gives one for each look
    scout.close()


def test_a_round_begun_by_the_long_look_has_its_tries_where_nothing_comes_of_it(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of() for _ in range(2)]
    scout, _ = got_ready(Empty(), Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.ahead = 19  # short of the third spike
    search.look_meanwhile(envs[0], 60.0)  # no round is under way
    assert found_in_one(search, envs, pool) >= TRIES
    assert not search.many  # what it found pays: the place is not a hard one
    scout.close()


def test_nothing_is_looked_for_meanwhile_by_a_search_that_goes_by_no_card(
    pool: ThreadPoolExecutor,
) -> None:
    envs = [copy_of()]
    Search([envs[0].moment()], foe=NOBODY).look_meanwhile(envs[0], 60.0)  # it has none
    card = MadeCard()
    scout, _ = got_ready(card, Clock())
    search = Search([envs[0].moment()], foe=NOBODY, scout=scout)
    search.stuck = GIVE_UP  # it is over: the next one begins elsewhere
    search.look_meanwhile(envs[0], 60.0)
    search.stuck = 0
    search._back = object()  # type: ignore[assignment]  # a floor is worked over, without the card
    search.look_meanwhile(envs[0], 60.0)
    assert not scout.looking
    scout.pause()
    search._back = None
    search.look_meanwhile(envs[0], 60.0)
    assert "beam" not in card.asked
    scout.close()
