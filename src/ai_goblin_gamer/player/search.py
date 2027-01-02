"""The search (T-826): save the game, try the next moments many ways, keep the best, go on.

Practice from the start learns from what it happens to meet, and once the policy is sure of
its way it meets nothing new: it takes the same hits at the same places every time. The search
holds the few best moments reached so far instead, and all the copies play on from them side by
side: some as the policy would, the others with its moves drawn hotter and some held at random.
Of the moments that come of it the best are the next to go on from. What it finds is the lab's
own play from the user's starting point, move by move, and can be played in one go.

Nothing here knows anything about a game: a moment's worth is the places passed, what practice
pays for, and the health left where the value map says where that is.
"""

from __future__ import annotations

import itertools
import math
import threading
from collections import deque
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.core import InvalidValueError
from ai_goblin_gamer.player.backwards import Backwards
from ai_goblin_gamer.player.foe_hunt import FoeHunt
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import HEATS, STRAYS, TRIES, Choose, Reached, Strays, share_out
from ai_goblin_gamer.player.scout import Pair, Scout, Way
from ai_goblin_gamer.player.ways import HIT
from ai_goblin_gamer.understanding.foe import FoeHealth

__all__ = [
    "AHEAD_MOST",
    "CLEAN",
    "FLOOR_TRIES",
    "GIVE_UP",
    "HEALTH_WORTH",
    "KEPT",
    "OTHER_WAYS",
    "ROUND_MOVES",
    "TRIES",
    "WORTH_AHEAD",
    "WORTH_GOING_ON",
    "Reached",
    "Search",
    "best_of",
    "worth",
]

ROUND_MOVES = 24  # how far a round plays on: 1.6 seconds of play
AHEAD_MOST = 384  # and how far at most, when nothing nearer pays
KEPT = 8  # moments gone on from
STAYING = 2  # of those gone on from, how many stay in the running with what a round finds
# Pay: a round that gains less has gained nothing (12 pixels of ground). See ANY_POINTS too.
WORTH_GOING_ON = 1.5
PLACE_WORTH = 1000.0  # one place further is worth more than all that can be got in one
# All of the health, in pay: as much as 1,200 pixels of ground. (With 300 the search kept to its
# healthiest moments and hardly got on in 10 minutes; with 150 it got to the same place with 42
# of 48 health in under 3, and past it.)
HEALTH_WORTH = 150.0
# T-835: that is what a hit weighs in a round that looks this many moves ahead, or more. One that
# looks half as far weighs it twice, and so on: first a way without a hit is looked for, and one
# is taken only where a longer look has found no other. (In trials a floor with a foe at its end
# cost 8 and 17 of 48 health with this and OTHER_WAYS, 28 and 35 with this alone.)
WORTH_AHEAD = 192
# Where there is a way on that only a hit bars, it does not look that far yet. It goes back a few
# rounds and comes at the place another way, so many times: who stands where is then different.
OTHER_WAYS = 3
# T-841: where a round finds nothing that pays it makes more tries before it is judged, so many
# times as many in all, and every round does until that place is left behind. (A foe at a floor's
# end that had cost 36 and 39 of 48 health was beaten for 2 to 5 with this and DEAR.)
MANY = 4
# T-841: without care a way on may cost so much of all the health at first, and twice as much each
# time the search has gone back since it last got on. (Else one try in a hundred that rushed past
# a foe, and has hardly any health to go on with, is what the search goes on from.)
DEAR = 0.125
FURTHER_ON = 20.0  # pay: only so much further is it another place, with other ways to it
# T-862: where points are all there is to gain any are getting on, be it one, and the next are
# another place. A foe beaten pays 1 at most, and there may be seconds between two.
ANY_POINTS = 0.1
SOONER = 3
# T-863: where no ground is known a round has a try for each way that holds it for so many moves.
# In many games the view moves along only once the player has walked to the middle of it, and
# only a view that moves shows how the game counts its ground. Once it is known a hard place has
# them too: else the first screen of such a game is one, as nothing pays until that is done.
WALK = 96
# All of the health of a foe that bars the way (T-833): as much as the player's own, so that blow
# for blow gains nothing. (With twice as much a trial's search swapped 47 of 48 for a win.)
FOE_WORTH = 150.0
LONGEST = 24_000  # moves: a search whose way is this long is over (27 minutes of play)
FLOORS_BEFORE = 3  # that a search which begins on a later one hunts on for a foe's health (T-846)
GIVE_UP = 8  # times in a row of going back with nothing new to show for it
# T-837: then a floor that was come to from another is begun again, so many times, before the
# search is over. (A new one begins at the starting point, and has all the floors before to do.)
AGAIN = 3
BACK_MOST = 20  # rounds
SCOUT_WAIT = 1.0  # seconds at a time, once the copies have tried enough
SCOUT_MORE = 8  # rounds of tries that the copies make at most while it looks
SCOUTED = 4  # times as far as a try of a round looks a graphics card (T-845)
ROUNDS_KEPT = 60  # to go back to, and where it began: up to 150 MB
# T-831: a floor (a new place) got through with hits is worked over (``Backwards``). When it has
# then still cost more than CLEAN of all the health it is searched again from its beginning, up
# to FLOOR_TRIES times in all, and the way that lost least is gone on from.
CLEAN = 0.25
# T-852: in a clean search a try that is hit is over, and to the graphics card a hit weighs this
# many times what it is worth: a twentieth of the health then costs more than a floor's ground.
CLEAN_CARE = 64.0
FLOOR_TRIES = 3
# A floor is worked over for no more moves than it took to find the way through, or this many.
BACK_LEAST = 50_000


def worth(reached: Reached, care: float = 1.0) -> float:
    """Places first, then pay, less all the health lost on the way (T-831; it was the health
    left, which says nothing of a floor once it is full again on the next), and what was taken
    off whoever bars the way, where the lab knows how to see that (T-833). With ``care`` the
    health lost weighs so many times more, and so does a place (T-835)."""
    return _worth(reached.moment, reached.paid, care)


def _worth(at: Moment | PracticeEnv, paid: float, care: float) -> float:
    lost = HEALTH_WORTH * care * at.hurt
    # Ground given up is still to be won back, and pays nothing then (T-836). Else a few points
    # got on the way back are worth more than the way on.
    return PLACE_WORTH * care * at.passed + paid - at.behind + FOE_WORTH * at.taken - lost


def one_ways(env: PracticeEnv) -> list[int]:
    """The moves that only go one way: Up, Down, Left and Right alone."""
    ways = ({"Up"}, {"Down"}, {"Left"}, {"Right"})
    words = [{button.name.split()[-1] for button in move} for move in env.moves]
    return [k for k, held in enumerate(words) if held in ways]


def _got(reached: Reached) -> float:
    """What it is worth, whatever it cost."""
    return worth(reached) + HEALTH_WORTH * reached.moment.hurt


def _on(reached: Reached) -> float:
    """How far it got: its pay, less the ground given up."""
    return reached.paid - reached.moment.behind


def _same(one: Reached, other: Reached) -> bool:
    return one.paid == other.paid and one.moment.memory == other.moment.memory


def best_of(found: Sequence[Reached], keep: int = KEPT, care: float = 1.0) -> list[Reached]:
    """The ``keep`` to go on from: three quarters of them by worth, with no more than a third
    from one parent, the rest by pay alone (a way on may have to cost some health). With
    ``care`` all of them by worth."""
    kept: list[Reached] = []

    def take(order: list[Reached], until: int, most: int) -> None:
        for reached in order:
            if len(kept) >= until:
                return
            siblings = sum(other.parent == reached.parent for other in kept)
            if siblings < most and not any(_same(reached, other) for other in kept):
                kept.append(reached)

    def by_worth(some: Sequence[Reached]) -> list[Reached]:
        return sorted(some, key=lambda reached: worth(reached, care), reverse=True)

    def by_pay(some: Sequence[Reached]) -> list[Reached]:
        return sorted(some, key=_on, reverse=True)

    take(by_worth(found), keep if care > 1 else max(1, keep * 3 // 4), max(2, keep // 3))
    alive = [reached for reached in found if reached.moment.health != 0]
    for rest in (alive, found):  # one with no health left goes on for a moment, and is lost
        take(by_worth(rest) if care > 1 else by_pay(rest), keep, keep)
    return kept


@dataclass(frozen=True)
class _Job:
    """One try of a round: from where, and how it strays from the policy."""

    reached: Reached
    rng: np.random.Generator
    heat: float = 1.0
    stray: float = 0.0
    way: Way | None = None  # the scout's, to be played as it is (T-845)
    walk: int | None = None  # the move that it holds all along (T-863)


class Search:
    """``foe``: the byte that is a foe's health, if the lab has found it; if not the search
    looks for it once it has got through a floor, and then goes by it. A floor got through with
    some of it left shows that it was something else, and it is looked for again."""

    def __init__(
        self,
        begin: Sequence[Moment],
        *,
        seed: int = 0,
        foe: FoeHealth | None = None,
        paid: float = 0.0,  # on the way to where it begins (T-840)
        scout: Scout | None = None,  # a graphics card's ways, where it plays the game (T-845)
        came_by: Sequence[Moment] = (),
        hunted: Collection[int] = (),
        clean: bool = False,
    ) -> None:
        """``came_by``: where the floors before the one it begins on began, first to last, on a
        way there: they show how to tell a fight that goes well before this one's has begun
        (T-846). ``hunted``: the floors where that showed nothing before. ``clean``: every floor
        is to be got through without a hit (T-852); one that no such way is found through is
        searched as ever, and the next without a hit again."""
        if not begin or not all(isinstance(moment, Moment) for moment in begin):
            raise InvalidValueError("a search begins from at least one Moment")
        self._rng = np.random.default_rng(seed)
        self._rounds = [[Reached(m, paid, n) for n, m in enumerate(begin[:KEPT])]]
        self._numbers = itertools.count(KEPT)
        self.ahead = ROUND_MOVES  # how far the next round plays on
        self.stuck = 0  # times in a row it has gone back with nothing new to show for it
        self.best = max(self._rounds[0], key=worth)  # the best moment of the search so far
        self.moves = 0  # played, by all the copies together
        self._seeds = itertools.count(seed)
        self.foe = foe
        self._hunt: FoeHunt | None = None  # under way, for a foe's health on the floor got through
        self._hunted = -1  # the last floor that was hunted on
        self._then: tuple[Reached, Reached, float] | None = None  # to work over after it
        self._back: Backwards | None = None  # the floor being worked over
        self._arrivals: list[Reached] = []  # the ways through this floor found so far
        self._floor = list(self._rounds[0])  # the moments this floor began at
        self._before: list[list[Reached]] = []  # the rounds that led to the first way through
        self._far = self.best  # the best of this floor since it was last begun
        self._since = 0  # the moves when it was
        self._again = 0  # times this floor was given up on and begun again
        self._led_here: list[list[Reached]] = []  # the rounds kept from before this floor
        # How far on this floor it has been, whatever that cost; and how far when it last
        # began to count the times below.
        self._most = self._place = _got(self.best)
        self._other_ways = 0  # times it went back to come at that place another way
        self.many = False  # whether that place has turned out hard: more tries a round (T-841)
        self._jobs: deque[_Job] = deque()  # of the round under way, still to be played
        self._found: list[Reached] = []  # what it has found so far
        self._scout = scout
        self.came_by = tuple(came_by)
        ends = [*self.came_by[1:], begin[0]]
        before = list(zip(self.came_by, ends, strict=False))[-FLOORS_BEFORE:]
        self._to_hunt = [pair for pair in before if pair[0].passed not in hunted]
        self.nothing_on: set[int] = set()  # the floors that a hunt found nothing on
        self._more = 0  # tries made while the scout was looking, in rounds' worth
        self._owed = self._made = 0  # tries that the round is judged by, and those made so far
        self.clean = clean
        self._hits_let = False  # on this floor: no way without one was found
        self.spoilt = False  # a floor was then got through with a hit: no more can be clean
        # The last place on this floor that only looks like an earlier one: how many had begun by
        # then, the rounds that led there, and the moments it began at (T-856).
        self._places = self.best.moment.places
        self._led_there: list[list[Reached]] = []
        self._there: list[Reached] = []
        self._pay, self._further = WORTH_GOING_ON, FURTHER_ON  # what it takes to get on (T-862)
        self._walks: list[int] = []  # the moves that go one way
        self._walked: set[int] = set()  # the moments, by their numbers, walked on from
        self._seeks = False  # whether no ground is known, and the lab looks for it
        self._first_look = False  # whether the last round paid, in points: this is the first since
        self._sooner = 0  # rounds in a row whose points came in half the time looked ahead
        self._scouted_well = False  # whether a way of the last look's came out: it owes no more

    @property
    def over(self) -> bool:
        long = min(len(r.moment.moves) for r in self._rounds[-1]) >= LONGEST
        return self.stuck >= GIVE_UP or long or len(self._far.moment.moves) >= LONGEST

    @property
    def now(self) -> tuple[Reached, ...]:
        """The moments the next round goes on from."""
        return tuple(self._rounds[-1])

    @property
    def got(self) -> float:
        """How far it has come since this floor was last begun, by what pays and whatever it
        cost: what it was worth."""
        return self._most

    @property
    def further(self) -> float:
        """How much more than that is getting on, in this game."""
        return self._further

    @property
    def unhurt(self) -> bool:
        """Whether a try that is hit is over now."""
        return self.clean and not self._hits_let

    def let_hits(self) -> None:
        """No way through this floor without a hit is found: begin it again, as any other. Where
        places have begun on it that only look like earlier ones, as all do once a game begins
        again, it is the last of them that is begun again: those before it were got through
        without a hit (T-856)."""
        self._hits_let = True
        self._walked = set()  # those that a hit ended may go on now
        if self._there:
            self._led_here, self._floor = self._led_there, self._there
        if self._scout is not None:
            self._scout.drop()  # it looks on from where the search no longer is
        self._made = self._owed = 0
        self._jobs.clear()
        self._found = []
        self._again = 0
        self._rounds = [*self._led_here, list(self._floor)]
        self._begin_floor(max(self._floor, key=worth))

    @property
    def care(self) -> float:
        """How many times more a hit weighs in this round than it is worth."""
        if self.unhurt:
            return CLEAN_CARE
        # A first look that is long only as points are far apart is no reason to take one (T-862).
        ahead = min(self.ahead, WORTH_AHEAD // 2) if self._first_look else self.ahead
        return max(1.0, WORTH_AHEAD / ahead)

    @property
    def working_back(self) -> bool:
        """Whether a floor that was got through is being worked over."""
        return self._back is not None

    @property
    def hunting(self) -> bool:
        """Whether it is looking for the byte that is a foe's health."""
        return self._hunt is not None

    def round(
        self,
        envs: Sequence[PracticeEnv],
        choose: Choose,
        pool: Executor,
        stop: Callable[[], bool] = lambda: False,
        moved: Callable[[int], object] = lambda n: None,
        enough: Callable[[], bool] = lambda: False,
    ) -> list[int]:
        """Play on once from the moments held; which of ``envs`` failed (what the others found
        counts). ``stop`` is asked at every move: told so, nothing more comes of the search.
        ``enough`` is asked before every try: told so, the round is left as it is, and the next
        call goes on with it, with whichever copies there are then (T-830). ``moved`` is told
        which of ``envs`` has made a move."""
        for env in envs:
            env.foe = self.foe
        if envs:
            self._see_what_there_is(envs[0])
        self._hunt_before()
        aside = self._hunt or self._back
        if aside is not None:
            before = aside.moves
            failed = aside.round(envs, choose, pool, stop, moved, enough)
            self.moves += aside.moves - before
            self._done_aside()
            return failed
        if not self._jobs and not self._scouting:
            self._made, self._owed = 0, TRIES * (MANY if self.many else 1)
            self._send_scout(envs)
            self._jobs.extend(self._plan(self._next_tries))
        counting = threading.Lock()

        def play(n: int, job: _Job) -> None:
            over = stop if job.way is not None else lambda: stop() or self._answered
            with counting:
                self._made += job.way is None
            reached, played = self._try(envs[n], job, choose, over, lambda: moved(n))
            with counting:
                self.moves += played
                if reached is None and job.way is None and self._answered:
                    self._made -= 1  # let go of, as the card's ways are to be played
                self._scouted_well |= job.way is not None and reached is not None
                if reached is not None:
                    self._found.append(reached)

        done = lambda: stop() or enough() or self._answered  # noqa: E731
        failed = share_out(self._jobs, envs, play, pool, done)
        if self._answered and not stop() and self._take_ways():
            return failed
        if not stop() and not self._jobs:
            found = self._found
            if not found and len(failed) == len(envs):
                return failed  # nothing was tried, so nothing is judged
            if self._scouted() or self._still_owes():
                return failed
            if not self.many and self._pays(found) is None:
                self.many = True  # what was found so far counts, with what more tries find
                self._owed = TRIES * MANY
                self._send_scout(envs)
                self._jobs.extend(self._plan(self._next_tries))
                return failed
            self._show_scout(found, envs)
            self._found = []
            self._judge(found)
        return failed

    def _see_what_there_is(self, env: PracticeEnv) -> None:
        """What it takes to get on in this game, as far as is known by now (T-862, T-863)."""
        points = env.points_only
        self._pay = ANY_POINTS if points else WORTH_GOING_ON
        self._further = ANY_POINTS if points else FURTHER_ON
        self._walks, self._seeks = one_ways(env), env.seeks_ground

    def _done_aside(self) -> None:
        """What a hunt, or working a floor over, has come to by now."""
        hunt, back = self._hunt, self._back
        if hunt is not None:
            if hunt.over:
                then, self._then = self._then, None
                self._hunt, self.foe = None, hunt.found
                if hunt.found is None:
                    self.nothing_on.add(self._hunted)
                if then is not None:  # else it was on a floor before this search's first
                    self._work_over(*then)
        elif back is not None:
            self._better(back.best)
            if back.over:
                self._arrived(back.best)

    def _hunt_before(self) -> None:
        """Begin a hunt for a foe's health on a floor before this search's first (T-846)."""
        if self._hunt is None and self._to_hunt:
            start, end = (Reached(moment, 0.0) for moment in self._to_hunt.pop())
            if self.foe is None and end.moment.health is not None:
                self._hunted = start.moment.passed
                self._hunt = FoeHunt(start, end, seed=next(self._seeds))

    # --- the scout (T-845) ----------------------------------------------------------------------

    @property
    def _scouting(self) -> bool:
        return self._scout is not None and self._scout.looking

    @property
    def _next_tries(self) -> int:
        """How many tries the copies still make: a look at the same time is worth more than most
        of those that are owed (T-848)."""
        return min(TRIES, self._owed) if self._scouting else self._owed - self._made

    def _still_owes(self) -> bool:
        """Whether nothing came of the look, so that the round is judged by all the tries of the
        copies' own; those still to be made are the next then."""
        if self._scouted_well or self._next_tries <= 0:
            return False
        self._jobs.extend(self._plan(self._next_tries))
        return True

    @property
    def _answered(self) -> bool:
        return self._scout is not None and self._scout.answered

    def _take_ways(self, wait: float = 0.0) -> bool | None:
        """Once the scout's look is over its ways are played next, in place of the tries that
        still wait, as it has seen very many more than they are (T-848). False where it has
        none, None where the look is not over."""
        assert self._scout is not None
        ways = self._scout.found(wait)
        if ways is None:
            return None
        if ways:  # those of a look before that still wait stay (T-861)
            self._jobs = deque(job for job in self._jobs if job.way is not None)
        for way in ways:
            rng = np.random.default_rng(0)  # not asked for anything
            self._jobs.append(_Job(way.begin, rng, way=way))
        return bool(ways)

    def look_meanwhile(self, env: PracticeEnv, seconds: float) -> None:
        """The search has to wait for so long: the card has all that time for one look, whose ways
        are played when it goes on (T-861; it stood idle). Not where the next round is none of
        the card's, or the search is over."""
        scout = self._scout
        if scout is None or not scout.ready or self._hunt or self._back or self.over:
            return
        if scout.answered:
            self._take_ways()
        elif not self._jobs and not self._found:  # no round is under way: this begins one
            self._made, self._owed = 0, TRIES * (MANY if self.many else 1)
            self._more, self._scouted_well = 0, False
        scout.drop()
        self._look(env, seconds)

    def _send_scout(self, envs: Sequence[PracticeEnv]) -> None:
        """Have it look for ways on from the moments held, further than the tries do."""
        self._more, self._scouted_well = 0, False
        self._look(envs[0])

    def _look(self, env: PracticeEnv, seconds: float = 0.0) -> None:
        if self._scout is not None and self._scout.ready:
            self._scout.look(
                self._rounds[-1],
                env,
                care=self.care,
                depth=min(AHEAD_MOST, SCOUTED * self.ahead),
                worths=(PLACE_WORTH, HEALTH_WORTH, FOE_WORTH),
                foe=self.foe,
                hard=self.many,
                least=seconds,
            )

    def _scouted(self) -> bool:
        """The round's own tries are made: whether there is more to it, the scout's ways or, until
        they are there, more tries."""
        if self._scout is None or not self._scout.looking:
            return False
        taken = self._take_ways(0.0 if self._more < SCOUT_MORE else SCOUT_WAIT)
        if taken is not None:
            return taken
        if self._more < SCOUT_MORE:
            self._more += 1
            self._jobs.extend(self._plan(TRIES))
        return True

    def _show_scout(self, found: Sequence[Reached], envs: Sequence[PracticeEnv]) -> None:
        """What the copies have played, for it to get ready by."""
        scout = self._scout
        if scout is None:
            return
        held = {reached.number: reached for reached in self._rounds[-1]}
        pairs: list[Pair] = [(held[r.parent], r) for r in found if r.parent in held]
        # Of a place that nothing came out of alive there is nothing to show.
        places = {before.moment.passed for before, _ in pairs}
        if places and (scout.wants or scout.wants_of(max(places))):
            scout.get_ready(pairs, envs[0])

    def _plan(self, count: int) -> list[_Job]:
        """The round's tries, from each moment held in turn: first from each of them as the
        policy would play, then ever more ways of its own. While no ground is known its first
        are a walk each way, and at a hard place there is one each way from each moment held."""
        held, rng = self._rounds[-1], self._rng
        ground = self._pay != ANY_POINTS  # else there is none to walk over
        walks: list[tuple[Reached, int]] = []
        if self._seeks and not self._made:
            walks = [(held[int(rng.integers(len(held)))], move) for move in self._walks]
        elif self.many and ground:  # from one of them after another, as it goes the same each time
            fresh = next((r for r in held if r.number not in self._walked), None)
            walks = [] if fresh is None else [(fresh, move) for move in self._walks]
        jobs = [
            _Job(reached, np.random.default_rng(0), walk=move) for reached, move in walks[:count]
        ]
        for n in range(count - len(jobs)):
            reached, own = held[n % len(held)], np.random.default_rng(int(rng.integers(2**63)))
            if n < len(held):
                jobs.append(_Job(reached, own))
            else:
                heat, stray = float(rng.choice(HEATS)), float(rng.choice(STRAYS))
                jobs.append(_Job(reached, own, heat, stray))
        return jobs

    def _try(
        self,
        env: PracticeEnv,
        job: _Job,
        choose: Choose,
        stop: Callable[[], bool],
        moved: Callable[[], object],
    ) -> tuple[Reached | None, int]:
        """Play on from the job's moment: where it got to, or None if it died on the way (or
        was told to stop), and how many moves it played. A long look is over where it first
        pays: what comes after that is for the next rounds to play well (T-835). A walk goes on
        to its end, and gives the best place that it came by: it may end in a pit (T-863)."""
        if job.way is not None:
            return self._try_way(env, job.way, stop, moved)
        care = self.care
        pays = max(worth(held, care) for held in self._rounds[-1]) + self._pay
        # As in ``_judge``: without care to get on at all pays, whatever it cost.
        on = max(map(_on, self._rounds[-1])) + self._pay
        seen, paid = env.go_to(job.reached.moment), job.reached.paid
        strays, before = Strays(job.rng, job.stray), self._hurt_before(job.reached)
        if job.walk is not None:
            self._walked.add(job.reached.number)
        got_on: Reached | None = None  # the best place that a walk came by
        env.watch_closely = WALK if self._seeks and job.walk is not None else 0
        for played in range(self.ahead if job.walk is None else WALK):
            if stop():
                return None, played
            if job.walk is None:
                move = strays.next(len(env.moves), lambda seen=seen: choose(seen, job.heat))  # type: ignore[misc]
            else:
                move = job.walk
            seen, pay, over = env.explore(move)
            paid += pay
            moved()
            if over or self._is_hit(env, before):
                return got_on, played + 1
            looked = (played + 1) % ROUND_MOVES == 0 and env.health != 0
            if looked and (
                _worth(env, paid, care) >= pays or (care == 1 and paid - env.behind >= on)
            ):
                if job.walk is None:
                    break
                here = Reached(env.moment(), paid, next(self._numbers), job.reached.number)
                if got_on is None or worth(here, care) > worth(got_on, care):
                    got_on = here
        if got_on is not None:
            return got_on, played + 1
        return Reached(env.moment(), paid, next(self._numbers), job.reached.number), played + 1

    def _try_way(
        self,
        env: PracticeEnv,
        way: Way,
        stop: Callable[[], bool],
        moved: Callable[[], object],
    ) -> tuple[Reached | None, int]:
        """Play a way of the scout's on the emulator's engine: that is what counts."""
        assert self._scout is not None
        env.go_to(way.begin.moment)
        paid, before = way.begin.paid, self._hurt_before(way.begin)
        for played, move in enumerate(way.moves):
            if stop():
                return None, played
            _, pay, over = env.explore(move)
            paid += pay
            moved()
            if over or self._is_hit(env, before):
                self._scout.came_out(not over)
                return None, played + 1
        self._scout.came_out(True)
        end = Reached(env.moment(), paid, next(self._numbers), way.begin.number)
        self._scout.got_to(way, end.moment)
        return end, len(way.moves)

    def _is_hit(self, env: PracticeEnv, before: float) -> bool:
        """Whether that ends the try: health that is counted off for points is no hit."""
        return self.unhurt and env.surely_hurt > before + HIT

    def _hurt_before(self, begin: Reached) -> float:
        """The health lost before this floor, on the way to ``begin``."""
        return (self._begun(begin) or begin).moment.hurt

    def _pays(self, found: list[Reached]) -> list[Reached] | None:
        """The best of what a round found, to go on from, or None if nothing of it pays."""
        held, care = self._rounds[-1], self.care

        def by(reached: Reached) -> float:
            return worth(reached, care)

        # The best gone on from stay in the running: a round's luck may be worse than theirs.
        kept = best_of([*found, *sorted(held, key=by, reverse=True)[:STAYING]], care=care)
        gain = max(map(by, kept)) - max(map(by, held))
        if care == 1:
            # There may be no way on without a hit: then to get on at all pays. It goes on from
            # those that did, and from none before the hit: with care again they would be liked
            # better, and what was gained lost at once.
            well, far = max(map(by, held)), max(map(_on, held))
            on = [r for r in found if max(by(r) - well, _on(r) - far) >= self._pay]
            # What rushed on and has no health left is no way on while there is a longer look.
            living = [r for r in on if r.moment.health != 0]
            on = living or (on if self.ahead >= AHEAD_MOST else [])
            # Nor is one that cost too much, unless it is through (T-841).
            most = max(held, key=by).moment.hurt + DEAR * 2**self.stuck
            floor = self._floor[0].moment.passed
            on = [r for r in on if r.moment.hurt <= most or r.moment.passed > floor]
            return best_of(on) if on else None
        return kept if gain >= self._pay else None

    def _judge(self, found: list[Reached]) -> None:
        """Go on from the best of what a round found, or see what bars the way."""
        kept = self._pays(found)
        if kept is not None:
            self.ahead, self._first_look = self._next_ahead(kept), self._pay == ANY_POINTS
            self._rounds.append(kept)
            if len(self._rounds) > ROUNDS_KEPT:
                del self._rounds[1]
            # One with no health left is most likely lost, only not yet over. It is gone on from
            # all the same (a game may count off what is left as a level ends), but it is no
            # find to keep (T-830).
            alive = [reached for reached in kept if reached.moment.health != 0]
            best = max(alive, key=worth, default=self._far)
            if worth(best) >= worth(self._far) + self._pay:
                self._far, self.stuck = best, 0
            most = max(map(_got, alive), default=self._most)
            if most >= self._most + self._pay:
                self._most, self.stuck = most, 0
            if most >= self._place + self._further:
                self._place, self._other_ways, self.many = most, 0, False
            points = self._pay == ANY_POINTS and best.moment.passed >= self.best.moment.passed
            points = points and _on(best) >= _on(self.best) + self._pay
            if points or worth(best) >= worth(self.best) + self._pay:
                self.best = best  # no foe is worth a hit, but points are all there is (T-862)
            self._see_place(best, alive)
            through = [r for r in alive if r.moment.passed > self._floor[0].moment.passed]
            if through:
                self._through(max(through, key=worth))
            elif self.over and self._arrivals:
                self._go_on()
            return
        self._barred(found)

    def _next_ahead(self, kept: Sequence[Reached]) -> int:
        """How far the round after one that paid looks: as near as can be where there is ground.
        Points come seconds apart: where there is nothing else it goes on looking as far as it
        took to get some, and half as far once they came sooner SOONER times in a row (T-862)."""
        if self._pay != ANY_POINTS:
            return ROUND_MOVES
        held = {reached.number: reached for reached in self._rounds[-1]}
        gained = max(map(_on, held.values())) + self._pay
        took = [
            len(reached.moment.moves) - len(held[reached.parent].moment.moves)
            for reached in kept
            if reached.parent in held and reached.number not in held and _on(reached) >= gained
        ]
        self._sooner = self._sooner + 1 if took and min(took) <= self.ahead // 2 else 0
        ahead = self.ahead
        if self._sooner >= SOONER:
            self._sooner, ahead = 0, ahead // 2
        return max(ROUND_MOVES, min(ahead, WORTH_AHEAD))

    def _see_place(self, best: Reached, alive: Sequence[Reached]) -> None:
        """Hold where the place began that the best of a round has come to."""
        places = best.moment.places
        if places > self._places:
            before = self._rounds[:-1]
            self._led_there = [*before[:1], *before[1:][-BACK_MOST:]]
            self._there = [r for r in alive if r.moment.places == places]
            self._places = places

    def _barred(self, found: list[Reached]) -> None:
        """Nothing of what a round found pays: come at the place another way, look further
        ahead, or go back."""
        self._first_look = False
        held = self._rounds[-1]
        got = max(map(_got, found), default=-math.inf)
        hits = got >= max(map(_got, held)) + self._pay  # are all that bars the way
        longer = 2 * self.ahead
        if longer == WORTH_AHEAD and hits and self._other_ways < OTHER_WAYS:
            self._other_ways += 1
            self.ahead = ROUND_MOVES
            self._back_up(2 * self._other_ways)
        elif found and longer <= AHEAD_MOST:
            self.ahead = longer
        else:
            self.ahead = ROUND_MOVES
            self.stuck += 1
            if self.stuck >= GIVE_UP and self._arrivals:
                self._go_on()  # this floor is not got through again: as well as it was, then
                return
            if (
                self.stuck >= GIVE_UP
                and not self.unhurt
                and self._again < AGAIN
                and self._floor[0].moment.passed
            ):
                self._again += 1
                self._rounds = [*self._led_here, list(self._floor)]
                self._begin_floor(max(self._floor, key=worth))
                return
            if self.stuck >= GIVE_UP and self.unhurt:
                self.let_hits()
                return
            self._back_up(min(BACK_MOST, 2 * self.stuck))

    def _back_up(self, most: int) -> None:
        """Go back to one of the rounds before: up to ``most`` of them, or one."""
        back = int(self._rng.integers(1, 2 + most))
        del self._rounds[max(1, len(self._rounds) - back) :]

    # --- floor by floor (T-831) ---------------------------------------------------------------

    def _better(self, found: Reached) -> None:
        if worth(found) > worth(self.best):
            self.best = found

    def _begun(self, end: Reached) -> Reached | None:
        """Of the moments the floor began at, the one that ``end`` was come to from; None if it
        was come to another way (from a round before them)."""
        moves = end.moment.moves
        before = [r for r in self._floor if r.moment.moves == moves[: len(r.moment.moves)]]
        return max(before, key=lambda begin: len(begin.moment.moves), default=None)

    def _through(self, end: Reached) -> None:
        """The floor was got through: work it over, and see first whether it shows how to tell
        a fight that goes well."""
        begin = self._begun(end)
        if begin is None:
            self._arrived(end)
            return
        most = max(BACK_LEAST, self.moves - self._since)
        if end.moment.spared:
            self.foe = None  # it bars no way, so it was not that: look again
        known = end.moment.health is not None  # the player's own, else it could be that
        if self.foe is None and known and self._hunted != begin.moment.passed:
            self._hunted, self._then = begin.moment.passed, (begin, end, most)
            self._hunt = FoeHunt(begin, end, seed=next(self._seeds))
            return
        self._work_over(begin, end, most)

    def _work_over(self, begin: Reached, end: Reached, most: float) -> None:
        """Back from its end, if it took any hits."""
        back = Backwards(begin, end, seed=next(self._seeds), most=most)
        if back.over:
            self._arrived(end)
        else:
            self._back = back

    def _arrived(self, end: Reached) -> None:
        """A way through the floor, as good as it gets: go on from it, or search again."""
        self._back = None
        self._better(end)
        self._arrivals.append(end)
        self._before = self._before or self._rounds
        begin = self._begun(end)
        lost = 0.0 if begin is None else end.moment.hurt_at_most - begin.moment.hurt
        if lost > CLEAN and len(self._arrivals) < FLOOR_TRIES:
            self._rounds = [list(self._floor)]
            self._begin_floor(max(self._floor, key=worth))
        else:
            self._go_on()

    def _go_on(self) -> None:
        """The next floor, from the ways through this one. The best is the first of them. The
        rounds before stay: a moment that is come to may be lost already, though nothing shows
        it yet, and then the search goes back past it."""

        def good(end: Reached) -> tuple[int, float, int]:
            return (-end.moment.passed, end.moment.hurt_at_most, len(end.moment.moves))

        ways = sorted(self._arrivals, key=good)
        before = self._hurt_before(ways[0])
        self._led_here = [*self._before[:1], *self._before[1:][-ROUNDS_KEPT + 2 :]]
        self._rounds = [*self._led_here, ways]
        beside = [r for r in self._before[-1] if r.moment.passed == ways[0].moment.passed]
        self._floor = [*ways, *beside]
        self._arrivals, self._before, self._again = [], [], 0
        if self._hits_let:
            self._hits_let = False
            self.spoilt |= ways[0].moment.hurt_at_most > before + HIT
        self.best = ways[0]
        self._begin_floor(ways[0])

    def _begin_floor(self, far: Reached) -> None:
        self.ahead, self.stuck, self._far, self._since = ROUND_MOVES, 0, far, self.moves
        self._most = self._place = _got(far)
        self._other_ways, self.many = 0, False
        self._places, self._led_there, self._there = far.moment.places, [], []
