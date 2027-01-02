"""One copy of the game being practised on (T-763): a move in; a small colour picture, a reward
and whether the attempt is over out.

The reward comes from the game's value map (``understanding.value_maps``) by rules that are
the same for every game: ground gained, score, a level further, a life lost. Nothing is ever
written to the game: an attempt starts by loading the user's starting point, and the only
other things asked of the emulator are the play step and a read of its main memory.

An attempt ends when a life is lost, when the map's own end rule comes true, after
``idle_steps`` steps in a row with nothing gained, or after ``max_steps``. The next attempt
then begins at once, so the picture given back with an ending is the new attempt's first.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import (
    EmulatorAdapter,
    PassedState,
    ScreenImage,
    SharesStates,
    StateHandle,
)
from ai_goblin_gamer.adapters.base import PLAY_STEP_MOST
from ai_goblin_gamer.adapters.small import SIDE, make_small
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import (
    LAG,
    GroundCount,
    GroundFinder,
)
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap

__all__ = [
    "GROUND_RUN",
    "GROUND_SEARCH",
    "GROUND_SELDOM",
    "GROUND_WATCH",
    "SIDE",
    "SPOTS_MOST",
    "SPOT_BEFORE",
    "SPOT_EVERY",
    "SPOT_HEAT",
    "SPOT_KEEP",
    "SPOT_STRIKES",
    "STACK",
    "START_SHARE",
    "WAY_SHARE",
    "Attempt",
    "Moment",
    "Picture",
    "PracticeEnv",
    "gained",
    "moves_for",
    "shrink",
]

Picture = npt.NDArray[np.uint8]
_Counts = tuple[GroundCount | None, GroundCount | None]
# where a try was, along x and along y: (its place, the furthest it had been), None if unknown

# Trouble spots (T-775): every SPOT_EVERY moves the emulator keeps the moment, in memory; the
# last SPOT_KEEP are held. When a life is lost, the latest of them that is at least SPOT_BEFORE
# moves before ground was last gained becomes a trouble spot; if there is none, no spot is
# made. (T-788; it was the oldest of the last three moments, 40 moves apart. A game may count
# a lost life long after the fatal move, 50 moves in the user's game, so a try from a spot
# often left a new spot from after the fatal move. Every try from such a spot dies, and
# leaves another like it.) A copy keeps its SPOTS_MOST latest spots; a new try begins at one
# of them, picked at random, or along a way found (below), unless the tries from the start
# have had less than START_SHARE of the moves played since there were any. (T-788; it was a
# share of the tries. A try from the start of a game may be twenty times as long as one from a
# spot, and then one move in twenty was practice at the trouble.)
SPOT_EVERY = 20
SPOT_KEEP = 8
SPOT_BEFORE = 30
SPOT_STRIKES = 3  # tries in a row from a spot that die soon with no more gained: dropped
SPOTS_MOST = 24
# About HOT_SHARE of the tries from a spot ask for their moves to be drawn adventurously, with
# SPOT_HEAT (T-789): a learner that is sure of the moves that fail at its trouble never tries
# others. On the stand, heat 2 got 1 try of 60 past the user's jump where 0 of 409 did without,
# and heat 4 none.
SPOT_HEAT = 2.0
HOT_SHARE = 0.5
START_SHARE = 0.5
# Along the ways the search found (T-828): of the moves that are not from the start WAY_SHARE
# begin at a moment of one of them, each as often as another. The game is then as it was on a
# good way through, where at a trouble spot it is as it was shortly before a death. (It took the
# place of T-821: to begin where a place began, which was not shown to help.)
WAY_SHARE = 0.75
STACK = 4  # the learner sees the last STACK pictures, each SIDE x SIDE, so that movement shows
FURTHEST_STEP = 64  # ground gained in one step beyond this is the game's doing: a new screen
# Ground the lab finds by itself (T-802), for a game whose map has none. While it looks, a
# copy has the finder watch GROUND_RUN steps on end out of every GROUND_WATCH; once the copies
# together have watched GROUND_SEARCH steps, or both ways are found, out of every
# GROUND_SELDOM (a way that is found late, a game that starts to scroll in a later level, is
# still found; a find that stops keeping step is let go). Measuring the picture costs a few
# thousandths of a second a step.
GROUND_RUN = 16
GROUND_WATCH = 64
GROUND_SELDOM = 512
GROUND_SEARCH = 30_000
# A new place (T-814): a game blanks its picture while it puts up another floor, level or room.
# Ground is then counted from where the view stands when the picture is back.
PLAIN = 8  # a picture whose shades differ by no more than this shows nothing
ALIKE_SHADE = 24  # a point of two pictures is the same if no colour of it differs by more
ALIKE_SHARE = 0.9  # and the pictures are alike if this share of their points is
# Many games fade a place in, from all but black. It is looked at once its picture has got no
# brighter for this many steps: all pictures that are nearly black look the same.
SETTLED = 3
LEVEL_REWARD = 5.0
# What the search goes by (T-830). A new place is one it has surely got to once this much ground
# was gained in it, or it has lasted this many moves: between a fatal hit and the life it costs
# a game may put up a screen of its own, which is no place further.
PLACE_GROUND = 16
PLACE_SURE = 60
# And points pay it only so much until the way has gone on by as much ground as STRETCH pays
# for: where enemies keep coming back it would stand and gather points for ever.
POINTS_MOST = 5.0
STRETCH = 8.0
OUT = 255  # of a byte that can't be what counts the floors (T-838)
ALIKE_MOST = 8  # floors counted that way with none between that looks new: doors may be counted too
NEXT_FOE = 64.0  # of ground: a foe's health full again counts as another's this much further on
COUNTED, MOSTLY = 4, 0.75  # health lost so often in a row, mostly with points: counted off
HELD = 15  # moves for which one with another number stands at it: then that is all of theirs
LITTLE = 4  # one with less than a quarter of the health it was found by does not bar the way
LIFE_REWARD = -3.0
MAIN_MEMORY = "RAM"
_DIRECTIONS = ("Up", "Down", "Left", "Right")
_NOT_PLAY = frozenset({"Start", "Select", "Reset", "Power"})


@dataclass(frozen=True)
class Attempt:
    """One attempt, start to end: ground gained, score gained, steps, levels, how it ended.
    ``lost_life`` says the go was lost: a life went, or the map's own end rule came true."""

    progress: float
    score: float
    steps: int
    levels: int
    lost_life: bool
    from_start: bool = True  # False for a try begun at a kept moment: it proves nothing
    # Every move of a try from the start, the idle ones that began it too: it can be shown
    # again from them (T-796). None from a kept moment: its beginning is nowhere on disk.
    moves: tuple[int, ...] = field(default=(), compare=False, repr=False)
    # The bytes its ground was counted by, where the lab found them (T-810); none before that,
    # nor where the map has its own ground.
    ground: tuple[int, ...] = ()


def gained(attempt: Attempt, value_map: ValueMap, known: Collection[int]) -> tuple[float, bool]:
    """What a try is counted by, and whether that is ground the lab found (T-810): the map's
    own ground; else how far the try got, by bytes that are still ``known`` to count the
    ground; else its points."""
    if value_map.progress_names:
        return attempt.progress, False
    if attempt.ground and all(address in known for address in attempt.ground):
        return attempt.progress, True
    return attempt.score, False


def _word(button: Button) -> str:
    return button.name.split()[-1]


def moves_for(buttons: tuple[Button, ...]) -> tuple[frozenset[Button], ...]:
    """What the learner may hold for a step: nothing; each direction; each of two action
    buttons; each direction with each of them; left and right with both. Chosen by the pad's
    own button names (their last word); buttons that start, pause or reset are never held."""
    by_word = {_word(b): b for b in buttons}
    directions = [by_word[word] for word in _DIRECTIONS if word in by_word]
    others = [b for b in buttons if _word(b) not in _NOT_PLAY and _word(b) not in _DIRECTIONS]
    named = [by_word[word] for word in ("A", "B") if word in by_word]
    actions = (named + [b for b in others if b not in named])[:2]
    moves: list[frozenset[Button]] = [frozenset()]
    moves += [frozenset({b}) for b in (*directions, *actions)]
    moves += [frozenset({action, d}) for action in actions for d in directions]
    if len(actions) == 2:
        moves += [frozenset({*actions, d}) for d in directions if _word(d) in ("Left", "Right")]
    return tuple(moves)


def shrink(screen: ScreenImage) -> Picture:
    """The screen as a SIDE x SIDE colour picture (``adapters/small.py``), made here unless
    the copy of the game has made it already."""
    if screen.small is not None:
        small: Picture = screen.small
        return small
    return make_small(screen.width, screen.height, screen.pixels)


def _contrast(picture: Picture) -> int:
    """How far apart the shades of a picture are, in the colour where they are furthest."""
    shades = picture.reshape(3, -1)
    return int((shades.max(axis=1).astype(int) - shades.min(axis=1)).max())


def _alike(one: Picture, other: Picture) -> bool:
    apart = np.abs(one.astype(np.int16) - other)
    return bool((apart <= ALIKE_SHADE).all(axis=0).mean() >= ALIKE_SHARE)


def _count_moved(count: GroundCount, before: bytes, now: bytes) -> int:
    """How far a byte's count went, the shorter way round, as the view moved."""
    return count.sign * ((now[count.address] - before[count.address] + 128) % 256 - 128)


@dataclass(frozen=True, eq=False)
class _Climb:
    """Which bytes of the memory may count a game's floors (T-838): from the beginning of one
    place of a try to the beginning of the next they have only ever stayed or gone up by one,
    and they never were another number while a place showed. Points and things picked up are out
    that way, and so is what tells the room a door leads to, once the way leads back. A game
    may count the doors gone through as well: that is told from floors by nothing here, and
    counts only ALIKE_MOST times."""

    began: npt.NDArray[np.uint8]  # the memory as this place began
    rose: npt.NDArray[np.uint8]  # how often each byte went up so far, up to 2; or OUT
    alike: int = 0  # floors told by it since a place that looked new

    @classmethod
    def of(cls, memory: bytes) -> _Climb:
        began = np.frombuffer(memory, np.uint8)
        return cls(began, np.zeros_like(began))

    def shows(self, memory: bytes) -> None:
        """One more move in this place, which shows: whatever changed counts no floors."""
        self.rose[np.frombuffer(memory, np.uint8) != self.began] = OUT

    def next(self, memory: bytes) -> tuple[_Climb, bool]:
        """At the next place: and whether a byte that went up before went up again. Once may
        be anything's doing."""
        now = np.frombuffer(memory, np.uint8)
        up = (now == self.began.astype(np.int16) + 1) & (self.rose != OUT)
        counted = bool((up & (self.rose > 0)).any())
        rose = np.where(up, np.minimum(self.rose, 1) + 1, self.rose)
        rose = np.where(up | (now == self.began), rose, OUT).astype(np.uint8)
        return replace(self, began=now, rose=rose), counted and self.alike < ALIKE_MOST

    def copy(self) -> _Climb:
        return replace(self, rose=self.rose.copy())


@dataclass(slots=True)
class _Ground:
    """Where a try is, by the ground the lab found. A moment kept in the emulator keeps it too,
    for a try that begins there."""

    place: list[int] = field(default_factory=lambda: [0, 0])  # from where counting began: x, y
    far: list[int] = field(default_factory=lambda: [0, 0])  # and the furthest it has been
    front: list[int] = field(default_factory=lambda: [0, 0])  # where new ground was last gained
    placed: list[bool] = field(default_factory=lambda: [False, False])  # is that known?
    # the pictures the places of this try began with, and how many began with one like it
    begun: list[tuple[Picture, int]] = field(default_factory=list)
    share: float = 1.0  # how much this place's ground counts: less each time it comes up
    passed: int = 0  # how many new places the try has come to, since the starting point
    sure: int = 0  # and how many of them it has surely got to (T-830)
    lasted: int = 0  # moves made in this place
    tops: dict[str, int] = field(default_factory=dict)  # the highest of each level value
    # From when the picture goes plain until the place it comes back with is known: the last
    # picture that showed something, big and small, and the memory with it (if there was one);
    # how strong the new picture is, and for how many steps it has got no stronger.
    between: bool = False
    lit: tuple[ScreenImage, Picture, bytes] | None = None
    strong: int = 0
    steady: int = 0
    climb: _Climb | None = field(default=None, compare=False)

    def copy(self) -> _Ground:
        kept = replace(self)
        kept.place, kept.far, kept.placed = self.place[:], self.far[:], self.placed[:]
        kept.front = self.front[:]
        kept.climb = None if self.climb is None else self.climb.copy()
        kept.begun, kept.tops = self.begun[:], dict(self.tops)
        return kept

    def last(self, memory: bytes) -> None:
        """One more move was made here."""
        self.lasted += 1
        if self.climb is not None and not self.between:
            self.climb.shows(memory)
        if self.lasted >= PLACE_SURE or max(self.far) >= PLACE_GROUND:
            self.sure = self.passed

    def behind(self) -> float:
        """The ground given up: what the way back to where new ground was last gained would pay,
        if that were new (T-836). Not how far each way is from its furthest: the way on may
        lead back, and then up."""
        given_up = 0
        for axis, placed in enumerate(self.placed):
            if placed:
                back = abs(self.front[axis] - self.place[axis])
                # Past the start new ground begins the other way as well.
                given_up += min(back, self.far[axis] - abs(self.place[axis]))
        return self.share * given_up / 8

    def settles(self, contrast: int) -> bool:
        """Whether a place whose picture is this strong by now is fully shown."""
        if contrast > self.strong + PLAIN:
            self.strong, self.steady = contrast, 0
        else:
            self.steady += 1
        return self.steady >= SETTLED


@dataclass(frozen=True)
class _CountOff:
    """Health that goes down move after move with points for it is counted off, as games do at a
    level's end, and is no hit. One time with points may be a hit in the move that someone was
    beaten in, and the search would look for such moves if they cost nothing (T-835). So every
    loss counts as a hit until the last COUNTED of them in a row went mostly with points; and
    they are hits after all if it stops with some health left (whoever is held, or burns, may
    get points all the while). It ends as it should where there is none left, or some is given
    back."""

    last: tuple[bool, ...] = ()  # the last COUNTED losses: did they go with points?
    lost: float = 0.0  # what is held against the way, and may yet be let off
    let: float = 0.0  # what was let off, and may yet be held against it
    paused: bool = False  # the last move took nothing; one may, between two that do

    @property
    def for_points(self) -> bool:
        return sum(self.last) >= MOSTLY * len(self.last)

    def seen(self, before: float, now: float, points: bool) -> tuple[_CountOff, float]:
        """After one more move, with the health before and after it: and by how much that
        changes the health lost to hits."""
        lost = before - now
        if lost <= 0:
            if lost < 0 or before <= 0:
                return _CountOff(), 0.0
            return (_CountOff(), self.let) if self.paused else (replace(self, paused=True), 0.0)
        after = _CountOff((*self.last, points)[-COUNTED:], self.lost + lost, self.let)
        if len(after.last) == COUNTED and after.for_points:
            return replace(after, lost=0.0, let=self.let + after.lost), -self.lost
        return after, lost


@dataclass(frozen=True)
class _Foe:
    """How a try has fared with whoever bars the way in the place it is in, where the lab knows
    which byte their health is (T-833)."""

    place: int = 0  # the new places got to by then
    taken: float = 0.0  # what was taken off them, in full healths of the one it was found by
    whole: int = 0  # what the latest of them began with
    left: int = 0  # the least that was seen left of that one
    at: float = -math.inf  # the ground where that one was down to nothing
    value: int = 0  # the number shown now
    held: int = 0  # and for how many moves it has been
    spared: bool = False  # the place before was got through with some of theirs left, not all

    def seen(self, foe: FoeHealth, memory: bytes, ground: float, place: int) -> _Foe:
        """After one more move. What was taken off is counted once: one that heals and is hit
        again pays nothing. Another counts once the way has gone on. It may have more or less
        health, which then has to stand still for a while: a bar that fills up, or a number the
        game counts something else by, is no health yet. A new place is begun anew: that the
        last one was got through pays for all that was done there."""
        now, value = self, foe.left(memory)
        if place != self.place:
            now = _Foe(place, spared=0 < self.left < self.whole)
        now = replace(now, value=value, held=self.held + 1 if value == self.value else 1)
        whole = value == foe.full or (now.held >= HELD and value * LITTLE >= foe.full)
        untouched = now.left in (0, now.whole)
        if value > now.left and whole and untouched and ground >= now.at + NEXT_FOE:
            return replace(now, whole=value, left=value)
        if value >= now.left:
            return now
        at, taken = ground if value == 0 else now.at, (now.left - value) / foe.full
        return replace(now, taken=now.taken + taken, left=value, at=at)


@dataclass(frozen=True, eq=False)
class Moment:
    """A moment of a try, for any copy of the game to go on from (T-825): the emulator's state
    of it, and all that practice knew there. ``moves`` are those made since the starting
    point. Nothing in it is changed by going on from it."""

    state: PassedState = field(repr=False)
    frames: tuple[Picture, ...] = field(repr=False)
    values: dict[str, int]
    memory: bytes = field(repr=False)
    rules: dict[str, DoneRule]
    moves: tuple[int, ...] = field(repr=False)
    progress: float
    score: float
    levels: int
    health: float | None
    ground: tuple[int, ...]  # the bytes the ground is counted by
    here: _Ground = field(repr=False)
    full: int = 0  # the health that ``health`` is the share of
    hurt: float = 0.0  # the shares of it lost on the way here, those healed since too (T-831)
    stretch: tuple[float, float] = (0.0, 0.0)  # what points and ground paid the search lately
    off: _CountOff = _CountOff()  # whether health is being counted off for points there
    foe: _Foe | None = None  # how it went with what bars the way; None: its health not known

    @property
    def passed(self) -> int:
        """How many new places had surely been got to since the starting point."""
        return self.here.sure

    @property
    def places(self) -> int:
        """How many places had begun, with those that only look like an earlier one: they are no
        further places (``passed``), but the way has gone on all the same (T-856)."""
        return sum(times for _, times in self.here.begun)

    @property
    def taken(self) -> float:
        """What was taken off whoever bars the way in this place, in full healths (T-833)."""
        return 0.0 if self.foe is None else self.foe.taken

    @property
    def behind(self) -> float:
        """The ground given up since new ground was last gained, in pay (T-836)."""
        return self.here.behind()

    @property
    def hurt_at_most(self) -> float:
        """The health lost, with what was let off and may still turn out to be hits."""
        return self.hurt + self.off.let

    @property
    def spared(self) -> bool:
        """Whether the place before was got through with a foe's health taken off but not gone:
        then it is not what barred the way."""
        return self.foe is not None and self.foe.spared

    @property
    def attempt(self) -> Attempt:
        """The way here as a try from the starting point."""
        steps, how = len(self.moves), (self.progress, self.score)
        return Attempt(*how, steps, self.levels, False, True, self.moves, ground=self.ground)

    @property
    def seen(self) -> Picture:
        """The pictures the learner sees there."""
        return np.concatenate(self.frames)


@dataclass(frozen=True, eq=False)
class _PutBy:
    """A try put by while the search has the copy (T-830), and all that practice counts of it."""

    moment: Moment
    counted: tuple[int, int, int]  # steps, idle, and the step ground was last gained at
    idle_begun: int
    from_start: bool
    spot: StateHandle | None
    heat: float
    moments: list[tuple[int, StateHandle, _Ground]]


def _whole(value: object, name: str, least: int, most: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise InvalidValueError(f"{name} must be a whole number of at least {least}")
    if most is not None and value > most:
        raise InvalidValueError(f"{name} must be at most {most}")
    return value


def _true(rule: DoneRule, value: int) -> bool:
    if rule.op == "zero":
        return value == 0
    if rule.op == "nonzero":
        return value != 0
    if rule.op == "positive":
        return value > 0
    if rule.op == "negative":
        return value < 0
    if rule.op == "equal":
        return rule.reference is not None and value == rule.reference
    return False  # a rule this reader doesn't know never ends an attempt


class PracticeEnv:
    def __init__(  # noqa: PLR0913, PLR0915
        self,
        adapter: EmulatorAdapter,
        value_map: ValueMap,
        start: Path | StateHandle,
        *,
        hold: int = 4,
        max_steps: int = 6000,
        idle_steps: int = 450,
        seed: int = 0,
        spots: bool = True,
        ground: GroundFinder | None = None,
    ) -> None:
        if not isinstance(value_map, ValueMap):
            raise InvalidValueError("practice needs the game's value map")
        if not isinstance(start, Path | StateHandle):
            raise InvalidValueError("the start is a state file's path or a saved state")
        self._adapter = adapter
        self._map = value_map
        self._start = start
        self._hold = _whole(hold, "hold", 1, PLAY_STEP_MOST)
        self._max_steps = _whole(max_steps, "max_steps", 1)
        self._idle_steps = _whole(idle_steps, "idle_steps", 1)
        self._rng = np.random.default_rng(_whole(seed, "seed", 0))
        caps = adapter.capabilities
        self.moves = moves_for(caps.buttons)
        names = [region.name for region in caps.regions]
        self._region = caps.region(MAIN_MEMORY if MAIN_MEMORY in names else names[0])
        # A value the main memory doesn't hold can't be read: it is left out of the map.
        held = {
            name: spec
            for name, spec in value_map.values.items()
            if spec.address + spec.size <= self._region.size
        }
        self._map = replace(
            value_map,
            values=held,
            done={name: rule for name, rule in value_map.done.items() if name in held},
        )
        self._frames: list[Picture] = []
        self.idle_begun = 0  # the idle steps that began this attempt
        self.screen: ScreenImage | None = None  # the latest screen, as the emulator gave it
        self._values: dict[str, int] = {}
        self._rules: dict[str, DoneRule] = {}
        self._full = 0  # the health a try from the starting point begins with (T-823)
        self._health = 1.0  # the share of it left, as last read
        self.hurt = 0.0  # the shares of it lost so far in this try
        self._off = _CountOff()
        self.foe: FoeHealth | None = None  # which byte is a foe's, once the lab has found it
        self._foe = _Foe()  # how this try fares with them
        self._steps = self._idle = self._levels = self._gained_at = 0
        self._progress = self._score = 0.0
        self._made: list[int] = []  # this try's moves so far
        # The map's own end rules that are a way of losing (T-803): all but one on a value
        # the map counts as a level or as ground, which would be a place got to.
        reached = {*self._map.level_names, *self._map.progress_names}
        self._losing = frozenset(name for name in self._map.done if name not in reached)
        # Trouble spots need a way to keep a moment, and a way to see a lost go by: a lives
        # count, or an end rule of the map's own.
        self._spotting = (
            bool(spots)
            and Capability.SAVE_STATES in adapter.capabilities.supported
            and (self._map.lives_name is not None or bool(self._losing))
        )
        # this try's latest moments, oldest first, each with the step it was kept at and
        # where the try then was (T-802)
        self._moments: list[tuple[int, StateHandle, _Ground]] = []
        self._spots: list[StateHandle] = []  # trouble spots, oldest first
        self._strikes: dict[str, int] = {}  # by a spot's id: its tries in a row that were no use
        self._spot: StateHandle | None = None  # the spot this try began at
        self.along: Sequence[Moment] = ()  # moments of the ways found, for tries to begin at
        self._aside: _PutBy | None = None  # the try the search came between
        self._points = 0.0  # what the latest move's points paid
        self._stretch = (0.0, 0.0)  # what points and ground paid the search lately
        self._from_start = True
        # moves played from the start and not, and of those not, from along a way and from spots
        self._played, self._apart = {True: 0, False: 0}, {True: 0, False: 0}
        self.heat = 1.0  # how adventurously this try's moves are to be drawn (1: as they are)
        # Ground the lab finds by itself, where the map has none (T-802). ``ground`` is the
        # finder every copy of the game adds to; a copy given none looks by itself.
        if ground is not None and (
            not isinstance(ground, GroundFinder) or ground.size != self._region.size
        ):
            raise InvalidValueError("the ground finder is not one for this game's main memory")
        self.finder: GroundFinder | None = None
        if not self._map.progress_names:
            self.finder = ground if ground is not None else GroundFinder(self._region.size)
        self._path = None if self.finder is None else self.finder.path()
        self._counts: _Counts = (None, None)  # the bytes this try's ground is counted by
        self._here = _Ground()
        self._spot_ground: dict[str, _Ground] = {}  # by a spot's id: as it was kept there
        self._ram = b""  # the main memory as last read
        self._was: ScreenImage | None = None  # the screen before the latest
        self._all_steps = 0
        self.watch_closely = 0  # for so many steps the finder is shown every one (T-863)

    @property
    def spots(self) -> int:
        """How many trouble spots this copy keeps."""
        return len(self._spots)

    @property
    def health(self) -> float | None:
        """The share left of the health a try begins with at the starting point, from the
        value map (T-823); None where the map does not say, or it is nothing there."""
        return self._health if self._full > 0 else None

    @property
    def passed(self) -> int:
        """How many new places this try has surely got to since the starting point."""
        return self._here.sure

    @property
    def value_map(self) -> ValueMap:
        """The game's value map, less what its main memory doesn't hold."""
        return self._map

    @property
    def hold(self) -> int:
        """For how many frames a move is held."""
        return self._hold

    @property
    def ground(self) -> tuple[GroundCount | None, GroundCount | None]:
        """The bytes this try's ground is counted by, from side to side and up and down, as
        the lab found them; None for a way it has not found (or the map has its own)."""
        return self._counts

    @property
    def points_only(self) -> bool:
        """Whether there is no ground to gain, by the value map or found by the lab: points are
        all that shows how far a try has got (T-862)."""
        return not self._map.progress_names and self._counts == (None, None)

    @property
    def seeks_ground(self) -> bool:
        """Whether the lab still looks for how this game counts its ground, and has found none
        of it: to walk one way for a while may show it (T-863)."""
        return self.points_only and self.finder is not None and self.finder.watched < GROUND_SEARCH

    def let_go(self) -> None:
        """Free every moment and spot this practice kept (not the starting point)."""
        self._drop_aside()
        kept = [*(handle for _, handle, _ in self._moments), *self._spots]
        self._moments, self._spots, self._strikes, self._spot = [], [], {}, None
        self._spot_ground = {}
        for handle in kept:
            self._release(handle)

    def _release(self, handle: StateHandle) -> None:
        with contextlib.suppress(GoblinError):  # a copy that is gone has freed it already
            self._adapter.release_state(handle)

    def _keep_moment(self) -> None:
        self._moments.append((self._steps, self._adapter.save_state(), self._here.copy()))
        while len(self._moments) > SPOT_KEEP:
            self._release(self._moments.pop(0)[1])

    def _ways_on(self) -> Sequence[Moment]:
        """The moments a try can begin at along a way: none where a moment can't come in."""
        return self.along if self.searchable else ()

    def _begin_apart(self) -> StateHandle | Moment:
        """Where a try that is not from the start begins: along a way found, or at a trouble
        spot; for a spot ``_here`` is then where the game was."""
        ways = self._ways_on()
        if not (ways and self._spots):
            self._apart = {True: 0, False: 0}
        along, spots = self._apart[True], self._apart[False]
        if ways and (not self._spots or along * (1 - WAY_SHARE) <= spots * WAY_SHARE):
            return ways[int(self._rng.integers(len(ways)))]
        self._spot = spot = self._spots[int(self._rng.integers(len(self._spots)))]
        if self._rng.random() < HOT_SHARE:
            self.heat = SPOT_HEAT
        kept_here = self._spot_ground.get(spot.id)
        self._here = _Ground() if kept_here is None else kept_here.copy()
        return spot

    def _end_try(self, lost: bool) -> None:
        """At the end of a try: on a death, the latest kept moment that is at least
        SPOT_BEFORE moves before ground was last gained becomes a trouble spot."""
        moments, self._moments = self._moments, []
        self._judge_spot(lost)
        latest = self._gained_at - SPOT_BEFORE
        before = [k for k, (step, _, _) in enumerate(moments) if step <= latest]
        if lost and self._gained_at and before:
            _, spot, ground = moments.pop(before[-1])
            self._spots.append(spot)
            self._spot_ground[spot.id] = ground
            while len(self._spots) > SPOTS_MOST:
                self._drop_spot(self._spots[0])
        for _, handle, _ in moments:
            self._release(handle)

    def _judge_spot(self, lost: bool) -> None:
        """A spot from which SPOT_STRIKES tries in a row died having last gained ground
        within SPOT_BEFORE moves of it (or never) is no use: the game there is already lost,
        whatever little ground it still gives while the death plays out. It is dropped."""
        spot, self._spot = self._spot, None
        if spot is None or spot not in self._spots:
            return
        if lost and self._gained_at < SPOT_BEFORE:
            self._strikes[spot.id] = self._strikes.get(spot.id, 0) + 1
            if self._strikes[spot.id] >= SPOT_STRIKES:
                self._drop_spot(spot)
        else:
            self._strikes.pop(spot.id, None)

    def _drop_spot(self, spot: StateHandle) -> None:
        self._spots.remove(spot)
        self._strikes.pop(spot.id, None)
        self._spot_ground.pop(spot.id, None)
        self._release(spot)

    @property
    def memory(self) -> bytes:
        """The game's main memory as last read."""
        return self._ram

    @property
    def progress(self) -> float:
        """Ground gained so far in this attempt."""
        return self._progress

    def reset(self, *, at_start: bool = False, idle: int | None = None) -> Picture:
        """Begin an attempt, at the starting point, at a trouble spot or along a way that was
        found (``at_start``: the starting point and no other); its first picture,
        (STACK * 3, SIDE, SIDE): each frame's red, green and blue in turn. From the starting
        point it begins with ``idle`` steps of nothing, or with a few if that is not said."""
        self._leave_try()
        apart = bool(self._spots or self._ways_on())
        if not apart:
            self._played = {True: 0, False: 0}
        from_start, others = self._played[True], self._played[False]
        self._from_start = (
            at_start or not apart or from_start * (1 - START_SHARE) <= others * START_SHARE
        )
        self._spot = None
        self.heat = 1.0
        if not self._from_start:
            begin = self._begin_apart()
            if isinstance(begin, Moment):
                return self._begin_along(begin)
            self._adapter.load_state(begin)
        elif isinstance(self._start, Path):
            self._adapter.load_state_file(self._start)
        else:
            self._adapter.load_state(self._start)
        # A few idle steps, a different number each time, so that attempts don't all run alike.
        # Not from a kept moment (T-788): it may be in mid-air, where letting go of the buttons is
        # fatal, and the spots are already a different beginning each.
        some = int(self._rng.integers(1, 9)) if idle is None else _whole(idle, "idle", 0)
        self.idle_begun = some if self._from_start else 0
        screen = self._adapter.screen()
        for _ in range(self.idle_begun):
            screen = self._adapter.play_step(frozenset(), self._hold)
        self._values = self._read()
        if self._from_start and self._map.health_name is not None:
            # a bar still empty on the first picture is not what a full one reads
            self._full = self._values[self._map.health_name] or self._full
        self._health = 1.0
        self._see_health()
        # An end rule already true at the start says nothing about this attempt.
        self._rules = {
            name: rule
            for name, rule in self._map.done.items()
            if name in self._values and not _true(rule, self._values[name])
        }
        self._steps = self._idle = self._levels = self._gained_at = 0
        self._progress = self._score = 0.0
        self._stretch, self.hurt, self._off = (0.0, 0.0), 0.0, _CountOff()
        self._foe = _Foe()
        self._made = [0] * self.idle_begun
        picture = shrink(screen)
        self._begin_ground(screen, picture)
        self.screen = screen
        self._frames = [picture] * STACK
        return np.concatenate(self._frames)

    def step(self, move: int) -> tuple[Picture, float, bool, Attempt | None]:
        """Hold ``move`` (an index into ``moves``) for the hold: the picture after it, the
        reward, whether the attempt ended, and the attempt if it did."""
        reward, lost, ended = self._go(move)
        if lost or ended or self._idle >= self._idle_steps or self._steps >= self._max_steps:
            attempt = Attempt(
                self._progress,
                self._score,
                self._steps,
                self._levels,
                lost,
                self._from_start,
                tuple(self._made) if self._from_start else (),
                ground=self._counted_by(),
            )
            self._played[self._from_start] += self._steps
            if not self._from_start:
                self._apart[self._spot is None] += self._steps
            if self._spotting:
                self._end_try(lost)
            return self.reset(), reward, True, attempt
        if self._spotting and self._steps % SPOT_EVERY == 0:
            self._keep_moment()
        return np.concatenate(self._frames), reward, False, None

    def _counted_by(self) -> tuple[int, ...]:
        """The bytes this try's ground is counted by."""
        return tuple(
            count.address
            for count, placed in zip(self._counts, self._here.placed, strict=True)
            if count is not None and placed
        )

    def _go(self, move: int) -> tuple[float, bool, bool]:
        """Play one move: its pay, whether the go was lost by it, and whether the map's own
        rule ended it."""
        if not self._frames:
            raise InvalidValueError("reset the practice before its first step")
        if isinstance(move, bool) or not isinstance(move, int | np.integer):
            raise InvalidValueError("a move is a whole number")
        if not 0 <= move < len(self.moves):
            raise InvalidValueError(f"there is no move {move}: 0 to {len(self.moves) - 1}")
        screen = self.screen = self._adapter.play_step(self.moves[int(move)], self._hold)
        picture = shrink(screen)
        memory = self._ram
        before, now = self._values, self._read()
        self._values, well = now, self._health
        self._see_health()
        reward, lost = self._reward(before, now)
        self._off, hurt = self._off.seen(well, self._health, self._points > 0)
        self.hurt = max(0.0, self.hurt + hurt)
        ended = [name for name, rule in self._rules.items() if _true(rule, now[name])]
        if not lost and any(name in self._losing for name in ended):
            lost = True  # the game's own rule ended the go: a lost go, as a lost life is
            reward += LIFE_REWARD
        if self.finder is not None:
            found = self._ground(memory, screen, picture)
            if not lost:  # a view the game puts back as the go is lost is no ground (T-807)
                reward += found
        self._here.last(self._ram)
        if self.foe is not None and not lost:
            self._foe = self._foe.seen(self.foe, self._ram, self._progress, self._here.sure)
        self._made.append(int(move))
        self._steps += 1
        self._idle = 0 if reward > 0 else self._idle + 1
        if reward > 0:
            self._gained_at = self._steps  # the step ground (or score) was last gained at
        self._frames = [*self._frames[1:], picture]
        return reward, lost, bool(ended)

    # --- going on from any moment, in any copy (T-825) ------------------------------------------

    @property
    def taken(self) -> float:
        """What was taken off whoever bars the way in this place, in full healths (T-833)."""
        return self._foe.taken

    @property
    def behind(self) -> float:
        """The ground given up since new ground was last gained, in pay (T-836)."""
        return self._here.behind()

    @property
    def hurt_at_most(self) -> float:
        """The health lost, with what was let off and may still turn out to be hits."""
        return self.hurt + self._off.let

    @property
    def surely_hurt(self) -> float:
        """The health lost without what may still turn out to be counted off for points."""
        return self.hurt - (self._off.lost if self._off.for_points else 0.0)

    @property
    def searchable(self) -> bool:
        """Whether this copy's moments can go to other copies, and theirs come to it."""
        supported = self._adapter.capabilities.supported
        return isinstance(self._adapter, SharesStates) and Capability.SAVE_STATES in supported

    def _sharing(self) -> SharesStates:
        if not isinstance(self._adapter, SharesStates) or not self.searchable:
            raise InvalidValueError("this emulator's save states can't go to another copy")
        return self._adapter

    def moment(self) -> Moment:
        """Where this try is now, for any copy to go on from."""
        adapter = self._sharing()
        if not self._frames:
            raise InvalidValueError("reset the practice before a moment of it is kept")
        handle = adapter.save_state()
        try:
            state = adapter.give_state(handle)
        finally:
            self._release(handle)
        return Moment(
            state=state,
            frames=tuple(self._frames),
            values=dict(self._values),
            memory=self._ram,
            rules=dict(self._rules),
            moves=tuple(self._made),
            progress=self._progress,
            score=self._score,
            levels=self._levels,
            health=self.health,
            ground=self._counted_by(),
            here=self._here.copy(),
            full=self._full,
            hurt=self.hurt,
            off=self._off,
            stretch=self._stretch,
            foe=None if self.foe is None else self._foe,
        )

    def go_to(self, moment: Moment) -> Picture:
        """Bring the game to ``moment``, a copy's of the same game; the pictures there."""
        adapter = self._sharing()
        if not isinstance(moment, Moment):
            raise InvalidValueError("a moment to go to is a Moment")
        self._leave_try()
        handle = adapter.take_state(moment.state)
        try:
            adapter.load_state(handle)
        finally:
            self._release(handle)
        self._frames = list(moment.frames)
        self._values, self._ram, self._rules = moment.values, moment.memory, moment.rules
        self._made = list(moment.moves)
        self._progress, self._score, self._levels = moment.progress, moment.score, moment.levels
        self._full, self._stretch = moment.full, moment.stretch
        self.hurt, self._off = moment.hurt, moment.off
        self._health = 1.0 if moment.health is None else moment.health
        self._foe = self._foe_at(moment)
        self._here = moment.here.copy()
        self._steps = self._idle = self._gained_at = 0
        self._from_start, self._spot, self.heat = False, None, 1.0
        # What the ground is counted by may have been found since the moment was kept.
        if self.finder is not None and self._path is not None:
            self._counts = self.finder.counters()
            for axis, count in enumerate(self._counts):
                self._here.placed[axis] &= count is not None
            self._path.begin()
        self.screen = self._was = adapter.screen()
        return np.concatenate(self._frames)

    def _foe_at(self, moment: Moment) -> _Foe:
        """How it went with foes until then. In one kept before their health was known, whoever
        is there now counts from what is left of them."""
        if moment.foe is not None or self.foe is None:
            return moment.foe or _Foe(moment.passed)
        left = self.foe.left(moment.memory)
        return _Foe(moment.passed, whole=left, left=left, value=left)

    def _begin_along(self, moment: Moment) -> Picture:
        """A try begins at ``moment``: what it gains is counted from there."""
        seen = self.go_to(moment)
        self.idle_begun = 0
        self._progress = self._score = 0.0
        self._levels = 0
        self._made = []
        return seen

    def explore(self, move: int) -> tuple[Picture, float, bool]:
        """Play one move of a search: the pictures after it, its pay, and whether the go is
        over (lost, or ended by the map's own rule). Another try is not begun, and neither
        idling nor a try's length ends it: that is for the search to judge. Where there is
        ground to gain points pay only so much until more of it is gained (T-830)."""
        reward, lost, ended = self._go(move)
        if not self.points_only:
            before, ground = self._stretch
            ground += max(0.0, reward - self._points - (LIFE_REWARD if lost else 0.0))
            counted = min(self._points, max(0.0, POINTS_MOST - before))
            reward -= self._points - counted
            on = ground >= STRETCH
            self._stretch = (0.0, 0.0) if on else (before + counted, ground)
        return np.concatenate(self._frames), reward, lost or ended

    def put_by(self) -> Picture:
        """Keep the try that is under way, for ``take_up`` to go on with it when the search
        has had its turn; the pictures of it now."""
        self._drop_aside()
        moment = self.moment()
        counted = (self._steps, self._idle, self._gained_at)
        moments, self._moments = self._moments, []
        self._aside = _PutBy(
            moment, counted, self.idle_begun, self._from_start, self._spot, self.heat, moments
        )
        return moment.seen

    def take_up(self) -> Picture:
        """Go on with the try put by: the pictures of it. A new try if there is none."""
        aside, self._aside = self._aside, None
        if aside is None:
            return self.reset()
        try:
            seen = self.go_to(aside.moment)
        finally:
            self._moments = aside.moments
        self._steps, self._idle, self._gained_at = aside.counted
        self.idle_begun, self._from_start = aside.idle_begun, aside.from_start
        self._spot, self.heat = aside.spot, aside.heat
        return seen

    def _drop_aside(self) -> None:
        aside, self._aside = self._aside, None
        for _, handle, _ in [] if aside is None else aside.moments:
            self._release(handle)

    def _leave_try(self) -> None:
        """Let go of what this try kept: it does not go on."""
        moments, self._moments = self._moments, []
        for _, handle, _ in moments:
            self._release(handle)

    def _see_health(self) -> None:
        """A reading above full tells nothing: a byte that went below zero for a moment reads
        high, which must not look like full health."""
        name = self._map.health_name
        if name is not None and 0 < self._full >= self._values[name]:
            self._health = max(0, self._values[name]) / self._full

    def _read(self) -> dict[str, int]:
        self._ram = self._adapter.read_memory(self._region.name, 0, self._region.size)
        return self._map.read(self._ram)

    def _begin_ground(self, screen: ScreenImage, picture: Picture) -> None:
        """A try begins: what the copies have found so far is taken up, and the try is placed
        (the starting point is where ground is counted from; a kept moment is where the try
        it is from was)."""
        if self._from_start:
            self._here = _Ground()
        if self.finder is None or self._path is None:
            return
        self._counts = self.finder.counters()
        shows = _contrast(picture) > PLAIN
        if self._from_start:
            begun = [(picture, 1)] if shows else []
            self._here = _Ground(placed=[True, True], begun=begun, between=not shows)
            self._here.climb = _Climb.of(self._ram)
        for axis, count in enumerate(self._counts):
            self._here.placed[axis] &= count is not None
        self._path.begin()
        self._was = screen

    def _new_place(self, picture: Picture) -> None:
        """The game has put up another place: ground is counted from here, whichever way it
        goes. The second time this try that a place begins with a picture like this its
        ground counts half, the third time a third: to go in and out of a door is no way
        to be paid for ever, and a later floor that looks like an earlier one still pays.
        Where the game itself counts its floors, such a one is as new as any (T-838)."""
        begun, times, passed = self._here.begun, 1, self._here.passed
        looks_known = False
        climb, counted = self._here.climb, False
        if climb is not None:
            climb, counted = climb.next(self._ram)
        for n, (like, before) in enumerate(begun):
            if _alike(like, picture):
                times = 1 if counted else before + 1
                begun[n] = (like, times)
                passed += counted
                looks_known = True
                break
        else:
            begun.append((picture, 1))
            passed += 1
        placed = [count is not None for count in self._counts]
        self._here = _Ground(
            placed=placed, begun=begun, share=1 / times, passed=passed, sure=self._here.sure
        )
        if climb is not None:
            self._here.climb = replace(climb, alike=climb.alike + counted if looks_known else 0)

    def _same_place(self, screen: ScreenImage, picture: Picture) -> bool:
        """Whether the picture that is back shows the place it showed before it went plain (a
        flash, a pause): the view moved between the two as the ground's count did."""
        if self._here.lit is None:
            return False
        was, small, before = self._here.lit
        moved = [0 if c is None else _count_moved(c, before, self._ram) for c in self._counts]
        still = all(abs(by) <= LAG for by in moved)
        # a place that is only fading in is dark, and may look like any other dark one
        shown = _contrast(picture) + ALIKE_SHADE >= _contrast(small)
        if still and shown and _alike(small, picture):
            return True
        if (was.width, was.height) != (screen.width, screen.height):
            return False
        shift = screen.moved_since(was)
        return shift is not None and all(
            count is None or abs(shift[axis] - moved[axis]) <= LAG
            for axis, count in enumerate(self._counts)
        )

    def _since(
        self, before: bytes, was: ScreenImage | None, screen: ScreenImage, picture: Picture
    ) -> bytes | None:
        """The memory that this step's ground is counted from: as before the step, or, when
        the place is back after a plain picture, as before that. None while the picture is
        plain, and until the place it comes back with is known (T-814)."""
        here, contrast = self._here, _contrast(picture)
        if contrast <= PLAIN:
            if not here.between:
                here.between = True
                here.lit = None if was is None else (was, self._frames[-1], before)
                if was is not None:
                    _ = was.pixels  # needed later: a copy keeps only its latest few pictures
            here.strong = here.steady = 0
            return None
        if not here.between:
            return before
        if here.lit is not None and self._same_place(screen, picture):
            before = here.lit[2]
            here.between, here.lit = False, None
            return before
        if here.settles(contrast):
            self._new_place(picture)
        return None

    def _watching(self) -> bool:
        if self.finder is None:
            return False
        if self.watch_closely:
            self.watch_closely -= 1
            return True
        # Seldom once both ways are found (T-807; it was never: a find that stopped keeping
        # step could not be let go), or once the copies have long looked.
        looking = None in self._counts and self.finder.watched < GROUND_SEARCH
        return self._all_steps % (GROUND_WATCH if looking else GROUND_SELDOM) < GROUND_RUN

    def _ground(self, before: bytes, screen: ScreenImage, picture: Picture) -> float:
        """Have the finder watch this step, if it is one of those watched, and pay for the
        new ground of it: an eighth a pixel further from the starting point than this try
        had been, each way apart, whatever the game's own points pay (T-809). A jump is the
        game's doing, as with a map's own ground."""
        was, self._was = self._was, screen
        if self._path is not None and self._watching():
            same = was is not None and (was.width, was.height) == (screen.width, screen.height)
            shift = screen.moved_since(was) if was is not None and same else None
            if shift is None:
                self._path.begin()
            else:
                self._path.watch(shift, before, self._ram)
        self._all_steps += 1
        if self._counts == (None, None):
            return 0.0
        since = self._since(before, was, screen, picture)
        if since is None:
            return 0.0
        here, new = self._here, 0.0
        for axis, count in enumerate(self._counts):
            if count is None or not here.placed[axis]:
                continue
            moved = _count_moved(count, since, self._ram)
            if abs(moved) > FURTHEST_STEP:
                continue
            here.place[axis] += moved
            gained = abs(here.place[axis]) - here.far[axis]
            if gained > 0:
                here.far[axis] += gained
                new += gained * here.share
        if new > 0:
            here.front = here.place[:]
        self._progress += new
        return new / 8

    def _reward(self, before: dict[str, int], now: dict[str, int]) -> tuple[float, bool]:
        a_map = self._map
        reward = self._points = 0.0
        for name in a_map.progress_names:
            gained = now[name] - before[name]
            if a_map.values[name].size == 1:  # a one-byte count that went round
                gained = (gained + 128) % 256 - 128
            if abs(gained) <= FURTHEST_STEP:
                reward += gained / 8
                self._progress += gained
        for name in a_map.score_names:
            gained = now[name] - before[name]
            if gained > 0:
                self._points += min(1.0, 0.2 * math.log1p(gained))
                self._score += gained
        reward += self._points
        for name in a_map.level_names:
            if 0 < now[name] - before[name] < 4:
                reward += LEVEL_REWARD
                self._levels += 1
                top = self._here.tops.get(name, before[name])
                # else the picture tells where one begins; and back and forth is no further
                if self._counts == (None, None) and now[name] > top:
                    self._here.passed += 1
                    self._here.sure = self._here.passed
                self._here.tops[name] = max(top, now[name])
        lives = a_map.lives_name
        lost = lives is not None and now[lives] < before[lives]
        return (reward + LIFE_REWARD if lost else reward), lost
