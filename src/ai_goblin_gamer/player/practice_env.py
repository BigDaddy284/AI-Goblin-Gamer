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
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.adapters.base import PLAY_STEP_MOST
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.value_maps import DoneRule, ValueMap

__all__ = [
    "SIDE",
    "SPOTS_MOST",
    "SPOT_EVERY",
    "SPOT_KEEP",
    "STACK",
    "START_SHARE",
    "Attempt",
    "Picture",
    "PracticeEnv",
    "moves_for",
    "shrink",
]

Picture = npt.NDArray[np.uint8]

# Trouble spots (T-775): every SPOT_EVERY moves the emulator keeps the moment, in memory; the
# last SPOT_KEEP are held, and when a life is lost the oldest of them (a few seconds before the
# death) becomes a trouble spot. A copy keeps its SPOTS_MOST latest spots; a new try begins at
# one of them, picked at random, unless it is one of the START_SHARE that begin at the start.
SPOT_EVERY = 40
SPOT_KEEP = 3
SPOTS_MOST = 24
START_SHARE = 0.5
SIDE = 84  # the picture the learner sees is SIDE x SIDE, in colour (T-784)
STACK = 4  # and it sees the last STACK of them, so that movement shows
FURTHEST_STEP = 64  # ground gained in one step beyond this is the game's doing: a new screen
LEVEL_REWARD = 5.0
LIFE_REWARD = -3.0
MAIN_MEMORY = "RAM"
_DIRECTIONS = ("Up", "Down", "Left", "Right")
_NOT_PLAY = frozenset({"Start", "Select", "Reset", "Power"})


@dataclass(frozen=True)
class Attempt:
    """One attempt, start to end: ground gained, score gained, steps, levels, how it ended."""

    progress: float
    score: float
    steps: int
    levels: int
    lost_life: bool
    from_start: bool = True  # False for a try begun at a trouble spot: it proves nothing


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


def _edges(size: int) -> npt.NDArray[np.intp]:
    return (np.arange(SIDE + 1) * size) // SIDE


def shrink(screen: ScreenImage) -> Picture:
    """The screen as a SIDE x SIDE colour picture, (3, SIDE, SIDE): red, green and blue, each
    small square the mean of the part of the screen it covers (a screen smaller than that is
    stretched). Grey before T-784, which made some colours one shade: the user's video showed
    the lab jumping for ground it could not see."""
    rgb = np.frombuffer(screen.pixels, dtype=np.uint8).reshape(screen.height, screen.width, 3)
    colour = rgb.transpose(2, 0, 1).astype(np.float64)
    for axis, size in ((1, screen.height), (2, screen.width)):
        edges = _edges(size)
        if size < SIDE:
            colour = np.take(colour, edges[:-1], axis=axis)
            continue
        counts = np.diff(edges).reshape((-1, 1) if axis == 1 else (1, -1))
        colour = np.add.reduceat(colour, edges[:-1], axis=axis) / counts
    small: Picture = np.rint(colour).astype(np.uint8)
    return small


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
    def __init__(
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
        self._steps = self._idle = self._levels = 0
        self._progress = self._score = 0.0
        # Trouble spots need a way to keep a moment, and a lives count to see a death by.
        self._spotting = (
            bool(spots)
            and Capability.SAVE_STATES in adapter.capabilities.supported
            and self._map.lives_name is not None
        )
        self._moments: list[StateHandle] = []  # this try's latest moments, oldest first
        self._spots: list[StateHandle] = []  # trouble spots, oldest first
        self._from_start = True

    @property
    def spots(self) -> int:
        """How many trouble spots this copy keeps."""
        return len(self._spots)

    def let_go(self) -> None:
        """Free every moment and spot this practice kept (not the starting point)."""
        kept, self._moments, self._spots = [*self._moments, *self._spots], [], []
        for handle in kept:
            self._release(handle)

    def _release(self, handle: StateHandle) -> None:
        with contextlib.suppress(GoblinError):  # a copy that is gone has freed it already
            self._adapter.release_state(handle)

    def _keep_moment(self) -> None:
        self._moments.append(self._adapter.save_state())
        while len(self._moments) > SPOT_KEEP:
            self._release(self._moments.pop(0))

    def _end_try(self, lost: bool) -> None:
        """At the end of a try: on a death, its oldest kept moment becomes a trouble spot."""
        moments, self._moments = self._moments, []
        if lost and moments:
            self._spots.append(moments.pop(0))
            while len(self._spots) > SPOTS_MOST:
                self._release(self._spots.pop(0))
        for handle in moments:
            self._release(handle)

    @property
    def progress(self) -> float:
        """Ground gained so far in this attempt."""
        return self._progress

    def reset(self) -> Picture:
        """Begin an attempt, at the starting point or at a trouble spot; its first picture,
        (STACK * 3, SIDE, SIDE): each frame's red, green and blue in turn."""
        self._from_start = not self._spots or self._rng.random() < START_SHARE
        if not self._from_start:
            self._adapter.load_state(self._spots[int(self._rng.integers(len(self._spots)))])
        elif isinstance(self._start, Path):
            self._adapter.load_state_file(self._start)
        else:
            self._adapter.load_state(self._start)
        # A few idle steps, a different number each time, so that attempts don't all run alike.
        self.idle_begun = int(self._rng.integers(1, 9))
        for _ in range(self.idle_begun):
            screen = self._adapter.play_step(frozenset(), self._hold)
        self._values = self._read()
        # An end rule already true at the start says nothing about this attempt.
        self._rules = {
            name: rule
            for name, rule in self._map.done.items()
            if name in self._values and not _true(rule, self._values[name])
        }
        self._steps = self._idle = self._levels = 0
        self._progress = self._score = 0.0
        self.screen = screen
        self._frames = [shrink(screen)] * STACK
        return np.concatenate(self._frames)

    def step(self, move: int) -> tuple[Picture, float, bool, Attempt | None]:
        """Hold ``move`` (an index into ``moves``) for the hold: the picture after it, the
        reward, whether the attempt ended, and the attempt if it did."""
        if not self._frames:
            raise InvalidValueError("reset the practice before its first step")
        if isinstance(move, bool) or not isinstance(move, int | np.integer):
            raise InvalidValueError("a move is a whole number")
        if not 0 <= move < len(self.moves):
            raise InvalidValueError(f"there is no move {move}: 0 to {len(self.moves) - 1}")
        screen = self.screen = self._adapter.play_step(self.moves[int(move)], self._hold)
        before, now = self._values, self._read()
        self._values = now
        reward, lost = self._reward(before, now)
        self._steps += 1
        self._idle = 0 if reward > 0 else self._idle + 1
        over = any(_true(rule, now[name]) for name, rule in self._rules.items())
        if lost or over or self._idle >= self._idle_steps or self._steps >= self._max_steps:
            attempt = Attempt(
                self._progress, self._score, self._steps, self._levels, lost, self._from_start
            )
            if self._spotting:
                self._end_try(lost)
            return self.reset(), reward, True, attempt
        if self._spotting and self._steps % SPOT_EVERY == 0:
            self._keep_moment()
        self._frames = [*self._frames[1:], shrink(screen)]
        return np.concatenate(self._frames), reward, False, None

    def _read(self) -> dict[str, int]:
        return self._map.read(self._adapter.read_memory(self._region.name, 0, self._region.size))

    def _reward(self, before: dict[str, int], now: dict[str, int]) -> tuple[float, bool]:
        a_map = self._map
        reward = 0.0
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
                reward += min(1.0, 0.2 * math.log1p(gained))
                self._score += gained
        for name in a_map.level_names:
            if 0 < now[name] - before[name] < 4:
                reward += LEVEL_REWARD
                self._levels += 1
        lives = a_map.lives_name
        lost = lives is not None and now[lives] < before[lives]
        return (reward + LIFE_REWARD if lost else reward), lost
