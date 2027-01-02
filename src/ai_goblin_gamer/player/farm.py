"""The practice farm (T-765): several copies of the game practising at once for one learner.

Each copy is an emulator running the game, given by ``make_adapter(index)`` already connected;
the farm loads the user's starting point into it and steps it with ``PracticeEnv``. One thread
runs the farm: for each step it asks the policy for every copy's move, has the copies make
their moves side by side, and after ``rollout`` steps hands what they played to the learner.
Every ``checkpoint_seconds`` the learning is saved and a point added to the game's curve.

A copy that fails is closed and made again while the others wait; one that can't be made is
left out and tried again later. Pausing stops the stepping at the next step. Nothing is ever
written to a game. ``rest`` is the share of the time the farm does nothing, so that the PC
stays the user's.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from statistics import median
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters import MAX_SPEED_PERCENT, EmulatorAdapter, ScreenImage
from ai_goblin_gamer.adapters.pc_speed import pc_note
from ai_goblin_gamer.core import (
    AdapterError,
    Capability,
    GoblinError,
    InvalidValueError,
    StorageError,
)
from ai_goblin_gamer.player.found import keep_foe, keep_ground, kept_foe, kept_ground
from ai_goblin_gamer.player.free_memory import free_memory
from ai_goblin_gamer.player.learner import STEP_AIM, Learner, Rollout
from ai_goblin_gamer.player.policy import Policy, PolicyError, read_file
from ai_goblin_gamer.player.practice_env import Attempt, Moment, Picture, PracticeEnv, gained
from ai_goblin_gamer.player.scout import SECONDS, Scout, kept
from ai_goblin_gamer.player.search import Reached, Search, worth
from ai_goblin_gamer.player.ways import Way, Ways
from ai_goblin_gamer.storage.busy import is_there, patiently
from ai_goblin_gamer.storage.learning import DISK_CAP, CleanRun, CurvePoint, LearningStore, Run
from ai_goblin_gamer.understanding.foe import FoeHealth
from ai_goblin_gamer.understanding.ground import WAYS, GroundCount, GroundFinder
from ai_goblin_gamer.understanding.value_maps import ValueMap

_LOG = logging.getLogger(__name__)

__all__ = [
    "CARD_COPIES",
    "CARD_TURNS",
    "COPIES_MOST",
    "Farm",
    "FarmError",
    "FarmStatus",
    "copies_for",
    "point_of",
    "rest_seconds",
]

COPIES_MOST = 12  # 18 were no faster on the user's PC (T-800)
# T-851: and where a graphics card plays the game. What the copies do there is play its ways again
# and give it something to go by. (Here 4 made as many moves a second as 6 and 12: one program
# drives them all.)
CARD_COPIES = 4
CARD_TURNS = (
    5  # times as long are the search's turns then; in the learner's it has one look (T-861)
)
# T-852: seconds of practice. Where the card plays the game a search that has come to no further
# floor for so long is over, or lets hits if it was to go without: others have their turn. In a
# place that looks like ones it has been in before (a game that begins again) it is as many times
# less.
PATIENCE = 2700.0
# Copies beyond the first COPIES_ALWAYS are opened only while more than MEMORY_LEFT bytes are
# free (T-793); beyond COPIES_UNSURE only where the computer says how much is free.
COPIES_ALWAYS = 2
COPIES_UNSURE = 12
MEMORY_LEFT = 4 << 30
RECENT = 100  # a curve point is the mean of this many of the latest attempts
# What practice paid the learner for, kept in its file (T-812). 2: ground the lab found, in full,
# beside the points. No mark (0.2.0rc16 and before): in a game with points, only those. Such a
# learner has learnt to stand where the points are, and was too sure of it to learn otherwise.
PAY = 2
# T-827: the copies take turns of searching and of learning, where they can share their moments.
SEARCH_SECONDS, LEARN_SECONDS = 60.0, 60.0
WAY_EVERY = 40  # moves from one moment kept along a way to the next (T-828)
WAY_MOMENTS = 100  # but no more of them than this, further apart: some 35 MB a way (T-830)
# T-830: no try of a round begins once it has run this long. The round goes on afterwards, and
# in between the farm sees to what the user asked for.
SLICE = 10.0
# A find is played again for at most this share of practice's time, unless it is the last of
# its search.
REPLAY_SHARE = 0.2
MODES = {"pc": 0.5, "away": 0.0}  # the way of working -> the share of the time at rest


class FarmError(GoblinError):
    """The farm can't do what was asked as things stand."""


def copies_for(mode: str, cpus: int) -> int:
    """How many copies practise: two while the user is at the PC; when away, all the
    processor's cores but two, at least two and at most ``COPIES_MOST``."""
    if mode not in MODES:
        raise InvalidValueError(f"the way of working is one of {sorted(MODES)}")
    return 2 if mode == "pc" else max(2, min(COPIES_MOST, cpus - 2))


def rest_seconds(busy: float, rest: float) -> float:
    """How long to rest after ``busy`` seconds of work, to be at rest ``rest`` of the time."""
    return busy * rest / (1.0 - rest)


@dataclass(frozen=True)
class FarmStatus:
    state: str  # "stopped", "learning", "paused" or "failed"
    frames: int  # practised in all, over every session
    seconds: float  # of practice in all
    frames_per_hour: float  # in this session
    copies: int  # practising now
    attempts: int  # ended in all
    last_point: CurvePoint | None
    message: str


@dataclass
class _Copy:
    adapter: EmulatorAdapter
    env: PracticeEnv
    seen: Picture


def point_of(
    frames: int,
    seconds: float,
    attempts: Iterable[Attempt],
    value_map: ValueMap,
    known: Collection[int],
) -> CurvePoint | None:
    """The curve point for these tries; only tries from the starting point count (a try from a
    kept moment teaches but proves nothing, T-776). None if there is none. Once any went by
    ``known`` ground that the lab found, the average is of those that did (T-810)."""
    counted = [a for a in attempts if a.from_start]
    if not counted:
        return None
    amounts = [gained(a, value_map, known) for a in counted]
    found = any(by for _, by in amounts)
    most = max(a.levels for a in counted)
    by_level = tuple(
        sum(1 for a in counted if a.levels >= level) / len(counted) for level in range(1, most + 1)
    )
    cleared = by_level[0] if by_level else 0.0
    average = float(np.mean([amount for amount, by in amounts if by == found]))
    return CurvePoint(frames, seconds, average, cleared, by_level, found)


def _number(value: object, name: str, least: float, below: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float) or value < least:
        raise InvalidValueError(f"{name} must be a number of at least {least}")
    if below is not None and value >= below:
        raise InvalidValueError(f"{name} must be below {below}")


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvalidValueError(f"{name} must be a whole number of at least 1")
    return value


class _Chooser:
    """Answers the copies' "which move?" together (T-783). A copy that asks while no answer is
    being worked out becomes the one that works it out: it waits a moment (at most
    ``GATHER_WAIT``, or until every copy still at work has asked), then asks the policy once
    for all the pictures waiting. One call for many costs the graphics card hardly more than
    one call for one. Waiting is off by default: copies that ask while a call runs are
    answered together by the next one, and holding a copy back cost 8% on our stand."""

    GATHER_WAIT = 0.0

    def __init__(self, policy: Policy, copies: int) -> None:
        self._policy = policy
        self._ready = threading.Condition()
        self._waiting: list[tuple[Picture, float, list[Any]]] = []
        self._busy = False
        self.at_work = copies  # copies still gathering this rollout

    def done(self) -> None:
        """A copy has finished its part of the rollout: no more asks from it."""
        with self._ready:
            self.at_work -= 1
            self._ready.notify_all()

    def choose(self, picture: Picture, heat: float = 1.0) -> tuple[int, float, float]:
        """A move for this picture, its log chance and the value; ``heat`` above 1 draws it
        more adventurously (T-789)."""
        answer: list[Any] = []
        with self._ready:
            self._waiting.append((picture, heat, answer))
            self._ready.notify_all()
            while not answer and self._busy:
                self._ready.wait()
            if answer:
                return self._answer(answer)
            self._busy = True  # this copy works out the answers for all waiting
            end = time.monotonic() + self.GATHER_WAIT
            while len(self._waiting) < self.at_work and time.monotonic() < end:
                self._ready.wait(max(0.0, end - time.monotonic()))
            batch, self._waiting = self._waiting, []
        try:
            seen = np.stack([picture for picture, _, _ in batch])
            heats = np.array([heat for _, heat, _ in batch], dtype=np.float32)
            if (heats == 1).all():
                moves, log_probs, values = self._policy.act(seen)
            else:
                moves, log_probs, values = self._policy.act(seen, heat=heats)
            for k, (_, _, slot) in enumerate(batch):
                slot.extend((int(moves[k]), float(log_probs[k]), float(values[k])))
        except BaseException as broke:  # every copy in the batch hears of it, not only this one
            for _, _, slot in batch:
                slot[:] = [broke]
            raise
        finally:
            with self._ready:
                self._busy = False
                self._ready.notify_all()
        return self._answer(answer)

    @staticmethod
    def _answer(answer: list[Any]) -> tuple[int, float, float]:
        if isinstance(answer[0], BaseException):
            raise answer[0]
        return answer[0], answer[1], answer[2]


@dataclass
class _Gathered:
    """A rollout's arrays, (steps, copies, ...), filled in by the copies side by side."""

    seen: npt.NDArray[np.uint8]
    moves: npt.NDArray[np.int64]
    log_probs: npt.NDArray[np.float32]
    values: npt.NDArray[np.float32]
    rewards: npt.NDArray[np.float32]
    ends: npt.NDArray[np.bool_]


class Farm:
    def __init__(  # noqa: PLR0913, PLR0915
        self,
        make_adapter: Callable[[int], EmulatorAdapter],
        copies: int,
        store: LearningStore,
        value_map: ValueMap,
        *,
        device: str = "cpu",
        rollout: int = 128,
        hold: int = 4,
        rest: float = 0.0,
        card_rest: float = 0.0,
        checkpoint_seconds: float = 300.0,
        retry_seconds: float = 5.0,
        max_steps: int = 6000,
        idle_steps: int = 450,
        disk_cap: int = DISK_CAP,
        search_seconds: float = SEARCH_SECONDS,
        learn_seconds: float = LEARN_SECONDS,
        seed: int = 0,
        close_copy: Callable[[int], None] | None = None,
        free_memory: Callable[[], int | None] = free_memory,
        pc_note: Callable[[], str] = pc_note,
        scout: Callable[[], Scout] | None = None,
    ) -> None:
        """``scout``: makes what asks the graphics card for ways, for copies whose moments it can
        use (T-845)."""
        self._make = make_adapter
        self._make_scout = scout
        self._scout: Scout | None = None
        self._close_copy = close_copy
        self._free_memory = free_memory
        self._pc_note = pc_note
        self._wanted = _count(copies, "copies")
        self._store = store
        self._map = value_map
        self._device = device
        self._rollout = _count(rollout, "rollout")
        self._hold = hold
        _number(rest, "rest", 0.0, 1.0)
        _number(checkpoint_seconds, "checkpoint_seconds", 0.0)
        _number(retry_seconds, "retry_seconds", 0.0)
        self._rest = float(rest)
        _number(card_rest, "card_rest", 0.0, 1.0)
        self._card_rest = float(card_rest)
        self._every = float(checkpoint_seconds)
        self._retry = float(retry_seconds)
        self._env_settings = {"hold": hold, "max_steps": max_steps, "idle_steps": idle_steps}
        self._disk_cap = disk_cap
        _number(search_seconds, "search_seconds", 0.0)
        _number(learn_seconds, "learn_seconds", 0.0)
        self._turns = {True: float(search_seconds), False: float(learn_seconds)}
        self._searching, self._turn_left = True, float(search_seconds)
        self._search: Search | None = None
        self._searches = 0  # begun so far
        self._begun_on = 0  # the floor the last one began on, if not from the start (T-840)
        self._search_known: tuple[int, ...] = ()  # what its ground is counted by
        self._ways = Ways()  # the best found so far
        self._cleanest: Way | None = None  # the one with the most floors without a hit (T-852)
        self._cleans = 0  # searches for such a one begun so far
        # When the clean search under way began: on which floor, and which was the last that any
        # way held had come to.
        self._clean_on, self._clean_floors = 0, 0
        # The search under way, how far it had got when it last came to another floor, and
        # practice's age then.
        self._got_on: tuple[Search | None, bool, float, float] = (None, False, 0.0, 0.0)
        self._seen_to: Moment | None = None  # the last find played again, kept or not
        self._replayed = (0.0, 0.0)  # how long the last replay took, and practice's age then
        self._extra_frames, self._extra_paused = 0, 0.0  # of replays, not counted yet
        self._recalled = False  # whether the best run of an earlier run was looked at (T-828)
        self._seed = seed
        # What the copies find of the game's ground, together (T-802): the first copy's finder
        # is every later copy's, and it is kept while practice is stopped.
        self._ground: GroundFinder | None = None
        self._no_foe: set[int] = set()  # floors a hunt for it found nothing on (T-846)
        self._foe: FoeHealth | None = None  # which byte is a foe's health, once found (T-833)
        self._foe_recalled = False
        self._picture_wanted = threading.Event()
        self._pictured: ScreenImage | None = None  # the last picture shown of a copy
        self._found: list[GroundCount | None] = [None, None]  # as written in the log
        self._copies: dict[int, _Copy] = {}
        self._tried: dict[int, float] = {}  # when a copy that would not start was last tried
        self._learner: Learner | None = None
        self._thread: threading.Thread | None = None
        self._spent = [0.0, 0.0, 0.0, 0]
        self._moved: list[float] = []  # how far each update moved the play, since the last save
        self._order: list[int] = []  # the copies of the latest rollout, in order
        self._acting = threading.Lock()  # seconds choosing moves, in the games, learning; frames
        self._stopping = threading.Event()
        self._running = threading.Event()  # clear while paused
        self._running.set()
        self._recent: deque[Attempt] = deque(maxlen=RECENT)
        self._state = "stopped"
        self._frames = self._attempts = self._session_frames = 0
        self._seconds = self._session_seconds = 0.0
        self._last_point: CurvePoint | None = None
        self._copy_note = self._event_note = self._save_note = self._best_note = ""
        self.updates = 0

    # --- what the window asks -----------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise FarmError("the farm is already running")
        if not is_there(self._store.start_path):
            raise FarmError("there is no starting point yet: take over the game first")
        self._stopping.clear()
        self._running.set()
        self._session_frames, self._session_seconds = 0, 0.0
        self._copy_note = self._event_note = self._save_note = self._best_note = ""
        self._state = "learning"
        self._pc_note()  # what the PC did before is not the first pace's
        self._thread = threading.Thread(target=self._run, name="practice farm", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._running.clear()
        scout = self._scout
        if scout is not None:  # the card is wanted for something else, most likely
            scout.pause()

    def resume(self) -> None:
        scout = self._scout
        if scout is not None:
            scout.resume()
        self._running.set()

    def stop(self) -> None:
        """Stop, save the learning and close the copies; returns when that is done."""
        self._stopping.set()
        self._running.set()
        if self._thread is not None:
            self._thread.join()

    def set_copies(self, copies: int) -> None:
        """Practise with this many copies from the next rollout on."""
        self._wanted = _count(copies, "copies")

    def set_rest(self, rest: float) -> None:
        """Of the practice itself: what is left of the processor."""
        _number(rest, "rest", 0.0, 1.0)
        self._rest = float(rest)

    def set_card_rest(self, rest: float) -> None:
        """Of the graphics card's search (T-853); at once, also in the middle of a look."""
        _number(rest, "card_rest", 0.0, 1.0)
        self._card_rest = float(rest)
        scout = self._scout
        if scout is not None:
            scout.leave(self._card_rest)

    def status(self) -> FarmStatus:
        rate = self._session_frames / self._session_seconds * 3600 if self._session_seconds else 0.0
        message = " ".join(
            note
            for note in (self._copy_note, self._event_note, self._save_note, self._best_note)
            if note
        )
        return FarmStatus(
            self._state,
            self._frames,
            self._seconds,
            rate,
            len(self._copies),
            self._attempts,
            self._last_point,
            message,
        )

    @property
    def ground(self) -> tuple[GroundCount | None, GroundCount | None]:
        """What the copies have found of the game's ground, from side to side and up and down
        (T-802): found by the lab, each with what had been seen when it was written in the
        log. None for a way not found, and for a game whose value map has its own ground."""
        return (self._found[0], self._found[1])

    @property
    def finder(self) -> GroundFinder | None:
        """The finder the copies add to, for Play to go by (T-805). None before a copy has
        been opened, and for a game whose value map has its own ground."""
        return self._ground

    @property
    def foe(self) -> FoeHealth | None:
        """The byte the lab found to be a foe's health (T-833), or None."""
        return self._foe

    def picture(self) -> ScreenImage | None:
        """The last picture of the copy that had got furthest in its attempt, and an ask for
        the next: that copy hands it over after its next step (T-816), so whoever draws it
        never waits for a copy. None until there is one."""
        self._picture_wanted.set()
        return self._pictured

    def _hand_picture(self, copy: _Copy) -> None:
        """From the copy's own thread, after a step."""
        if not self._picture_wanted.is_set():
            return
        screen = copy.env.screen
        if screen is None or copy is not self._furthest():
            return
        with contextlib.suppress(AdapterError):  # the next step will say what is wrong
            _ = screen.pixels  # one that is still with its copy's program comes over now
            self._pictured = screen
            self._picture_wanted.clear()

    def _furthest(self) -> _Copy | None:
        copies = list(self._copies.values())
        return max(copies, key=lambda copy: copy.env.progress) if copies else None

    # --- the farm's own thread ----------------------------------------------------------------

    def _run(self) -> None:
        failed = False
        try:
            with ThreadPoolExecutor(max_workers=COPIES_MOST, thread_name_prefix="copy") as pool:
                last_save = time.monotonic()
                while not self._stopping.is_set():
                    self._fit_copies()
                    if not self._copies:
                        self._stopping.wait(self._retry)
                        continue
                    began, self._extra_frames, self._extra_paused = time.monotonic(), 0, 0.0
                    searching = self._takes_turns()
                    search = self._the_search() if searching else None
                    if not self._copies or (searching and search is None):
                        continue  # a copy failed as the copies changed over
                    played = self._look(pool, search) if search else self._learn(pool)
                    if played is None:
                        continue
                    frames = played[0] + self._extra_frames
                    paused = played[1] + self._extra_paused
                    busy = time.monotonic() - began - paused
                    self._turn_left -= busy
                    self._frames += frames
                    self._session_frames += frames
                    self._seconds += busy
                    self._session_seconds += busy
                    if time.monotonic() - last_save >= self._every:
                        self._save()
                        last_save = time.monotonic()
                    self._stopping.wait(rest_seconds(busy, self._rest))
        except Exception as exc:
            failed = True
            self._event_note = f"Learning stopped: {exc}"
        finally:
            with contextlib.suppress(GoblinError):
                self._save()
            scout, self._scout = self._scout, None
            if scout is not None:
                scout.close()
            for index in list(self._copies):
                self._close(index)
            self._state = "failed" if failed else "stopped"

    def _learn(self, pool: ThreadPoolExecutor) -> tuple[int, float] | None:
        """A rollout from every copy, learnt from: its frames, and the seconds spent paused;
        None if it was cut short."""
        played = self._play(pool)
        assert self._learner is not None
        if played is None:
            self._learner.memory.drop_open()  # the copies' tries were cut (T-786)
            return None
        rollout, paused = played
        learning = time.monotonic()
        self._moved.append(self._learner.update(rollout).moved)
        self._spent[2] += time.monotonic() - learning
        frames = rollout.moves.size * self._hold
        self._spent[3] += frames
        self.updates = self._learner.updates
        return frames, paused

    # --- the search (T-827) ---------------------------------------------------------------------

    def _able(self) -> bool:
        """Whether there is a search at all: these copies can hand each other their moments."""
        return bool(self._turns[True]) and all(c.env.searchable for c in self._copies.values())

    @property
    def card_plays(self) -> bool:
        """Whether a graphics card helps with this game now, for the window."""
        return self._card_plays

    @property
    def _card_plays(self) -> bool:
        """Whether a graphics card plays this game for the search."""
        return self._scout is not None and self._scout.fits is True

    def _turn(self, searching: bool) -> float:
        """How long the next turn is."""
        return self._turns[searching] * (CARD_TURNS if searching and self._card_plays else 1)

    def _takes_turns(self) -> bool:
        """Whether it is the search's turn now. As a turn ends the copies change over; what it
        ran over is made up for in the other's."""
        if not self._able():
            if self._searching and self._search is not None:  # these copies are of another kind
                self._searching = False
                self._after_search()
            return False
        if not self._recalled:
            self._recall_way()
        if self._turn_left <= 0:
            self._searching = not self._searching
            self._turn_left = self._turn(self._searching) - self._turn_left
            if self._searching:
                self._every_copy(lambda copy: copy.env.put_by())
            else:
                self._after_search()
                self._look_on()
        elif not self._searching and self._scout is not None and not self._scout.looking:
            self._look_on()  # it was made ready, or went on after a pause, only now
        return self._searching

    def _look_on(self) -> None:
        """It is the learner's turn: the card need not wait for the end of it (T-861)."""
        if self._search is not None and self._copies and self._turn_left >= SECONDS:
            copy = next(iter(self._copies.values()))
            # The turn is as long as the learner works; while it rests the card need not.
            self._search.look_meanwhile(copy.env, self._turn_left / (1 - self._rest))

    def _every_copy(self, does: Callable[[_Copy], object]) -> None:
        """Have every copy do this; those that fail are made again."""
        failed = []
        for index, copy in list(self._copies.items()):
            try:
                does(copy)
            except GoblinError:
                failed.append(index)
        self._remake(failed)

    def _look(self, pool: ThreadPoolExecutor, search: Search) -> tuple[int, float]:
        """One round of the search with every copy, or SLICE seconds of it: as ``_learn``."""
        assert self._learner is not None
        order = sorted(self._copies)
        copies = [self._copies[index] for index in order]
        chooser = _Chooser(self._learner.policy, len(copies))
        paused: defaultdict[int, float] = defaultdict(float)  # by the thread that waited
        choosing: defaultdict[int, float] = defaultdict(float)

        def choose(seen: Picture, heat: float) -> int:
            asked = time.monotonic()
            move = chooser.choose(seen, heat)[0]
            choosing[threading.get_ident()] += time.monotonic() - asked
            return move

        def stop() -> bool:
            paused[threading.get_ident()] += self._wait_out_pause()
            return self._stopping.is_set()

        before, began, wanted = search.moves, time.monotonic(), self._wanted

        def enough() -> bool:
            return self._wanted != wanted or time.monotonic() - began > SLICE

        envs = [copy.env for copy in copies]
        failed = search.round(
            envs, choose, pool, stop, lambda n: self._hand_picture(copies[n]), enough
        )
        waited = max(paused.values(), default=0.0)
        frames = (search.moves - before) * self._hold
        chose = sum(choosing.values()) / len(copies)
        self._spent[0] += chose
        self._spent[1] += time.monotonic() - began - waited - chose
        self._spent[3] += frames
        if search.foe != self._foe:
            self._foe_found(search.foe)
        self._remake([order[n] for n in failed])
        return frames, waited

    def _foe_found(self, foe: FoeHealth | None) -> None:
        """Every copy goes by it from now on, and the next run of the app from the start. None:
        the one before is let go."""
        self._foe = foe
        for copy in self._copies.values():
            copy.env.foe = foe
        if foe is None:
            _LOG.info(
                "What the lab found was not the health of who bars the way after all: a place was "
                "got through with some of it left. The search looks for it again."
            )
        else:
            _LOG.info(
                "Found by the lab, the health of who bars the way: %s. The search goes by it.",
                foe.evidence,
            )
        try:
            keep_foe(self._store, foe)
        except GoblinError as exc:
            _LOG.warning("It could not be kept for the next time (%s).", exc)

    def _wait_out_pause(self) -> float:
        """The seconds waited here because practice is paused."""
        if self._running.is_set():
            return 0.0
        waited = time.monotonic()
        self._state = "paused"
        self._running.wait()
        self._state = "learning"
        return time.monotonic() - waited

    def _the_search(self) -> Search | None:
        """The search under way; a new one from the starting point when there is none, when it
        is over, or when what the ground is counted by is no longer what it was. None if a
        copy failed as it was brought there."""
        old, known = self._search, self._known()
        if old is not None and known != self._search_known:
            self._ways, self._cleanest = Ways(), None  # counted by the old ground
            self._recall_cleanest()
            self._along_the_ways()
        elif old is not None:
            if not (old.over or self._no_cleaner(old) or self._out_of_patience(old)):
                return old
            self._keep_found(old, last=True)
        way = next(iter(self._ways.best), None)
        floor = None if way is None else way.floor
        # In turns with one from the starting point, which may find a way with fewer hits; but a
        # floor further than any search has begun at is begun at first (T-840).
        if way is not None and floor is not None and not (0 < floor.passed <= self._begun_on):
            return self._new_search([floor], known, floor.passed, way.floor_paid, way.came_by)
        # Where a way past the first floor is known the hits on it are what there is to better, if
        # they can be seen (T-852).
        clean = way is not None and way.floor is not None and bool(way.hurt_by)
        if clean:
            self._cleans += 1
            later = self._clean_from()
            if later is not None:
                moment, paid, came_by = later
                return self._new_search([moment], known, 0, paid, came_by, clean=True)
        moments = []
        for index in sorted(self._copies):
            env = self._copies[index].env
            try:
                env.reset(at_start=True)
                moments.append(env.moment())
            except GoblinError:
                self._remake([index])
                return None
        if not moments:
            return None
        return self._new_search(moments, known, clean=clean)

    def _clean_from(self) -> tuple[Moment, float, tuple[Moment, ...]] | None:
        """Where a clean search begins, what was paid by then and the floors before: in turns
        the last floor the cleanest way came to, the first it was hit on, and (None) the
        starting point, as other ways there leave other ways on."""
        way = self._cleanest
        if way is None or way.floor is None:
            return None
        floors = (*way.came_by, way.floor)
        turns, now = (way.floors, way.unhurt, 0), (self._cleans - 1) % 3
        # Not where the search before has just been: the next of them has its turn then.
        at = next(at for at in (*turns[now:], 0) if at == 0 or floors[at].passed != self._begun_on)
        return None if at == 0 else (floors[at], way.paid_by[at], floors[:at])

    def _no_cleaner(self, search: Search) -> bool:
        """Whether a clean search was hit on a floor and has nothing new after it: the floors from
        there on are known already. The floor it was hit on is the one to try again."""
        return search.spoilt and search.best.moment.passed <= self._clean_floors

    def _out_of_patience(self, search: Search) -> bool:
        """Whether the search has not got on for too long. To get on is to win new ground or a
        part of a fight, on a floor that only looks like an earlier one too: a game that begins
        again is no further floor for all of a round (T-856)."""
        share, now = search.best.moment.here.share, self._seconds
        whose, unhurt, got, since = self._got_on
        another = search is not whose or search.unhurt != unhurt  # it let hits by itself: afresh
        if another or search.got >= got + search.further * share or not self._card_plays:
            self._got_on = (search, search.unhurt, search.got, now)
            return False
        if now - since < PATIENCE * share:
            return False
        if search.unhurt:
            search.let_hits()
            self._got_on = (search, search.unhurt, search.got, now)
            return False
        return True

    def _new_search(
        self,
        begin: list[Moment],
        known: tuple[int, ...],
        on: int = 0,
        paid: float = 0.0,
        came_by: Sequence[Moment] = (),
        *,
        clean: bool = False,
    ) -> Search:
        if known != self._search_known:
            self._no_foe = set()  # the floors are counted another way now
            if self._scout is not None:
                self._scout.forget_places()
        elif self._search is not None:
            self._no_foe |= self._search.nothing_on
        self._searches += 1
        self._search_known, self._begun_on = known, on
        self._clean_on = begin[0].passed
        known_ways = (next(iter(self._ways.best), None), self._cleanest)
        floors = [way.floor.passed for way in known_ways if way is not None and way.floor]
        self._clean_floors = max(floors, default=0)
        self._search = Search(
            begin,
            seed=self._seed + self._searches,
            foe=self._foe,
            paid=paid,
            scout=self._the_scout(begin[0]),
            came_by=came_by,
            hunted=self._no_foe,
            clean=clean,
        )
        return self._search

    def _the_scout(self, moment: Moment) -> Scout | None:
        """The one there is, with what the search before asked for forgotten. A game practised on
        other copies than the engine's has none."""
        if self._scout is None and self._make_scout is not None:
            try:
                kept(moment)
            except GoblinError:
                return None
            self._scout = self._make_scout()
            self._scout.rest = self._card_rest
            if not self._running.is_set():
                self._scout.pause()
                if self._running.is_set():  # just now
                    self._scout.resume()
        if self._scout is not None:
            self._scout.drop()
        return self._scout

    def _after_search(self) -> None:
        """The search's turn is over: keep what it found, and every copy goes on with the try
        that the search came between (T-830; it was dropped, and a try longer than a turn never
        ended), or begins a new one."""
        if self._search is not None:
            self._keep_found(self._search)

        def goes_on(copy: _Copy) -> None:
            copy.seen = copy.env.take_up()

        self._every_copy(goes_on)

    def _keep_found(self, search: Search, *, last: bool = False) -> None:
        """Keep the way to the search's best moment: as the best run, if it got further than
        the best so far, and for practice to begin along (T-828), if it is among the best found.
        Its moves are played from the starting point in one go for that, with nothing loaded
        on the way, and must end in that same moment. That takes the longer the longer the way
        is: it is not done again and again (T-830), but always for the ``last`` of a search."""
        moment, good = search.best.moment, worth(search.best)
        run = self._run_of(moment.attempt)
        if run is None or search.best.parent is None or moment is self._seen_to:
            return  # there is none, it has got nowhere yet, or it has been seen to
        if self._known() != self._search_known or not self._copies:
            return
        took, then = self._replayed
        if not last and (self._seconds - then) * REPLAY_SHARE < took:
            return
        better = self._store.is_better(run)
        cleaner = search.clean and self._may_be_cleanest(moment)
        if not better and not cleaner and not self._ways.wants(good, self._searches):
            return
        way = self._played_again(moment.moves, self._searches, moment)
        if way is None:
            if not self._stopping.is_set():
                self._seen_to = moment
            return
        self._seen_to = moment
        if better:
            self._save_best(run)
        self._keep_cleanest(way, run)
        self._practise_along(replace(way, worth=good))

    def _may_be_cleanest(self, moment: Moment) -> bool:
        """Whether a way to there may be cleaner than the one kept: it is not known before it is
        played again how many floors of it were without a hit."""
        kept = self._cleanest
        if kept is None:
            return True
        # One begun past the first hit has as many floors without one as the run it goes on from.
        least = kept.unhurt if self._clean_on <= kept.unhurt else kept.floors
        run = self._run_of(moment.attempt)
        far, before = (0.0 if r is None else r.progress for r in (run, kept.run))
        return (moment.passed, -moment.hurt, far) > (least, -kept.hurt, before)

    def _keep_cleanest(self, way: Way, run: Run) -> None:
        """Keep what was played again, if it got through more floors without a hit than any."""
        clean = CleanRun(run, way.unhurt, way.floors, way.hurt, way.walked)
        try:
            if self._store.save_cleanest(clean):
                self._cleanest = way
                _LOG.info(
                    "The cleanest run so far: the first %d of its %d floors without a hit, "
                    "%d%% of a full bar lost in all.",
                    way.unhurt,
                    way.floors,
                    round(100 * way.hurt),
                )
        except StorageError as exc:
            self._best_note = f"The cleanest run could not be saved: {exc}."

    def _practise_along(self, way: Way) -> None:
        """Have some of the tries begin along ``way``, in every copy."""
        self._ways.add(way)
        self._along_the_ways()

    def _along_the_ways(self) -> None:
        for copy in self._copies.values():
            copy.env.along = self._ways.moments

    def _recall_way(self) -> None:
        """What was found in an earlier run of the app is practised along again: the best run
        kept, unless it ended in a lost life."""
        self._recalled = True
        best, way = self._store.best(), None
        if best is not None and not best.lost_life and best.hold == self._hold:
            way = self._played_again(best.moves, 0)
            if way is not None:
                self._practise_along(way)
        clean = self._store.cleanest()
        same = best is not None and clean is not None and best.moves == clean.run.moves
        self._recall_cleanest(way if same else None)
        if best is not None and way is not None:
            self._keep_cleanest(way, best)

    def _recall_cleanest(self, way: Way | None = None) -> None:
        """The cleanest run kept, for searches to go on from. What is kept of it is put right
        where it plays otherwise now: the floors may be counted another way."""
        clean = self._store.cleanest()
        if clean is None or clean.run.hold != self._hold or not self._copies:
            return
        if way is None:  # else it has been played just now
            way = self._played_again(clean.run.moves, 0)
        if way is None or not way.hurt_by:  # its health can't be seen now: that says nothing
            return
        run = way.run or clean.run  # how far it gets may be told by other ground now
        now = CleanRun(run, way.unhurt, way.floors, way.hurt, way.walked)
        self._cleanest = way if way.unhurt else None
        if now != clean:
            try:
                self._store.replace_cleanest(now if way.unhurt else None)
            except StorageError as exc:
                self._best_note = f"The cleanest run could not be saved: {exc}."

    def _played_again(
        self, moves: tuple[int, ...], search: int, end: Moment | None = None
    ) -> Way | None:
        """These moves played from the starting point, as a way to practise along; None if that
        can't be done, if they lose a life, or if they do not come to ``end``."""
        index = min(self._copies)
        env = self._copies[index].env
        along, over, paid = [], False, 0.0
        floor, floor_paid = None, 0.0
        every = max(WAY_EVERY, math.ceil(len(moves) / WAY_MOMENTS))
        began, paused = time.monotonic(), 0.0
        try:
            env.reset(at_start=True, idle=0)
            floors, paid_by, hurt_by = [env.moment()], [0.0], [0.0]
            for n, move in enumerate(moves):
                paused += self._wait_out_pause()
                if self._stopping.is_set():
                    return None
                if n % every == 0 and n:
                    along.append(env.moment())
                _, pay, over = env.explore(move)
                self._extra_frames += self._hold
                paid += pay
                if over:
                    break
                if env.passed > (0 if floor is None else floor.passed):
                    floor, floor_paid = env.moment(), paid
                    floors.append(floor)
                    paid_by.append(paid)
                    hurt_by.append(env.surely_hurt)
            there = env.moment()
            if there.health is None:
                hurt_by = []  # nobody knows
        except GoblinError:
            self._remake([index])
            return None
        finally:
            self._extra_paused += paused
            self._replayed = (time.monotonic() - began - paused, self._seconds)
        if over or (end is not None and there.memory != end.memory):
            _LOG.warning("What the search found did not play again the same: it is not kept.")
            return None
        return Way(
            tuple(along),
            worth(Reached(there, paid)),
            search,
            floor,
            floor_paid,
            tuple(floors[:-1]),
            tuple(paid_by),
            tuple(hurt_by),
            there.hurt,
            there.progress,
            self._run_of(there.attempt),
        )

    def _fit_copies(self) -> None:
        wanted = min(self._wanted, CARD_COPIES) if self._card_plays else self._wanted
        for index in [i for i in self._copies if i >= wanted]:
            self._close(index)
        problems = []
        short = False
        for index in range(wanted):
            if index in self._copies:
                continue
            if time.monotonic() - self._tried.get(index, -self._retry) < self._retry:
                problems.append(f"copy {index} would not start")
                continue
            if self._stopping.is_set():
                return
            if not self._room():
                short = True
                break
            problem = self._open(index)
            if problem:
                self._tried[index] = time.monotonic()
                problems.append(problem)
        if short and not problems:
            self._copy_note = (
                "This computer does not say if it has memory for more copies."
                if self._free_memory() is None
                else "More copies would leave too little memory free."
            )
        elif not problems:
            self._copy_note = ""
        elif not self._copies:
            self._copy_note = f"There is no copy of the game to practise on: {problems[0]}."
        else:
            self._copy_note = (
                f"{len(self._copies)} of {wanted} copies are practising: {problems[0]}."
            )

    def _room(self) -> bool:
        """Whether the computer has the memory for one more copy."""
        if len(self._copies) < COPIES_ALWAYS:
            return True
        free = self._free_memory()
        return len(self._copies) < COPIES_UNSURE if free is None else free > MEMORY_LEFT

    def _open(self, index: int) -> str:
        """Make copy ``index`` and begin its first attempt; what went wrong, if anything."""
        adapter = None
        try:
            adapter = self._make(index)
            if Capability.SPEED in adapter.capabilities.supported:
                adapter.set_speed(MAX_SPEED_PERCENT)  # practice needs no one to watch it
            env = PracticeEnv(
                adapter,
                self._map,
                self._store.start_path,
                seed=self._seed + index,
                hold=self._env_settings["hold"],
                max_steps=self._env_settings["max_steps"],
                idle_steps=self._env_settings["idle_steps"],
                ground=self._ground,
            )
            if self._ground is None and env.finder is not None:
                self._recall(env.finder)
            self._ground = env.finder
            self._ensure_learner(len(env.moves))
            env.along = self._ways.moments
            seen = env.reset()
            if not self._foe_recalled:
                self._recall_foe(len(env.memory))
            env.foe = self._foe
            self._copies[index] = _Copy(adapter, env, seen)
        except GoblinError as exc:
            if adapter is not None:
                with contextlib.suppress(GoblinError):
                    adapter.disconnect()
            self._end_program(index)
            return f"copy {index} would not start ({exc})"
        return ""

    def _recall(self, finder: GroundFinder) -> None:
        """What was found in an earlier run of the app is known from the first try (T-811)."""
        finder.recall(kept_ground(self._store, wait=True))
        self._found = list(finder.counters())
        for axis, count in enumerate(self._found):
            if count is not None:
                _LOG.info(
                    "Known from before, found by the lab: memory 0x%04X, %s. Practice pays "
                    "for getting further that way.",
                    count.address,
                    WAYS[axis],
                )

    def _recall_foe(self, size: int) -> None:
        """What was found in an earlier run of the app, as the ground is recalled, if it lies in
        this game's memory of ``size`` bytes."""
        foe = kept_foe(self._store, wait=True)
        self._foe = foe if foe is not None and foe.address < size else None
        self._foe_recalled = True
        if self._foe is not None:
            _LOG.info(
                "Known from before, found by the lab, the health of who bars the way: "
                "memory 0x%04X. The search goes by it.",
                self._foe.address,
            )

    def _close(self, index: int) -> None:
        copy = self._copies.pop(index)
        self._order = []  # its half try in the learner's memory does not go on (T-786)
        with contextlib.suppress(GoblinError):
            copy.adapter.disconnect()
        self._end_program(index)

    def _end_program(self, index: int) -> None:
        """A copy the farm lets go of is ended for good: an emulator only disconnected would
        run on by itself, out of sight."""
        if self._close_copy is not None:
            with contextlib.suppress(Exception):
                self._close_copy(index)

    def _ensure_learner(self, moves: int) -> None:
        if self._learner is not None:
            if self._learner.policy.moves != moves:
                raise FarmError(
                    f"a copy has {moves} moves, the others {self._learner.policy.moves}"
                )
            return
        path = self._store.checkpoint_path
        if is_there(path):
            try:  # a file that is only busy is a PolicyBusyError: the copy is tried again later
                learner = Learner.load(path, self._device, moves=moves)
                kept: dict[str, Any] = read_file(path).get("farm", {})
                frames, attempts = int(kept.get("frames", 0)), int(kept.get("attempts", 0))
                seconds = float(kept.get("seconds", 0.0))
            except (PolicyError, ValueError, TypeError):
                aside = path.with_name("learning.unreadable.pt")
                try:
                    patiently(lambda: path.replace(aside))
                except OSError as exc:
                    raise FarmError(f"{path.name} can't be put aside: {exc}") from exc
                self._event_note = (
                    f"The saved learning could not be read and was put aside as {aside.name}."
                )
            else:
                if self._map.progress_names or kept.get("pay") == PAY:
                    self._learner = learner
                    self._frames, self._seconds, self._attempts = frames, seconds, attempts
                    self.updates = learner.updates
                    curve = self._store.curve()
                    self._last_point = curve[-1] if curve else None
                    return
                aside = self._store.put_aside()
                self._event_note = (
                    "This game is learnt afresh: practice now pays for getting further. "
                    f"What it had learnt is kept in {aside.name}."
                )
                _LOG.info("%s", self._event_note)
        self._learner = Learner(Policy(moves, self._device, seed=self._seed), seed=self._seed)

    def _play(self, pool: ThreadPoolExecutor) -> tuple[Rollout, float] | None:
        """One rollout from every copy, and the seconds spent paused; None if it was cut
        short (the farm is stopping, or a copy failed and was made again).

        Each copy plays its own steps one after another, without waiting for the others at
        every step (T-781): a step then lasts as long as that copy takes, not as long as the
        slowest copy that step. They meet again only at the end of the rollout."""
        assert self._learner is not None
        order = sorted(self._copies)
        copies = [self._copies[index] for index in order]
        if order != self._order and self._learner is not None:
            self._learner.memory.drop_open()  # each column of the memory is one copy (T-786)
        self._order = order
        shape = (self._rollout, len(copies))
        out = _Gathered(
            np.zeros((*shape, *copies[0].seen.shape), np.uint8),
            np.zeros(shape, np.int64),
            np.zeros(shape, np.float32),
            np.zeros(shape, np.float32),
            np.zeros(shape, np.float32),
            np.zeros(shape, bool),
        )
        abandon = threading.Event()
        chooser = _Chooser(self._learner.policy, len(copies))
        choosing = [0.0] * len(copies)  # each copy's seconds asking the policy
        began = time.monotonic()
        results = list(
            pool.map(
                lambda n: self._gather(n, copies[n], out, abandon, choosing, chooser),
                range(len(copies)),
            )
        )
        failed = [index for index, result in zip(order, results, strict=True) if result is None]
        paused = max((r for r in results if r is not None), default=0.0)  # gave up: -1
        if self._stopping.is_set():
            return None
        if failed:
            self._remake(failed)
            return None
        chose = float(np.mean(choosing))  # the copies chose side by side: a copy's share
        self._spent[0] += chose
        self._spent[1] += time.monotonic() - began - paused - chose
        last = np.stack([copy.seen for copy in copies])
        return Rollout(
            out.seen, out.moves, out.log_probs, out.values, out.rewards, out.ends, last
        ), paused

    def _remake(self, failed: list[int]) -> None:
        """Close the copies that failed and make them again."""
        for index in failed:
            self._close(index)
            if not self._room():  # perhaps why it failed; opened when there is (T-793)
                self._event_note = f"Copy {index} stopped."
                continue
            problem = self._open(index)
            self._event_note = (
                f"Copy {index} stopped and was started again."
                if not problem
                else f"Copy {index} stopped and would not start again."
            )
            if problem:
                self._tried[index] = time.monotonic()

    def _gather(
        self,
        n: int,
        copy: _Copy,
        out: _Gathered,
        abandon: threading.Event,
        choosing: list[float],
        chooser: _Chooser,
    ) -> float | None:
        """Copy ``n``'s steps of the rollout, written into column ``n`` of ``out``; the seconds
        it waited while paused, None if it failed, or -1 if it stopped because another copy
        failed or the farm is stopping."""
        try:
            return self._gather_steps(n, copy, out, abandon, choosing, chooser)
        finally:
            chooser.done()

    def _gather_steps(
        self,
        n: int,
        copy: _Copy,
        out: _Gathered,
        abandon: threading.Event,
        choosing: list[float],
        chooser: _Chooser,
    ) -> float | None:
        paused = 0.0
        for t in range(self._rollout):
            paused += self._wait_out_pause()
            if self._stopping.is_set() or abandon.is_set():
                return -1.0
            out.seen[t, n] = copy.seen
            asked = time.monotonic()
            move, log_prob, value = chooser.choose(copy.seen, copy.env.heat)
            out.moves[t, n], out.log_probs[t, n], out.values[t, n] = move, log_prob, value
            choosing[n] += time.monotonic() - asked
            result = self._step(copy, move)
            if result is None:
                abandon.set()
                return None
            copy.seen, out.rewards[t, n], out.ends[t, n], attempt = result
            self._hand_picture(copy)
            if attempt is not None:
                self._consider(attempt)
                self._recent.append(replace(attempt, moves=()))
                with self._acting:
                    self._attempts += 1
        return paused

    def _known(self) -> tuple[int, ...]:
        """The bytes the ground is counted by now."""
        return () if self._ground is None else self._ground.known

    def _consider(self, attempt: Attempt) -> None:
        """Keep a try from the starting point as the best run if it got further (T-796). A
        disk that won't take it is said, and practice goes on."""
        run = self._run_of(attempt)
        if run is not None:
            self._save_best(run)

    def _run_of(self, attempt: Attempt) -> Run | None:
        """The try as a run to keep; None if it is not one from the starting point."""
        if not attempt.from_start or not attempt.moves:
            return None
        amount, found = gained(attempt, self._map, self._known())
        hold = self._env_settings["hold"]
        return Run(attempt.moves, hold, amount, attempt.levels, attempt.lost_life, found)

    def _save_best(self, run: Run) -> None:
        try:
            self._store.save_best(run)
            self._best_note = ""
        except StorageError as exc:
            self._best_note = f"The best run could not be saved: {exc}."

    @staticmethod
    def _step(copy: _Copy, move: int) -> tuple[Picture, float, bool, Attempt | None] | None:
        try:
            return copy.env.step(int(move))
        except GoblinError:
            return None

    def _say_pace(self) -> None:
        """Write in the log how fast practice went since the last time, and on what."""
        choosing, games, learning, frames = self._spent
        whole = choosing + games + learning
        if whole <= 0 or not frames:
            return
        _LOG.info(
            "Practice pace: %d frames a second with %d copies: "
            "choosing moves %d%%, the games %d%%, learning %d%%.",
            round(frames / whole),
            len(self._copies),
            round(100 * choosing / whole),
            round(100 * games / whole),
            round(100 * learning / whole),
        )
        note = self._pc_note()  # why a pace is slow, if the PC is (T-819)
        if note:
            _LOG.info("%s", note)
        self._spent = [0.0, 0.0, 0.0, 0]
        if self._moved and self._learner is not None:
            _LOG.info(
                "Learning steps: %d since the last save; each moved the play by about %.4f "
                "(the aim is %g); their size is now %.1e.",
                len(self._moved),
                median(self._moved),
                STEP_AIM,
                self._learner.lr,
            )
        self._moved = []

    def _say_search(self) -> None:
        """Write in the log how far the search is (T-827)."""
        if self._search is None:
            return
        best = self._search.best.moment
        health = f", {best.score:,.0f} points" if best.score else ""
        if best.health is not None:
            left, lost = round(100 * best.health), round(100 * best.hurt)
            health += f", {left}% of its health left and {lost}% of a full bar lost on the way"
        if self._search.clean:
            health += " (a clean run: a try that is hit is over" + (
                ")" if self._search.unhurt else ", but on this floor no other way was found)"
            )
        if self._search.working_back:
            health += " (working back from the end of a floor, for fewer hits)"
        if self._search.hunting:
            health += " (looking for how to tell a fight that goes well)"
        _LOG.info(
            "Search %d: its best moment is %d far, %d new places on%s; %d moves tried, "
            "gone back %d times since it last got further.",
            self._searches,
            round(best.progress),
            best.passed,
            health,
            self._search.moves,
            self._search.stuck,
        )
        told = "" if self._scout is None else self._scout.tell()
        if told:
            _LOG.info("%s", told)

    def _say_found(self) -> None:
        """Write in the log what the copies have newly found of the game's ground (T-802),
        and keep what is found now for the next run of the app (T-811)."""
        if self._ground is None:
            return
        counts = self._ground.counters()
        if counts != (None, None) or self._found != [None, None]:
            keep_ground(self._store, counts)
        now = [None if count is None else count.address for count in counts]
        if any(s is not None and s.address != a for s, a in zip(self._found, now, strict=True)):
            self._store.forget_found()  # the best run's distance was by a byte let go since
            self._cleanest = None  # and the cleanest run's floors
        for axis, count in enumerate(counts):
            said = self._found[axis]
            if count is None:
                self._found[axis] = None  # the finder let the find go (T-807)
                continue
            if said is not None and said.address == count.address:
                continue
            self._found[axis] = count
            _LOG.info(
                "Found by the lab: %s, %s. Practice pays for getting further that way.",
                count.evidence,
                WAYS[axis],
            )

    def _save(self) -> None:
        """Save the learning, add a point to the curve, and keep the folder under its cap."""
        if self._learner is None:
            return
        try:
            kept = {
                "frames": self._frames,
                "seconds": self._seconds,
                "attempts": self._attempts,
                "pay": PAY,
            }
            self._learner.save(self._store.checkpoint_path, {"farm": kept})
            before = self._last_point.frames if self._last_point else -1
            point = point_of(self._frames, self._seconds, self._recent, self._map, self._known())
            if point is not None and self._frames > before:
                self._store.append_curve(point)
                self._last_point = point
            self._store.trim(self._disk_cap)
            self._save_note = ""
            self._say_pace()
            self._say_search()
            self._say_found()
        except (GoblinError, OSError) as exc:
            # Another program may hold the file for a moment; the next save tries again.
            self._save_note = f"The learning could not be saved just now ({exc})."
