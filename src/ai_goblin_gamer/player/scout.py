"""The scout (T-845): the search asks a graphics card for ways on, while its copies go on trying
their own.

A card plays many times as many moves a second as the copies do. What it plays is the
game's program converted, without a picture, so it only proposes: every way it finds is played
again by a copy, on the emulator's own engine, and that is what the search goes by. Before it is
asked at all, what the copies have just played is played on the card too, and the memory has to
come out the same. Where it does not, where there is no card or it fails, the search goes on
without one, as it did before.

Everything here runs on a thread of its own; the copies never wait for it to get ready.
"""

from __future__ import annotations

import logging
import queue
import struct
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import numpy as np

from ai_goblin_gamer.adapters.nes_engine import RAM_SIZE
from ai_goblin_gamer.adapters.swift.program import Card, Kept
from ai_goblin_gamer.core import AdapterError, GoblinError
from ai_goblin_gamer.player.asking import asked, pads_of, row_names, tell_apart, way_of
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.player.steered import FRAMES, steered
from ai_goblin_gamer.understanding.foe import FoeHealth

__all__ = ["Pair", "Scout", "Way", "alike", "kept"]

_LOG = logging.getLogger(__name__)
Pair = tuple[Reached, Reached]  # a moment, and one that a copy came to from it


class Way(NamedTuple):
    """From which moment, by which moves, and whether it got to a new place, as the card has it."""

    begin: Reached
    moves: tuple[int, ...]
    new: bool = False


Said = TypeVar("Said")

PAIRS_MOST = 64
PLAIN_ALIKE = 0.98  # of the memory, on average, must come out the same
MATTERS_ALIKE = 0.9  # and of the tries, those in which all did that anything is judged by
SECONDS = 10.0  # that a look may take
LONGER = 5  # times as long, where the way on is hard to find
BEYOND = 24  # moves: a way is given as far as those lead that live so much longer
WAYS = 12
# So many moves altogether, each try as long as the longest: else it would take minutes.
MOVES_MOST, PAIRS_LEAST = 12_000, 16
LESS_BITS = 3  # of the player's place: eight pixels are one place
EARLIER = 24  # tries of each of the places it was made ready for before that it is shown again
PLACES = 6  # so many of them
# A card that has not answered after so many times what a look may take, and so many seconds
# more, will not: its program is ended. After a failure it is begun again some time later, so
# many times.
LATE, LATE_BY = 5, 60.0
AGAIN_AFTER, AGAIN = 600.0, 3
READY_MOST = 600.0  # seconds that getting ready may take
KEPT_LEAST, KEPT_OF = 0.2, 100  # of the last so many ways, the share that must have come out


def kept(moment: Moment) -> Kept:
    """A moment as the card's program takes it. The engine's copies pass on their state behind
    its length (``adapters/nes_engine.py``)."""
    contents = moment.state.contents
    size = struct.unpack_from("<I", contents)[0] if len(contents) >= 4 else 0
    if not size or len(contents) < 4 + size or len(moment.memory) != RAM_SIZE:
        raise AdapterError("this is no moment of EmuHawk's NES engine")
    return contents[4 : 4 + size], moment.memory


def alike(
    there: np.ndarray[Any, Any], here: np.ndarray[Any, Any], matters: Sequence[int]
) -> tuple[float, float]:
    """The share of the memory that came out the same, and that of the tries in which all did
    that ``matters``. The stack says nothing: old bytes stay there."""
    same = there == here
    everything = np.ones(RAM_SIZE, bool)
    everything[0x100:0x200] = False
    return float(same[:, everything].mean()), float(same[:, list(matters)].all(axis=1).mean())


class _NotNowError(Exception):
    """Getting ready is broken off: practice was paused or ended, or it took too long."""


def _some(pairs: Sequence[Pair], most: int) -> list[Pair]:
    """At most so many of them, from first to last."""
    step = -(-len(pairs) // max(1, most))
    return list(pairs[:: max(1, step)])


class _Hand:
    """Does one thing after another on a thread of its own, which the end of the app does not wait
    for: a driver may hang for good."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        threading.Thread(target=self._work, name="scout", daemon=True).start()

    def _work(self) -> None:
        while (work := self._queue.get()) is not None:
            work()

    def submit(self, what: Callable[[], Said]) -> Future[Said]:
        said: Future[Said] = Future()

        def work() -> None:
            try:
                said.set_result(what())
            except Exception as exc:  # it is for who asked to see to
                said.set_exception(exc)

        self._queue.put(work)
        return said

    def close(self) -> None:
        self._queue.put(None)


class Scout:
    """``game``: the game file's path, for the card's program to convert. ``rest``: the share of
    the time that the card is left to the user's other programs."""

    def __init__(
        self,
        card: Card,
        game: Path,
        *,
        rest: float = 0.0,
        seconds: float = SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._card, self._game, self.rest = card, game, rest
        self._seconds, self._clock = seconds, clock
        self._hand = _Hand()
        self._turn = 0  # which hand it is, counted
        self.fits: bool | None = None  # whether the card plays this game the same
        self._readied: Future[None] | None = None
        self._looking: Future[list[Way]] | None = None
        self._dropped = threading.Event()  # that look is no longer wanted
        self._niches: tuple[tuple[int, int], ...] = ()
        self._name = ""
        self._shown: dict[int, list[Pair]] = {}  # tries of the places it was made ready for
        self._due = 0.0  # when what it was asked must have been answered
        self._fails, self._again_at = 0, float("inf")  # when to try again after a failure
        self._useless = False  # it was asked often enough to know
        self._came_out: list[bool] = []
        # Places after which another was got to, and those after which only the card says so.
        self._led_on: set[int] = set()
        self._seen: set[int] = set()
        self._looks = self._gave = self._played = self._well = 0  # since it last told
        self._pace = (0.0, 0.0)
        self._closed = self._paused = False
        self._lock = threading.Lock()

    # --- getting ready --------------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        """Whether it can be asked now."""
        if self._readying:  # first, as it may find just now that the card does not answer
            return False
        return self.fits is True and not self._closed and not self._paused

    @property
    def _readying(self) -> bool:
        if self._readied is None or self._readied.done():
            return False
        if self._clock() > self._due:
            self._late()
            return False
        return True

    @property
    def wants(self) -> bool:
        """Whether it still has to be shown what the copies played, to get ready by."""
        if self._closed or self._paused or self._readying:
            return False
        return self.fits is None or self._clock() >= self._again_at

    def wants_of(self, place: int) -> bool:
        """Whether it has seen nothing of this place yet: a game may do other things there."""
        return self.ready and self._looking is None and place not in self._shown

    def get_ready(self, pairs: Sequence[Pair], env: PracticeEnv) -> None:
        """Convert the game by what the copies played, and see that it plays the same there."""
        pairs = [pair for pair in pairs if len(pair[1].moment.moves) > len(pair[0].moment.moves)]
        if not pairs or self._closed or self._paused or self._readying:
            return
        matters = _matters(env)
        pads, hold, moves = pads_of(env), env.hold, _held_for(env)
        by_place: dict[int, list[Pair]] = {}
        for pair in pairs:
            by_place.setdefault(pair[0].moment.passed, []).append(pair)
        some = [pair for of in by_place.values() for pair in _some(of, PAIRS_MOST // len(by_place))]
        # What it was converted by before is part of it again: a search goes back to such places.
        some += [pair for shown in self._shown.values() for pair in shown]
        longest = max(len(r.moment.moves) - len(before.moment.moves) for before, r in some)
        some = _some(some, max(PAIRS_LEAST, MOVES_MOST // longest))
        self._again_at, turn = float("inf"), self._turn
        self._due = self._clock() + READY_MOST
        self._readied = self._hand.submit(
            lambda: self._ready(some, by_place, matters, pads, hold, moves, turn)
        )

    def _ready(
        self,
        pairs: Sequence[Pair],
        by_place: dict[int, list[Pair]],
        matters: list[int],
        pads: Any,
        hold: int,
        moves: list[int],
        turn: int,
    ) -> None:
        def wanted() -> None:
            if turn != self._turn or self._paused or self._closed:
                raise _NotNowError

        try:
            began = self._clock()
            wanted()
            if not self._name:
                self._name = self._card.open(self._game)
                wanted()
            begins = [kept(before.moment) for before, _ in pairs]
            made = [r.moment.moves[len(before.moment.moves) :] for before, r in pairs]
            most = max(map(len, made))
            played = np.array([[*m, *[0] * (most - len(m))] for m in made])
            presses = pads[played].repeat(hold, axis=1)
            share = self._card.convert(begins, presses)
            wanted()
            ends = np.array([len(m) * hold for m in made])
            frames, there = self._card.ends(begins, presses, ends)
            here = np.array([np.frombuffer(r.moment.memory, np.uint8) for _, r in pairs])
            there[frames < ends] = ~here[frames < ends]  # it could not go on
            plain, mattering = alike(there, here, matters)
            fits = plain >= PLAIN_ALIKE and mattering >= MATTERS_ALIKE
            wanted()
            if fits:
                some = begins[:: max(1, len(begins) // 8)]
                self._niches = self._steered(some, pads, moves, wanted)
            _LOG.info(
                "The graphics card (%s) %s this game: %.1f%% of its memory came out the same in "
                "%d tries, and all that counts in %.0f%% of them; %.1f%% converted, in %.0f "
                "seconds.",
                self._name,
                "helps the search with" if fits else "is not used for",
                100 * plain,
                len(pairs),
                100 * mattering,
                100 * share,
                self._clock() - began,
            )
            for place, tries in by_place.items():
                self._shown.pop(place, None)
                self._shown[place] = _some(tries, EARLIER)
            while len(self._shown) > PLACES:
                del self._shown[next(iter(self._shown))]
            self.fits = fits
            if not fits:
                self._card.end()
        except _NotNowError:
            if turn == self._turn and not self.fits:
                self._again_at = self._clock()  # it still has to be made ready
        except Exception as exc:  # nothing that goes wrong here may stop the practice
            if turn == self._turn:
                self._gone(exc)

    def _steered(
        self, held: Sequence[Kept], pads: Any, moves: list[int], wanted: Callable[[], None]
    ) -> tuple[tuple[int, int], ...]:
        seen, whole = [], np.ones(len(held), bool)
        for move in moves:
            wanted()
            played, there = self._card.show(
                held, np.full((len(held), FRAMES), pads[move], np.uint8)
            )
            whole &= played >= FRAMES  # one that it can't play on from says nothing
            seen.append(there)
        if not whole.any():
            return ()
        still, left, right, *others = (there[whole] for there in seen)
        return tuple((at, LESS_BITS) for at in steered(still, left, right, np.stack(others)))

    def _gone(self, exc: Exception, *, again: bool = True) -> None:
        """The card failed. A driver may be all right again later; what is no use stays none."""
        if self._useless:
            return
        self.fits, self._name, self._useless = False, "", not again
        self._fails += 1
        again = again and self._fails <= AGAIN
        self._again_at = self._clock() + AGAIN_AFTER if again else float("inf")
        if not self._closed:
            later = ", for now" if again else ""
            _LOG.info("The search goes on without the graphics card%s: %s.", later, exc)
        self._card.end()

    def _late(self) -> None:
        """What it was asked is not answered: whoever waits for that is left to it."""
        self._turn += 1
        self._dropped.set()
        self._looking = self._readied = None
        self._hand.close()
        self._hand = _Hand()
        self._gone(AdapterError("it did not answer"))

    def leave(self, rest: float) -> None:
        """Leave the card to the user's other programs for this share of the time, at once."""
        self.rest = rest
        self._card.leave(rest)

    # --- looking --------------------------------------------------------------------------------

    @property
    def looking(self) -> bool:
        """Whether a look was asked for whose ways have not been taken yet."""
        return self._looking is not None

    @property
    def answered(self) -> bool:
        """Whether the look asked for is over, and its ways are there to be taken."""
        looking = self._looking
        return looking is not None and looking.done()

    def look(
        self,
        held: Sequence[Reached],
        env: PracticeEnv,
        *,
        care: float,
        depth: int,
        worths: tuple[float, float, float],
        foe: FoeHealth | None,
        hard: bool = False,
        least: float = 0.0,
    ) -> None:
        """Ask for ways on from the moments held, ``depth`` moves long; not while it is
        paused. ``least``: seconds that it has for this look, if that is more than usual."""
        full = max(reached.moment.full for reached in held)
        ask = asked(env, full=full, care=care, worths=worths, foe=foe)
        moves = _held_for(env)
        ways = np.array([way_of(reached, env, foe) for reached in held])
        ways["seen"] = [reached.moment.passed in self._seen - self._led_on for reached in held]
        begins, pads = [kept(reached.moment) for reached in held], pads_of(env)
        seconds = max(least, self._seconds * (LONGER if hard else 1))

        dropped = self._dropped = threading.Event()

        def wanted() -> None:
            if dropped.is_set():
                raise _NotNowError

        def ways_on() -> list[Way]:
            try:
                wanted()  # it may be dropped while the card is busy with something else
                # Afresh each time: where a picture stops moving along, or in another place of the
                # game, other bytes say where the player is than did before.
                here = self._steered(begins, pads, moves, wanted)
                wanted()
            except _NotNowError:
                return []
            tell_apart(ask, tuple(dict.fromkeys((*here, *self._niches))))
            found = self._card.beam(
                ask,
                pads,
                begins,
                ways,
                seconds=seconds,
                depth=depth,
                beyond=BEYOND,
                most=WAYS,
                rest=self.rest,  # as it is by now
            )
            pace = self._card.pace()
            self._fails = 0
            with self._lock:
                self._looks, self._gave = self._looks + 1, self._gave + len(found)
                self._pace = pace
            return [
                Way(
                    held[way.begin],
                    way.moves,
                    way.through and way.sure > held[way.begin].moment.passed,
                )
                for way in found
            ]

        with self._lock:
            if self._paused or self._closed:
                return
            # The time that is left to others is part of ``seconds``.
            self._due = self._clock() + LATE * seconds + LATE_BY
            self._looking = self._hand.submit(ways_on)

    def found(self, wait: float = 0.0) -> list[Way] | None:
        """The ways of the look asked for, or None while it is under way (``wait``: for how many
        seconds to wait for it). They are given once."""
        looking = self._looking
        if looking is None:
            return []
        try:
            found = looking.result(timeout=wait)
        except TimeoutError:
            if self._clock() <= self._due:
                return None
            self._late()
            return []
        except Exception as exc:
            self._gone(exc)
            found = []
        self._looking = None
        return found

    def drop(self) -> None:
        """The look asked for is no longer wanted."""
        with self._lock:
            if self._looking is not None:
                self._dropped.set()
                self._card.stop()
                self._looking = None

    def pause(self) -> None:
        """The card is wanted for something else: nothing is asked of it until ``resume``."""
        with self._lock:
            self._paused = True
        self.drop()

    def resume(self) -> None:
        self._paused = False

    def came_out(self, well: bool) -> None:
        """Whether a way that was given did not end the go when a copy played it. When nearly
        none does, the card does not play this game the same after all."""
        with self._lock:
            self._played, self._well = self._played + 1, self._well + well
            self._came_out = [*self._came_out, well][-KEPT_OF:]
            few = len(self._came_out) == KEPT_OF and sum(self._came_out) < KEPT_LEAST * KEPT_OF
            if few:
                self._came_out = []
        if few:
            wrong = AdapterError("its ways did not come out on the emulator's engine")
            self._gone(wrong, again=False)

    def got_to(self, way: Way, end: Moment) -> None:
        """Where a way led when a copy played it. The card has no picture: where that goes dark and
        comes back it takes the place for a new one, looks no further, and gives the way as one
        that got through. When practice has seen the place before, that is worth nothing, so from
        then on the card is told so, and looks on through it (T-848). A way that was told so and
        got further shows nothing against it."""
        if not way.new:
            return
        begin = way.begin.moment
        if end.passed > begin.passed:
            self._led_on.add(begin.passed)
        elif not end.here.between and end.here.passed == begin.here.passed:
            self._seen.add(begin.passed)  # else practice is not sure of it yet

    def forget_places(self) -> None:
        """The places are counted another way from here on."""
        self._led_on, self._seen = set(), set()

    def tell(self) -> str:
        """How it did since it was last asked this, for the log; nothing if it did not look."""
        with self._lock:
            looks, gave, played, well = self._looks, self._gave, self._played, self._well
            self._looks = self._gave = self._played = self._well = 0
        if not looks:
            return ""
        return (
            f"The graphics card looked {looks} times, at {self._pace[0]:,.0f} frames a second "
            f"({self._pace[1]:,.0f} without the picking), and gave {gave} ways; {well} of the "
            f"{played} played did not end the go."
        )

    def close(self) -> None:
        self._closed = True
        self._card.close()
        self._hand.close()


def _matters(env: PracticeEnv) -> list[int]:
    """The bytes that anything is judged by."""
    specs = [env.value_map.values[name] for name in row_names(env.value_map)]
    values = [at for spec in specs for at in range(spec.address, spec.address + spec.size)]
    ground = [count.address for count in env.ground if count is not None]
    foe = [] if env.foe is None else [env.foe.address]
    return sorted({*values, *ground, *foe})


def _held_for(env: PracticeEnv) -> list[int]:
    """The moves that show what the player's place is: none, Left, Right, and each other
    button alone."""
    words = [frozenset(button.name.split()[-1] for button in move) for move in env.moves]
    ways = [frozenset(), frozenset({"Left"}), frozenset({"Right"})]
    others = [k for k, held in enumerate(words) if len(held) == 1 and held not in ways]
    try:
        return [*(words.index(way) for way in ways), *others]
    except ValueError as exc:
        raise GoblinError("the pad has no Left and Right") from exc
