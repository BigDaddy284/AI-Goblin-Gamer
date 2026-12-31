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
import struct
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters.nes_engine import RAM_SIZE
from ai_goblin_gamer.adapters.swift.program import Card, Kept
from ai_goblin_gamer.core import AdapterError, GoblinError
from ai_goblin_gamer.player.asking import asked, pads_of, row_names, way_of
from ai_goblin_gamer.player.practice_env import Moment, PracticeEnv
from ai_goblin_gamer.player.rounds import Reached
from ai_goblin_gamer.player.steered import FRAMES, steered
from ai_goblin_gamer.understanding.foe import FoeHealth

__all__ = ["Pair", "Scout", "alike", "kept"]

_LOG = logging.getLogger(__name__)
Pair = tuple[Reached, Reached]  # a moment, and one that a copy came to from it
Way = tuple[Reached, tuple[int, ...]]  # from which moment, and by which moves

PAIRS_MOST = 64
PLAIN_ALIKE = 0.98  # of the memory, on average, must come out the same
MATTERS_ALIKE = 0.9  # and of the tries, those in which all did that anything is judged by
SECONDS = 15.0  # that a look may take
LONGER = 4  # times as long, where the way on is hard to find
BEYOND = 24  # moves: a way is given as far as those lead that live so much longer
WAYS = 12
LESS_BITS = 2  # of the player's place: four pixels are one place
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
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="scout")
        self.fits: bool | None = None  # whether the card plays this game the same
        self._readied: Future[None] | None = None
        self._looking: Future[list[Way]] | None = None
        self._dropped = threading.Event()  # that look is no longer wanted
        self._niches: tuple[tuple[int, int], ...] = ()
        self._name = ""
        self._places: set[int] = set()  # the places it was made ready for
        self._came_out: list[bool] = []
        self._looks = self._gave = self._played = self._well = 0  # since it last told
        self._pace = 0.0
        self._closed = False
        self._lock = threading.Lock()

    # --- getting ready --------------------------------------------------------------------------

    @property
    def ready(self) -> bool:
        """Whether it can be asked now."""
        done = self._readied is None or self._readied.done()
        return self.fits is True and done and not self._closed

    @property
    def wants(self) -> bool:
        """Whether it still has to be shown what the copies played, to get ready by."""
        return self._readied is None and self.fits is None and not self._closed

    def wants_of(self, place: int) -> bool:
        """Whether it has seen nothing of this place yet: a game may do other things there."""
        return self.ready and self._looking is None and place not in self._places

    def get_ready(self, pairs: Sequence[Pair], env: PracticeEnv) -> None:
        """Convert the game by what the copies played, and see that it plays the same there."""
        pairs = [pair for pair in pairs if len(pair[1].moment.moves) > len(pair[0].moment.moves)]
        if not pairs or self._closed or (self._readied is not None and not self._readied.done()):
            return
        step = max(1, len(pairs) // PAIRS_MOST)
        matters = _matters(env)
        pads, hold, moves = pads_of(env), env.hold, _held_for(env)
        self._places |= {r.moment.passed for pair in pairs for r in pair}
        some = pairs[::step][:PAIRS_MOST]
        self._readied = self._pool.submit(self._ready, some, matters, pads, hold, moves)

    def _ready(
        self, pairs: Sequence[Pair], matters: list[int], pads: Any, hold: int, moves: list[int]
    ) -> None:
        try:
            began = self._clock()
            if not self._name:
                self._name = self._card.open(self._game)
            begins = [kept(before.moment) for before, _ in pairs]
            made = [r.moment.moves[len(before.moment.moves) :] for before, r in pairs]
            most = max(map(len, made))
            played = np.array([[*m, *[0] * (most - len(m))] for m in made])
            presses = pads[played].repeat(hold, axis=1)
            share = self._card.convert(begins, presses)
            frames, seen = self._card.show(begins, presses)
            ends = np.array([len(m) * hold for m in made])
            there = seen[np.arange(len(pairs)), ends - 1]
            here = np.array([np.frombuffer(r.moment.memory, np.uint8) for _, r in pairs])
            there[frames < ends] = ~here[frames < ends]  # it could not go on
            plain, mattering = alike(there, here, matters)
            self.fits = plain >= PLAIN_ALIKE and mattering >= MATTERS_ALIKE
            if self.fits:
                self._niches = self._steered(begins[:: max(1, len(begins) // 8)], pads, moves)
            _LOG.info(
                "The graphics card (%s) %s this game: %.1f%% of its memory came out the same in "
                "%d tries, and all that counts in %.0f%% of them; %.1f%% converted, in %.0f "
                "seconds.",
                self._name,
                "helps the search with" if self.fits else "is not used for",
                100 * plain,
                len(pairs),
                100 * mattering,
                100 * share,
                self._clock() - began,
            )
        except Exception as exc:  # nothing that goes wrong here may stop the practice
            self._gone(exc)

    def _steered(
        self, held: Sequence[Kept], pads: Any, moves: list[int]
    ) -> tuple[tuple[int, int], ...]:
        def hold(move: int) -> Any:
            return self._card.show(held, np.full((len(held), FRAMES), pads[move], np.uint8))[1]

        still, left, right, *others = (hold(move) for move in moves)
        return tuple((at, LESS_BITS) for at in steered(still, left, right, np.stack(others)))

    def _gone(self, exc: Exception) -> None:
        if not self._closed:
            _LOG.info("The search goes on without the graphics card: %s.", exc)
        self.fits = False
        self._card.close()

    # --- looking --------------------------------------------------------------------------------

    @property
    def looking(self) -> bool:
        """Whether a look was asked for whose ways have not been taken yet."""
        return self._looking is not None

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
    ) -> None:
        """Ask for ways on from the moments held, ``depth`` moves long."""
        full = max(reached.moment.full for reached in held)
        ask = asked(env, full=full, care=care, worths=worths, foe=foe, niches=self._niches)
        ways = np.array([way_of(reached, env, foe) for reached in held])
        begins, pads = [kept(reached.moment) for reached in held], pads_of(env)
        seconds, rest = self._seconds * (LONGER if hard else 1), self.rest

        dropped = self._dropped = threading.Event()

        def ways_on() -> list[Way]:
            if dropped.is_set():  # while the card was busy with something else
                return []
            found = self._card.beam(
                ask,
                pads,
                begins,
                ways,
                seconds=seconds,
                depth=depth,
                beyond=BEYOND,
                most=WAYS,
                rest=rest,
            )
            pace = self._card.pace()
            with self._lock:
                self._looks, self._gave = self._looks + 1, self._gave + len(found)
                self._pace = pace
            return [(held[way.begin], way.moves) for way in found]

        self._looking = self._pool.submit(ways_on)

    def found(self, wait: float = 0.0) -> list[Way] | None:
        """The ways of the look asked for, or None while it is under way (``wait``: for how many
        seconds to wait for it). They are given once."""
        looking = self._looking
        if looking is None:
            return []
        try:
            found = looking.result(timeout=wait)
        except TimeoutError:
            return None
        except Exception as exc:
            self._gone(exc)
            found = []
        self._looking = None
        return found

    def drop(self) -> None:
        """The look asked for is no longer wanted."""
        if self._looking is not None:
            self._dropped.set()
            self._card.stop()
            self._looking = None

    def came_out(self, well: bool) -> None:
        """Whether a way that was given did not end the go when a copy played it. When nearly
        none does, the card does not play this game the same after all."""
        with self._lock:
            self._played, self._well = self._played + 1, self._well + well
            self._came_out = [*self._came_out, well][-KEPT_OF:]
            if len(self._came_out) == KEPT_OF and sum(self._came_out) < KEPT_LEAST * KEPT_OF:
                self._gone(AdapterError("its ways did not come out on the emulator's engine"))

    def tell(self) -> str:
        """How it did since it was last asked this, for the log; nothing if it did not look."""
        with self._lock:
            looks, gave, played, well = self._looks, self._gave, self._played, self._well
            self._looks = self._gave = self._played = self._well = 0
        if not looks:
            return ""
        return (
            f"The graphics card looked {looks} times, at {self._pace:,.0f} frames a second, and "
            f"gave {gave} ways; {well} of the {played} played did not end the go."
        )

    def close(self) -> None:
        self._closed = True
        self._card.close()
        self._pool.shutdown(wait=False, cancel_futures=True)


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
