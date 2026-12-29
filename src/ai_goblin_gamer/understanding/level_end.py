"""The level's end, found in one unbroken play (T-753b).

With no progress value named and a cheat that keeps a go from ending, the lab plays one long
unbroken play from the moment the game is at, with moves drawn at random from its own moves:
every ``LEVEL_MOVE`` frames a move is drawn and held, then the lab looks: it reads the screen
and compares it with the screen read before (the share of the screen that changed), and reads
whole each memory area the sign of play has a usable place in. It never loads a state and
writes nothing (the cheat, switched on by the caller, writes through the cheat engine).

What was read gives the rule. ``usual`` is the 90th percentile of the shares; a burst of screen
change is a look whose share is at least ``mark = max(BURST_LEAST, BURST_TIMES * usual)``. A
byte is a level value when it is higher than the look before at ``RISES_LEAST`` looks or
more; it rose at more looks than it fell at; it changed (up or down) at ``RISES_MOST`` looks at
most; its first change is a rise; and every look at which it changed, up or down, is within
``LEVEL_NEAR`` looks of a burst (T-753e: a fall no longer rules a byte out, since a game whose
rooms branch can take a level's count down once). Best first: the fewest falls; then the most
rises; then every rise by exactly one before not; then the areas in the sign's order; then the
address. Nothing about levels is assumed: a game with no such byte gives none, and the lab says
so.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter
from ai_goblin_gamer.core import Button, Capability, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.observation.screen_changes import diff_screens
from ai_goblin_gamer.understanding.findings import Confidence, Evidence, EvidenceKind, Finding
from ai_goblin_gamer.understanding.finish import END_OF_LEVEL
from ai_goblin_gamer.understanding.playing import usable_sign
from ai_goblin_gamer.understanding.setbacks import _moves, _whole
from ai_goblin_gamer.understanding.starting import Opposed

LEVEL_FRAMES = 200_000  # the play's frames
LEVEL_MOVE = 8  # frames each move is held; the lab looks after each
LEVEL_NEAR = 40  # the most looks between a rise and a burst of screen change
RISES_LEAST = 3  # the fewest rises of a level value
RISES_MOST = 40  # the most rises of a level value
BURST_LEAST = 0.2  # the least share of the screen a burst changes
BURST_TIMES = 5  # a burst changes at least this many times the usual share
LEVEL_TOLD = 5_000  # ``progress`` is told how far the play is every this many frames


@dataclass(frozen=True, slots=True)
class LevelValue:
    """A byte that behaves like a level's count in the play: its area and address, how many
    times it rose, how many times it fell (``falls``: the looks it was lower at than the look
    before), whether every rise was by exactly one, its value at the first and last look,
    the play frame of each rise's look (``frames``) and each rise's value before and after
    (``steps``)."""

    region: str
    address: int
    rises: int
    falls: int
    by_one: bool
    first: int
    last: int
    frames: tuple[int, ...]
    steps: tuple[tuple[int, int], ...]

    @property
    def subject(self) -> str:
        return f"{self.region} 0x{self.address:04X}"


@dataclass(frozen=True, slots=True)
class LevelPlay:
    """The unbroken play and what the rule found in it: the frames played, the looks taken,
    the usual share of the screen that changed between two looks, the mark of a burst, the
    number of bursts, and the level values, best first."""

    frames: int
    looks: int
    usual: float
    mark: float
    bursts: int
    values: tuple[LevelValue, ...]

    @property
    def best(self) -> LevelValue | None:
        return self.values[0] if self.values else None

    def claim(self) -> str | None:
        """The end-of-level finding's claim, from the best value; None with no value."""
        best = self.best
        if best is None:
            return None
        return (
            f"a level ends when {best.subject} goes up with a burst of screen change "
            f"(seen {best.rises} time{'s' * (best.rises != 1)} in one unbroken play of "
            f"{self.frames:,} frames)"
        )

    def to_finding(self, *, with_cheats: bool) -> Finding | None:
        """The ``END_OF_LEVEL`` finding from the best value, one recording evidence per rise;
        None with no value."""
        if not isinstance(with_cheats, bool):
            raise InvalidValueError("with_cheats must be True or False")
        best, claim = self.best, self.claim()
        if best is None or claim is None:
            return None
        evidence = tuple(
            Evidence(
                EvidenceKind.RECORDING,
                f"at frame {frame:,} of one unbroken play {best.subject} went from {before} "
                f"to {after}, within {LEVEL_NEAR} looks of a burst of screen change",
                frames=(Frame(frame),),
                with_cheats=with_cheats,
                details={
                    "kind": "progress",
                    "region": best.region,
                    "address": best.address,
                    "size": 1,
                    "order": "little",
                    "before": before,
                    "after": after,
                    "value_subject": best.subject,
                },
            )
            for frame, (before, after) in zip(best.frames, best.steps, strict=True)
        )
        return Finding(END_OF_LEVEL, claim, Confidence.HIGH, evidence)


def find_level_end(
    adapter: EmulatorAdapter,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    *,
    frames: int = LEVEL_FRAMES,
    seed: int = 0,
    progress: Callable[[str], object] | None = None,
) -> LevelPlay | None:
    """Play one unbroken play from the moment the game is at and find the level values in it
    (see the module's docstring).

    ``moves``: checked as ``long_play`` checks them; ``frames``: a whole number of
    ``LEVEL_MOVE`` or more; ``seed``: a whole number; ``progress``: a function or None, told
    "frame D of F" every ``LEVEL_TOLD`` frames played. All checked before anything is played.
    None, nothing played, when the sign has no usable place. ``frames // LEVEL_MOVE`` moves are
    drawn with one ``random.Random(seed)``, each held ``LEVEL_MOVE`` frames. No state is loaded
    and nothing is written. At the end, on an error too, no button is held; an error is raised.
    """
    chosen = _moves(adapter, moves)
    check_level_frames(frames)
    _whole(seed, "seed", None)
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be a function or None, got {progress!r}")
    places = usable_sign(adapter, opposed)
    if not places:
        return None
    caps = adapter.capabilities
    for needed in (
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
        Capability.SCREEN,
    ):
        caps.require(needed)
    areas = list(dict.fromkeys(place[0] for place in places))
    sizes = {name: caps.region(name).size for name in areas}
    looks = frames // LEVEL_MOVE
    played = looks * LEVEL_MOVE
    rng = random.Random(seed)
    shares: list[float] = []
    reads: dict[str, list[bytes]] = {name: [] for name in areas}
    try:
        last = adapter.screen()
        for look in range(looks):
            adapter.set_buttons(rng.choice(chosen))
            adapter.advance_frames(LEVEL_MOVE)
            now = adapter.screen()
            shares.append(diff_screens(last, now).fraction)
            last = now
            for name in areas:
                reads[name].append(adapter.read_memory(name, 0, sizes[name]))
            done = (look + 1) * LEVEL_MOVE
            if progress is not None and done % LEVEL_TOLD == 0:
                progress(f"frame {done:,} of {played:,}")
    except BaseException:
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        raise
    adapter.set_buttons(())
    return level_rule(played, shares, [(name, reads[name]) for name in areas])


def check_level_frames(frames: object, name: str = "frames") -> int:
    """``frames`` as the unbroken play takes them: a whole number of ``LEVEL_MOVE`` or more."""
    return _whole(frames, name, LEVEL_MOVE)


def level_rule(
    frames: int, shares: Sequence[float], reads: Sequence[tuple[str, Sequence[bytes]]]
) -> LevelPlay:
    """The rule on what was read: ``shares`` the share of the screen changed at each look,
    ``reads`` each area (in the sign's order) and its bytes at each look."""
    share = np.asarray(shares, dtype=np.float64)
    usual = float(np.percentile(share, 90))
    mark = max(BURST_LEAST, BURST_TIMES * usual)
    bursts = np.flatnonzero(share >= mark)
    found: list[tuple[tuple[int, int, bool, int, int], LevelValue]] = []
    for order, (name, data) in enumerate(reads):
        table = np.stack([np.frombuffer(b, dtype=np.uint8) for b in data]).astype(np.int16)
        d = np.diff(table, axis=0)
        ups, downs = (d > 0).sum(axis=0), (d < 0).sum(axis=0)
        kept = (ups >= RISES_LEAST) & (ups > downs) & (ups + downs <= RISES_MOST)
        for where in np.flatnonzero(kept):
            col = int(where)
            changed = [int(x) + 1 for x in np.flatnonzero(d[:, col] != 0)]  # looks it changed at
            if d[changed[0] - 1, col] <= 0:  # its first change is a fall
                continue
            if not all(len(bursts) and np.min(np.abs(bursts - x)) <= LEVEL_NEAR for x in changed):
                continue
            at = [int(x) + 1 for x in np.flatnonzero(d[:, col] > 0)]  # the looks it is higher at
            steps = tuple((int(table[x - 1, col]), int(table[x, col])) for x in at)
            by_one = all(after - before == 1 for before, after in steps)
            value = LevelValue(
                name,
                col,
                len(at),
                int(downs[col]),
                by_one,
                int(table[0, col]),
                int(table[-1, col]),
                tuple((x + 1) * LEVEL_MOVE for x in at),
                steps,
            )
            found.append(((value.falls, -value.rises, not by_one, order, value.address), value))
    found.sort(key=lambda pair: pair[0])
    return LevelPlay(
        frames, len(share), usual, mark, len(bursts), tuple(value for _, value in found)
    )
