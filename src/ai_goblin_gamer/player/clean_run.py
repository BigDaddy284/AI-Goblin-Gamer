"""The clean run's line: a line of play with no setback, found by looking ahead (T-753d).

With a proven setback value and a level's end, the lab builds the run before it plays it. With
no cheat on and nothing written, it builds a line of play in steps of ``CLEAN_STEP`` frames from
the starting point, holding a save state after each kept step. From the line's end up to
``CLEAN_PICK`` steps are tried (and at most ``CLEAN_TRIES`` from one moment in all): the state
loaded, ``CLEAN_STEP // CLEAN_MOVE`` moves played, each the move before kept with chance
``CLEAN_KEEP``, else drawn from the lab's moves. A tried step is thrown away when the setback
value is lower after it than at the line's end. When the level value is higher than at the
start, the step is kept and the line is complete. Otherwise the step is looked past: up to
``CLEAN_ROLLS`` times, ``CLEAN_LOOK`` frames of moves drawn afresh every ``CLEAN_MOVE`` frames;
it stands when after one of them the setback value is not lower. Of the steps that stand, the
one whose sight of the screen (shrunk to 11 x 8 blocks of 8 grey levels) has been kept fewest
times so far is kept (the first such). When a moment's tries are used up and no step stood,
the line goes back one step (at the starting point the count starts again). It stops when the
frames played in all (tried steps and looks) reach the budget.

With no level value (``level`` None, T-755a) no level value is read and no step ever counts as
risen: the search goes on until the frames played reach the budget, and gives the longest line
it held (the first to reach that length). Then at most ``held_most`` steps behind the line's
end keep their states: after a step is kept, while more are held, the oldest is let go (never
``start``) and the line never goes back past the oldest held step (when its tries are used up
they start again, as at the starting point).

Every draw comes from one ``random.Random(seed)``, in that order. The line is only a list of
inputs: the counted run plays them from the starting point with no state loaded, and the
referee judges that run (DESIGN.md §3.5, CLAUDE.md §6); nothing seen here counts by itself.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats import CheatsOnError
from ai_goblin_gamer.core import Button, Capability, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding.setbacks import _moves, _whole

CLEAN_STEP = 96  # the frames of one step of the line
CLEAN_MOVE = 8  # the frames one move is held
CLEAN_LOOK = 192  # the frames of one look past a step
CLEAN_ROLLS = 2  # the looks past a step, at most
CLEAN_PICK = 4  # the steps tried at a time
CLEAN_TRIES = 12  # the steps tried from one moment, at most
CLEAN_KEEP = 0.75  # the chance a step's move is the move before
CLEAN_BUDGET = 1_500_000  # the frames played in all, at most
CLEAN_HELD = 600  # with no level value, the steps behind the line's end whose states are held
CLEAN_TOLD = 50  # ``progress`` is told how far the search is every this many kept steps
SIGHT_ROWS, SIGHT_COLUMNS, SIGHT_LEVELS = 8, 11, 32  # the sight of a screen


@dataclass(frozen=True, slots=True)
class CleanLine:
    """What the search found: whether a line reached the level value's rise, its inputs (one
    tuple of button names, sorted, for each frame; empty when none was found), the frames
    played in all, the steps taken back, the furthest frame a line got to, and the level value
    at the start and at the line's end (the start's again when none was found).

    With no level value: whether the longest line has at least one step, its inputs, and the
    level values 0."""

    found: bool
    inputs: tuple[tuple[str, ...], ...]
    played: int
    backs: int
    furthest: int
    level_before: int
    level_after: int


def _place(adapter: EmulatorAdapter, place: object, name: str) -> tuple[str, int, int, bool]:
    """A place as the referee reads it: (region, address, size, big-endian)."""
    if not isinstance(place, Mapping):
        raise InvalidValueError(f"{name} must be a place (region, address, size), got {place!r}")
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    if not isinstance(region, str):
        raise InvalidValueError(f"{name}'s region must be text, got {region!r}")
    _whole(address, f"{name}'s address", 0)
    _whole(size, f"{name}'s size", 1)
    assert isinstance(address, int)
    assert isinstance(size, int)
    known = {r.name: r.size for r in adapter.capabilities.regions}
    if region not in known:
        raise InvalidValueError(f"the emulator has no memory area {region!r} ({name})")
    if address + size > known[region]:
        raise InvalidValueError(f"{name} lies past the end of {region}")
    return region, address, size, place.get("order") == "big"


def _value(adapter: EmulatorAdapter, place: tuple[str, int, int, bool]) -> int:
    region, address, size, big = place
    data = adapter.read_memory(region, address, size)
    return int.from_bytes(data, "big" if big else "little")


def sight(adapter: EmulatorAdapter) -> bytes:
    """The screen shrunk to 11 x 8 blocks of 8 grey levels, as the reference shrinks it: the
    grey of each pixel the mean of its three colours, the screen cut to a whole number of blocks
    from the top left, each block's mean grey divided by 32 and rounded down."""
    screen = adapter.screen()
    height, width = (
        (screen.height // SIGHT_ROWS) * SIGHT_ROWS,
        (screen.width // SIGHT_COLUMNS) * SIGHT_COLUMNS,
    )
    if not height or not width:
        # Narrower than 11 or lower than 8 pixels: no block holds a pixel, so the reference's
        # sight has nothing in it; every such screen looks the same.
        return bytes(SIGHT_ROWS * SIGHT_COLUMNS)
    grey = (
        np.frombuffer(screen.pixels, dtype=np.uint8)
        .reshape(screen.height, screen.width, 3)
        .mean(axis=2)
    )
    blocks = grey[:height, :width].reshape(
        SIGHT_ROWS, height // SIGHT_ROWS, SIGHT_COLUMNS, width // SIGHT_COLUMNS
    )
    return bytes((blocks.mean(axis=(1, 3)) // SIGHT_LEVELS).astype(np.uint8).tobytes())


@dataclass(slots=True)
class _Best:
    seen: int  # how often its sight was kept before; -1 for the step the level rose in
    state: StateHandle
    value: int  # the setback value after it
    sight: bytes | None  # None for the step the level rose in
    step: list[tuple[Button, ...]]
    risen: bool
    level: int


def find_clean_line(  # noqa: PLR0912, PLR0913, PLR0915 - the reference's search, step for step
    adapter: EmulatorAdapter,
    moves: Sequence[Sequence[Button]],
    setback: Mapping[str, Any],
    level: Mapping[str, Any] | None,
    *,
    start: StateHandle,
    budget: int = CLEAN_BUDGET,
    seed: int = 0,
    held_most: int = CLEAN_HELD,
    progress: Callable[[str], object] | None = None,
) -> CleanLine:
    """Look ahead with save states for a line of play from ``start`` to the level value's rise
    with the setback value never lower at a step's end (see the module's docstring); with
    ``level`` None, the longest such line it can find in the budget.

    ``moves``: checked as ``long_play`` checks them; ``setback`` and ``level``: places (region,
    address, size, order) read as the referee reads them, ``level`` or None; ``start``: a save
    state with nothing written on the way to it; ``budget``: a whole number of at least 1;
    ``seed``: a whole number; ``held_most``: a whole number of at least 1, used only with
    ``level`` None; ``progress``: a function or None, told "a line of F frames so far, P frames
    tried" every ``CLEAN_TOLD`` kept steps. All checked before anything is played; a cheat on
    (a frame hook in place) is refused. It writes nothing. At the end, on an error too: every
    state it made let go, ``start`` loaded, no button held; an error is raised.
    """
    chosen = _moves(adapter, moves)
    caps = adapter.capabilities
    for needed in (
        Capability.INPUT,
        Capability.FRAME_ADVANCE,
        Capability.READ_MEMORY,
        Capability.SCREEN,
        Capability.SAVE_STATES,
    ):
        caps.require(needed)
    value_at = _place(adapter, setback, "setback")
    level_at = _place(adapter, level, "level") if level is not None else None
    _whole(budget, "budget", 1)
    _whole(seed, "seed", None)
    _whole(held_most, "held_most", 1)
    if progress is not None and not callable(progress):
        raise InvalidValueError(f"progress must be a function or None, got {progress!r}")
    if not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a StateHandle, got {start!r}")
    if not adapter.state_history(start).clean:
        raise InvalidValueError("start isn't clean: something was written on the way to it")
    if adapter.frame_hooks:
        raise CheatsOnError(
            "a cheat is on (something runs before frames): the line is looked for with none"
        )
    rng = random.Random(seed)
    held: list[StateHandle] = []  # every state made and not yet let go
    try:
        adapter.load_state(start)
        adapter.set_buttons(())
        states, values, tries = [start], [_value(adapter, value_at)], [0]
        line: list[list[tuple[Button, ...]]] = [[]]
        level0 = _value(adapter, level_at) if level_at is not None else 0
        level_after = level0
        longest: list[list[tuple[Button, ...]]] = [[]]  # with no level value, the longest line
        low = 0  # the oldest step whose state is still held (0 with a level value)
        sights: dict[bytes, int] = {}
        move = chosen[0]
        played = backs = furthest = kept = 0
        done = False
        while not done and played < budget:
            k = len(states) - 1
            if tries[k] >= CLEAN_TRIES:
                if k == low:
                    tries[k] = 0
                    continue
                gone = states.pop()
                held.remove(gone)
                adapter.release_state(gone)
                values.pop()
                tries.pop()
                line.pop()
                backs += 1
                continue
            best: _Best | None = None
            for _ in range(CLEAN_PICK):
                if tries[k] >= CLEAN_TRIES:
                    break
                adapter.load_state(states[k])
                tries[k] += 1
                step: list[tuple[Button, ...]] = []
                for _ in range(CLEAN_STEP // CLEAN_MOVE):
                    if rng.random() >= CLEAN_KEEP:
                        move = rng.choice(chosen)
                    adapter.set_buttons(move)
                    adapter.advance_frames(CLEAN_MOVE)
                    step.append(move)
                played += CLEAN_STEP
                now = _value(adapter, value_at)
                if now < values[k]:
                    continue  # the setback value fell across the step
                risen_to = _value(adapter, level_at) if level_at is not None else 0
                risen = level_at is not None and risen_to > level0
                adapter.set_buttons(())
                here = adapter.save_state()
                held.append(here)
                stands = risen
                for _ in range(0 if risen else CLEAN_ROLLS):
                    adapter.load_state(here)
                    for _ in range(CLEAN_LOOK // CLEAN_MOVE):
                        adapter.set_buttons(rng.choice(chosen))
                        adapter.advance_frames(CLEAN_MOVE)
                    played += CLEAN_LOOK
                    if _value(adapter, value_at) >= now:
                        stands = True
                        break
                adapter.set_buttons(())
                if not stands:
                    held.remove(here)
                    adapter.release_state(here)
                    continue
                adapter.load_state(here)
                seen_sight = None if risen else sight(adapter)
                seen = -1 if seen_sight is None else sights.get(seen_sight, 0)
                if best is None or seen < best.seen:
                    if best is not None:
                        held.remove(best.state)
                        adapter.release_state(best.state)
                    best = _Best(seen, here, now, seen_sight, step, risen, risen_to)
                else:
                    held.remove(here)
                    adapter.release_state(here)
                if risen:
                    break
            if best is None:
                continue
            if best.sight is not None:
                sights[best.sight] = sights.get(best.sight, 0) + 1
            states.append(best.state)
            values.append(best.value)
            tries.append(0)
            line.append(best.step)
            done = best.risen
            if done:
                level_after = best.level
            if level_at is None:
                if len(line) > len(longest):
                    longest = [list(s) for s in line]
                while len(states) - 1 - low > held_most:
                    if states[low] is not start:
                        held.remove(states[low])
                        adapter.release_state(states[low])
                    low += 1
            furthest = max(furthest, len(states) - 1)
            kept += 1
            if progress is not None and kept % CLEAN_TOLD == 0:
                progress(
                    f"a line of {(len(states) - 1) * CLEAN_STEP:,} frames so far, "
                    f"{played:,} frames tried"
                )
        if level_at is None:
            line, done = longest, len(longest) > 1
        inputs = (
            tuple(
                tuple(sorted(b.name for b in held_move))
                for step_moves in line
                for held_move in step_moves
                for _ in range(CLEAN_MOVE)
            )
            if done
            else ()
        )
    except BaseException:
        for state in held:
            with contextlib.suppress(GoblinError):
                adapter.release_state(state)
        with contextlib.suppress(GoblinError):
            adapter.load_state(start)
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        raise
    for state in held:
        adapter.release_state(state)
    adapter.load_state(start)
    adapter.set_buttons(())
    return CleanLine(done, inputs, played, backs, furthest * CLEAN_STEP, level0, level_after)
