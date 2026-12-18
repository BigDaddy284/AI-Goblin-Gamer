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

With ``ground`` (T-756b, the far run's search) the line gains ground: a tried step is measured
by its picture (the screen's grey shrunk to blocks of ``GROUND_BLOCK`` pixels), taken after
every ``GROUND_EVERY`` moves; the shifts (``shift``) across and down between each picture and
the one before are added up: the step's movement. The picture before a step's first is the one
kept with the state it starts from: the last picture of the kept step that ended there (T-756c).
The starting point has none, so a step from it measures only from its first picture to its
next. The line's way is the sum of its kept steps' movements (a step taken back takes its
movement and its picture with it). A
standing step's gain is, while the way is under ``GROUND_SETTLED`` blocks (across plus down),
how far it moved either way; after, how far it moved across (or down, when the way has gone
more down than across) in the way's direction, negative against it. Of the steps that stand
the one of greatest gain is kept, then the fewest seen, then the first. Each move is counted
tried in every tried step it is in, and gained in every one whose gain is over 0; where a tried
step draws a move afresh it draws by ``rng.choices`` with weights ((gained + 1) / (tried + 2))
to the power ``GROUND_POWER`` (the looks past a step draw as without). Without ``ground`` the
search, its draws and its line are as before.

No screen is read right after a state is loaded (T-756c): an emulator may show the picture from
before a load until a frame is advanced (the real EmuHawk does). So a tried step's sight is read
when its frames are played and no button is held, just before its state is saved, and the
picture a step is measured from is the one kept with its state, never one read after the load.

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
# T-756b: the ground a step gains, measured by how far the picture moves
GROUND_BLOCK = 4  # the picture is shrunk to blocks of this many pixels a side
GROUND_EVERY = 6  # the picture is looked at after every this many moves of a tried step
GROUND_REACH = 30  # the furthest the picture is taken to have moved between two looks, in blocks
GROUND_EDGE = 8  # a shift leaves at least this many blocks of the two pictures to compare
GROUND_CLEAR = 0.6  # a shift counts when its difference is under this share of no shift's
GROUND_SETTLED = 8  # the line's way is settled once it has moved this many blocks
GROUND_POWER = 2  # how strongly the moves that gained ground are drawn more often


def picture(adapter: EmulatorAdapter) -> Any:
    """The screen's grey (the mean of the three colours), cut to a whole number of blocks from
    the top left, each block's mean."""
    screen = adapter.screen()
    rows, columns = screen.height // GROUND_BLOCK, screen.width // GROUND_BLOCK
    grey = (
        np.frombuffer(screen.pixels, dtype=np.uint8)
        .reshape(screen.height, screen.width, 3)
        .mean(axis=2)
    )
    return (
        grey[: rows * GROUND_BLOCK, : columns * GROUND_BLOCK]
        .reshape(rows, GROUND_BLOCK, columns, GROUND_BLOCK)
        .mean(axis=(1, 3))
    )


def shift(before: Any, after: Any, axis: int) -> int:
    """How many blocks the picture moved along ``axis`` (1 across, 0 down) from ``before`` to
    ``after``: the shift d from -GROUND_REACH to GROUND_REACH (in that order; only those with
    abs(d) < n - GROUND_EDGE, n the blocks along the axis) whose mean difference between
    ``before`` moved by d and ``after`` (over the part both have) is least (the first such);
    0 unless that difference is under GROUND_CLEAR times the difference with no shift."""
    n = before.shape[axis]
    best_d, best_c, zero = 0, None, None
    for d in range(-GROUND_REACH, GROUND_REACH + 1):
        if abs(d) >= n - GROUND_EDGE:
            continue
        if axis == 1:
            x, y = (
                (before[:, d:], after[:, : n - d])
                if d >= 0
                else (before[:, : n + d], after[:, -d:])
            )
        else:
            x, y = (before[d:], after[: n - d]) if d >= 0 else (before[: n + d], after[-d:])
        c = float(np.abs(x - y).mean())
        if d == 0:
            zero = c
        if best_c is None or c < best_c:
            best_d, best_c = d, c
    return best_d if zero is not None and best_c is not None and best_c < GROUND_CLEAR * zero else 0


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
    gain: int = 0  # T-756b: the ground the step gained
    moved: tuple[int, int] = (0, 0)  # T-756b: how the picture moved over the step
    picture: Any = None  # T-756c: the picture at the step's end (None with ground off)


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
    ground: bool = False,  # T-756b
    progress: Callable[[str], object] | None = None,
) -> CleanLine:
    """Look ahead with save states for a line of play from ``start`` to the level value's rise
    with the setback value never lower at a step's end (see the module's docstring); with
    ``level`` None, the longest such line it can find in the budget.

    ``moves``: checked as ``long_play`` checks them; ``setback`` and ``level``: places (region,
    address, size, order) read as the referee reads them, ``level`` or None; ``start``: a save
    state with nothing written on the way to it; ``budget``: a whole number of at least 1;
    ``seed``: a whole number; ``held_most``: a whole number of at least 1, used only with
    ``level`` None; ``ground``: True or False (T-756b); ``progress``: a function or None, told
    "a line of F frames so far, P frames tried" every ``CLEAN_TOLD`` kept steps. All checked
    before anything is played; a cheat on (a frame hook in place) is refused. It writes
    nothing. At the end, on an error too: every state it made let go, ``start`` loaded, no
    button held; an error is raised.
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
    if not isinstance(ground, bool):
        raise InvalidValueError(f"ground must be True or False, got {ground!r}")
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
        # T-756b
        # T-756c: the picture at each kept step's end, taken before its state was saved (None
        # for the starting point: a screen read right after a state is loaded may be an old one)
        pictures: list[Any] = [None]
        way = [(0, 0)]  # how far the picture has moved along the line, after each kept step
        tried_moves = [0] * len(chosen)
        gained_moves = [0] * len(chosen)

        def draw() -> tuple[Button, ...]:
            if not ground:
                return rng.choice(chosen)
            weights = [
                ((gained_moves[i] + 1) / (tried_moves[i] + 2)) ** GROUND_POWER
                for i in range(len(chosen))
            ]
            return rng.choices(chosen, weights)[0]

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
                way.pop()  # T-756b
                pictures.pop()  # T-756c
                backs += 1
                continue
            best: _Best | None = None
            for _ in range(CLEAN_PICK):
                if tries[k] >= CLEAN_TRIES:
                    break
                adapter.load_state(states[k])
                tries[k] += 1
                step: list[tuple[Button, ...]] = []
                before = pictures[k] if ground else None  # T-756c: never read after a load
                across = down = 0
                for j in range(CLEAN_STEP // CLEAN_MOVE):
                    if rng.random() >= CLEAN_KEEP:
                        move = draw()  # T-756b
                    adapter.set_buttons(move)
                    adapter.advance_frames(CLEAN_MOVE)
                    step.append(move)
                    if ground and j % GROUND_EVERY == GROUND_EVERY - 1:  # T-756b
                        after = picture(adapter)
                        if before is not None:  # T-756c
                            across += shift(before, after, 1)
                            down += shift(before, after, 0)
                        before = after
                played += CLEAN_STEP
                now = _value(adapter, value_at)
                used = {chosen.index(m) for m in step}  # T-756b
                for i in used:
                    tried_moves[i] += 1
                if now < values[k]:
                    continue  # the setback value fell across the step
                # T-756b: the ground the step gained
                far_across, far_down = way[k]
                if abs(far_across) + abs(far_down) < GROUND_SETTLED:
                    gain = abs(across) + abs(down)
                elif abs(far_across) >= abs(far_down):
                    gain = across if far_across > 0 else -across
                else:
                    gain = down if far_down > 0 else -down
                if not ground:
                    gain = 0
                if gain > 0:
                    for i in used:
                        gained_moves[i] += 1
                risen_to = _value(adapter, level_at) if level_at is not None else 0
                risen = level_at is not None and risen_to > level0
                adapter.set_buttons(())
                # T-756c: the sight read before the state is saved, not after a load
                end_sight = sight(adapter)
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
                seen_sight = None if risen else end_sight  # T-756c
                seen = -1 if seen_sight is None else sights.get(seen_sight, 0)
                if best is None or (-gain, seen) < (-best.gain, best.seen):  # T-756b
                    if best is not None:
                        held.remove(best.state)
                        adapter.release_state(best.state)
                    best = _Best(
                        seen,
                        here,
                        now,
                        seen_sight,
                        step,
                        risen,
                        risen_to,
                        gain,
                        (across, down),
                        before,  # T-756c: the step's last picture (its 12th move's)
                    )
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
            way.append((way[k][0] + best.moved[0], way[k][1] + best.moved[1]))  # T-756b
            pictures.append(best.picture)  # T-756c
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
