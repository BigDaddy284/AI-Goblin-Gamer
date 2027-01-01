"""Very many moments of a converted game at once, on a graphics card (T-843).

``Swarm`` converts one game's program and holds it on the card. It is asked three things: what
the memory is after each frame of some presses (``show``, by which the lab sees that the game
runs here as it does in the emulator), which ways on are best from some moments (``beam``), and
to convert the program (``convert``) by what it does from some moments.

The card is reached through OpenCL, which its driver brings along: the driver compiles the
program too. Any other OpenCL device will do, and plays the same, only more slowly.
"""

from __future__ import annotations

import importlib
import io
import os
import re
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt

from ai_goblin_gamer.adapters.swift.cartridge import Cartridge
from ai_goblin_gamer.adapters.swift.ratnes import lift, translate
from ai_goblin_gamer.core import AdapterError

__all__ = [
    "NICHES",
    "VALUES",
    "Found",
    "Swarm",
    "any_device",
    "ask_type",
    "best_device",
    "opencl",
    "pick",
    "way_type",
    "whole_text",
]

RAM_SIZE = 2048
GROUP = 256  # lanes come in multiples of this: cards like that
LOCAL = 64  # and so many go together, always: a driver may compile the program anew for each size
VALUES, NICHES = 16, 6  # as in swarm.cl
PATH = 16_384  # instructions of a frame that are looked at: more do not fit into one
LINES = 16_000  # of converted program at most: what the card's compiler makes of it in a minute
SHARE = 0.9999  # of what the program does is converted, and the rest interpreted
# A card does one thing at a time, the desktop too, and Windows stops what takes 2 seconds.
AT_ONCE = 0.04  # seconds
FRAMES_AT_ONCE = 8  # of a way that is only shown
NEAR = 4.0  # worths that are this near are taken for the same
OVER = 3
SPEED = 200_000.0  # frames a second, until the card has shown how fast it is
NARROWEST, WIDEST = 1000, 65_536  # ways held at once
_i4, _f4, _u4 = "<i4", "<f4", "<u4"

value_type = np.dtype(
    [(n, _i4) for n in ("role", "at", "size", "letter", "big", "op", "reference")]
)
ask_type = np.dtype(
    [
        *((n, _i4) for n in ("pads", "hold", "values", "full")),
        ("count_at", _i4, 2),
        ("count_sign", _i4, 2),
        *((n, _i4) for n in ("foe_at", "foe_full", "niches")),
        ("niche_at", _i4, NICHES),
        ("niche_less", _i4, NICHES),
        *((n, _i4) for n in ("furthest_step", "place_ground", "place_sure", "settled")),
        *((n, _f4) for n in ("care", "place_worth", "health_worth", "foe_worth", "level")),
        *((n, _f4) for n in ("points_most", "stretch", "next_foe")),
        ("value", value_type, VALUES),
    ]
)
way_type = np.dtype(
    [
        *((n, _i4, 2) for n in ("place", "far", "front", "placed")),
        ("share", _f4),
        *((n, _i4) for n in ("passed", "sure", "lasted", "between", "steady")),
        *((n, _f4) for n in ("paid", "hurt", "health")),
        *((n, _i4) for n in ("off_n", "off_bits", "off_paused")),
        *((n, _f4) for n in ("off_lost", "off_let")),
        *((n, _i4) for n in ("foe_place", "foe_whole", "foe_left", "foe_value", "foe_held")),
        *((n, _f4) for n in ("foe_taken", "foe_at", "progress", "points_paid", "ground_paid")),
        *((n, _i4) for n in ("rules", "seen")),
    ]
)
child_type = np.dtype(
    [("key", _u4, 2), ("careful", _f4), ("plain", _f4), ("niche", _u4), ("alive", _i4)]
)

Array = npt.NDArray[Any]


def state_type(wram: int, board: int) -> np.dtype[Any]:
    """The machine between two frames: ``RtState`` of ratnes/machine.h."""
    return np.dtype(
        [
            ("ram", "u1", RAM_SIZE),
            *([("wram", "u1", wram)] if wram else []),
            ("cyc", _u4),
            ("pc", "<u2"),
            *((n, "u1") for n in ("a", "x", "y", "s", "p", "ctrl", "mask", "flag", "turn")),
            *((n, "u1") for n in ("oam", "high", "quiet", "nmi", "strobe")),
            ("shift", "u1", 2),
            ("b", "u1", board),
            ("pad", "u1", 10 if board == 16 else 2),
        ]
    )


@dataclass(frozen=True)
class Found:
    """A way on: from which of the moments, by which moves, what it is worth with and without
    care, and the places it had got to (``through``: another one on the way itself, not only in
    what was looked at beyond it)."""

    begin: int
    moves: tuple[int, ...]
    careful: float
    plain: float
    sure: int
    through: bool = False


def opencl() -> Any:
    """The library that the card is reached by, loaded only where it is used. It is to keep no
    program on disk: a converted game stays in memory (and where its keeping fails, so does it)."""
    # Read as it is loaded; the others are the drivers' own (NVIDIA's, and the tests' stand-in).
    os.environ["PYOPENCL_NO_CACHE"] = os.environ["CUDA_CACHE_DISABLE"] = "1"
    os.environ["POCL_KERNEL_CACHE"] = "0"
    return importlib.import_module("pyopencl")


def best_device() -> Any:
    """The PC's fastest OpenCL graphics card. ``None`` if it has none."""
    try:
        cl = opencl()

        cards = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
        # One that is a part of the processor shares its memory; makers count units their own way.
        cards = [d for d in cards if not d.host_unified_memory] or cards
    except Exception:  # no driver, no platform, a broken one: there is no card then
        return None
    return max(cards, key=lambda d: d.max_compute_units * d.max_clock_frequency, default=None)


def any_device() -> Any:
    """Any OpenCL device, a stand-in for a card where there is none: for the tests."""
    try:
        cl = opencl()

        return next((d for p in cl.get_platforms() for d in p.get_devices()), None)
    except Exception:
        return None


def whole_text() -> int:
    """How long the card's program is without a game's part: every file of it is there."""
    return len(_text("swarm.cl", {"spec.h": "", "blocks.inc": ""}, set()))


def _in_order(numbers: Array) -> Array:
    """What ``argsort`` gives for whole numbers below 2**32, those alike in the order they came,
    and several times as fast: numpy sorts plain numbers quickly, with their places in them."""
    packed = numbers.astype(np.uint64) << np.uint64(32) | np.arange(numbers.size, dtype=np.uint64)
    packed.sort()
    return np.asarray((packed & np.uint64(0xFFFFFFFF)).astype(np.int64))


def _best_first(worth: Array) -> Array:
    """Numbers that put these (``float32``) in order from the highest to the lowest."""
    bits = (-(worth + 0.0) + 0.0).astype(np.float32).view(np.uint32)
    below = bits >> 31 == 1  # of two numbers below nothing the one with more in it is the lower
    return np.asarray(np.where(below, ~bits, bits | np.uint32(0x80000000)))


def pick(children: Array, width: int, quota: int) -> Array:
    """Which children go on: three quarters by their worth with care, the rest by worth without,
    no two alike, and of one kind (``niche``) no more than ``quota``, unless there are too few.
    Of those worth about as much every kind has its turn: where nothing pays for a while, some
    of all that was come to is what the way on may begin with."""
    alive = np.flatnonzero(children["alive"])
    if not alive.size:
        return alive
    careful, plain = children["careful"][alive], children["plain"][alive]
    niche, key = children["niche"][alive], children["key"][alive].astype(np.uint64)
    order = _in_order(_best_first(careful))
    keys = (key[:, 0] << np.uint64(32) | key[:, 1])[order]
    by_key = np.argsort(keys)
    keys = keys[by_key]
    begins = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    first = np.zeros(order.size, bool)
    first[np.minimum.reduceat(by_key, begins)] = True
    order = order[first]  # each once, the best first
    if order.size <= width:
        return np.asarray(alive[order])

    def rank(order: Array) -> Array:
        """Of those in ``order``, how many of its kind come before each."""
        kinds = niche[order]
        by_kind = _in_order(kinds)
        ordered = kinds[by_kind]
        begins = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        ranks = np.empty(order.size, np.int64)
        ranks[by_kind] = np.arange(order.size) - np.repeat(
            begins, np.diff(np.r_[begins, order.size])
        )
        return ranks

    def in_turns(order: Array, worth: Array, ranks: Array) -> Array:
        """Those within the quota, and of those worth about as much one of each kind first."""
        within = ranks < quota
        order, ranks = order[within], ranks[within]
        by_rank = _in_order(ranks)
        about = np.floor(worth[order] / NEAR)[by_rank]
        return np.asarray(order[by_rank[_in_order(_best_first(about))]])

    chosen = in_turns(order, careful, rank(order))[: width * 3 // 4]
    taken = np.zeros(careful.size, bool)
    taken[chosen] = True
    rest = order[~taken[order]]
    by_plain = rest[_in_order(_best_first(plain[rest]))]
    ranks = rank(np.concatenate([chosen, by_plain]))[chosen.size :]
    more = in_turns(by_plain, plain, ranks)[: width - chosen.size]
    taken[more] = True
    chosen = np.concatenate([chosen, more])
    if chosen.size < width:
        rest = order[~taken[order]]
        chosen = np.concatenate([chosen, rest[: width - chosen.size]])
    return np.asarray(alive[chosen])


def _text(name: str, given: dict[str, str], done: set[str]) -> str:
    """The text of a file of the card's program, with those it includes in place."""
    if name in given:
        text = given[name]
    else:
        here = resources.files(__package__)
        file = here / name
        text = (file if file.is_file() else here / "ratnes" / name).read_text("utf-8")
    out = []
    for line in text.splitlines(keepends=True):
        includes = re.match(r'\s*#include "([\w.]+)"', line)
        if includes is None:
            out.append(line)
            continue
        inner = includes[1]
        if inner == "own.h" or (inner in done and inner != "blocks.inc"):
            continue
        done.add(inner)
        out.append(_text(inner, given, done))
    return "".join(out)


class Swarm:
    def __init__(
        self, cartridge: Cartridge, device: Any = None, *, at_once: float = AT_ONCE
    ) -> None:
        """Refuses a cartridge the converter does not know (``AdapterError``)."""
        cl = opencl()

        self._cl, self._at_once = cl, at_once
        try:
            self.game = lift.Game(cartridge, ram_code=True)
        except lift.Refused as exc:
            raise AdapterError(str(exc)) from exc
        self.game.without_reads()
        self.board = 16 if cartridge.mapper == 4 else 8
        self.state = state_type(self.game.wram, self.board)
        device = best_device() if device is None else device
        if device is None:
            raise AdapterError("there is no graphics card to use")
        self.name = str(device.name).strip()
        self._context = cl.Context([device])
        self._queue = cl.CommandQueue(self._context)
        self._lanes = GROUP  # at once: more as it shows how fast it is
        self._program = self._rom = None
        self._rest = 0.0  # the share of the time that the card is left to others
        self._due = 0.0  # when it has been left to them for long enough since it last worked
        self._rested = 0.0  # seconds waited for that
        self._looking = False
        self.speed = SPEED  # frames a second, as last seen, with the picking between them
        self.alone = SPEED  # and without it
        self._worked = 0.0  # seconds, by the card
        self.width = 0  # of the latest beam
        self.converted = 0.0  # the share of what it does that is converted

    # --- the card ------------------------------------------------------------------------------

    def _build(self, defines: Sequence[str], blocks: str = "") -> Any:
        given = {"spec.h": self.game.spec(), "blocks.inc": blocks}
        head = "".join(f"#define {line}\n" for line in ("RT_PLAIN 1", *defines))
        program = self._cl.Program(self._context, head + _text("swarm.cl", given, set()))
        try:
            with warnings.catch_warnings():  # some drivers always have something to say
                warnings.simplefilter("ignore")
                built = program.build(options=["-cl-std=CL1.2", "-w"])
        except self._cl.Error as exc:
            raise AdapterError(f"the card would not take the program: {str(exc)[:600]}") from exc
        kernels = {k.function_name: k for k in built.all_kernels()}
        ours = [d.itemsize for d in (self.state, way_type, ask_type, child_type)]
        there = np.zeros(4, np.uint32)
        kernels["sizes"].set_args(sizes := self._room(there.nbytes))
        self._cl.enqueue_nd_range_kernel(self._queue, kernels["sizes"], (1,), None)
        self._cl.enqueue_copy(self._queue, there, sizes)
        if there.tolist() != ours:
            raise AdapterError(f"the card lays things out differently: {there.tolist()}, {ours}")
        return kernels

    def _give(self, what: Array | bytes) -> Any:
        flags = self._cl.mem_flags
        there = np.frombuffer(what, np.uint8) if isinstance(what, bytes) else what
        return self._cl.Buffer(
            self._context,
            flags.READ_WRITE | flags.COPY_HOST_PTR,
            hostbuf=np.ascontiguousarray(there),
        )

    def _room(self, size: int) -> Any:
        return self._cl.Buffer(self._context, self._cl.mem_flags.READ_WRITE, max(size, 16))

    def _take(self, buffer: Any, kind: np.dtype[Any] | type, count: int) -> Array:
        out = np.empty(count, kind)
        if count:
            self._cl.enqueue_copy(self._queue, out, buffer)
        return out

    def _run(self, kernel: Any, lanes: int, *args: Any) -> None:
        """In pieces that are over soon, so that the desktop gets its turn between them."""
        kernel.set_args(*args)
        at = 0
        while at < lanes:
            some = min(self._lanes, -(-(lanes - at) // GROUP) * GROUP)
            wait = self._due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
                self._rested += wait
            began = time.perf_counter()
            self._cl.enqueue_nd_range_kernel(
                self._queue, kernel, (some,), (LOCAL,), global_work_offset=(at,)
            )
            self._queue.finish()
            took = time.perf_counter() - began
            self._worked += took
            # What the processor does before it works again is rest as well (T-853).
            self._due = began + took + took * self._rest / (1 - self._rest)
            if some == self._lanes:
                if took > self._at_once * 1.5 and self._lanes > GROUP:
                    self._lanes = max(GROUP, self._lanes // 2 // GROUP * GROUP)
                elif took < self._at_once / 2:
                    self._lanes *= 2
            at += some

    def leave(self, rest: float) -> None:
        """From now on leave it to others for this share of the time, if it is looking."""
        if self._looking:
            self._rest = rest

    # --- converting ----------------------------------------------------------------------------

    def convert(self, held: Array, pads: Array, *, lines: int = LINES) -> None:
        """Convert what the program does from the moments ``held`` with ``pads`` (a row of
        presses for each, a byte a frame). What it does elsewhere is still played, by an
        interpreter, only much more slowly."""
        size = len(self.game.prg)
        once = self._walked(held, pads)
        times = once[:, 3]
        seen = {
            (int(p) % size, 0x8000 + (int(p) // size) * 0x2000 + int(p) % 0x2000): int(times[p])
            for p in np.flatnonzero(times)
        }
        if not seen:
            raise AdapterError("the game does not go on from there on the card")
        made = translate.Translator(self.game, seen, 200, once=True, plain=True)
        made.run()
        self.converted, _ = made.keep(SHARE, lines, once[:, :3].astype(np.uint32).tobytes())
        blocks = io.StringIO()
        made.write(blocks)
        defines = ("RT_LIFTED", f"RT_MEETS {made.meets}", f"RT_STORE {len(made.text) + 1}")
        self._program = self._build(defines, blocks.getvalue())
        self._rom = self._give(self.game.image() + made.index())

    def _walked(self, held: Array, pads: Array) -> Array:
        """For each place of the program: in how many frames it ran once, in how many more often,
        how far into the frame (in thousandths) that once was, and how often it ran in all."""
        lanes, frames = pads.shape
        kernels = self._build(("RT_COVER 1", f"RT_PATH {PATH}u"))
        size = 4 * len(self.game.prg)
        rom = self._give(self.game.image())
        states, path, path_n = self._give(held), self._room(lanes * PATH * 4), self._room(lanes * 4)
        out = np.zeros((size, 4), np.int64)
        for frame in range(frames):
            args = (rom, states, self._give(pads[:, frame].astype(np.uint8)), path, path_n)
            kernels["walk"].set_args(*args)
            self._cl.enqueue_nd_range_kernel(self._queue, kernels["walk"], (lanes,), None)
            ran = self._take(path_n, np.uint32, lanes)
            places = self._take(path, np.uint32, lanes * PATH).reshape(lanes, PATH)
            for lane in np.flatnonzero(ran):
                way = places[lane, : ran[lane]]
                here, first, times = np.unique(way, return_index=True, return_counts=True)
                single = times == 1
                out[here[single], 0] += 1
                out[here[~single], 1] += 1
                out[here[single], 2] += 1000 * first[single] // len(way)
                out[here, 3] += times
        out[:, 2] //= np.maximum(out[:, 0], 1)
        return out

    def _ready(self) -> tuple[Any, Any]:
        if self._program is None:
            raise AdapterError("the game has not been converted yet")
        return self._program, self._rom

    # --- asking --------------------------------------------------------------------------------

    def _shown(self, held: Array, pads: Array) -> Iterator[tuple[int, Array]]:
        """Play ``pads`` (a row for each of ``held``, a byte a frame), some frames at a time:
        from which frame on, and the memory after each of them, (lanes, frames, RAM)."""
        kernels, rom = self._ready()
        lanes, frames = pads.shape
        states, presses = self._give(held), self._give(pads.astype(np.uint8))
        played = self._give(np.zeros(lanes * 3, np.uint32))
        most, self._lanes = self._lanes, GROUP
        for at in range(0, frames, FRAMES_AT_ONCE):
            count = min(FRAMES_AT_ONCE, frames - at)
            seen = self._room(lanes * count * RAM_SIZE)
            numbers = [np.uint32(n) for n in (frames, at, count)]
            self._run(
                kernels["show"], lanes, rom, states, presses, *numbers, played, seen,
                np.uint32(lanes),
            )  # fmt: skip
            memory = self._take(seen, np.uint8, lanes * count * RAM_SIZE)
            yield at, memory.reshape(lanes, count, RAM_SIZE)
        self._lanes = most
        self.wrong = self._take(played, np.uint32, lanes * 3).reshape(lanes, 3)

    def show(self, held: Array, pads: Array) -> tuple[Array, Array]:
        """How many frames of ``pads`` (a row for each of ``held``) could be played, and the
        memory after each: (lanes, frames, RAM)."""
        memory = [seen for _, seen in self._shown(held, pads)]
        return self.wrong[:, 0], np.concatenate(memory, axis=1)

    def ends(self, held: Array, pads: Array, frames: Array) -> tuple[Array, Array]:
        """The same, but the memory only after so many ``frames`` of each lane: (lanes, RAM)."""
        out = np.zeros((len(held), RAM_SIZE), np.uint8)
        for at, seen in self._shown(held, pads):
            here = np.flatnonzero((frames > at) & (frames <= at + seen.shape[1]))
            out[here] = seen[here, frames[here] - at - 1]
        return self.wrong[:, 0], out

    def along(self, ask: Array, pads: Array, held: Array, ways: Array, moves: Array) -> Array:
        """Play ``moves`` (a row for each of ``held``) and tell what each way is worth after every
        move: rows of ``child_type``, of which ``alive`` is 0 from where a go was over."""
        kernels, rom = self._ready()
        lanes, steps = moves.shape
        n = len(pads)
        asked, presses = self._give(ask), self._give(pads.astype(np.uint8))
        now, then = (
            (self._room(lanes * self.state.itemsize), self._room(lanes * way_type.itemsize))
            for _ in range(2)
        )
        self._cl.enqueue_copy(self._queue, now[0], np.ascontiguousarray(held))
        self._cl.enqueue_copy(self._queue, now[1], np.ascontiguousarray(ways))
        children = self._room(lanes * n * child_type.itemsize)
        out = np.zeros((lanes, steps), child_type)
        over = np.zeros(lanes, bool)
        for step in range(steps):
            total = np.uint32(lanes * n)
            self._run(kernels["expand"], int(total), rom, asked, presses, *now, children, total)
            chosen = np.arange(lanes) * n + moves[:, step]
            out[:, step] = self._take(children, child_type, int(total))[chosen]
            over |= out["alive"][:, step] == 0
            out["alive"][over, step] = 0
            picked = self._give(chosen.astype(np.uint32))
            self._run(
                kernels["follow"], lanes, rom, asked, presses, *now, picked, *then, np.uint32(lanes)
            )
            now, then = then, now
        return out

    def beam(  # noqa: PLR0913
        self,
        ask: Array,
        pads: Array,
        held: Array,
        ways: Array,
        *,
        depth: int,
        width: int = 0,
        seconds: float = 0.0,
        beyond: int = 0,
        most: int = 24,
        rest: float = 0.0,
        stop: Callable[[], bool] = lambda: False,
    ) -> list[Found]:
        """The best ways on from the moments ``held`` (and what practice knew there, ``ways``):
        at every move all the moves are tried from each of the ``width`` ways held, and the best
        go on. If no width is said it is what the card gets done in about so many ``seconds``,
        of which it is at rest for a share of ``rest``. They are ``depth`` moves long, and those
        that the ways ``beyond`` moves further on came by. One that got to another place is given
        as it is: then no more is looked at than is needed to see that it did. A card that turns
        out much slower than was thought is given ``OVER`` times the ``seconds``: the ways are
        shorter then."""
        self._rest, self._looking = rest, True
        try:
            return self._beam(
                ask,
                pads,
                held,
                ways,
                depth=depth,
                width=width,
                seconds=seconds,
                beyond=beyond,
                most=most,
                stop=stop,
            )
        finally:
            self._rest, self._looking, self._due = 0.0, False, 0.0

    def _beam(  # noqa: PLR0913
        self,
        ask: Array,
        pads: Array,
        held: Array,
        ways: Array,
        *,
        depth: int,
        width: int,
        seconds: float,
        beyond: int,
        most: int,
        stop: Callable[[], bool],
    ) -> list[Found]:
        kernels, rom = self._ready()
        n = len(pads)
        if not width:
            frames = seconds * min(self.speed, self.alone * (1 - self._rest))
            width = round(frames / (n * int(ask["hold"]) * (depth + beyond)))
            width = min(WIDEST, max(NARROWEST, width))
        self.width = width
        quota = max(4, width // 100)
        spent, played, self._worked, self._rested = 0.0, 0, 0.0, 0.0
        until = time.monotonic() + (OVER * seconds or float("inf"))
        asked, presses = self._give(ask), self._give(pads.astype(np.uint8))
        state, way = self.state.itemsize, way_type.itemsize
        rooms = [(self._room(width * state), self._room(width * way)) for _ in range(2)]
        children, picked = self._room(width * n * child_type.itemsize), self._room(width * 4)
        copy = self._cl.enqueue_copy
        copy(self._queue, rooms[0][0], np.ascontiguousarray(held[:width]))
        copy(self._queue, rooms[0][1], np.ascontiguousarray(ways[:width]))
        count, begun = min(len(held), width), int(ways["sure"].max())
        layers: list[Array] = []
        through: int | None = None
        last = np.empty(0, child_type)
        for layer in range(depth + beyond):
            if stop():
                return []
            now, then = rooms[layer % 2], rooms[1 - layer % 2]
            total = np.uint32(count * n)
            began = time.perf_counter()
            self._run(kernels["expand"], int(total), rom, asked, presses, *now, children, total)
            found = self._take(children, child_type, int(total))
            chosen = pick(found, width, quota)
            if not chosen.size:
                break
            last = found[chosen]
            layers.append(chosen.astype(np.uint32))
            copy(self._queue, picked, layers[-1])
            count = chosen.size
            self._run(
                kernels["follow"], count, rom, asked, presses, *now, picked, *then, np.uint32(count)
            )
            spent += time.perf_counter() - began
            played += int(total) * int(ask["hold"])
            if through is None and last["alive"].max() > begun + 1:
                through = layer
            if through is not None and layer >= through + beyond:
                break
            if time.monotonic() > until:
                break
        if played > width * n:
            self.speed, self.alone = played / (spent - self._rested), played / self._worked
        # As far as those lead that lived so much longer. Where none did it is given no further.
        far = min(depth, len(layers) - beyond)
        whole = through is not None and len(layers) > through + beyond
        return _ways_back(layers, last, n, len(layers) if whole else far, most, whole)


def _ways_back(
    layers: list[Array], last: Array, n: int, depth: int, most: int, through: bool
) -> list[Found]:
    """The ways of the last layer, best first: each ``depth`` moves long at most, and no two the
    same; or, when there is one that got through, those as they are."""
    if not layers or depth < 1:
        return []
    order = np.argsort(-last["careful"], kind="stable")
    if through:
        order = order[last["alive"][order] == last["alive"].max()]
    out: list[Found] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    at = order[: 64 * most].astype(np.int64)
    moves = np.zeros((len(layers), at.size), np.int64)
    for layer in range(len(layers) - 1, -1, -1):
        child = layers[layer][at]
        moves[layer], at = child % n, child // n
    ancestors: dict[Any, int] = {}
    for k in range(at.size):
        whole = tuple(moves[:, k].tolist())
        cut = whole[:depth]
        key = (int(at[k]), cut)
        if key in seen:
            continue
        seen.add(key)
        branch = (int(at[k]), cut[: max(1, len(cut) * 3 // 4)])
        ancestors[branch] = ancestors.get(branch, 0) + 1
        if ancestors[branch] > max(1, most // 4):
            continue
        child = last[order[k]]
        out.append(
            Found(
                *key,
                float(child["careful"]),
                float(child["plain"]),
                int(child["alive"]) - 1,
                through,
            )
        )
        if len(out) >= most:
            break
    return out
