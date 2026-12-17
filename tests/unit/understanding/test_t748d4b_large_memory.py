"""T-748d4b: the long play's record and the candidates on an emulator with large memory areas.
The record and the candidates cost memory and time by what changes, not by what the emulator
offers: the checks hold the areas the lab watches (the writable ones, or all when none is), an
area unchanged since the check before is that check's very object, and ``candidates`` puts in a
table only the addresses that change. The results are the same as on ``main``.

Every game and record here is scripted in the test; nothing in it is any real game's. The
practice game is reached through its adapter only (AC 7), by the lab's own way in.
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import inspect
import random
import time
import tracemalloc
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ai_goblin_gamer.adapters import EmulatorAdapter, ScreenImage, StateHandle
from ai_goblin_gamer.core import (
    Button,
    Capabilities,
    Capability,
    Frame,
    GameId,
    InvalidValueError,
    MemoryRegion,
)
from ai_goblin_gamer.understanding import (
    IN_CONTROL_SHARE,
    Check,
    PlayRecord,
    SetbackCandidate,
    Stretch,
    long_play,
    reach_play,
    setback_candidates,
    setbacks,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "0748d4b1")
BUTTONS = tuple(Button(n) for n in ("Left", "Right", "Up", "Down"))
LEFT, RIGHT, UP, DOWN = BUTTONS
MOVES: tuple[tuple[Button, ...], ...] = ((LEFT,), (RIGHT,), (UP,), (DOWN,))
# The small area: the place Right and Left steer and two clocks that run (the game goes on).
PLACE, CLOCK, CLOCK2 = range(3)
SMALL = 8
SIGN = (("RAM", PLACE, "Right", "Left"),)
KB = 1024
HANDLE = StateHandle("kept")


class Wide(EmulatorAdapter):
    """A scripted game in play throughout, with large areas beside its small one.

    ``areas``: (name, size, writable, kind) in the emulator's order; ``kind`` "ram" is the small
    area the pad steers (Right raises ``PLACE``, Left lowers it, the clocks run), "still" an
    area whose bytes never change, "some" an area whose first and last bytes are the game
    frame divided by ``every`` (so it changes once every ``every`` frames). Every read of a
    whole large area is kept (the game frame, and the bytes handed back unless ``keep`` is
    False); every read, save, load, release and write is counted."""

    def __init__(
        self, areas: Sequence[tuple[str, int, bool, str]], *, every: int = 500, keep: bool = True
    ) -> None:
        super().__init__()
        self.areas = tuple(areas)
        self.keep = keep  # whether the bytes of whole reads are kept (not when memory is traced)
        self.every = every
        self.ram = bytearray(SMALL)
        self.ram[PLACE] = 100
        self.still = {
            name: bytearray(i % 251 for i in range(size))
            for name, size, _, kind in areas
            if kind == "still"
        }
        self.frame = 0
        self.held: frozenset[Button] = frozenset()
        self.states: dict[str, tuple[bytes, int]] = {}
        self.made = 0
        self.writes = 0
        self.reads: dict[str, int] = {name: 0 for name, *_ in areas}
        self.whole: dict[str, list[tuple[int, bytes]]] = {name: [] for name, *_ in areas}

    def _do_connect(self) -> Capabilities:
        return Capabilities(
            frozenset(Capability),
            tuple(MemoryRegion(name, size, writable) for name, size, writable, _ in self.areas),
            BUTTONS,
        )

    def _do_disconnect(self) -> None:
        pass

    def _do_game_id(self) -> GameId:
        return GAME

    def _do_current_frame(self) -> Frame:
        return Frame(self.frame)

    def _do_set_speed(self, percent: int) -> None:
        pass

    def _do_advance_frames(self, count: int) -> None:
        ram = self.ram
        for _ in range(count):
            ram[PLACE] = (ram[PLACE] + (RIGHT in self.held) - (LEFT in self.held)) % 256
            ram[CLOCK] = (ram[CLOCK] + 1) % 256
            ram[CLOCK2] = (ram[CLOCK2] + 3) % 256
            self.frame += 1

    def _kind(self, region: str) -> tuple[int, str]:
        for name, size, _, kind in self.areas:
            if name == region:
                return size, kind
        raise AssertionError(region)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.reads[region] += 1
        size, kind = self._kind(region)
        if kind == "ram":
            return bytes(self.ram[address : address + length])
        if kind == "still":
            data = bytes(self.still[region][address : address + length])
        else:
            area = bytearray(size)
            area[0] = area[-1] = (self.frame // self.every) % 256
            data = bytes(area[address : address + length])
        if address == 0 and length == size:
            self.whole[region].append((self.frame, data if self.keep else b""))
        return data

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.writes += 1

    def _do_screen(self) -> ScreenImage:
        return ScreenImage(1, 1, bytes(3))

    def _do_set_buttons(self, pressed: frozenset[Button]) -> None:
        self.held = pressed

    def _do_save_state(self) -> StateHandle:
        self.made += 1
        handle = StateHandle(f"s{self.made}")
        self.states[handle.id] = (bytes(self.ram), self.frame)
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        ram, self.frame = self.states[handle.id]
        self.ram[:] = ram

    def _do_release_state(self, handle: StateHandle) -> None:
        del self.states[handle.id]


def connected(areas: Sequence[tuple[str, int, bool, str]], **options: Any) -> Wide:
    game = Wide(areas, **options)
    game.connect()
    return game


def play(game: Wide, frames: int, seed: int = 1) -> PlayRecord:
    record = long_play(game, SIGN, MOVES, frames=frames, seed=seed)
    assert record is not None
    return record


# --- AC 1: the areas the lab watches -----------------------------------------------------------


def test_ac1_the_checks_hold_the_writable_areas_alone_in_the_emulators_order() -> None:
    game = connected(
        (
            ("FIRST", 64, True, "some"),
            ("ROM", 128, False, "still"),
            ("RAM", SMALL, True, "ram"),
            ("LAST", 32, True, "still"),
        )
    )
    record = play(game, 500)
    assert len(record.checks) == 5
    for check in record.checks:
        assert list(check.memory) == ["FIRST", "RAM", "LAST"]
    assert game.reads["ROM"] == 0  # the read-only area is not even read
    record.release(game)


def test_ac1_with_no_writable_area_the_checks_hold_all_of_them() -> None:
    game = connected(
        (("ROM", 128, False, "still"), ("RAM", SMALL, False, "ram"), ("CHR", 64, False, "some"))
    )
    record = play(game, 500)
    for check in record.checks:
        assert list(check.memory) == ["ROM", "RAM", "CHR"]
    record.release(game)


# --- AC 2: an unchanged area is held once ------------------------------------------------------


def test_ac2_an_area_that_never_changes_is_one_object_and_one_that_changes_new_at_its_changes() -> (
    None
):
    game = connected(
        (
            ("STILL", 4 * KB, True, "still"),
            ("SOME", 4 * KB, True, "some"),
            ("RAM", SMALL, True, "ram"),
        ),
        every=500,
    )
    record = play(game, 10_000)
    checks = record.checks
    assert len(checks) == 100
    first = checks[0].memory["STILL"]
    assert all(c.memory["STILL"] is first for c in checks)
    # SOME changes once every 500 frames, so at every fifth check
    new_at = [
        i for i in range(1, 100) if checks[i].memory["SOME"] is not checks[i - 1].memory["SOME"]
    ]
    assert new_at == list(range(5, 100, 5))
    # each check's bytes are what the emulator held at that check (a plain read: the spy)
    for name in ("STILL", "SOME"):
        reads = game.whole[name]
        assert [frame for frame, _ in reads] == [c.frame for c in checks]
        assert [data for _, data in reads] == [bytes(c.memory[name]) for c in checks]
    assert checks[57].memory["SOME"][0] == checks[57].memory["SOME"][-1] == 57 // 5
    # the small area changes at every check (its clocks run): a new object each time
    assert all(checks[i].memory["RAM"] is not checks[i - 1].memory["RAM"] for i in range(1, 100))
    assert game.writes == 0
    record.release(game)


def test_ac2_the_check_before_is_any_check_the_way_backs_second_check_too() -> None:
    # the rule as ``_read`` applies it: the object of the check before when equal, else the new
    before = {"A": bytes(4), "B": b"abcd"}
    game = connected((("A", 4, True, "still"), ("B", 4, True, "still")))
    game.still["A"][:] = bytes(4)
    game.still["B"][:] = b"abcd"
    again = setbacks._read(game, before)
    assert again["A"] is before["A"]
    assert again["B"] is before["B"]
    game.still["B"][3] = 0
    changed = setbacks._read(game, again)
    assert changed["A"] is before["A"]
    assert changed["B"] is not before["B"]
    assert changed["B"] == b"abc\x00"
    fresh = setbacks._read(game, None)
    assert fresh == {"A": bytes(4), "B": b"abc\x00"}


# --- AC 3: the same candidates as on main ------------------------------------------------------
# ``on_main`` and its two helpers are ``candidates``, ``_areas`` and ``_staircase`` as they are
# on ``main`` (T-748d2, commit cfccb9b), kept here word for word as a plain reading: every
# area's whole table of every check. Updated on purpose by T-748d7 (plan change 1): ``on_main``
# takes T-748d7's rule, written out on the whole tables (its four rule lines below; T-748d2's
# kept in a comment), so that its point stays: the changing-addresses path gives the same as
# the whole-table path.


def _main_areas(record: PlayRecord) -> tuple[tuple[str, int], ...]:
    """The areas of the record's checks, in the first check's order; every check must have the
    same areas of the same sizes, and every stretch's checks must be in the record."""
    first = record.checks[0].memory
    areas = tuple((name, len(data)) for name, data in first.items())
    for check in record.checks:
        if tuple((name, len(data)) for name, data in check.memory.items()) != areas:
            raise InvalidValueError("every check of a record must hold the same memory areas")
    for stretch in record.stretches:
        for index in (stretch.before, stretch.after):
            if isinstance(index, bool) or not isinstance(index, int):
                raise InvalidValueError(f"a stretch's check must be a whole number: {index!r}")
            if not 0 <= index < len(record.checks):
                raise InvalidValueError(f"a stretch's check {index} is not in the record")
    return areas


def _main_staircase(
    befores: npt.NDArray[np.int16], afters: npt.NDArray[np.int16], small: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """For each byte: of the stretches it changed across, two in a row were small falls and the
    value after the first is the value before the second."""
    found = np.zeros(befores.shape[1], dtype=bool)
    last_small = np.zeros(befores.shape[1], dtype=bool)  # its last change was a small fall
    last_after = np.zeros(befores.shape[1], dtype=np.int16)  # the value after its last change
    for before, after, fell in zip(befores, afters, small, strict=True):
        changed = before != after
        found |= fell & last_small & (last_after == before)
        last_small = np.where(changed, fell, last_small)
        last_after = np.where(changed, after, last_after)
    return found


def on_main(record: PlayRecord) -> tuple[SetbackCandidate, ...]:
    """The values in a long play's record that behave like a count of setbacks (T-748d2).

    For every byte of every area in the checks' memory: ``in_control``, the steps in control
    (two checks next to each other in the record, both in control) across which it differs;
    across each stretch, its value at the ``after`` check minus its value at the ``before``
    check (a plain difference, no wrap): from -1 down to -``SMALL_FALL`` a small fall, above 0
    a rise, below -``SMALL_FALL`` a big fall. A candidate fell a little across 2 or more
    stretches, changed in control at most ``IN_CONTROL_SHARE`` of its changes across stretches,
    and shows a staircase (``_staircase``). Most falls first, then fewest changes in control,
    then the areas in the record's order, then the address. Not a ``PlayRecord``:
    ``InvalidValueError``.
    """
    if not isinstance(record, PlayRecord):
        raise InvalidValueError(f"expected a PlayRecord, got {record!r}")
    if not record.checks or not record.stretches:
        return ()
    areas = _main_areas(record)
    held = np.array([check.held for check in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, SetbackCandidate]] = []
    for order, (name, size) in enumerate(areas):
        if size == 0:
            continue
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8) for c in record.checks]
        ).astype(np.int16)

        # Updated on purpose by T-754c: 0 then 255 is -1, and a change that is not then a small
        # fall onto the first check's value is none; the lines were:
        #     in_control = (values[1:] != values[:-1])[steps].sum(axis=0)
        #     step_change = (values[1:] - values[:-1])[steps]
        #     change = afters - befores
        def wrapped_and_reset(
            b: npt.NDArray[np.int16], a: npt.NDArray[np.int16], start: npt.NDArray[np.int16]
        ) -> npt.NDArray[np.int16]:
            c = np.where((b == 0) & (a == 255), -1, a - b)
            again = (c != 0) & ~((c < 0) & (c >= -SMALL_FALL)) & (a == start)
            return np.where(again, 0, c).astype(np.int16)

        step_change = wrapped_and_reset(values[:-1][steps], values[1:][steps], values[0])
        in_control = (step_change != 0).sum(axis=0)
        # Updated on purpose by T-754a (plan change 3): the small falls in control
        small_in = ((step_change < 0) & (step_change >= -SMALL_FALL)).sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = wrapped_and_reset(befores, afters, values[0])
        # T-748d2's rule lines:
        #     small = (change < 0) & (change >= -SMALL_FALL)
        #     falls = small.sum(axis=0)
        #     rises = (change > 0).sum(axis=0)
        #     big_falls = (change < -SMALL_FALL).sum(axis=0)
        #     kept = (falls >= 2) & (in_control * whole <= (falls + rises + big_falls) * share)
        pressed = np.array([[s.pressed] for s in record.stretches], dtype=bool)
        changed = change != 0
        small = (change < 0) & (change >= -SMALL_FALL) & ~pressed
        falls = small.sum(axis=0)
        rises = (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        # Updated on purpose by T-754a (plan change 3); the line was:
        # against = in_control + (changed & ~small & ~pressed).sum(axis=0)
        held_in = np.where(small_in <= falls, in_control - small_in, in_control)
        against = held_in + (changed & ~small & ~pressed).sum(axis=0)
        kept = (falls >= 2) & (against * whole <= (falls + (changed & pressed).sum(axis=0)) * share)
        kept &= _main_staircase(befores, afters, small)
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for address in np.flatnonzero(kept).tolist():
            found.append(
                (
                    order,
                    SetbackCandidate(
                        region=name,
                        address=address,
                        falls=int(falls[address]),
                        rises=int(rises[address]),
                        big_falls=int(big_falls[address]),
                        in_control=int(in_control[address]),
                        fell_at=tuple(np.flatnonzero(small[:, address]).tolist()),
                        lowest=int(lowest[address]),
                        highest=int(highest[address]),
                        # Updated on purpose by T-754a (plan change 3): the new field
                        fell_in_control=int(small_in[address]),
                    ),
                )
            )
    found.sort(key=lambda item: (-item[1].falls, item[1].in_control, item[0], item[1].address))
    return tuple(candidate for _, candidate in found)


def shared(
    checks: Sequence[tuple[bool, Mapping[str, bytes]]],
) -> list[tuple[bool, dict[str, bytes]]]:
    """The checks with each area's object shared with the check before where its bytes are the
    same, as step 2 makes them."""
    made: list[tuple[bool, dict[str, bytes]]] = []
    for held, memory in checks:
        now = {}
        for name, data in memory.items():
            was = made[-1][1].get(name) if made else None
            now[name] = was if was is not None and was == data else bytes(data)
        made.append((held, now))
    return made


def record_of(
    checks: Sequence[tuple[bool, Mapping[str, bytes]]], pressed: Collection[int] = ()
) -> PlayRecord:
    """A record of these checks with its stretches as the long play makes them; those whose
    indexes are in ``pressed`` the lab pressed its way back at (T-748d7)."""
    made = []
    stretches: list[Stretch] = []  # T-748d7: typed, as its length is read below
    last_held: int | None = None
    opened: int | None = None
    for index, (held, memory) in enumerate(checks):
        made.append(Check(index * 100, held, memory))
        if held:
            if opened is not None:
                # Updated on purpose by T-748d7 (plan change 1): the stretch may be pressed
                # stretches.append(Stretch(opened, index, False, 0, HANDLE, HANDLE))
                by_press = len(stretches) in pressed
                stretches.append(Stretch(opened, index, by_press, 0, HANDLE, HANDLE))
                opened = None
            last_held = index
        elif opened is None and last_held is not None:
            opened = last_held
    return PlayRecord(tuple(made), tuple(stretches), len(made) * 100, 1, False)


def random_record(seed: int) -> PlayRecord:
    """Two or three areas of random small sizes; values that step down, rise, wrap and stay;
    an area that stays for a while (so checks share objects); the last byte changes too.
    Updated on purpose by T-748d7 (plan change 1): every stretch pressed or not at random, the
    values falling a little the more across one that ended by itself and put back up or
    wrapped the more across a pressed one, seldom otherwise (so that both kinds are tried on
    every seed and candidates are found). The old lines:

        rng = random.Random(seed)
        count = rng.randint(2, 80)
        held = [rng.random() < 0.6 for _ in range(count)]
        sizes = {"RAM": rng.randint(1, 16), "WORK": rng.randint(0, 6), "ZED": rng.randint(1, 5)}
        value = {name: [rng.randint(0, 6) for _ in range(size)] for name, size in sizes.items()}
        checks: list[tuple[bool, Mapping[str, bytes]]] = []
        for is_held in held:
            for values in value.values():
                if rng.random() < 0.5:
                    continue  # the area stays the same at this check
                for i in range(len(values)):
                    roll = rng.random()
                    if roll < 0.25:
                        values[i] = max(0, values[i] - rng.choice((1, 1, 2, 17)))
                    elif roll < 0.32:
                        values[i] = min(255, values[i] + rng.randint(1, 40))
                    elif roll < 0.34:
                        values[i] = rng.choice((0, 255))
            checks.append((is_held, {name: bytes(values) for name, values in value.items()}))
        return record_of(shared(checks))
    """
    rng = random.Random(seed)
    count = rng.randint(2, 80)
    held = [rng.random() < 0.6 for _ in range(count)]
    sizes = {"RAM": rng.randint(1, 16), "WORK": rng.randint(0, 6), "ZED": rng.randint(1, 5)}
    value = {name: [rng.randint(0, 6) for _ in range(size)] for name, size in sizes.items()}
    checks: list[tuple[bool, Mapping[str, bytes]]] = []
    pressed: set[int] = set()
    stretches = 0
    away = False  # a stretch is open
    by_press = False  # the open stretch is pressed
    for index, is_held in enumerate(held):
        if not is_held and not away and index > 0 and any(held[:index]):
            away, by_press = True, rng.random() < 0.4
            if by_press:
                pressed.add(stretches)
        fall, rise, wrap = (0.1, 0.3, 0.05) if by_press else (0.3, 0.02, 0.01)
        if not away:
            fall, rise, wrap = 0.02, 0.01, 0.005
        for values in value.values():
            if rng.random() < 0.5:
                continue  # the area stays the same at this check
            for i in range(len(values)):
                roll = rng.random()
                if roll < fall:
                    values[i] = max(0, values[i] - rng.choice((1, 1, 2, 17)))
                elif roll < fall + rise:
                    values[i] = min(255, values[i] + rng.randint(1, 40))
                elif roll < fall + rise + wrap:
                    values[i] = rng.choice((0, 255))
        checks.append((is_held, {name: bytes(values) for name, values in value.items()}))
        if is_held and away:
            stretches += 1
            away = by_press = False
    return record_of(shared(checks), pressed=pressed)


def as_main(found: tuple[SetbackCandidate, ...]) -> tuple[SetbackCandidate, ...]:
    """Updated on purpose by T-751d: the candidates without ``fell_from``, the new last field
    that ``main``'s rule never had (each one's own is checked by T-751d's finder tests)."""
    return tuple(dataclasses.replace(c, fell_from=0) for c in found)


@pytest.mark.parametrize("seed", range(40))
def test_ac3_the_same_as_main_on_random_records_with_shared_objects(seed: int) -> None:
    record = random_record(seed)
    # Updated on purpose by T-751d: assert setback_candidates(record) == on_main(record)
    assert as_main(setback_candidates(record)) == on_main(record)


def test_ac3_the_random_records_share_objects_and_give_candidates_and_none() -> None:
    # the comparison above is not over empty lists only, nor over records sharing nothing
    records = [random_record(seed) for seed in range(40)]
    assert sum(1 for r in records if on_main(r)) >= 5
    assert sum(1 for r in records if not on_main(r)) >= 5
    # Added by T-748d7 (plan change 1): both kinds of stretch are in the records
    assert sum(1 for r in records if {s.pressed for s in r.stretches} == {False, True}) >= 20
    assert all(
        any(
            a.memory[name] is b.memory[name]
            for a, b in zip(r.checks, r.checks[1:], strict=False)
            for name in a.memory
        )
        for r in records
        if len(r.checks) > 3
    )


def test_ac3_a_changing_byte_at_an_areas_last_address_and_first() -> None:
    def area(first: int, last: int) -> bytes:
        return bytes([first]) + bytes(30) + bytes([last])

    held = [True, False, True, False, True, False, True, True, True]
    lasts = [5, 5, 4, 4, 3, 3, 2, 2, 2]
    firsts = [9, 9, 8, 8, 7, 7, 6, 6, 6]
    record = record_of(
        shared([(h, {"RAM": area(f, v)}) for h, f, v in zip(held, firsts, lasts, strict=True)])
    )
    found = setback_candidates(record)
    # Updated on purpose by T-751d: assert found == on_main(record)
    assert as_main(found) == on_main(record)
    assert [(c.region, c.address, c.falls) for c in found] == [("RAM", 0, 3), ("RAM", 31, 3)]


def _d2_module() -> Any:
    path = Path(__file__).with_name("test_t748d2_setback_candidates.py")
    spec = importlib.util.spec_from_file_location("t748d2_hand_made", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _calls(function: Callable[..., Any]) -> list[dict[str, Any]]:
    """Each set of arguments a test function of T-748d2 is run with (its parametrize marks)."""
    marks = [m for m in getattr(function, "pytestmark", []) if m.name == "parametrize"]
    if not inspect.signature(function).parameters:
        return [{}]
    assert len(marks) == 1, function.__name__
    names, values = marks[0].args[0], marks[0].args[1]
    names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
    calls = []
    for each in values:
        value = each.values if hasattr(each, "values") and hasattr(each, "marks") else each
        given = value if len(names) > 1 else (value,)
        calls.append(dict(zip(names, given, strict=True)))
    return calls


def test_ac3_the_same_as_main_on_t748d2s_hand_made_records(monkeypatch: pytest.MonkeyPatch) -> None:
    # every test of T-748d2 is run again here with ``setback_candidates`` giving this branch's
    # answer and asserting it is main's on the very same record (or both refuse it)
    module = _d2_module()
    seen: list[PlayRecord] = []

    def both(record: Any) -> tuple[SetbackCandidate, ...]:
        try:
            got = setback_candidates(record)
        except InvalidValueError:
            with pytest.raises(InvalidValueError):
                on_main(record)
            raise
        # Updated on purpose by T-751d: assert got == on_main(record)
        assert as_main(got) == on_main(record)
        seen.append(record)
        return got

    monkeypatch.setattr(module, "setback_candidates", both)
    ran = 0
    for name, function in vars(module).items():
        # its constants test asserts the module's own function is the export: no record in it
        if name == "test_ac1_the_constants":
            continue
        if name.startswith("test_") and inspect.isfunction(function):
            for arguments in _calls(function):
                function(**arguments)
                ran += 1
    assert ran >= 60
    assert len(seen) >= 70
    assert sum(1 for r in seen if on_main(r)) >= 20


def test_ac3_the_same_as_main_on_a_long_plays_record() -> None:
    # step 2's own record: a play on the scripted emulator, its areas shared between checks;
    # stretches made by hand over its checks, a byte of the small area read as a count
    game = connected(
        (
            ("STILL", 2 * KB, True, "still"),
            ("SOME", 2 * KB, True, "some"),
            ("RAM", SMALL, True, "ram"),
        ),
        every=300,
    )
    record = play(game, 6000)
    held = [i % 7 not in (3, 4) for i in range(len(record.checks))]
    checks = [Check(c.frame, h, c.memory) for c, h in zip(record.checks, held, strict=True)]
    made = record_of([(c.held, c.memory) for c in checks])
    assert made.stretches
    assert any(
        a.memory["STILL"] is b.memory["STILL"]
        for a, b in zip(made.checks, made.checks[1:], strict=False)
    )
    # Updated on purpose by T-751d: assert setback_candidates(made) == on_main(made)
    assert as_main(setback_candidates(made)) == on_main(made)
    record.release(game)


# --- AC 4: large memory ------------------------------------------------------------------------


def large_record() -> tuple[PlayRecord, int]:
    """3,000 checks and 60 stretches: a 128 KB area that never changes (one object), a 128 KB
    area in which 40 bytes change at 10 checks, a 64 KB area in which 2,000 bytes change at 30
    checks (the checks between share their objects), and a 2 KB area with a staircase byte; the
    changes of the large areas fall at checks in control far from any stretch. The staircase
    byte's address is handed back."""
    rng = np.random.default_rng(748)
    count, stretches = 3000, 60
    held = [True] * count
    for s in range(stretches):
        held[50 * s + 11] = False  # stretch s: from check 50s + 10 to 50s + 12
    still = bytes(rng.integers(0, 256, 128 * KB, dtype=np.uint8))
    some = bytearray(rng.integers(0, 256, 128 * KB, dtype=np.uint8).tobytes())
    some_at = rng.choice(128 * KB, size=40, replace=False)
    many = bytearray(rng.integers(0, 256, 64 * KB, dtype=np.uint8).tobytes())
    many_at = rng.choice(64 * KB, size=2000, replace=False)
    small = bytearray(2 * KB)
    stair = 1234
    small[stair] = 5
    some_changes = {50 * s + 30 for s in range(0, 60, 6)}  # 10 checks
    many_changes = {50 * s + 30 for s in range(0, 60, 2)}  # 30 checks
    objects = {"STILL": still, "SOME": bytes(some), "MANY": bytes(many), "SMALL": bytes(small)}
    checks = []
    for k in range(count):
        if k in some_changes:
            for a in some_at.tolist():
                some[a] = (some[a] + 1) % 256
            objects["SOME"] = bytes(some)
        if k in many_changes:
            for a in many_at.tolist():
                many[a] = (many[a] + 7) % 256
            objects["MANY"] = bytes(many)
        if k % 50 == 11 and k // 50 % 5 != 4:
            small[stair] -= 1  # a small fall across this stretch: 5, 4, 3, 2, 1
            objects["SMALL"] = bytes(small)
        elif k % 50 == 11:
            # Updated on purpose by T-754c (plan change 2b): back up to 6, as back to 5, the
            # first value, is now a setting-again (no rise); the line was:
            # small[stair] = 5  # back up across every fifth stretch (pressed: T-748d7)
            small[stair] = 6  # back up across every fifth stretch (pressed: T-748d7)
            objects["SMALL"] = bytes(small)
        checks.append(Check(k * 100, held[k], dict(objects)))
    record = PlayRecord(
        tuple(checks),
        # Updated on purpose by T-748d7 (plan change 1): every fifth stretch, where the
        # staircase byte goes back up, is one the lab pressed its way back at
        # tuple(
        #     Stretch(50 * s + 10, 50 * s + 12, False, 0, HANDLE, HANDLE) for s in range(stretches)
        # ),
        tuple(
            Stretch(50 * s + 10, 50 * s + 12, s % 5 == 4, 0, HANDLE, HANDLE)
            for s in range(stretches)
        ),
        count * 100,
        1,
        False,
    )
    return record, stair


def test_ac4_candidates_on_large_memory_fast_and_small() -> None:
    # The same record through the function on ``main`` is not run: its table of every check of
    # every area would need over a gigabyte (3,000 checks of 322 KB, widened to two bytes each).
    record, stair = large_record()
    assert len(record.checks) == 3000
    assert len(record.stretches) == 60
    assert len({id(c.memory["STILL"]) for c in record.checks}) == 1
    assert len({id(c.memory["SOME"]) for c in record.checks}) == 11
    assert len({id(c.memory["MANY"]) for c in record.checks}) == 31
    gc.collect()
    tracemalloc.start()
    try:
        began = time.perf_counter()
        found = setback_candidates(record)
        took = time.perf_counter() - began
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [(c.region, c.address) for c in found] == [("SMALL", stair)]
    (candidate,) = found
    assert (candidate.falls, candidate.rises, candidate.big_falls, candidate.in_control) == (
        48,
        12,
        0,
        0,
    )
    assert candidate.fell_at == tuple(s for s in range(60) if s % 5 != 4)
    # Updated on purpose by T-754c (plan change 2b): highest 5 -> 6 (the value put back to)
    assert (candidate.lowest, candidate.highest) == (1, 6)
    assert took < 5.0
    assert peak < 100 * 1024 * 1024


# --- AC 5: the long play on large memory -------------------------------------------------------


@pytest.mark.slow
def test_ac5_the_long_play_on_large_memory_stays_small() -> None:
    game = connected(
        (
            ("WIDE", 128 * KB, True, "still"),
            ("ROM", 128 * KB, False, "still"),
            ("RAM", SMALL, True, "ram"),
        ),
        keep=False,
    )
    gc.collect()
    tracemalloc.start()
    try:
        record = play(game, 100_000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(record.checks) == 1000
    assert all(c.held for c in record.checks)
    assert game.reads["WIDE"] == 1000  # read from the emulator at every check
    assert len(game.whole["WIDE"]) == 1000
    assert len({id(c.memory["WIDE"]) for c in record.checks}) == 1  # but held once
    assert game.reads["ROM"] == 0
    assert peak < 20 * 1024 * 1024
    record.release(game)


# --- AC 7: the practice game -------------------------------------------------------------------


def practice_play(seed: int) -> tuple[PracticeAdapter, PlayRecord]:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    way = reach_play(adapter)
    names = [b.name for b in adapter.capabilities.buttons]
    dirs = [n for n in names if n.split()[-1] in ("Up", "Down", "Left", "Right")]
    acts = [n for n in names if n.split()[-1] in ("A", "B")]
    moves = [(Button(d),) for d in dirs] + [(Button(d), Button(b)) for b in acts for d in dirs]
    record = long_play(adapter, way.opposed, moves, frames=6000, seed=1)
    assert record is not None
    return adapter, record


def main_read(adapter: EmulatorAdapter, before: object) -> Mapping[str, bytes]:
    """``_read`` as on ``main``: every area the emulator offers, read whole, never shared."""
    return {r.name: adapter.read_memory(r.name, 0, r.size) for r in adapter.capabilities.regions}


def test_ac7_the_practice_game_as_on_main(monkeypatch: pytest.MonkeyPatch) -> None:
    game, record = practice_play(5)
    with monkeypatch.context() as patched:
        patched.setattr(setbacks, "_read", main_read)
        main_game, on_main_record = practice_play(5)
    assert record.stretches
    assert [(c.frame, c.held, dict(c.memory)) for c in record.checks] == [
        (c.frame, c.held, dict(c.memory)) for c in on_main_record.checks
    ]
    assert [(s.before, s.after, s.pressed, s.waited) for s in record.stretches] == [
        (s.before, s.after, s.pressed, s.waited) for s in on_main_record.stretches
    ]
    assert (record.frames, record.alive_least, record.not_back) == (
        on_main_record.frames,
        on_main_record.alive_least,
        on_main_record.not_back,
    )
    assert setback_candidates(record) == on_main(on_main_record) == on_main(record)
    record.release(game)
    on_main_record.release(main_game)
    assert game.write_log.is_clean


def test_the_module_text_says_it() -> None:
    text = " ".join((setbacks.__doc__ or "").split())
    assert "T-748d4b" in text
    assert "held once for the whole play" in text
    check = " ".join((Check.__doc__ or "").split())
    assert "the writable ones" in check
    assert "very object" in check
    assert IN_CONTROL_SHARE == (1, 10)
    assert SMALL_FALL == 16
