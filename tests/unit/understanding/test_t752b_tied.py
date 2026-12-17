"""T-752b: when several values fall at exactly the same setbacks (a count and the copies the
game keeps of it), the values in the areas the sign of play is in come first, and the values
tied with the one proved are proved too and kept with the finding.

Every record here is made by hand and every game is scripted in the tests (the hand-over
helper's ``Goes``, and ``Viewed``: the same with a copy of its count in a second area that the
emulator lists first): nothing in them is any real game's.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import inspect
import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from hand_over import COUNT, MOVES, PLACE, SIGN, Goes

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.core import Capabilities, Capability, InvalidValueError, MemoryRegion
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    SETBACK,
    Confidence,
    EvidenceKind,
    Notebook,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    find_setback,
    setback_candidates,
    setback_place,
    setbacks,
)
from ai_goblin_gamer.understanding.notebook import finding_to_record
from ai_goblin_gamer.understanding.setbacks import (
    IN_CONTROL_SHARE,
    Check,
    PlayRecord,
    Stretch,
    _areas,
    _changing,
    _staircase,
)
from ai_goblin_gamer.understanding.starting import SMALL_FALL

HANDLE = StateHandle("hand-made")
HERE = Path(__file__).parent


# --- main's ``candidates``, kept word for word (main e6396f8, T-751d's), for AC 1 ----------------


def on_main(record: PlayRecord) -> tuple[SetbackCandidate, ...]:
    """``candidates`` as it is on ``main`` (e6396f8): its body word for word, with the
    module's own helpers (``_areas``, ``_changing``, ``_staircase``), which T-752b leaves as
    they are."""
    if not isinstance(record, PlayRecord):
        raise InvalidValueError(f"expected a PlayRecord, got {record!r}")
    if not record.checks or not record.stretches:
        return ()
    areas = _areas(record)
    held = np.array([check.held for check in record.checks], dtype=bool)
    steps = held[:-1] & held[1:]
    before_at = np.array([s.before for s in record.stretches], dtype=np.intp)
    after_at = np.array([s.after for s in record.stretches], dtype=np.intp)
    by_itself = np.array([not s.pressed for s in record.stretches], dtype=bool)[:, None]
    ended_list = [bool(s.ended) for s in record.stretches]
    ended = np.array(ended_list, dtype=bool)[:, None]
    came_back = by_itself & ~ended
    share, whole = IN_CONTROL_SHARE
    found: list[tuple[int, SetbackCandidate]] = []
    for order, (name, size) in enumerate(areas):
        if size == 0:
            continue
        addresses = _changing(record, name, size)
        if addresses.size == 0:
            continue
        values = np.stack(
            [np.frombuffer(c.memory[name], dtype=np.uint8)[addresses] for c in record.checks]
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
        # Updated on purpose by T-754a (plan change 2): the small falls in control
        small_in = ((step_change < 0) & (step_change >= -SMALL_FALL)).sum(axis=0)
        befores, afters = values[before_at], values[after_at]
        change = wrapped_and_reset(befores, afters, values[0])
        small = (change < 0) & (change >= -SMALL_FALL) & by_itself
        falls = small.sum(axis=0)
        ended_falls = (small & ended).sum(axis=0)
        back_falls = small & came_back
        fell_from = np.where(back_falls, befores, 0).max(axis=0)
        rises = (change > 0).sum(axis=0)
        big_falls = (change < -SMALL_FALL).sum(axis=0)
        other = (((change > 0) | (change < -SMALL_FALL)) & came_back).sum(axis=0)
        new_go = ((change != 0) & ~by_itself).sum(axis=0)
        # Updated on purpose by T-754a (plan change 2); the line was:
        # kept = (falls >= 2) & ((in_control + other) * whole <= (falls + new_go) * share)
        against = np.where(small_in <= falls, in_control - small_in, in_control) + other
        kept = (falls >= 2) & (against * whole <= (falls + new_go) * share)
        kept &= _staircase(befores, afters, small, ended_list)
        lowest, highest = values.min(axis=0), values.max(axis=0)
        for column in np.flatnonzero(kept).tolist():
            address = int(addresses[column])
            found.append(
                (
                    order,
                    SetbackCandidate(
                        region=name,
                        address=address,
                        falls=int(falls[column]),
                        rises=int(rises[column]),
                        big_falls=int(big_falls[column]),
                        in_control=int(in_control[column]),
                        fell_at=tuple(np.flatnonzero(back_falls[:, column]).tolist()),
                        lowest=int(lowest[column]),
                        highest=int(highest[column]),
                        ended_falls=int(ended_falls[column]),
                        fell_from=int(fell_from[column]),
                        # Updated on purpose by T-754a (plan change 2): the new field
                        fell_in_control=int(small_in[column]),
                    ),
                )
            )
    found.sort(key=lambda item: (-item[1].falls, item[1].in_control, item[0], item[1].address))
    return tuple(candidate for _, candidate in found)


# --- hand-made records ---------------------------------------------------------------------------


def made(
    held: Sequence[bool],
    areas: Mapping[str, Sequence[Sequence[int]]],
    ended: Sequence[int] = (),
) -> PlayRecord:
    """A record of checks 100 play frames apart: ``held`` at each, each area's bytes at each;
    its stretches as the long play makes them (none pressed; those whose index is in ``ended``
    ended a go)."""
    checks = [
        Check(i * 100, h, {name: bytes(values[i]) for name, values in areas.items()})
        for i, h in enumerate(held)
    ]
    stretches: list[Stretch] = []
    last: int | None = None
    opened: int | None = None
    for index, h in enumerate(held):
        if h:
            if opened is not None:
                gone = len(stretches) in ended
                stretches.append(Stretch(opened, index, False, 0, HANDLE, HANDLE, ended=gone))
                opened = None
            last = index
        elif opened is None and last is not None:
            opened = last
    return PlayRecord(tuple(checks), tuple(stretches), len(held) * 100, 1, False)


def staircase(
    stretches: int, top: int = 20, *, in_control: int = 0
) -> tuple[list[bool], list[int]]:
    """``held`` and one byte for a play of ``stretches`` setbacks, the byte one lower after
    each; ``in_control`` changes of it while in control first (checks in control at the start,
    the byte one lower at each, down to ``top``)."""
    held = [True] * (1 + in_control)
    values = [top + in_control - i for i in range(1 + in_control)]
    value = top
    for _ in range(stretches):
        held += [False, True]
        value -= 1
        values += [value + 1, value]
    return held, values


def column(values: Sequence[int], width: int = 1, at: int = 0) -> list[list[int]]:
    """An area of ``width`` bytes at each check, the value at ``at`` and 0 elsewhere."""
    return [[v if i == at else 0 for i in range(width)] for v in values]


def three_areas(order: Sequence[str] = ("X", "Y", "Z")) -> PlayRecord:
    held, values = staircase(4)
    return made(held, {name: column(values) for name in order})


# --- AC 1: ``candidates`` with ``first`` ---------------------------------------------------------


def test_ac1_three_tied_candidates_the_named_area_first() -> None:
    record = three_areas()
    today = setback_candidates(record)
    assert [c.region for c in today] == ["X", "Y", "Z"]
    # tied: the same falls, the same changes in control, the same stretches
    assert len({(c.falls, c.ended_falls, c.in_control, c.fell_at) for c in today}) == 1
    assert [c.region for c in setback_candidates(record, ("Z",))] == ["Z", "X", "Y"]
    assert [c.region for c in setback_candidates(record, ("Y", "Z"))] == ["Y", "Z", "X"]
    # several named: still the areas in the record's order among them, not ``first``'s order
    assert [c.region for c in setback_candidates(record, ("Z", "Y"))] == ["Y", "Z", "X"]
    # a list is a sequence of names too
    assert [c.region for c in setback_candidates(record, ["Z"])] == ["Z", "X", "Y"]


def test_ac1_more_falls_still_come_before_an_area_in_first() -> None:
    held, values = staircase(12)
    fewer = [*values[:-2], values[-3], values[-3]]  # the last setback not a fall
    record = made(held, {"X": column(values), "Z": column(fewer)})
    assert [(c.region, c.falls) for c in setback_candidates(record, ("Z",))] == [
        ("X", 12),
        ("Z", 11),
    ]


def test_ac1_fewer_changes_in_control_still_come_before_an_area_in_first() -> None:
    held, values = staircase(12, in_control=1)
    _, still = staircase(12)
    still = [still[0], *still]  # the same falls, no change in control
    assert len(still) == len(values)
    record = made(held, {"X": column(still), "Z": column(values)})
    found = setback_candidates(record, ("Z",))
    assert [(c.region, c.falls, c.in_control) for c in found] == [("X", 12, 0), ("Z", 12, 1)]


def test_ac1_within_an_area_the_address_and_areas_order_stay() -> None:
    held, values = staircase(4)
    two = [[v, 0, v] for v in values]
    record = made(held, {"X": column(values), "Z": two})
    found = setback_candidates(record, ("Z",))
    assert [(c.region, c.address) for c in found] == [("Z", 0), ("Z", 2), ("X", 0)]


@pytest.mark.parametrize("first", [(), ("NOWHERE",), ("x",), ["NOWHERE", "ELSE"]])
def test_ac1_first_empty_or_naming_no_area_is_todays_order(first: Sequence[str]) -> None:
    for order in (("X", "Y", "Z"), ("Z", "X", "Y")):
        record = three_areas(order)
        assert setback_candidates(record, first) == on_main(record)
        assert [c.region for c in setback_candidates(record, first)] == list(order)


def _module(name: str) -> Any:
    path = HERE / name
    spec = importlib.util.spec_from_file_location(f"t752b_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("seed", range(40))
def test_ac1_todays_order_on_random_records(seed: int) -> None:
    record = _module("test_t748d4b_large_memory.py").random_record(seed)
    expected = on_main(record)
    assert setback_candidates(record) == expected
    assert setback_candidates(record, ()) == expected
    assert setback_candidates(record, ("NOWHERE",)) == expected


def test_ac1_the_random_records_give_candidates_in_several_areas() -> None:
    module = _module("test_t748d4b_large_memory.py")
    found = [on_main(module.random_record(seed)) for seed in range(40)]
    assert sum(1 for f in found if len({c.region for c in f}) >= 2) >= 3
    # and naming an area of a record does move its candidates up there
    moved = 0
    for seed in range(40):
        record = module.random_record(seed)
        today = on_main(record)
        if len({c.region for c in today}) < 2:
            continue
        last = today[-1].region
        firsted = setback_candidates(record, (last,))
        assert sorted(map(repr, firsted)) == sorted(map(repr, today))
        moved += firsted != today
    assert moved >= 1


def _calls(function: Callable[..., Any]) -> list[dict[str, Any]]:
    """Each set of arguments a test function is run with (its parametrize marks)."""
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


def test_ac1_todays_order_on_t748d2s_hand_made_records(monkeypatch: pytest.MonkeyPatch) -> None:
    # every test of T-748d2 is run again with ``setback_candidates`` giving this branch's answer
    # with ``first`` empty and naming no area, asserting each is main's (or all refuse it)
    module = _module("test_t748d2_setback_candidates.py")
    seen: list[PlayRecord] = []

    def all_three(record: Any) -> tuple[SetbackCandidate, ...]:
        try:
            got = setback_candidates(record)
        except InvalidValueError:
            with pytest.raises(InvalidValueError):
                on_main(record)
            with pytest.raises(InvalidValueError):
                setback_candidates(record, ("NOWHERE",))
            raise
        assert got == on_main(record)
        assert setback_candidates(record, ()) == got
        assert setback_candidates(record, ("NOWHERE",)) == got
        seen.append(record)
        return got

    monkeypatch.setattr(module, "setback_candidates", all_three)
    ran = 0
    for name, function in vars(module).items():
        if name == "test_ac1_the_constants":
            continue
        if name.startswith("test_") and inspect.isfunction(function):
            for arguments in _calls(function):
                function(**arguments)
                ran += 1
    assert ran >= 60
    assert sum(1 for r in seen if on_main(r)) >= 20


@pytest.mark.parametrize(
    "first",
    ["RAM", b"RAM", 5, None, ("RAM", 3), (b"RAM",), [None], {"RAM": 1}.keys()],
    ids=["text", "bytes", "number", "None", "a number among", "bytes among", "None among", "keys"],
)
def test_ac1_a_bad_first_is_refused(first: Any) -> None:
    with pytest.raises(InvalidValueError):
        setback_candidates(three_areas(), first)


def test_ac1_a_bad_first_is_refused_on_an_empty_record_too() -> None:
    record = PlayRecord((), (), 0, 1, False)
    assert setback_candidates(record, ()) == ()
    with pytest.raises(InvalidValueError):
        setback_candidates(record, "RAM")


# --- a scripted game with a copy of its count in a second area (AC 2, 3) -------------------------


VIEW_SIZE = 4


class Viewed(Goes):
    """``Goes`` with a second area, ``VIEW``, listed first by the emulator: its byte 0 shows the
    count (a copy the game keeps for its screen, made from the count whenever it is read; a
    write to it is lost). The sign of play is in ``RAM``."""

    def __init__(self, away: int = 150) -> None:
        super().__init__(away=away)
        self.view_writes = 0

    def _do_connect(self) -> Capabilities:
        caps = super()._do_connect()
        return Capabilities(
            frozenset(Capability),
            (MemoryRegion("VIEW", VIEW_SIZE, True), *caps.regions),
            caps.buttons,
        )

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        if region == "VIEW":
            view = bytes([self.ram[COUNT]]) + bytes(VIEW_SIZE - 1)
            return view[address : address + length]
        return super()._do_read_memory(region, address, length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        if region == "VIEW":
            self.view_writes += 1
            return
        super()._do_write_memory(region, address, data)


def connected(game: Goes) -> Goes:
    game.connect()
    return game


class Told:
    def __init__(self) -> None:
        self.said: list[str] = []

    def __call__(self, text: str) -> None:
        self.said.append(text)

    def proving(self) -> list[str]:
        return [t for t in self.said if t.startswith("proving ")]


class Spied:
    """Every call of ``candidates`` and ``prove`` the finder makes (they still do their work)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.firsts: list[tuple[str, ...]] = []
        self.proved: list[tuple[str, int, int]] = []
        real_candidates, real_prove = setbacks.candidates, setbacks.prove

        def candidates(record: Any, first: Any = ()) -> Any:
            self.firsts.append(tuple(first))
            return real_candidates(record, first)

        def prove(
            adapter: Any, opposed: Any, record: Any, candidate: Any, *a: Any, **k: Any
        ) -> Any:
            self.proved.append((candidate.region, candidate.address, k.get("seed", -1)))
            return real_prove(adapter, opposed, record, candidate, *a, **k)

        monkeypatch.setattr(setbacks, "candidates", candidates)
        monkeypatch.setattr(setbacks, "prove", prove)


# --- AC 2: the areas handed to ``candidates`` ----------------------------------------------------


def test_ac2_the_sign_s_areas_each_once_in_its_order(monkeypatch: pytest.MonkeyPatch) -> None:
    spied = Spied(monkeypatch)
    game = connected(Viewed())
    sign = (
        ("RAM", PLACE, "Right", "Left"),
        ("VIEW", 2, "Right", "Left"),
        ("GONE", 0, "Right", "Left"),  # an area the emulator does not offer: not usable
        ("RAM", 0, "Right", "Left"),
        ("VIEW", 3, "Right", "Left"),
    )
    found = find_setback(game, sign, MOVES, rounds=(3_000, 3_000), restart=True)
    assert found is not None
    assert spied.firsts == [("RAM", "VIEW")] * len(found.rounds)
    spied.firsts.clear()
    find_setback(game, tuple(reversed(sign)), MOVES, rounds=(3_000,), restart=True)
    assert spied.firsts == [("VIEW", "RAM")]


def test_ac2_one_area_per_round(monkeypatch: pytest.MonkeyPatch) -> None:
    spied = Spied(monkeypatch)
    game = connected(Goes(away=20))  # a setback too short to find anything: two rounds played
    found = find_setback(game, SIGN, MOVES, rounds=(1_000, 1_000), restart=True)
    assert found is not None
    assert len(found.rounds) == len(spied.firsts) >= 1
    assert set(spied.firsts) == {("RAM",)}


# --- AC 3: a count with a copy in another area ---------------------------------------------------


def test_ac3_without_the_sign_s_area_first_the_copy_would_be_first() -> None:
    """Today's order (``first`` empty) puts the copy first: the emulator lists its area first."""
    game = connected(Viewed())
    start = game.save_state()
    record = setbacks.long_play(game, SIGN, MOVES, frames=6_000, start=start)
    assert record is not None
    try:
        today = setback_candidates(record)
        ordered = setback_candidates(record, ("RAM",))
    finally:
        record.release(game)
    assert [(c.region, c.address) for c in today][:2] == [("VIEW", 0), ("RAM", COUNT)]
    assert [(c.region, c.address) for c in ordered][:2] == [("RAM", COUNT), ("VIEW", 0)]


def test_ac3_the_count_is_the_finding_and_its_copy_is_proved_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spied = Spied(monkeypatch)
    told = Told()
    game = Viewed()
    game.connect()
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), seed=3, progress=told, restart=True)
    assert search is not None
    (played,) = search.rounds
    count, copy = played.candidates[:2]
    assert (count.region, count.address, copy.region, copy.address) == ("RAM", COUNT, "VIEW", 0)
    # proved the same way: the same seed, in order, told as the first was
    assert spied.proved == [("RAM", COUNT, 3), ("VIEW", 0, 3)]
    assert [p.verdict for p in played.proofs] == [ProofVerdict.PROVED, ProofVerdict.PROVED]
    assert played.also == (copy,)
    assert told.proving() == [
        f"proving RAM 0x0003 (fell at {count.falls:,} of {played.stretches:,} times control "
        "was lost)",
        f"proving VIEW 0x0000 (fell at {copy.falls:,} of {played.stretches:,} times control "
        "was lost)",
    ]
    assert search.found == (count, played.proofs[0])
    finding = search.to_finding()
    assert finding.confidence is Confidence.CONFIRMED
    # the claim: today's words, of the count and its own proof
    proof = played.proofs[0]
    assert finding.claim == (
        f"RAM 0x0003 goes down at a setback: in a long play of {played.played:,} frames it fell "
        f"at {count.falls - count.ended_falls:,} of the "
        f"{played.stretches - played.by_press - played.ended:,} times the game gave control "
        f"back by itself and at {count.ended_falls:,} of the {played.ended:,} times a go ended, "
        f"and changed {count.in_control:,} times while in control; avoiding the setback at "
        f"{len(proof.places):,} of them kept it the same"
    )
    recording, experiment = finding.evidence
    assert recording.kind is EvidenceKind.RECORDING
    assert recording.summary == (
        f"a long play of {played.played:,} frames with the lab's own moves (seed 3): "
        f"{played.checks:,} checks, {played.stretches:,} times control was lost "
        f"({played.by_press:,} needing a press to get back); RAM 0x0003 fell a little at "
        f"{count.falls:,} of them, rose at {count.rises:,}, fell more at {count.big_falls:,}, "
        f"and changed {count.in_control:,} times while in control (from {count.lowest} to "
        f"{count.highest}); proved the same way and tied with it: VIEW 0x0000"
    )
    assert recording.details["also"] == (
        {"named": "VIEW 0x0000", "region": "VIEW", "address": 0, "fell_from": copy.fell_from},
    )
    assert copy.fell_from == count.fell_from == 3
    assert (recording.details["region"], recording.details["address"]) == ("RAM", COUNT)
    # the experiment is the count's own proof
    assert experiment.trials == proof.tries
    # setback_place gives it with the rest; saved and read back it stays
    book = Notebook(game.game_id())
    book.record(finding)
    place = setback_place(book)
    assert place is not None
    assert place[0] == "RAM 0x0003"
    assert place[1]["also"] == recording.details["also"]
    assert game.view_writes == 0
    assert game.writes == 0


def test_ac3_the_also_kept_through_the_store(tmp_path: Path) -> None:
    game = connected(Viewed())
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), restart=True)
    assert search is not None
    book = Notebook(game.game_id())
    book.record(search.to_finding())
    with GameStore(tmp_path / "notebooks", game.game_id()) as store:
        book.save(store)
    with GameStore(tmp_path / "notebooks", game.game_id()) as store:
        again = Notebook.load(store)
    assert again.get(SETBACK) == book.get(SETBACK)
    place = setback_place(again)
    assert place is not None
    assert [dict(e) for e in place[1]["also"]] == [
        {"named": "VIEW 0x0000", "region": "VIEW", "address": 0, "fell_from": 3}
    ]


# --- AC 4: tied means all four equal -------------------------------------------------------------


def candidate(address: int, **changed: Any) -> SetbackCandidate:
    fields: dict[str, Any] = {
        "region": "RAM",
        "address": address,
        "falls": 6,
        "rises": 0,
        "big_falls": 0,
        "in_control": 0,
        "fell_at": (0, 1, 2),
        "lowest": 0,
        "highest": 3,
        "ended_falls": 3,
        "fell_from": 3,
    }
    fields.update(changed)
    return SetbackCandidate(**fields)


def by_hand(
    monkeypatch: pytest.MonkeyPatch,
    found: Sequence[SetbackCandidate],
    verdicts: Mapping[int, ProofVerdict],
) -> tuple[SetbackSearch, list[int], Told]:
    """The finder on ``Goes`` with its candidates given by hand and each proof's verdict by the
    candidate's address; the addresses proved, in order."""
    proved: list[int] = []
    monkeypatch.setattr(setbacks, "candidates", lambda record, first=(): tuple(found))

    def prove(_adapter: Any, _opposed: Any, _record: Any, c: Any, *_a: Any, **_k: Any) -> Any:
        proved.append(c.address)
        verdict = verdicts.get(c.address, ProofVerdict.NOT_SHOWN)
        places = (0, 1) if verdict is ProofVerdict.PROVED else ()
        return SetbackProof(verdict, places, 10 + c.address, 5, 0, 0, 5, 1_000)

    monkeypatch.setattr(setbacks, "prove", prove)
    told = Told()
    search = find_setback(
        connected(Goes()), SIGN, MOVES, rounds=(3_000,), progress=told, restart=True
    )
    assert search is not None
    return search, proved, told


PROVED, NOT_SHOWN, REFUTED = ProofVerdict.PROVED, ProofVerdict.NOT_SHOWN, ProofVerdict.REFUTED


def test_ac4_other_stretches_or_one_more_change_in_control_is_not_tied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = [
        candidate(0),
        candidate(1, fell_at=(0, 1, 3)),  # the same falls at other stretches
        candidate(2, in_control=1),  # one change in control more
        candidate(3, ended_falls=2, falls=6),  # fewer at a go's end, the same falls in all
    ]
    search, proved, told = by_hand(monkeypatch, found, {a: PROVED for a in range(4)})
    (played,) = search.rounds
    assert proved == [0]
    assert played.also == ()
    assert len(played.proofs) == 1
    assert len(told.proving()) == 1
    assert search.to_finding().evidence[0].details["also"] == ()
    assert "tied with it" not in search.to_finding().evidence[0].summary


def test_ac4_tied_but_not_proved_is_not_in_also_its_proof_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = [
        candidate(0),
        candidate(1, fell_at=(0, 1, 3)),
        candidate(4),  # tied, not shown
        candidate(5),  # tied, refuted
    ]
    search, proved, _ = by_hand(monkeypatch, found, {0: PROVED, 4: NOT_SHOWN, 5: REFUTED})
    (played,) = search.rounds
    assert proved == [0, 4, 5]
    assert [p.verdict for p in played.proofs] == [PROVED, NOT_SHOWN, REFUTED]
    assert played.also == ()
    assert search.found == (found[0], played.proofs[0])
    assert search.to_finding().evidence[0].details["also"] == ()


def test_ac4_the_tied_ones_in_order_only_among_the_first_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found = [
        candidate(9),  # not shown: the next is tried
        candidate(0),
        candidate(6),  # tied, proved
        candidate(7),  # tied, not shown
        candidate(8),  # tied and proved, but the fifth: not tried
    ]
    verdicts = {0: PROVED, 6: PROVED, 7: NOT_SHOWN, 8: PROVED, 9: NOT_SHOWN}
    search, proved, told = by_hand(monkeypatch, found, verdicts)
    (played,) = search.rounds
    assert proved == [9, 0, 6, 7]
    assert played.also == (found[2],)
    assert [p.tries for p in played.proofs] == [19, 10, 16, 17]
    # found: the first PROVED (the candidate whose proof it is), not the last proof made
    assert search.found == (found[1], played.proofs[1])
    finding = search.to_finding()
    assert finding.claim.startswith("RAM 0x0000 goes down at a setback")
    assert finding.evidence[0].details["also"] == (
        {"named": "RAM 0x0006", "region": "RAM", "address": 6, "fell_from": 3},
    )
    assert finding.evidence[0].summary.endswith(
        "; proved the same way and tied with it: RAM 0x0006"
    )
    assert finding.evidence[1].trials == 10  # the proof of the value found
    assert told.proving() == [
        f"proving RAM 0x{a:04X} (fell at 6 of {played.stretches:,} times control was lost)"
        for a in (9, 0, 6, 7)
    ]


def test_ac4_two_proved_ties_named_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [candidate(0), candidate(2, region="WORK"), candidate(1)]
    search, proved, _ = by_hand(monkeypatch, found, {0: PROVED, 1: PROVED, 2: PROVED})
    assert proved == [0, 2, 1]
    recording = search.to_finding().evidence[0]
    assert recording.summary.endswith(
        "; proved the same way and tied with it: WORK 0x0002, RAM 0x0001"
    )
    assert [e["named"] for e in recording.details["also"]] == ["WORK 0x0002", "RAM 0x0001"]


def test_ac4_a_proof_before_the_one_proved_is_never_a_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    """A candidate tied with the one proved but before it in the order is not proved again."""
    found = [candidate(1), candidate(0), candidate(2)]
    search, proved, _ = by_hand(monkeypatch, found, {1: NOT_SHOWN, 0: PROVED, 2: PROVED})
    (played,) = search.rounds
    assert proved == [1, 0, 2]
    assert played.also == (found[2],)


def test_ac4_no_round_after_a_proof_with_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [candidate(0), candidate(1)]
    proved: list[int] = []
    monkeypatch.setattr(setbacks, "candidates", lambda record, first=(): tuple(found))

    def prove(_adapter: Any, _opposed: Any, _record: Any, c: Any, *_a: Any, **_k: Any) -> Any:
        proved.append(c.address)
        verdict = PROVED if c.address == 0 else NOT_SHOWN
        return SetbackProof(verdict, (0, 1), 1, 1, 0, 0, 0, 100)

    monkeypatch.setattr(setbacks, "prove", prove)
    search = find_setback(connected(Goes()), SIGN, MOVES, rounds=(1_000, 1_000), restart=True)
    assert search is not None
    assert len(search.rounds) == 1  # the last proof made was NOT_SHOWN; the round still ends it
    assert proved == [0, 1]
    assert search.found is not None


def test_ac4_hand_made_rounds_found_by_their_first_proved() -> None:
    a, b = candidate(0), candidate(1)
    proved = SetbackProof(PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    shown = SetbackProof(NOT_SHOWN, (), 12, 6, 0, 0, 6, 1_200)
    base = SetbackRound(3_000, 0, 3_000, 40, 9, 0, False, (a, b), (proved, shown), 3)
    assert SetbackSearch((base,)).found == (a, proved)
    assert SetbackSearch((dataclasses.replace(base, proofs=(shown, proved)),)).found == (b, proved)
    assert SetbackSearch((dataclasses.replace(base, proofs=(shown, shown)),)).found is None
    assert SetbackSearch((dataclasses.replace(base, proofs=()),)).found is None
    assert SetbackSearch(()).found is None


# --- AC 5: no tie, as on main --------------------------------------------------------------------


class Logged(Goes):
    """``Goes`` with every request to it kept, in order (as main's measure took them)."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[tuple[Any, ...]] = []

    def _do_advance_frames(self, count: int) -> None:
        self.requests.append(("advance", count, tuple(sorted(b.name for b in self.held))))
        super()._do_advance_frames(count)

    def _do_read_memory(self, region: str, address: int, length: int) -> bytes:
        self.requests.append(("read", region, address, length))
        return super()._do_read_memory(region, address, length)

    def _do_write_memory(self, region: str, address: int, data: bytes) -> None:
        self.requests.append(("write", region, address, data.hex()))
        super()._do_write_memory(region, address, data)

    def _do_set_buttons(self, pressed: Any) -> None:
        self.requests.append(("buttons", tuple(sorted(b.name for b in pressed))))
        super()._do_set_buttons(pressed)

    def _do_save_state(self) -> StateHandle:
        handle = super()._do_save_state()
        self.requests.append(("save", handle.id))
        return handle

    def _do_load_state(self, handle: StateHandle) -> None:
        self.requests.append(("load", handle.id))
        super()._do_load_state(handle)

    def _do_release_state(self, handle: StateHandle) -> None:
        self.requests.append(("release", handle.id))
        super()._do_release_state(handle)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# Measured on main e6396f8 with the same game, arguments and digests
# (/mnt/project-files/runs/T-752b/build/measure/measure.py, measure-main.json).
MAIN_REQUESTS = 13_304
MAIN_REQUESTS_SHA = "4c24eaeb1a100ea539737b86ad74241180a7e3c9b28318dc9eed8ac8e1fd3b7c"
MAIN_ROUND_SHA = "ebc510aeb06bb2a3577131b100c154d85e51d219f89a3ecff01a038c98af1041"
MAIN_FINDING_SHA = "30427c31cab76e1a376c2ce18a65563db03396be3cd982425e51be128c3844d8"


def test_ac5_no_tie_everything_as_on_main(monkeypatch: pytest.MonkeyPatch) -> None:
    spied = Spied(monkeypatch)
    game = Logged()
    game.connect()
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), seed=3, restart=True)
    assert search is not None
    (played,) = search.rounds
    assert len(spied.proved) == len(played.proofs) == 1
    assert played.also == ()
    # every request made to the emulator, in order
    assert len(game.requests) == MAIN_REQUESTS
    assert _sha(repr(game.requests)) == MAIN_REQUESTS_SHA
    # the round, but for its new empty field
    text = repr(played)
    assert text.endswith(", also=())")
    # Updated on purpose by T-754a (plan change 2): every candidate's new field taken out too;
    # the old line: assert _sha(text.replace(", also=()", "")) == MAIN_ROUND_SHA
    assert all(c.fell_in_control == 0 for c in played.candidates)
    text = text.replace(", fell_in_control=0)", ")")
    assert _sha(text.replace(", also=()", "")) == MAIN_ROUND_SHA
    # the finding, its details but for an empty "also"
    finding = search.to_finding()
    record = finding_to_record(finding)
    assert record["evidence"][0]["details"]["also"] == []
    for evidence in record["evidence"]:
        evidence["details"].pop("also", None)
    assert _sha(json.dumps(record, sort_keys=True, default=str)) == MAIN_FINDING_SHA
    assert "tied with it" not in finding.evidence[0].summary
    assert finding.subject == SETBACK


def test_ac5_a_search_that_finds_nothing_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    spied = Spied(monkeypatch)
    game = connected(Goes(away=20))
    search = find_setback(game, SIGN, MOVES, rounds=(1_000,), restart=True)
    assert search is not None
    (played,) = search.rounds
    assert played.also == ()
    assert all(p.verdict is not PROVED for p in played.proofs)
    assert len(spied.proved) == len(played.proofs) == min(len(played.candidates), 4)
    finding = search.to_finding()
    assert finding.confidence is Confidence.UNKNOWN
    assert "also" not in finding.evidence[0].details


def test_ac5_random_order_of_ties_is_kept_in_the_round() -> None:
    """Hand-made rounds give the summary and details the round's ``also`` in its order."""
    rng = random.Random(7)
    found = [candidate(a) for a in range(5)]
    proof = SetbackProof(PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    also = tuple(rng.sample(found[1:], 3))
    played = SetbackRound(
        3_000, 0, 3_000, 40, 9, 0, False, tuple(found), (proof,) * 4, 3, also=also
    )
    recording = SetbackSearch((played,)).to_finding().evidence[0]
    assert [e["address"] for e in recording.details["also"]] == [c.address for c in also]
