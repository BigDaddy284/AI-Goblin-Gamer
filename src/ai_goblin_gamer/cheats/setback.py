"""The no-setback cheat (DESIGN.md §10 step 3, T-751d), made from the value step 2 proved goes
down at a setback.

No lives or health has to be named: the cheat holds the ``SETBACK`` finding's value at the
highest value it fell from with control given back (``fell_from``), and its test asks the game
itself whether a go still ends. From the user's starting point the same long play as step 2's
(its seed) is played again with the cheat on, up to ``SETBACK_TEST_MORE`` play frames past the
first go's end step 2 saw (never past the frames step 2 played): a go that still ends is a
failed cheat; control given back by itself where the go ended, or more often than a go lasted
without it, with no go ended, is a cheat that works; anything else can't be judged.

A failed test does not contradict the ``SETBACK`` finding: the value does go down at a setback;
holding it did not keep the go. The test's own finding is recorded, made with cheats.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeGuard

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatKind, CheatStatus, make_cheat
from ai_goblin_gamer.core import Button, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding import Confidence, Evidence, EvidenceKind, Finding, Notebook
from ai_goblin_gamer.understanding.setbacks import SETBACK, PlayRecord, long_play, setback_place
from ai_goblin_gamer.understanding.starting import Opposed

NO_SETBACK = "no-setback"
SETBACK_TEST = "the no-setback cheat's test"
SETBACK_TEST_MORE = 6_000  # play frames the test plays past the first go's end step 2 saw

NOTHING_TO_PREVENT = (
    "no go ended in step 2's long play, so there is nothing to see the cheat prevent"
)


def _whole(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def setback_hold(notebook: Notebook) -> Cheat | None:
    """The no-setback cheat, untested: hold the value that goes down at a setback (the lab's own
    confirmed ``SETBACK`` finding, at its region and address) at ``fell_from``, the highest
    value it fell from with control given back. None when there is no such finding (missing,
    imported or not confirmed) or ``fell_from`` is missing or below 1."""
    place = setback_place(notebook)
    if place is None:
        return None
    named, details = place
    fell = details.get("fell_from")
    if not _whole(fell) or not 1 <= fell <= 255:  # one byte
        return None
    finding = notebook.get(SETBACK)
    assert finding is not None  # setback_place found it
    return make_cheat(
        finding,
        id=NO_SETBACK,
        kind=CheatKind.HOLD,
        region=details["region"],
        address=details["address"],
        data=bytes([fell]),
        description=(
            f"no setback counts: keep {named} (what goes down at a setback) at {fell}, "
            "the highest value it fell from"
        ),
    )


@dataclass(frozen=True, slots=True)
class SetbackTest:
    """What the no-setback cheat's test decided (T-751d): ``status`` WORKS or FAILED when
    judged, UNTESTED when it can't be judged (then the cheat isn't trusted); ``frames``, the
    play frames played with the cheat on; ``ended_without``, the goes that ended in step 2's
    long play within those frames; ``ended_with`` and ``backs_with``, the stretches of the play
    with the cheat that ended a go and that control came back from by itself; ``finding``, the
    test's own finding."""

    cheat: Cheat
    status: CheatStatus
    reason: str
    frames: int = 0
    ended_without: int = 0
    ended_with: int = 0
    backs_with: int = 0
    finding: Finding | None = None


def _check_test(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    start: StateHandle,
) -> None:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(engine, CheatEngine) or not engine.serves(adapter):
        raise InvalidValueError("expected the cheat engine of this emulator")
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    if not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a save state, got {start!r}")
    if engine.any_on:
        raise InvalidValueError("switch every other cheat off before testing one")
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")


def _first_end(details: Mapping[str, Any]) -> tuple[int, int, int] | None:
    first = details.get("first_end")
    if (
        not isinstance(first, Sequence)
        or isinstance(first, (str, bytes))
        or len(first) != 3
        or not all(_whole(n) for n in first)
    ):
        return None
    lost, end, before = first
    return lost, end, before


def test_setback_hold(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    *,
    start: StateHandle,
) -> SetbackTest:
    """Does holding the value that goes down at a setback keep the go? (T-751d)

    Refused before anything is played (``InvalidValueError``): the notebook not a
    ``Notebook``, the engine not this emulator's, the cheat not a ``Cheat``, ``start`` not a
    save state, any cheat already on, or the notebook another game's. When the ``SETBACK``
    finding's details give no first go's end (or no seed, or no frames): nothing is played and
    it can't be judged. Otherwise, with ``span`` the frames step 2 played or the first go's end
    and ``SETBACK_TEST_MORE``, the fewer: ``start`` loaded, no button held, the cheat switched
    on, and ``long_play`` of ``span`` frames with step 2's seed from ``start``. Afterwards, on
    an error too: every cheat off and verified off, the record's states let go, no button
    held, ``start`` loaded. Judged as the module says; the cheat's status is set and the
    test's finding recorded.
    """
    _check_test(adapter, engine, notebook, cheat, start)
    place = setback_place(notebook)
    named, details = place if place is not None else (f"{cheat.region} 0x{cheat.address:04X}", {})
    held = cheat.data[0]
    first = _first_end(details)
    seed, played = details.get("seed"), details.get("frames")
    if first is None or not _whole(seed) or not _whole(played) or played < 1:
        return _record(notebook, SetbackTest(cheat, CheatStatus.UNTESTED, NOTHING_TO_PREVENT))
    lost, end, before_first = first
    span = min(played, end + SETBACK_TEST_MORE)
    go_ends = details.get("go_ends", ())
    ended_without = sum(1 for frame in go_ends if _whole(frame) and frame <= span)
    record = _play(adapter, engine, cheat, opposed, moves, span, seed, start)
    holding = f"with {named} held at {held}"
    if record is None:
        why = (
            f"{holding} the lab lost control only 0 time(s) in {span:,} frames, not more than "
            f"the {before_first} a go lasted without it"
        )
        unjudged = SetbackTest(cheat, CheatStatus.UNTESTED, why, span, ended_without)
        return _record(notebook, unjudged, first=first, seed=seed)
    ended_with = sum(1 for s in record.stretches if s.ended)
    backs_with = sum(1 for s in record.stretches if not s.ended and not s.pressed)
    there = any(record.checks[s.before].frame == lost and not s.ended for s in record.stretches)
    if ended_with > 0:
        status = CheatStatus.FAILED
        reason = (
            f"{holding} a go still ended ({ended_with} in {span:,} frames; without it "
            f"{ended_without})"
        )
    elif there:
        status = CheatStatus.WORKS
        reason = (
            f"{holding} the game gave control back by itself at frame {lost:,}, where without "
            f"it the go ended, and no go ended in {span:,} frames (without it: {ended_without})"
        )
    elif backs_with > before_first:
        status = CheatStatus.WORKS
        reason = (
            f"{holding} the game gave control back by itself {backs_with} times in {span:,} "
            f"frames and no go ended; without it a go ended after {before_first}"
        )
    else:
        status = CheatStatus.UNTESTED
        reason = (
            f"{holding} the lab lost control only {backs_with} time(s) in {span:,} frames, not "
            f"more than the {before_first} a go lasted without it"
        )
    test = SetbackTest(cheat, status, reason, span, ended_without, ended_with, backs_with)
    return _record(notebook, test, first=first, seed=seed)


test_setback_hold.__test__ = False  # type: ignore[attr-defined]  # a lab function, not a test


def _play(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheat: Cheat,
    opposed: Opposed,
    moves: Sequence[Sequence[Button]],
    span: int,
    seed: int,
    start: StateHandle,
) -> PlayRecord | None:
    """Step 2's long play again from ``start`` with the cheat on; afterwards, on an error too,
    every cheat off and verified off, the record's states let go, no button, ``start``
    loaded."""
    record: PlayRecord | None = None
    try:
        adapter.load_state(start)
        adapter.set_buttons(())
        engine.switch_on(cheat)
        record = long_play(adapter, opposed, moves, frames=span, seed=seed, start=start)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
        if record is not None:
            with contextlib.suppress(GoblinError):
                record.release(adapter)
        with contextlib.suppress(GoblinError):
            adapter.set_buttons(())
        with contextlib.suppress(GoblinError):
            adapter.load_state(start)
        raise
    proof = engine.all_off()
    try:
        if record is not None:
            record.release(adapter)
    finally:
        adapter.set_buttons(())
        adapter.load_state(start)
    engine.verify_off(proof)
    return record


def _record(
    notebook: Notebook,
    test: SetbackTest,
    *,
    first: tuple[int, int, int] | None = None,
    seed: int | None = None,
) -> SetbackTest:
    """Set the cheat's status and record the test's finding, made with cheats."""
    cheat = test.cheat
    details = {
        "setback_test": test.status.value,
        "cheat": cheat.id,
        "region": cheat.region,
        "address": cheat.address,
        "held": cheat.data[0],
        "frames": test.frames,
        "ended_without": test.ended_without,
        "ended_with": test.ended_with,
        "backs_with": test.backs_with,
        "first_end": first,
        "seed": seed,
    }
    judged = test.status is not CheatStatus.UNTESTED
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        test.reason,
        # step 2's long play without the cheat and this one with it, from the same start
        trials=2 if judged else 1,
        supports=judged,
        with_cheats=True,
        details=details,
    )
    if judged:
        works = test.status is CheatStatus.WORKS
        # The cheat's own record: evidence for it when it works, against it when it failed.
        cheat = cheat.with_result(works, [replace(evidence, supports=works)])
        finding = Finding(SETBACK_TEST, test.reason, Confidence.CONFIRMED, (evidence,))
    else:
        finding = Finding(SETBACK_TEST, test.reason, Confidence.UNKNOWN, (evidence,))
    recorded = notebook.record(finding.marked_with_cheats())
    return replace(test, cheat=cheat, finding=recorded)
