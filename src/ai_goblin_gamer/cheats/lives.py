"""The infinite-lives cheat (DESIGN.md §10 step 3), made from the lab's own lives value.

Its test (T-736) asks the game itself whether it keeps the game going: with health held at its
lowest, the game must end without the cheat and still be in play with it. A lives value whose
cheat fails that test is contradicted, and the next value that goes down when health runs out
is named lives and tested the same way (``search_lives``).

The play without the lives cheat holds health where it runs out until the game ends, so
whatever really is lives is spent in it (T-743). The memory areas of the lab's values are read
at its start and at each check, and each value that only fell while the game was still in
play is recorded in the finding ``SPENT``: further lives candidates, tried after those of the
relationships.
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_goblin_gamer.adapters import EmulatorAdapter, StateHandle
from ai_goblin_gamer.cheats.engine import CheatEngine
from ai_goblin_gamer.cheats.model import Cheat, CheatKind, CheatStatus, cheat_id, make_cheat
from ai_goblin_gamer.cheats.proposals import encode
from ai_goblin_gamer.core import Button, Frame, GoblinError, InvalidValueError
from ai_goblin_gamer.understanding import (
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    role_place,
)
from ai_goblin_gamer.understanding.places import first_details, value_places
from ai_goblin_gamer.understanding.playing import in_play, play_sign, usable_sign
from ai_goblin_gamer.understanding.roles import (
    LIVES_TEST,
    SPENT,
    _countdowns,
    _input_copies,
    _progress_values,
    lives_candidates,
    name_lives,
    ruled_out_lives,
)
from ai_goblin_gamer.understanding.scoring import score_place
from ai_goblin_gamer.understanding.starting import Opposed, _step, small_fall

INFINITE_LIVES = "infinite-lives"


def infinite_lives(notebook: Notebook, *, least: Confidence = Confidence.HIGH) -> Cheat | None:
    """Keep the named lives value at its highest seen value; untested.

    None when lives isn't named with at least ``least`` confidence (high unless told; T-743:
    ``search_lives`` passes medium for the values it names itself after a failed try), or its
    highest seen value or its place isn't known.
    """
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(least, Confidence):
        raise InvalidValueError(f"least must be a Confidence, got {least!r}")
    found = role_place(notebook, Role.LIVES)
    if found is None:
        return None
    value, place, confidence = found
    role = notebook.get(Role.LIVES.subject)
    known = notebook.get(value)
    if confidence < least or role is None or known is None:
        return None
    details = first_details(known)
    high = None if details is None else details.get("max")
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    if (
        not isinstance(high, int)
        or not isinstance(region, str)
        or not isinstance(address, int)
        or not isinstance(size, int)
    ):
        return None
    order = place.get("order")
    data = encode(high, size, order if isinstance(order, str) else None)
    if data is None:
        return None
    return make_cheat(
        role,
        id=INFINITE_LIVES,
        kind=CheatKind.HOLD,
        region=region,
        address=address,
        data=data,
        description=f"infinite lives: keep {value} (lives) at {high}, its highest seen value",
    )


# --- does it keep the game going? (T-736) --------------------------------------------------------

LIVES_TEST_FRAMES = 1800  # frames of nothing played with health held at its lowest, each way
LIVES_CHECK_EVERY = 300  # frames between two looks at whether the game is still in play
LIVES_TRIES = 5  # the most lives values whose cheat is tested in one search (T-746)
LOW_HEALTH = "lowhealth"  # the prefix of the test cheat that holds health at its lowest


@dataclass(frozen=True, slots=True)
class LivesTest:
    """What the infinite-lives cheat's test decided about one lives value (T-736).

    ``status`` is WORKS or FAILED when judged, UNTESTED when it can't be judged (then the cheat
    isn't trusted). ``ended`` is the frame a check found the game no longer in play: without
    the cheat when it works, with it when it failed. ``finding`` is the test's own finding.
    """

    cheat: Cheat
    value: str | None
    status: CheatStatus
    reason: str
    ended: int | None = None
    finding: Finding | None = None

    @property
    def said(self) -> str:
        """The value and what its test decided, for step 3's line."""
        word = {
            CheatStatus.WORKS: "kept the game going",
            CheatStatus.FAILED: "did not keep the game going",
            CheatStatus.UNTESTED: "can't be judged",
        }[self.status]
        return f"{self.value or 'lives'} ({word})"


def _unjudged(cheat: Cheat, value: str | None, why: str) -> LivesTest:
    return LivesTest(cheat, value, CheatStatus.UNTESTED, f"can't be judged: {why}")


def _run_out_value(notebook: Notebook, health: str) -> int | None:
    """The value health was held at when the relationship that named lives was seen: when it
    is at that value, lives goes down ("runs out"; T-736's plan change). For lives named from
    the "spent while health ran out" finding (T-743), the value health was held at in that
    play."""
    role = notebook.get(Role.LIVES.subject)
    if role is None:
        return None
    for evidence in role.evidence:
        details = evidence.details
        if details.get("via") == SPENT and details.get("health") == health:
            held = details.get("held_at")
        elif details.get("relation") == "at limit" and details.get("value_subject") == health:
            held = details.get("value")
        else:
            continue
        if evidence.supports and isinstance(held, int) and not isinstance(held, bool):
            return held
    return None


def _health_hold(notebook: Notebook) -> tuple[Cheat, str, int] | str:
    """The test cheat that holds the named health at the value it runs out at, the health
    value and that value; else why there is none."""
    found = role_place(notebook, Role.HEALTH)
    role = notebook.get(Role.HEALTH.subject)
    if found is None or role is None:
        return "health isn't named"
    value, place, _ = found
    low = _run_out_value(notebook, value)
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    order = place.get("order")
    unknown = f"the value {value} (health) runs out at isn't known"
    if (
        low is None
        or not isinstance(region, str)
        or not isinstance(address, int)
        or not isinstance(size, int)
    ):
        return unknown
    data = encode(low, size, order if isinstance(order, str) else None)
    if data is None:
        return unknown
    cheat = make_cheat(
        role,
        id=cheat_id(LOW_HEALTH, region, address, low),
        kind=CheatKind.HOLD,
        region=region,
        address=address,
        data=data,
        description=f"keep {value} (health) at {low}, where it runs out, for a test",
    )
    return cheat, value, low


def _held(cheat: Cheat, notebook: Notebook) -> int:
    """The value the cheat holds, read as its value is."""
    found = role_place(notebook, Role.LIVES)
    order = None if found is None else found[1].get("order")
    return int.from_bytes(cheat.data, "big" if order == "big" else "little")


def _checks(frames: int, every: int) -> list[int]:
    marks = list(range(every, frames + 1, every))
    if not marks or marks[-1] != frames:
        marks.append(frames)
    return marks


Reading = dict[str, bytes]  # the whole of each memory area read, by name


def _read(adapter: EmulatorAdapter, areas: Sequence[tuple[str, int]]) -> Reading:
    return {name: adapter.read_memory(name, 0, size) for name, size in areas}


def _play_on(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    cheats: Sequence[Cheat],
    sign: Opposed,
    steps: Sequence[Sequence[Button]],
    marks: Sequence[int],
    *,
    areas: Sequence[tuple[str, int]] = (),
    readings: list[Reading] | None = None,
) -> tuple[int | None, int, bool]:
    """Play ``steps`` (the buttons held on each frame) with ``cheats`` on, asking at each mark
    whether the game is still in play: (the frame it no longer was, or None; checks made;
    whether a check couldn't tell).

    Each check is made with the cheats off and they go back on after it: the check asks about
    the moment the play reached, and a value held at the point where it runs out would
    otherwise run out again on every frame of the check's holds, so that a character could
    never move there even while the game goes on.

    With ``readings`` (T-743), the whole of each of ``areas`` (name, size) is read at the
    start, before any cheat is on, and at each mark, with the cheats off, before the check:
    nothing is written and no frame is played for it."""
    played, checks = 0, 0
    if readings is not None:
        readings.append(_read(adapter, areas))
    for mark in marks:
        for cheat in cheats:
            engine.switch_on(cheat)
        for held in steps[played:mark]:
            adapter.set_buttons(held)
            adapter.advance_frames(1)
        engine.all_off()
        played = mark
        checks += 1
        if readings is not None:
            readings.append(_read(adapter, areas))
        playing = in_play(adapter, sign)  # puts the game back with no button held
        if playing is None:
            return None, checks, True
        if not playing:
            return adapter.current_frame().number, checks, False
    adapter.set_buttons(())
    return None, checks, False


def _repeated(inputs: Sequence[Sequence[Button]], frames: int) -> list[list[Button]]:
    """The inputs played over and over until ``frames`` frames."""
    steps = [list(held) for held in inputs]
    return [steps[k % len(steps)] for k in range(frames)]


def test_infinite_lives(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    *,
    # The plan's name starts with "test_"; it is the lab's own test of a cheat, not a pytest one.
    inputs: Sequence[Sequence[Button]] | None = None,  # noqa: PT028
    start: StateHandle | None = None,  # noqa: PT028
    frames: int = LIVES_TEST_FRAMES,  # noqa: PT028
    every: int = LIVES_CHECK_EVERY,  # noqa: PT028
) -> LivesTest:
    """Does the infinite-lives cheat keep the game going? (T-736)

    From ``start`` (the clean start's play moment; the current moment when None), with health
    held by a test cheat at the value it runs out at (the value of the relationship that named
    lives), play the lab's own ``inputs`` (step 2's first exploring play), repeated until
    ``frames`` frames, twice: without the lives cheat and with it, asking every ``every``
    frames whether the game is still in play (``in_play``, by the sign of play found on the
    way in, its bytes in memory areas left out as views left aside, T-739). With no inputs, or
    no byte of the sign left, nothing is played and it can't be judged. It works only when
    without the cheat the game stopped being in play at some check and with it every check
    said in play; it failed when with it a check said not in play; otherwise it can't be
    judged and the cheat isn't trusted. The test's finding is recorded; when it failed the
    lives role finding is marked contradicted with the test as evidence. The game is put back
    where it was, every cheat off and verified off.
    """
    _check_test(adapter, engine, notebook, cheat, start, frames, every)
    steps = None if inputs is None else [list(buttons) for buttons in inputs]
    for buttons in steps or ():
        if not all(isinstance(b, Button) for b in buttons):
            raise InvalidValueError("inputs are the buttons held on each frame")
    found = role_place(notebook, Role.LIVES)
    value = None if found is None else found[0]
    if value is None:
        return _unjudged(cheat, None, "lives isn't named")
    hold = _health_hold(notebook)
    if isinstance(hold, str):
        return _record(notebook, _unjudged(cheat, value, hold))
    health, health_name, low = hold
    recorded = play_sign(notebook)
    if not recorded:
        why = "no sign of play is known (a held button that raises a value another lowers)"
        return _record(notebook, _unjudged(cheat, value, why))
    sign = usable_sign(adapter, recorded)  # only its bytes in areas still offered (T-739)
    if not sign:
        why = (
            "the sign of play lies only in memory areas left out as views, so whether the "
            "game is in play can't be read"
        )
        return _record(notebook, _unjudged(cheat, value, why))
    if not steps:
        why = "no inputs of the lab's own were given to play"
        return _record(notebook, _unjudged(cheat, value, why))
    played = _repeated(steps, frames)
    marks = _checks(frames, every)
    readings: list[Reading] = []
    plays = (played, marks, _value_areas(adapter, notebook), readings)
    without, with_ = _both_plays(adapter, engine, health, cheat, sign, start, plays)
    held = _held(cheat, notebook)
    test = _judge(cheat, value, held, f"{health_name} (health) at {low}", without, with_, frames)
    test = _record(notebook, test)
    gone, checks, _ = without
    if gone is not None:  # the game ended without the lives cheat: what did it spend? (T-743)
        # The reading of the check that found the end is left out: a game that ends may set
        # its values back.
        _record_spent(notebook, readings[:checks], health_name, low, gone)
    return test


_Plays = tuple[list[list[Button]], list[int], list[tuple[str, int]], list[Reading]]


def _both_plays(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    health: Cheat,
    cheat: Cheat,
    sign: Opposed,
    start: StateHandle | None,
    plays: _Plays,
) -> tuple[tuple[int | None, int, bool], tuple[int | None, int, bool]]:
    """The same moment played without the lives cheat (its value areas read into the readings,
    T-743) and with it, health held by ``health`` in both; the game put back where it was,
    every cheat off and verified off."""
    played, marks, areas, readings = plays
    back = adapter.save_state()
    try:
        if start is not None:
            adapter.load_state(start)
        moment = adapter.save_state()
        try:
            without = _play_on(
                adapter, engine, [health], sign, played, marks, areas=areas, readings=readings
            )
            engine.all_off()
            adapter.load_state(moment)
            with_ = _play_on(adapter, engine, [health, cheat], sign, played, marks)
            engine.all_off()
        finally:
            with contextlib.suppress(GoblinError):
                adapter.release_state(moment)
    except BaseException:
        with contextlib.suppress(GoblinError):
            engine.all_off()
            adapter.set_buttons(())
            adapter.load_state(back)
            adapter.release_state(back)
        raise
    proof = engine.all_off()
    adapter.set_buttons(())
    adapter.load_state(back)
    adapter.release_state(back)
    engine.verify_off(proof)
    return without, with_


test_infinite_lives.__test__ = False  # type: ignore[attr-defined]  # a lab function, not a test


def _check_test(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    cheat: Cheat,
    start: StateHandle | None,
    frames: int,
    every: int,
) -> None:
    if not isinstance(notebook, Notebook):
        raise InvalidValueError(f"expected a Notebook, got {notebook!r}")
    if not isinstance(engine, CheatEngine) or not engine.serves(adapter):
        raise InvalidValueError("expected the cheat engine of this emulator")
    if not isinstance(cheat, Cheat):
        raise InvalidValueError(f"expected a Cheat, got {cheat!r}")
    if start is not None and not isinstance(start, StateHandle):
        raise InvalidValueError(f"start must be a save state, got {start!r}")
    for number, name in ((frames, "frames"), (every, "every")):
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise InvalidValueError(f"{name} must be a whole number of at least 1, got {number!r}")
    if every > frames:
        raise InvalidValueError(f"every ({every}) can't be more than frames ({frames})")
    if engine.any_on:
        raise InvalidValueError("switch every other cheat off before testing one")
    if adapter.game_id() != notebook.game:
        raise InvalidValueError("that notebook belongs to another game")


def _judge(
    cheat: Cheat,
    value: str,
    held: int,
    health: str,
    without: tuple[int | None, int, bool],
    with_: tuple[int | None, int, bool],
    frames: int,
) -> LivesTest:
    (gone, checks_without, unsure_without), (ended, checks_with, unsure_with) = without, with_
    holding = f"holding {value} at {held}"
    if ended is not None:
        reason = f"{holding} did not keep the game going: it ended at frame {ended}"
        status, at = CheatStatus.FAILED, ended
    elif unsure_without or unsure_with:
        return _unjudged(cheat, value, "whether the game was in play couldn't be told")
    elif gone is None:
        return _unjudged(
            cheat,
            value,
            f"with {health} and without the cheat the game was still in play at all "
            f"{checks_without} checks over {frames} frames, so the test can't tell",
        )
    else:
        reason = (
            f"{holding} kept the game going: with {health}, without it the game ended at frame "
            f"{gone}, and with it the game was in play at all {checks_with} checks over "
            f"{frames} frames"
        )
        status, at = CheatStatus.WORKS, gone
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        reason,
        frames=(Frame(at),),
        trials=2,  # the same moment played without the cheat and with it
        supports=True,
        with_cheats=True,
        details={
            "lives_test": status.value,
            "named": value,
            "held": held,
            "ended": at,
            "frames": frames,
            "cheat": cheat.id,
        },
    )
    works = status is CheatStatus.WORKS
    # The cheat's own record: evidence for it when it works, against it when it failed.
    tested = cheat.with_result(works, [replace(evidence, supports=works)])
    return LivesTest(tested, value, status, reason, at)


def _record(notebook: Notebook, test: LivesTest) -> LivesTest:
    """Record the test's finding; when it failed, mark the lives role contradicted by it."""
    value = test.value
    if value is None:
        return test
    subject = f"{LIVES_TEST}{value}"
    if test.status is CheatStatus.UNTESTED:
        evidence = Evidence(
            EvidenceKind.EXPERIMENT,
            test.reason,
            trials=1,
            supports=False,
            with_cheats=True,
            details={"lives_test": "can't be judged", "named": value, "cheat": test.cheat.id},
        )
        finding = Finding(
            subject,
            f"not sure whether holding {value} keeps the game going: "
            + test.reason.removeprefix("can't be judged: "),
            Confidence.UNKNOWN,
            (evidence,),
        )
        return replace(test, finding=notebook.record(finding))
    (tested,) = test.cheat.test_evidence
    evidence = replace(tested, supports=True)  # what the test showed, as its own finding says
    finding = notebook.record(Finding(subject, test.reason, Confidence.CONFIRMED, (evidence,)))
    if test.status is CheatStatus.FAILED:
        role = notebook.get(Role.LIVES.subject)
        if role is not None:
            against = replace(evidence, supports=False)
            notebook.record(role.with_evidence(against))
    return replace(test, finding=finding)


# --- what the play without the lives cheat spent (T-743) ----------------------------------------


def _value_areas(adapter: EmulatorAdapter, notebook: Notebook) -> list[tuple[str, int]]:
    """The memory areas of the lab's values (as the running-out search reads them), only those
    the emulator offers, with their sizes, by name."""
    offered = {region.name: region.size for region in adapter.capabilities.regions}
    named = {str(p.get("region")) for p in value_places(notebook).values()}
    return [(name, offered[name]) for name in sorted(named & offered.keys())]


def _span(place: Mapping[str, Any]) -> tuple[str, int, int] | None:
    region, address, size = place.get("region"), place.get("address"), place.get("size", 1)
    if (
        not isinstance(region, str)
        or isinstance(address, bool)
        or not isinstance(address, int)
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 1
    ):
        return None
    return region, address, size


def _left_out(notebook: Notebook, health: str) -> tuple[set[str], set[tuple[str, int]]]:
    """The values never counted as spent (the held health, values shown not to be lives, pad
    copies, countdowns, the progress values and the game score), and their bytes."""
    subjects = (
        {health}
        | set(ruled_out_lives(notebook))
        | _input_copies(notebook)
        | _countdowns(notebook)
        | _progress_values(notebook)
    )
    places = value_places(notebook)
    spans = [_span(places[s]) for s in subjects if s in places]
    score = score_place(notebook)
    if score is not None:
        subjects.add(score[0])
        spans.append(_span(score[1]))
    taken = {
        (span[0], a)
        for span in spans
        if span is not None
        for a in range(span[1], span[1] + span[2])
    }
    return subjects, taken


def _signed(before: int, after: int, size: int) -> int:
    """A value's change as a signed step modulo its size: ``starting._step`` for one byte."""
    if size == 1:
        return _step(before, after)
    whole = 1 << (8 * size)
    return (after - before + whole // 2) % whole - whole // 2


@dataclass(frozen=True, slots=True)
class _Spent:
    subject: str
    region: str
    address: int
    first: int
    last: int
    falls: int
    values: tuple[int, ...]  # each reading's value, in order
    place: bool  # a value the notebook already knew


def _spent(notebook: Notebook, readings: Sequence[Reading], health: str) -> list[_Spent]:
    """Each value (a value place, read in its order, or a byte that is no place yet) whose
    readings fell at least once and never rose, each fall between two readings a small fall
    of the whole value (``small_fall``, T-746: a jump is no fall of something spent), the
    left-out values aside; by number of falls (most first, T-746), then area and address."""
    if len(readings) < 2:
        return []
    skipped, taken = _left_out(notebook, health)
    units: list[tuple[str, str, int, int, str | None, bool]] = []
    covered: set[tuple[str, int]] = set()
    for subject, place in value_places(notebook).items():
        span = _span(place)
        if span is None or span[0] not in readings[0]:
            continue
        region, address, size = span
        mine = {(region, a) for a in range(address, address + size)}
        covered |= mine
        if subject in skipped or mine & taken:
            continue
        if address + size > len(readings[0][region]):
            continue
        order = place.get("order")
        units.append((subject, region, address, size, order if order == "big" else None, True))
    for region, data in readings[0].items():
        for address in range(len(data)):
            name = f"{region} 0x{address:04X}"
            if (region, address) in covered or (region, address) in taken or name in skipped:
                continue
            units.append((name, region, address, 1, None, False))
    found = []
    for subject, region, address, size, order, known in units:
        values = tuple(
            int.from_bytes(r[region][address : address + size], "big" if order else "little")
            for r in readings
        )
        steps = [_signed(a, b, size) for a, b in itertools.pairwise(values)]
        falls = sum(1 for step in steps if step < 0)
        if (
            falls
            and not any(step > 0 for step in steps)
            and all(small_fall(step) for step in steps if step < 0)
        ):
            found.append(
                _Spent(subject, region, address, values[0], values[-1], falls, values, known)
            )
    found.sort(key=lambda s: (-s.falls, s.region, s.address))
    return found


def _spent_value(spent: _Spent, health: str, low: int) -> Finding:
    """A byte that was no value yet, recorded as one the way the running-out search records a
    cost (``running_out._value_finding``): the value it was read at at the play's start, before
    any cheat was on, is the one it is said to take; what it fell through with health held is
    kept apart (``fell_through``)."""
    changes = sum(1 for a, b in itertools.pairwise(spent.values) if a != b)
    details = {
        "kind": "bounded value",
        "region": spent.region,
        "address": spent.address,
        "size": 1,
        "order": None,
        "min": spent.first,
        "max": spent.first,
        "distinct": 1,
        "values": (spent.first,),
        "fell_through": tuple(sorted(set(spent.values))),
        "changes_without": 0,
        "changes_fell": changes,
    }
    return Finding(
        spent.subject,
        f"it went down {spent.falls} time{'s' * (spent.falls != 1)} while {health} (health) was "
        f"held at {low}, from {spent.first} to {spent.last}, until the game ended",
        Confidence.MEDIUM,
        (
            Evidence(
                EvidenceKind.EXPERIMENT,
                f"went down in the lives test's play with {health} (health) held at {low}",
                trials=1,
                with_cheats=True,
                details=details,
            ),
            Evidence(
                EvidenceKind.EXPERIMENT,
                f"read at {spent.first} at the start of that play, before any cheat was on",
                trials=1,
                details=details,
            ),
        ),
    )


SPENT_LISTED = 10  # the most spent values the finding's claim names


def _record_spent(
    notebook: Notebook, readings: Sequence[Reading], health: str, low: int, ended: int
) -> Finding:
    """Record what the play without the lives cheat spent while health ran out (``SPENT``),
    from its readings up to the last check that still said in play; and a value finding for
    each spent byte that was no value yet."""
    spent = _spent(notebook, readings, health)
    for one in spent:
        if not one.place:
            notebook.record(_spent_value(one, health, low))
    held = f"{health} (health) held at {low}"
    if spent:
        named = ", ".join(
            f"{s.subject} ({s.first} to {s.last}, {s.falls} fall{'s' * (s.falls != 1)})"
            for s in spent[:SPENT_LISTED]
        )
        more = len(spent) - SPENT_LISTED
        claim = (
            f"with {held}, until the game ended at frame {ended}, these went down and never up: "
            + named
            + (f", and {more} more" if more > 0 else "")
        )
    else:
        claim = (
            f"nothing was spent but the game ended at frame {ended}, with {held}: no value went "
            "down and never up while the game was in play"
        )
    evidence = Evidence(
        EvidenceKind.EXPERIMENT,
        f"read the memory areas of the lab's values at the start of the lives test's play "
        f"without the lives cheat and at each check while the game was in play "
        f"({len(readings)} reading{'s' * (len(readings) != 1)}), with {held}",
        frames=(Frame(ended),),
        trials=1,
        with_cheats=True,
        details={
            "spent": [[s.subject, s.first, s.last, s.falls] for s in spent],
            "health": health,
            "held_at": low,
            "ended": ended,
        },
    )
    return notebook.record(Finding(SPENT, claim, Confidence.MEDIUM, (evidence,)))


@dataclass(frozen=True, slots=True)
class LivesSearch:
    """Each lives value whose cheat was tested, in order (T-736): the last is the one used."""

    tried: tuple[LivesTest, ...]

    @property
    def last(self) -> LivesTest | None:
        return self.tried[-1] if self.tried else None

    @property
    def line(self) -> str:
        """Step 3's line on each lives value tried."""
        return "lives values tried for the infinite-lives cheat: " + ", ".join(
            t.said for t in self.tried
        )


def search_lives(
    adapter: EmulatorAdapter,
    engine: CheatEngine,
    notebook: Notebook,
    *,
    inputs: Sequence[Sequence[Button]] | None = None,
    start: StateHandle | None = None,
    frames: int = LIVES_TEST_FRAMES,
    every: int = LIVES_CHECK_EVERY,
    tries: int = LIVES_TRIES,
) -> LivesSearch:
    """Make the infinite-lives cheat and test it (``test_infinite_lives``); while it fails, name
    lives from the next value that goes down when health runs out, then from the values the
    failed tests' plays spent while health ran out (``lives_candidates``, T-743; leaving out
    any shown before not to be lives) and test that, at most ``tries`` values in all. Nothing
    is tried when no infinite-lives cheat can be made."""
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise InvalidValueError(f"tries must be a whole number of at least 1, got {tries!r}")
    tried: list[LivesTest] = []
    cheat = infinite_lives(notebook)
    while cheat is not None:
        test = test_infinite_lives(
            adapter,
            engine,
            notebook,
            cheat,
            inputs=inputs,
            start=start,
            frames=frames,
            every=every,
        )
        tried.append(test)
        if test.status is not CheatStatus.FAILED or len(tried) >= tries:
            break
        done = {t.value for t in tried} | ruled_out_lives(notebook)
        following = next((v for v in lives_candidates(notebook) if v not in done), None)
        if following is None:
            break
        notebook.record(name_lives(notebook, following))
        # A value it names itself may be named at medium (T-743): its cheat is still untested
        # until its own test, and only one that works is used.
        cheat = infinite_lives(notebook, least=Confidence.MEDIUM)
    return LivesSearch(tuple(tried))
