from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recorder, Recording
from ai_goblin_gamer.storage import GameStore
from ai_goblin_gamer.understanding import (
    BIG_CHANGE,
    MANY,
    MOST_KINDS,
    Candidate,
    CandidateKind,
    Change,
    Confidence,
    EventKind,
    EvidenceKind,
    Notebook,
    Occurrence,
    RelationKind,
    Relationship,
    candidate_series,
    find_candidates,
    find_events,
    find_relationships,
    relationship_search,
)
from ai_goblin_gamer.understanding.relationships import (
    MIN_TIMES,
    Observation,
    Signature,
    Support,
    _limit_of,
    _start,
    describe,
    most_seen,
)
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "00000000")
HEALTH, LIVES = "RAM 0x0002", "RAM 0x0003"


def build(columns: dict[int, Callable[[int], int]], frames: int = 400) -> Recording:
    recording = Recording(GAME, ("RAM",))
    for i in range(frames + 1):
        ram = bytearray(16)
        for address, value in columns.items():
            ram[address] = value(i) & 0xFF
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def health(i: int) -> int:
    # Hit at 40, 80, 120 (now 0); at 150 a life goes and health refills; again from 200.
    if i < 150:
        return 3 - sum(1 for f in (40, 80, 120) if f <= i)
    if i < 310:
        return 3 - sum(1 for f in (200, 240, 280) if f <= i)
    return 3


def lives(i: int) -> int:
    return 5 - sum(1 for f in (150, 310) if f <= i)


def observe(*recordings: Recording) -> tuple[list[Observation], tuple]:  # type: ignore[type-arg]
    candidates = find_candidates(recordings[0], "RAM")
    return [(r, find_events(r, candidates)) for r in recordings], candidates


def test_value_at_its_limit() -> None:
    observations, candidates = observe(build({2: health, 3: lives}))
    found = find_relationships(observations, candidates)
    (relation,) = [r for r in found if r.kind is RelationKind.AT_LIMIT]
    assert relation.effect == ((HEALTH, "goes up"), (LIVES, "goes down"))
    assert (relation.value_subject, relation.limit, relation.value) == (HEALTH, "lowest", 0)
    assert relation.claim() == (
        f"{HEALTH} goes up and {LIVES} goes down only when {HEALTH} is at its lowest value (0), "
        "every time (2 times)"
    )
    finding = relation.to_finding()
    assert finding.confidence is Confidence.HIGH
    assert [e.frames for e in finding.evidence] == [(Frame(150),), (Frame(310),)]
    assert all(e.kind is EvidenceKind.RECORDING for e in finding.evidence)
    # Health going down is not always followed by losing a life within 60 frames.
    assert not [
        r for r in found if r.kind is RelationKind.FOLLOWS and r.cause == ((HEALTH, "goes down"),)
    ]


# Irregular moments on purpose: a value that steps at a steady interval looks like a clock,
# and clocks are not events.
def a(i: int) -> int:
    return sum(1 for f in (50, 140, 250) if f <= i)


def b(i: int) -> int:
    return sum(1 for f in (60, 152, 261) if f <= i)


def test_follows_with_delays() -> None:
    observations, candidates = observe(build({4: a, 5: b}, frames=300))
    (relation,) = find_relationships(observations, candidates)
    assert relation.kind is RelationKind.FOLLOWS
    assert relation.cause == (("RAM 0x0004", "goes up"),)
    assert relation.effect == (("RAM 0x0005", "goes up"),)
    assert [s.delay for s in relation.supports] == [10, 12, 11]
    assert relation.claim() == (
        "after RAM 0x0004 goes up, RAM 0x0005 goes up follows within 10-12 frames, "
        "every time (3 times)"
    )
    assert relation.subject == "relationship: after RAM 0x0004 goes up, RAM 0x0005 goes up"
    finding = relation.to_finding()
    assert finding.evidence[0].frames == (Frame(50), Frame(60))
    assert finding.evidence[0].details["delay"] == 10
    assert not find_relationships(observations, candidates, within=11)  # 12 is too late


def test_steady_delay_claim() -> None:
    observations, candidates = observe(
        build({4: a, 5: lambda i: sum(1 for f in (60, 150, 260) if f <= i)}, frames=300)
    )
    (relation,) = find_relationships(observations, candidates)
    assert "follows 10 frames later" in relation.claim()


def test_something_that_happens_all_the_time_is_not_credited() -> None:
    observations, candidates = observe(build({4: a, 6: lambda i: i // 20}, frames=300))
    assert all(
        r.effect != (("RAM 0x0006", "goes up"),)
        for r in find_relationships(observations, candidates)
    )


def test_one_contradiction_anywhere_removes_it() -> None:
    first = build({4: a, 5: b}, frames=300)
    second = build({4: lambda i: int(i >= 100), 5: lambda i: 0}, frames=300)
    observations, candidates = observe(first, second)
    assert len(find_relationships(observations[:1], candidates)) == 1  # holds in the first
    assert find_relationships(observations, candidates) == ()


def test_no_room_to_see_is_not_a_contradiction() -> None:
    first = build({4: a, 5: b}, frames=300)
    late = build({4: lambda i: int(i >= 280), 5: lambda i: 0}, frames=300)
    observations, candidates = observe(first, late)
    (relation,) = find_relationships(observations, candidates)
    assert len(relation.supports) == 3


def test_value_at_its_limit_too_often_is_not_credited() -> None:
    # Byte 7 sits at 0 most of the time; the event at 100 and 200 happens with it at 0.
    observations, candidates = observe(
        build(
            {
                7: lambda i: 1 if 30 <= i < 60 else 0,
                8: lambda i: sum(1 for f in (100, 200) if f <= i),
            }
        )
    )
    assert all(
        r.kind is not RelationKind.AT_LIMIT for r in find_relationships(observations, candidates)
    )


def test_invalid_inputs() -> None:
    observations, candidates = observe(build({4: a, 5: b}, frames=300))
    for within in (0, -5, 2.5, True):
        with pytest.raises(InvalidValueError):
            find_relationships(observations, candidates, within=within)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        find_relationships([("recording", ())], candidates)  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_relationships([(observations[0][0], ("kind",))], candidates)  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_relationships([(Recording(GAME, ("RAM",)), ())], candidates)
    with pytest.raises(InvalidValueError):
        find_relationships(observations, ["RAM 0x0004"])  # type: ignore[list-item]
    assert find_relationships([], []) == ()


def test_practice_game_black_box() -> None:
    adapter = PracticeAdapter(9)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    buttons = adapter.capabilities.buttons
    start = adapter.save_state()
    recordings = []
    for offset in (0, 13):
        adapter.load_state(start)
        recorder = Recorder(adapter, [region], screen=False)
        recorder.start()
        for i in range(900):
            recorder.step([buttons[((i + offset) // 25) % len(buttons)]] if i % 4 else [])
        recordings.append(recorder.recording)
    candidates = find_candidates(recordings[0], region)
    observations = [(r, find_events(r, candidates)) for r in recordings]
    found = find_relationships(observations, candidates)
    assert found == find_relationships(observations, candidates)
    for relation in found:
        finding = relation.to_finding()
        assert finding.confidence <= Confidence.HIGH
        assert len(finding.evidence) >= 2


# --- T-711: the bounded search ---------------------------------------------------------------
#
# A copy of main's ``find_relationships`` (at 0fb4486), to compare the bounded search with.


def _old_follows(
    observations: Sequence[Observation], cause: Signature, effect: Signature, within: int
) -> Relationship | None:
    supports: list[Support] = []
    effects_total = 0
    effects_after_cause = 0
    for recording, kinds in observations:
        last_frame = recording.records[-1].frame.number
        causes = [o for k in kinds if k.signature == cause for o in k.occurrences]
        effects = [o for k in kinds if k.signature == effect for o in k.occurrences]
        effects_total += len(effects)
        for e in effects:
            if any(0 < _start(e) - c.frames[-1].number <= within for c in causes):
                effects_after_cause += 1
        for c in causes:
            end = c.frames[-1].number
            later = [e for e in effects if _start(e) - end > 0 and _start(e) - _start(c) <= within]
            if later:
                first = min(later, key=_start)
                delay = _start(first) - _start(c)
                supports.append(
                    Support(
                        (*c.frames, *first.frames),
                        f"at frame {_start(c)} {describe(cause)}; {delay} frames later "
                        f"{describe(effect)}",
                        delay=delay,
                    )
                )
            elif end + within <= last_frame:
                return None
    if len(supports) < MIN_TIMES or effects_after_cause * 2 < effects_total:
        return None
    return Relationship(RelationKind.FOLLOWS, effect, cause, None, None, None, tuple(supports))


def _old_at_limit(
    observations: Sequence[Observation], effect: Signature, candidate: Candidate
) -> Relationship | None:
    series_all = []
    before_values: list[tuple[Occurrence, int]] = []
    for recording, kinds in observations:
        series = candidate_series(recording, candidate)
        series_all.append(series)
        first_frame = recording.records[0].frame.number
        for kind in kinds:
            if kind.signature != effect:
                continue
            for occurrence in kind.occurrences:
                index = _start(occurrence) - first_frame - 1
                if index < 0:
                    return None
                before_values.append((occurrence, int(series[index])))
    if len(before_values) < MIN_TIMES:
        return None
    values = {v for _, v in before_values}
    if len(values) != 1:
        return None
    (value,) = values
    limit = _limit_of(np.concatenate(series_all), value)
    if limit is None:
        return None
    supports = tuple(
        Support(
            o.frames,
            f"at frame {_start(o)} {describe(effect)}, with {candidate.subject} at {value}",
            value=value,
        )
        for o, _ in before_values
    )
    return Relationship(
        RelationKind.AT_LIMIT, effect, None, candidate.subject, limit, value, supports
    )


def old_find_relationships(
    observations: Sequence[Observation], candidates: Sequence[Candidate], within: int = 60
) -> tuple[Relationship, ...]:
    signatures = sorted({k.signature for _, kinds in observations for k in kinds})
    found: list[Relationship] = []
    for cause in signatures:
        for effect in signatures:
            if cause != effect:
                relation = _old_follows(observations, cause, effect, within)
                if relation is not None:
                    found.append(relation)
    for effect in signatures:
        for candidate in candidates:
            if candidate.kind is CandidateKind.COUNTER and candidate.details.get("interval"):
                continue
            relation = _old_at_limit(observations, effect, candidate)
            if relation is not None:
                found.append(relation)
    return tuple(found)


def practice_observations() -> tuple[list[Observation], tuple[Candidate, ...]]:
    """The observations of ``test_practice_game_black_box``."""
    adapter = PracticeAdapter(9)
    adapter.connect()
    region = adapter.capabilities.regions[0].name
    buttons = adapter.capabilities.buttons
    start = adapter.save_state()
    recordings = []
    for offset in (0, 13):
        adapter.load_state(start)
        recorder = Recorder(adapter, [region], screen=False)
        recorder.start()
        for i in range(900):
            recorder.step([buttons[((i + offset) // 25) % len(buttons)]] if i % 4 else [])
        recordings.append(recorder.recording)
    candidates = find_candidates(recordings[0], region)
    return [(r, find_events(r, candidates)) for r in recordings], candidates


def every_existing_case() -> list[tuple[str, Callable[[], tuple[Sequence[Observation], tuple]]]]:  # type: ignore[type-arg]
    """The observations of every existing relationship test above, by name."""
    first = build({4: a, 5: b}, frames=300)
    return [
        ("value at its limit", lambda: observe(build({2: health, 3: lives}))),
        ("follows with delays", lambda: observe(build({4: a, 5: b}, frames=300))),
        (
            "steady delay",
            lambda: observe(
                build({4: a, 5: lambda i: sum(1 for f in (60, 150, 260) if f <= i)}, frames=300)
            ),
        ),
        ("all the time", lambda: observe(build({4: a, 6: lambda i: i // 20}, frames=300))),
        (
            "one contradiction",
            lambda: observe(first, build({4: lambda i: int(i >= 100), 5: lambda i: 0}, frames=300)),
        ),
        (
            "no room to see",
            lambda: observe(first, build({4: lambda i: int(i >= 280), 5: lambda i: 0}, frames=300)),
        ),
        (
            "at its limit too often",
            lambda: observe(
                build(
                    {
                        7: lambda i: 1 if 30 <= i < 60 else 0,
                        8: lambda i: sum(1 for f in (100, 200) if f <= i),
                    }
                )
            ),
        ),
        ("practice game", practice_observations),
    ]


@pytest.mark.parametrize(
    "case", [c for _, c in every_existing_case()], ids=[n for n, _ in every_existing_case()]
)
def test_t5_the_same_relationships_in_the_same_order_as_main(
    case: Callable[[], tuple[Sequence[Observation], tuple[Candidate, ...]]],
) -> None:
    """T5 (AC 5): every case of the existing relationship tests, the first one recording only
    as well as all of them, and with a shorter ``within``."""
    observations, candidates = case()
    for chosen in (observations, observations[:1]):
        for within in (60, 11):
            search = relationship_search(chosen, candidates, within=within)
            assert search.relationships == old_find_relationships(chosen, candidates, within)
            assert find_relationships(chosen, candidates, within=within) == search.relationships
            kinds = {k.signature for _, ks in chosen for k in ks}
            assert search.kinds == len(kinds) < MOST_KINDS
            assert search.compared == search.kinds


def random_recording(rng: random.Random, frames: int = 600) -> Recording:
    """16 bytes: 8 changing at a few drawn moments by a drawn step, 3 following one of those a
    few frames later, the rest still."""
    moments: dict[int, list[tuple[int, int]]] = {}
    for address in range(8):
        for _ in range(rng.randint(2, 5)):
            moments.setdefault(rng.randrange(1, frames), []).append((address, rng.choice((1, -1))))
    for address in range(8, 11):  # each follows one of the first bytes a few frames later
        leader, delay = rng.randrange(8), rng.randint(3, 20)
        for at, changes in list(moments.items()):
            if any(a == leader for a, _ in changes) and at + delay < frames:
                moments.setdefault(at + delay, []).append((address, 1))
    ram = bytearray(rng.randrange(256) for _ in range(16))
    recording = Recording(GAME, ("RAM",))
    for i in range(frames + 1):
        for address, step in moments.get(i, ()):
            ram[address] = (ram[address] + step) % 256
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


@pytest.mark.parametrize("seed", [5, 8, 9])
def test_t5_seeded_random_cases_as_main(seed: int) -> None:
    """T5 (AC 5): three seeded random cases with fewer than 40 kinds, two recordings each that
    differ, so a series built for one recording and used for the other would show."""
    rng = random.Random(seed)
    first, second = random_recording(rng), random_recording(rng)
    observations, candidates = observe(first, second)
    kinds = {k.signature for _, ks in observations for k in ks}
    assert 10 < len(kinds) < MOST_KINDS
    search = relationship_search(observations, candidates)
    old = old_find_relationships(observations, candidates)
    assert old  # the case has relationships to compare
    assert search.relationships == old
    assert (search.kinds, search.compared) == (len(kinds), len(kinds))
    by_one = relationship_search(observations[1:], candidates)
    assert by_one.relationships == old_find_relationships(observations[1:], candidates)


def occurrence(subject: str, frame: int) -> Occurrence:
    return Occurrence((Change(subject, Frame(frame), 0, 1),))


def test_t6_with_41_kinds_the_one_seen_least_often_is_left_out() -> None:
    """T6 (AC 6): 41 kinds of event: the 40 seen most often are compared. The one seen least
    often (twice) is always followed by another kind 5 frames later, a relationship the
    unbounded search finds; the bounded one doesn't compare it."""
    recording = build({}, frames=15000)
    kinds = []
    for n in range(40):  # each seen three times, 100 frames from any other kind
        subject = f"RAM 0x{n:04X}"
        at = [base + 100 * n for base in (0, 5000, 10000)]
        if n == 7:  # this one follows the rare kind twice, and is once seen on its own
            at = [4105, 9105, 14105]
        kinds.append(EventKind(((subject, "goes up"),), tuple(occurrence(subject, f) for f in at)))
    rare = "RAM 0x0040"
    kinds.append(EventKind(((rare, "goes up"),), (occurrence(rare, 4100), occurrence(rare, 9100))))
    observations: list[Observation] = [(recording, tuple(kinds))]
    unbounded = old_find_relationships(observations, ())
    assert [(r.cause, r.effect) for r in unbounded] == [
        (((rare, "goes up"),), (("RAM 0x0007", "goes up"),))
    ]  # found when compared
    search = relationship_search(observations, ())
    assert (search.kinds, search.compared) == (41, 40)
    assert search.relationships == ()
    assert most_seen(observations) == sorted(k.signature for k in kinds[:40])


def test_t6_the_kind_left_out_is_the_one_seen_least_often_not_the_last() -> None:
    """T6 (AC 6): the kind seen least often is first in the signature's order (RAM 0x0000), so
    leaving out the last kind in that order, or counting each kind once, would keep it and
    find its relationship."""
    recording = build({}, frames=15000)
    rare = "RAM 0x0000"
    kinds = [EventKind(((rare, "goes up"),), (occurrence(rare, 4100), occurrence(rare, 9100)))]
    for n in range(1, 41):  # each seen three times, 100 frames from any other kind
        subject = f"RAM 0x{n:04X}"
        at = [base + 100 * n for base in (0, 5000, 10000)]
        if n == 7:  # this one follows the rare kind twice, and is once seen on its own
            at = [4105, 9105, 14105]
        kinds.append(EventKind(((subject, "goes up"),), tuple(occurrence(subject, f) for f in at)))
    observations: list[Observation] = [(recording, tuple(kinds))]
    assert [(r.cause, r.effect) for r in old_find_relationships(observations, ())] == [
        (((rare, "goes up"),), (("RAM 0x0007", "goes up"),))
    ]
    assert most_seen(observations) == [k.signature for k in kinds[1:]]
    search = relationship_search(observations, ())
    assert (search.kinds, search.compared) == (41, 40)
    assert search.relationships == ()


def test_t6_ties_go_by_the_signature_order() -> None:
    """Of kinds seen equally often, those first in the signature's order are compared."""
    recording = build({}, frames=3000)
    kinds = [
        EventKind(
            ((f"RAM 0x{n:04X}", "goes up"),),
            tuple(occurrence(f"RAM 0x{n:04X}", 50 + 60 * n + d) for d in (0, 1500)),
        )
        for n in range(42)
    ]
    observations: list[Observation] = [(recording, tuple(reversed(kinds)))]
    assert most_seen(observations) == [k.signature for k in kinds[:40]]
    assert most_seen(observations, 2) == [kinds[0].signature, kinds[1].signature]
    search = relationship_search(observations, ())
    assert (search.kinds, search.compared) == (42, 40)


def big(frame: int, first: int) -> Occurrence:
    """A big change: 25 different values at ``frame``."""
    return Occurrence(
        tuple(Change(f"RAM 0x{first + n:04X}", Frame(frame), 0, 1) for n in range(25))
    )


def test_t4_a_big_change_can_be_an_effect_found_and_recorded(tmp_path: Path) -> None:
    """T4 (AC 4): "after RAM 0x0004 goes up, many values change at once" is found from
    recordings and goes through a notebook and back."""
    recording = Recording(GAME, ("RAM",))
    ups = (50, 140, 250)
    for i in range(301):
        ram = bytearray(64)
        ram[4] = sum(1 for f in ups if f <= i)
        for address in range(30, 60):  # 30 values, 10 frames after each rise
            ram[address] = sum(1 for f in ups if f + 10 <= i) * 3
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    observations, candidates = observe(recording)
    events = {k.signature for k in observations[0][1]}
    assert BIG_CHANGE in events
    found = find_relationships(observations, candidates)
    follows = [r for r in found if r.kind is RelationKind.FOLLOWS and r.effect == BIG_CHANGE]
    (relation,) = follows
    assert relation.cause == (("RAM 0x0004", "goes up"),)
    assert relation.subject == "relationship: after RAM 0x0004 goes up, many values change at once"
    assert relation.claim() == (
        "after RAM 0x0004 goes up, many values change at once follows 10 frames later, "
        "every time (3 times)"
    )
    notebook = Notebook(GAME)
    notebook.record(relation.to_finding())
    with GameStore(tmp_path, GAME) as store:
        notebook.save(store)
        kept = Notebook.load(store).get(relation.subject)
    assert kept is not None
    assert kept.evidence[0].details["effect"] == ((MANY, "change at once"),)


def test_t4_a_big_change_can_be_a_cause() -> None:
    """T4 (AC 4): a big change as cause, from occurrences made by hand."""
    recording = build({}, frames=400)
    after = "RAM 0x0002"
    kinds = (
        EventKind(BIG_CHANGE, (big(40, 10), big(200, 60))),
        EventKind(((after, "goes down"),), (occurrence(after, 52), occurrence(after, 213))),
    )
    (relation,) = find_relationships([(recording, kinds)], ())
    assert relation.cause == BIG_CHANGE
    assert (
        relation.subject == "relationship: after many values change at once, RAM 0x0002 goes down"
    )


# --- T-712: the search tells how far it has got, by a clock it is given ----------------------


class Ticking:
    """A clock that moves on ``step`` seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step, self.read = 0.0, step, 0

    def __call__(self) -> float:
        self.now += self.step
        self.read += 1
        return self.now


def test_t8_the_search_tells_where_it_is_every_10_seconds_of_its_clock() -> None:
    """T8 (AC 8): the relationship stage tells "looking for relationships, kind K of N" once
    10 seconds of the clock it is given have gone by since it began or last told, and finds
    the same relationships whatever that clock says."""
    rng = random.Random(8)
    observations, candidates = observe(random_recording(rng), random_recording(rng))
    quiet = relationship_search(observations, candidates)
    told: list[str] = []
    still = relationship_search(observations, candidates, progress=told.append, clock=lambda: 5.0)
    assert told == []  # a clock that stands still: nothing to tell
    assert still == quiet
    clock = Ticking(4.0)  # 10 seconds go by every third reading
    fast = relationship_search(observations, candidates, progress=told.append, clock=clock)
    assert fast == quiet  # the same relationships, in the same order
    compared = quiet.compared
    assert 10 < compared < MOST_KINDS
    assert told  # it told while it compared
    assert len(told) == (clock.read - 1) // 3  # once each 10 seconds (12 s) of its clock
    # T-729: comparing each value at its limit, the text says which value too.
    values = len(candidates)
    pattern = re.compile(
        rf"looking for relationships, kind (\d+) of {compared}(, value (\d+) of {values})?"
    )
    matches = [m for m in map(pattern.fullmatch, told) if m is not None]
    assert len(matches) == len(told)  # every text says the kind and how many are compared
    kinds = [int(m.group(1)) for m in matches]
    assert all(1 <= k <= compared for k in kinds)
    # As causes first (kind 1 to N), then as effects of each value at its limit (1 to N again).
    restart = next(i for i in range(1, len(kinds)) if kinds[i] < kinds[i - 1])
    assert kinds[:restart] == sorted(kinds[:restart])
    assert kinds[restart:] == sorted(kinds[restart:])
    assert kinds[0] == 1
    assert kinds[restart - 1] == compared
    assert all(m.group(2) is None for m in matches[:restart])  # as causes: no value
    at_limit = [(int(m.group(1)), int(m.group(3))) for m in matches[restart:] if m.group(2)]
    assert len(at_limit) == len(matches) - restart  # at the limit: every text says the value
    assert all(1 <= v <= values for _, v in at_limit)
    assert at_limit == sorted(at_limit)  # kind by kind, value by value


def test_t8_a_progress_that_raises_stops_the_search_and_bad_tellers_are_refused() -> None:
    rng = random.Random(8)
    observations, candidates = observe(random_recording(rng))

    def broken(_text: str) -> None:
        raise RuntimeError("the window has gone")

    with pytest.raises(RuntimeError, match="the window has gone"):
        relationship_search(observations, candidates, progress=broken, clock=Ticking(11.0))
    with pytest.raises(InvalidValueError, match="progress"):
        relationship_search(observations, candidates, progress="say")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="clock"):
        relationship_search(observations, candidates, clock=5.0)  # type: ignore[arg-type]
