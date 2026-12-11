"""T-752b: one no-setback cheat for each value tied with the proven one, and step 3 tries each
one's cheat in turn until one works.

``setback_holds`` makes the proven value's cheat first and then one for each of the finding's
``"also"`` entries; ``test_setback_hold`` names the value the cheat holds; ``reach_further``
tests them in turn, every cheat off between two tests, and plays on with the first that works.

Every game here is scripted in the tests (T-751d's ``Goes`` and ``Copy`` joined: the count and a
copy of it both shown): nothing in them is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import pytest
from hand_over import COUNT, MOVES, SIGN, FailedError, Goes, bring_to_play

from ai_goblin_gamer.adapters import StateHandle
from ai_goblin_gamer.cheats import (
    NO_SETBACK,
    SETBACK_TEST,
    SETBACK_TEST_MORE,
    Cheat,
    CheatEngine,
    CheatKind,
    CheatStatus,
    SetbackTest,
    setback_hold,
    setback_holds,
    test_setback_hold,
)
from ai_goblin_gamer.cheats import engine as engine_module
from ai_goblin_gamer.core import AdapterError
from ai_goblin_gamer.player import reaching
from ai_goblin_gamer.player.reaching import Reach, ReachOutcome, reach_further
from ai_goblin_gamer.understanding import (
    SETBACK,
    Confidence,
    Finding,
    Notebook,
    ProofVerdict,
    SetbackCandidate,
    SetbackProof,
    SetbackRound,
    SetbackSearch,
    find_setback,
    setback_place,
)
from ai_goblin_gamer.understanding.roles import LIVES_TEST

OTHER = 7  # the second byte that shows the count, after ``COUNT`` (3) in the same area
DESCRIPTION = (
    "no setback counts: keep {} (what goes down at a setback) at {}, the highest value it fell from"
)


class Both(Goes):
    """``Goes`` with its count shown at two bytes of its memory, ``COUNT`` and ``OTHER``, both in
    the area the sign of play is in. ``copy_first``: the byte at ``COUNT`` is only a copy (made
    from ``OTHER`` before each frame, so holding it changes nothing) and ``OTHER`` is the count
    the game goes by; else the other way round (``COUNT`` the count, ``OTHER`` written from it
    after each frame)."""

    def __init__(self, *, copy_first: bool, hazard: int = 0) -> None:
        super().__init__(hazard=hazard)
        self.copy_first = copy_first
        self.ram[OTHER] = self.ram[COUNT]

    def _tick(self) -> None:
        if self.copy_first:
            self.ram[COUNT] = self.ram[OTHER]  # the shown copy, from the real count
        super()._tick()
        self.ram[OTHER] = self.ram[COUNT]


class Copies(Goes):
    """``Goes`` whose count is kept outside the memory and shown at both ``COUNT`` and
    ``OTHER``: holding either changes nothing (T-751d's ``Copy`` with a second copy)."""

    def __init__(self, hazard: int = 0) -> None:
        super().__init__(hazard=hazard)
        self.real = self.ram[COUNT]
        self.ram[OTHER] = self.ram[COUNT]

    def _tick(self) -> None:
        self.ram[COUNT] = self.real
        super()._tick()
        self.real = self.ram[COUNT]
        self.ram[OTHER] = self.ram[COUNT]

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.real = self.ram[COUNT]


def handed(game: Goes) -> StateHandle:
    bring_to_play(game)  # the test stands in for the user
    return game.save_state()


def found_book(game: Goes) -> Notebook:
    search = find_setback(game, SIGN, MOVES, rounds=(6_000,), restart=True)
    assert search is not None
    book = Notebook(game.game_id())
    book.record(search.to_finding())
    return book


def reached(game: Goes, book: Notebook, start: StateHandle) -> Reach:
    return reach_further(
        game, CheatEngine(game), book, frames=60, chunk=60, start=start, opposed=SIGN, moves=MOVES
    )


def back_at(game: Goes, start: StateHandle) -> bool:
    ram, frame, away = game.states[start.id]
    return (bytes(game.ram), game.frame, game.away_left) == (ram, frame, away)


class Searches:
    """Every lives search step 3 runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = getattr(reaching, "search_lives")  # noqa: B009 - not exported

        def searched(*args: Any, **kwargs: Any) -> Any:
            self.count += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(reaching, "search_lives", searched)


# --- AC 6: the cheats ----------------------------------------------------------------------------


def _candidate(address: int, fell_from: int = 3, region: str = "RAM") -> SetbackCandidate:
    return SetbackCandidate(region, address, 6, 0, 0, 0, (0, 1, 2), 1, 3, 3, fell_from=fell_from)


def made_finding(*also: SetbackCandidate) -> Finding:
    """A confirmed ``SETBACK`` finding made by hand: the count at ``COUNT``, ``also`` tied."""
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    played = SetbackRound(
        3_000,
        0,
        3_000,
        40,
        9,
        0,
        False,
        (_candidate(COUNT), *also),
        (proof,) * (1 + len(also)),
        3,
        (400, 1_600, 2),
        (1_600, 3_200, 4_800),
        also=also,
    )
    return SetbackSearch((played,)).to_finding()


def with_also(finding: Finding, also: Any) -> Finding:
    played = finding.evidence[0]
    details = {**played.details, "also": also}
    if also is None:
        del details["also"]
    return dataclasses.replace(
        finding, evidence=(dataclasses.replace(played, details=details), *finding.evidence[1:])
    )


def book_with(game: Goes, finding: Finding) -> Notebook:
    game.connect()
    book = Notebook(game.game_id())
    book.record(finding)
    return book


def test_ac6_the_cheats_word_for_word_with_two_also_entries() -> None:
    book = book_with(Goes(), made_finding(_candidate(OTHER, 4), _candidate(2, 9, "WORK")))
    cheats = setback_holds(book)
    assert cheats == (
        Cheat(
            id=NO_SETBACK,
            kind=CheatKind.HOLD,
            region="RAM",
            address=COUNT,
            data=bytes([3]),
            finding=SETBACK,
            description=DESCRIPTION.format("RAM 0x0003", 3),
            status=CheatStatus.UNTESTED,
            test_evidence=(),
        ),
        Cheat(
            id="no-setback-2",
            kind=CheatKind.HOLD,
            region="RAM",
            address=OTHER,
            data=bytes([4]),
            finding=SETBACK,
            description=DESCRIPTION.format("RAM 0x0007", 4),
            status=CheatStatus.UNTESTED,
            test_evidence=(),
        ),
        Cheat(
            id="no-setback-3",
            kind=CheatKind.HOLD,
            region="WORK",
            address=2,
            data=bytes([9]),
            finding=SETBACK,
            description=DESCRIPTION.format("WORK 0x0002", 9),
            status=CheatStatus.UNTESTED,
            test_evidence=(),
        ),
    )
    assert cheats[0] == setback_hold(book)  # unchanged


GOOD = {"named": "RAM 0x0007", "region": "RAM", "address": OTHER, "fell_from": 4}


@pytest.mark.parametrize(
    "damaged",
    [
        {k: v for k, v in GOOD.items() if k != "address"},
        {**GOOD, "fell_from": 0},
        {**GOOD, "fell_from": 300},
        {**GOOD, "fell_from": True},
        {**GOOD, "fell_from": None},
        {**GOOD, "named": 7},
        {**GOOD, "named": ""},
        {**GOOD, "region": None},
        {**GOOD, "address": -1},
        {**GOOD, "address": "7"},
        "RAM 0x0007",
        7,
    ],
    ids=[
        "no address",
        "fell_from 0",
        "fell_from 300",
        "fell_from not a number",
        "fell_from missing",
        "name not text",
        "name empty",
        "region not text",
        "address below 0",
        "address text",
        "an entry that is text",
        "an entry that is a number",
    ],
)
def test_ac6_a_damaged_entry_is_passed_over_and_the_others_ids_stay(damaged: Any) -> None:
    last = {"named": "WORK 0x0002", "region": "WORK", "address": 2, "fell_from": 9}
    book = book_with(Goes(), with_also(made_finding(), (GOOD, damaged, last)))
    cheats = setback_holds(book)
    assert [(c.id, c.region, c.address, c.data) for c in cheats] == [
        (NO_SETBACK, "RAM", COUNT, bytes([3])),
        ("no-setback-2", "RAM", OTHER, bytes([4])),
        ("no-setback-4", "WORK", 2, bytes([9])),
    ]


@pytest.mark.parametrize("also", [None, (), "nothing", 5], ids=["old", "empty", "text", "number"])
def test_ac6_an_old_finding_without_also_one_cheat_todays(also: Any) -> None:
    book = book_with(Goes(), with_also(made_finding(), also))
    assert setback_holds(book) == (setback_hold(book),)
    assert setback_holds(book)[0] is not None


def test_ac6_no_first_cheat_no_cheats() -> None:
    finding = made_finding(_candidate(OTHER, 4))
    played = finding.evidence[0]
    details = {**played.details, "fell_from": 0}
    no_first = dataclasses.replace(
        finding, evidence=(dataclasses.replace(played, details=details), *finding.evidence[1:])
    )
    assert setback_holds(book_with(Goes(), no_first)) == ()
    game = Goes()
    game.connect()
    assert setback_holds(Notebook(game.game_id())) == ()


# --- AC 7: the first value a copy, the second the count ------------------------------------------


def test_ac7_the_copy_fails_the_count_works_and_is_played_on_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searches = Searches(monkeypatch)
    game = Both(copy_first=True)
    start = handed(game)
    book = found_book(game)
    place = setback_place(book)
    assert place is not None
    named, details = place
    assert named == "RAM 0x0003"  # the copy: in the sign's area too, at the lower address
    assert [dict(e) for e in details["also"]] == [
        {"named": "RAM 0x0007", "region": "RAM", "address": OTHER, "fell_from": 3}
    ]
    _lost, end, _before = details["first_end"]
    span = min(details["frames"], end + SETBACK_TEST_MORE)
    without = sum(1 for f in details["go_ends"] if f <= span)
    reach = reached(game, book, start)
    first, second = reach.setbacks
    assert first.status is CheatStatus.FAILED
    assert first.reason == (
        f"with RAM 0x0003 held at 3 a go still ended ({first.ended_with} in {span:,} frames; "
        f"without it {without})"
    )
    assert (
        first.reason
        == "with RAM 0x0003 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
    )
    assert second.status is CheatStatus.WORKS
    assert second.reason == (
        "with RAM 0x0007 held at 3 the game gave control back by itself at frame 400, where "
        "without it the go ended, and no go ended in 6,000 frames (without it: 3)"
    )
    assert (first.cheat.id, second.cheat.id) == (NO_SETBACK, "no-setback-2")
    assert second.cheat.description == DESCRIPTION.format("RAM 0x0007", 3)
    # played on with the second; the lives search not run
    assert reach.cheat is second.cheat
    assert reach.setback is second
    assert reach.lives == ()
    assert searches.count == 0
    assert not any(f.subject.startswith(LIVES_TEST) for f in book)
    # both tests' findings, under the two subjects
    one = book.get(SETBACK_TEST)
    two = book.get(f"{SETBACK_TEST} (RAM 0x0007)")
    assert one is not None
    assert two is not None
    assert (one.claim, one.confidence) == (first.reason, Confidence.CONFIRMED)
    assert (two.claim, two.confidence) == (second.reason, Confidence.CONFIRMED)
    assert one.evidence[0].details["cheat"] == NO_SETBACK
    assert two.evidence[0].details["cheat"] == "no-setback-2"
    assert (first.finding, second.finding) == (one, two)
    assert reach.setback_line == f"the cheat's test: {second.reason}"
    # only the two no-setback cheats wrote
    assert {w.source for w in game.write_log.records} == {
        f"cheat:{NO_SETBACK}",
        "cheat:no-setback-2",
    }
    # the SETBACK finding still stands
    setback = book.get(SETBACK)
    assert setback is not None
    assert setback.confidence is Confidence.CONFIRMED


def test_ac7_with_the_count_first_one_test_as_today(monkeypatch: pytest.MonkeyPatch) -> None:
    searches = Searches(monkeypatch)
    tested: list[str] = []
    real: Any = getattr(reaching, "test_setback_hold")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> SetbackTest:
        tested.append(args[3].id)
        test: SetbackTest = real(*args, **kwargs)
        return test

    monkeypatch.setattr(reaching, "test_setback_hold", spied)
    game = Both(copy_first=False)
    start = handed(game)
    book = found_book(game)
    assert len(setback_holds(book)) == 2  # the copy was proved too
    reach = reached(game, book, start)
    assert tested == [NO_SETBACK]
    (only,) = reach.setbacks
    assert reach.setback is only
    assert only.status is CheatStatus.WORKS
    assert only.reason == (
        "with RAM 0x0003 held at 3 the game gave control back by itself at frame 400, where "
        "without it the go ended, and no go ended in 6,000 frames (without it: 3)"
    )
    assert reach.cheat is only.cheat
    assert searches.count == 0
    assert book.get(f"{SETBACK_TEST} (RAM 0x0007)") is None


def test_ac7_a_test_names_the_value_its_cheat_holds() -> None:
    """``test_setback_hold`` on its own: the first cheat today's name and subject, another the
    entry's; a cheat at no place of the finding is named as before (the finding's name)."""
    game = Copies()
    start = handed(game)
    book = found_book(game)
    first, second = setback_holds(book)
    one = test_setback_hold(game, CheatEngine(game), book, first, SIGN, MOVES, start=start)
    two = test_setback_hold(game, CheatEngine(game), book, second, SIGN, MOVES, start=start)
    assert one.reason.startswith("with RAM 0x0003 held at 3 a go still ended")
    assert two.reason.startswith("with RAM 0x0007 held at 3 a go still ended")
    assert one.finding is not None
    assert two.finding is not None
    assert one.finding.subject == SETBACK_TEST
    assert two.finding.subject == "the no-setback cheat's test (RAM 0x0007)"
    elsewhere = dataclasses.replace(first, id="x", address=5)
    three = test_setback_hold(game, CheatEngine(game), book, elsewhere, SIGN, MOVES, start=start)
    assert three.reason.startswith("with RAM 0x0003 held at 3 ")
    assert three.finding is not None
    assert three.finding.subject == SETBACK_TEST


# --- AC 8: every tied cheat fails ----------------------------------------------------------------


def test_ac8_each_tested_once_in_order_then_the_lives_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searches = Searches(monkeypatch)
    tested: list[str] = []
    real: Any = getattr(reaching, "test_setback_hold")  # noqa: B009 - not exported

    def spied(*args: Any, **kwargs: Any) -> SetbackTest:
        tested.append(args[3].id)
        test: SetbackTest = real(*args, **kwargs)
        return test

    monkeypatch.setattr(reaching, "test_setback_hold", spied)
    game = Copies()
    start = handed(game)
    book = found_book(game)
    reach = reached(game, book, start)
    assert tested == [NO_SETBACK, "no-setback-2"]
    first, second = reach.setbacks
    assert (first.status, second.status) == (CheatStatus.FAILED, CheatStatus.FAILED)
    assert (
        first.reason
        == "with RAM 0x0003 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
    )
    assert (
        second.reason
        == "with RAM 0x0007 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
    )
    assert reach.setback is second
    assert searches.count == 1
    assert reach.outcome is ReachOutcome.NO_CHEAT  # no lives value is named here
    assert reach.cheat is None


def test_ac8_unjudged_then_failed_then_the_lives_search(monkeypatch: pytest.MonkeyPatch) -> None:
    searches = Searches(monkeypatch)
    verdicts = iter([CheatStatus.UNTESTED, CheatStatus.FAILED])

    def judged(_a: Any, _e: Any, _b: Any, cheat: Cheat, *_args: Any, **_k: Any) -> SetbackTest:
        return SetbackTest(cheat, next(verdicts), f"{cheat.id} said so")

    monkeypatch.setattr(reaching, "test_setback_hold", judged)
    game = Copies()
    start = handed(game)
    book = found_book(game)
    reach = reached(game, book, start)
    assert [(t.cheat.id, t.status, t.reason) for t in reach.setbacks] == [
        (NO_SETBACK, CheatStatus.UNTESTED, "no-setback said so"),
        ("no-setback-2", CheatStatus.FAILED, "no-setback-2 said so"),
    ]
    assert searches.count == 1


# --- AC 9: between and after the tests -----------------------------------------------------------


class Watched:
    """After each no-setback cheat's test: whether every cheat is off and verified off, no
    button held, the game at the start and no state left but the start."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, game: Goes, start: StateHandle) -> None:
        self.after: list[tuple[bool, bool, bool, bool, bool, int]] = []
        self.verified = 0
        self.fail_at: int | None = None
        real: Any = getattr(reaching, "test_setback_hold")  # noqa: B009 - not exported
        verify = engine_module.CheatEngine.verify_off

        def verify_off(engine: Any, *args: Any, **kwargs: Any) -> Any:
            self.verified += 1
            return verify(engine, *args, **kwargs)

        monkeypatch.setattr(engine_module.CheatEngine, "verify_off", verify_off)

        def spied(adapter: Any, engine: CheatEngine, *args: Any, **kwargs: Any) -> SetbackTest:
            number = len(self.after) + 1
            if number == self.fail_at:
                stop = failing(game, 40)
                next(stop)
            try:
                test: SetbackTest = real(adapter, engine, *args, **kwargs)
                return test
            finally:
                game.fail = None
                self.after.append(
                    (
                        not engine.any_on,
                        not game.frame_hooks,
                        game.held == frozenset(),
                        back_at(game, start),
                        set(game.states) == {start.id},
                        self.verified,
                    )
                )

        monkeypatch.setattr(reaching, "test_setback_hold", spied)


def failing(game: Goes, at: int) -> Iterator[None]:
    seen = [0]

    def fail(name: str, _args: tuple[Any, ...]) -> None:
        if name == "advance":
            seen[0] += 1
            if seen[0] == at:
                raise FailedError("the emulator stopped answering")

    game.fail = fail
    yield


def test_ac9_off_and_put_back_between_and_after_the_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Copies()
    start = handed(game)
    book = found_book(game)
    watched = Watched(monkeypatch, game, start)
    reached(game, book, start)
    assert watched.after == [(True, True, True, True, True, 1), (True, True, True, True, True, 2)]


def test_ac9_an_error_in_the_second_test(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Copies()
    start = handed(game)
    book = found_book(game)
    watched = Watched(monkeypatch, game, start)
    watched.fail_at = 2
    engine = CheatEngine(game)
    with pytest.raises(AdapterError, match="the emulator stopped answering"):
        reach_further(
            game, engine, book, frames=60, chunk=60, start=start, opposed=SIGN, moves=MOVES
        )
    # the second test's verification can't be reached on an error: every cheat is switched off
    assert watched.after == [(True, True, True, True, True, 1), (True, True, True, True, True, 1)]
    assert not engine.any_on
    assert not game.frame_hooks
    assert game.held == frozenset()
    assert back_at(game, start)
    assert set(game.states) == {start.id}
    assert book.get(SETBACK_TEST) is not None
    assert book.get(f"{SETBACK_TEST} (RAM 0x0007)") is None
    written = len(game.write_log)
    game.advance_frames(10)
    assert len(game.write_log) == written
