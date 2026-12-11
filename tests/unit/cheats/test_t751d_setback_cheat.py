"""T-751d: the no-setback cheat holds the value step 2 proved goes down at a setback, and its
test asks the game whether a go still ends.

``setback_hold`` makes the cheat from the lab's own confirmed ``SETBACK`` finding, at the
highest value the value fell from with control given back; ``test_setback_hold`` plays step 2's
long play again from the starting point with the cheat on, up to ``SETBACK_TEST_MORE`` frames
past the first go's end, and judges it.

Every game here is scripted in the tests (``Goes``, the hand-over helper's, and a copy of it
whose shown count is only a copy): nothing in it is any real game's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import pytest
from hand_over import COUNT, MOVES, SIGN, FailedError, Goes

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
    test_setback_hold,
)
from ai_goblin_gamer.cheats import setback as setback_cheat
from ai_goblin_gamer.core import AdapterError, InvalidValueError
from ai_goblin_gamer.understanding import (
    SETBACK,
    Confidence,
    Evidence,
    EvidenceKind,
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

NAMED = f"RAM 0x{COUNT:04X}"


class Copy(Goes):
    """``Goes`` whose shown count is only a copy of the real one, kept outside the memory: a
    write to it is undone before the next frame, so holding it changes nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.real = self.ram[COUNT]

    def _tick(self) -> None:
        self.ram[COUNT] = self.real  # the game shows its own count again
        super()._tick()
        self.real = self.ram[COUNT]

    def _do_load_state(self, handle: StateHandle) -> None:
        super()._do_load_state(handle)
        self.real = self.ram[COUNT]


def handed(game: Goes) -> StateHandle:
    """The game connected and the user's starting point (the moment it is at)."""
    game.connect()
    return game.save_state()


def found_book(game: Goes, *, rounds: tuple[int, ...] = (6_000,), seed: int = 0) -> Notebook:
    """Step 2's finder from the starting point, its finding in a new notebook."""
    search = find_setback(game, SIGN, MOVES, rounds=rounds, seed=seed, restart=True)
    assert search is not None
    book = Notebook(game.game_id())
    book.record(search.to_finding())
    return book


def details_of(book: Notebook) -> Any:
    place = setback_place(book)
    assert place is not None
    return place[1]


def made(**round_fields: Any) -> Finding:
    """A confirmed ``SETBACK`` finding from a round made by hand (the count at 0x0003)."""
    candidate = SetbackCandidate("RAM", COUNT, 6, 0, 0, 0, (0, 1, 2), 1, 3, 3, fell_from=3)
    proof = SetbackProof(ProofVerdict.PROVED, (0, 1), 12, 6, 0, 0, 6, 1_200)
    fields: dict[str, Any] = {
        "frames": 3_000,
        "seed": 0,
        "played": 3_000,
        "checks": 40,
        "stretches": 9,
        "by_press": 0,
        "not_back": False,
        "candidates": (candidate,),
        "proofs": (proof,),
        "ended": 3,
        "first_end": (400, 1_600, 2),
        "go_ends": (1_600, 3_200, 4_800),
    }
    fields.update(round_fields)
    return SetbackSearch((SetbackRound(**fields),)).to_finding()


def with_details(finding: Finding, **changed: Any) -> Finding:
    """The finding with its recorded play's details changed (a key given None is left out)."""
    played = finding.evidence[0]
    details = {k: v for k, v in played.details.items() if k not in changed}
    details.update({k: v for k, v in changed.items() if v is not None})
    return dataclasses.replace(
        finding, evidence=(dataclasses.replace(played, details=details), *finding.evidence[1:])
    )


def book_with(game: Goes, finding: Finding) -> Notebook:
    book = Notebook(game.game_id())
    book.record(finding)
    return book


# --- AC 3: the cheat ----------------------------------------------------------------------------


def test_ac3_the_cheat_word_for_word() -> None:
    game = Goes()
    game.connect()
    book = book_with(game, made())
    cheat = setback_hold(book)
    assert cheat == Cheat(
        id=NO_SETBACK,
        kind=CheatKind.HOLD,
        region="RAM",
        address=COUNT,
        data=bytes([3]),
        finding=SETBACK,
        description=(
            "no setback counts: keep RAM 0x0003 (what goes down at a setback) at 3, the highest "
            "value it fell from"
        ),
        status=CheatStatus.UNTESTED,
        test_evidence=(),
    )
    assert NO_SETBACK == "no-setback"
    assert SETBACK_TEST == "the no-setback cheat's test"
    assert SETBACK_TEST_MORE == 6_000


def test_ac3_the_cheat_holds_fell_from_not_highest() -> None:
    game = Goes()
    game.connect()
    candidate = SetbackCandidate("RAM", COUNT, 6, 1, 0, 0, (0, 1), 0, 255, 3, fell_from=2)
    finding = made(candidates=(candidate,))
    cheat = setback_hold(book_with(game, finding))
    assert cheat is not None
    assert cheat.data == bytes([2])
    assert cheat.description.endswith(" at 2, the highest value it fell from")


def _unconfirmed(finding: Finding) -> Finding:
    return Finding(finding.subject, finding.claim, Confidence.MEDIUM, finding.evidence)


def _imported(finding: Finding) -> Finding:
    return Finding(finding.subject, finding.claim, finding.confidence, finding.evidence, (), True)


@pytest.mark.parametrize(
    "finding",
    [
        None,
        _unconfirmed(made()),
        _imported(made()),
        with_details(made(), fell_from=None),
        with_details(made(), fell_from=0),
        with_details(made(), fell_from=True),
        with_details(made(), fell_from=256),
        SetbackSearch((SetbackRound(3_000, 0, 3_000, 40, 0, 0, False, (), ()),)).to_finding(),
    ],
    ids=[
        "no finding",
        "unconfirmed",
        "imported",
        "fell_from missing",
        "fell_from 0",
        "fell_from not a number",
        "fell_from past a byte",
        "not found",
    ],
)
def test_ac3_no_cheat(finding: Finding | None) -> None:
    game = Goes()
    game.connect()
    book = Notebook(game.game_id())
    if finding is not None:
        book.record(finding)
    assert setback_hold(book) is None


def test_ac3_not_a_notebook_is_refused() -> None:
    with pytest.raises(InvalidValueError):
        setback_hold("book")  # type: ignore[arg-type]


# --- AC 4: a count of three that ends the go at its last setback ------------------------------


class Spied:
    """The test's long plays: their arguments, and whether the cheat was on at every frame."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, game: Goes, engine: CheatEngine) -> None:
        self.calls: list[dict[str, Any]] = []
        self.frames_on: list[bool] = []
        self.playing = False
        real = getattr(setback_cheat, "long_play")  # noqa: B009 - not exported

        def played(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            self.playing = True
            try:
                return real(*args, **kwargs)
            finally:
                self.playing = False

        monkeypatch.setattr(setback_cheat, "long_play", played)
        advance = game._do_advance_frames

        def advanced(count: int) -> None:
            for _ in range(count):
                if self.playing:
                    self.frames_on.append(
                        [c.id for c in engine.active] == [NO_SETBACK]
                        and game.ram[COUNT] == 3  # held there before every frame
                    )
                advance(1)

        monkeypatch.setattr(game, "_do_advance_frames", advanced)


def back_at(game: Goes, start: StateHandle) -> bool:
    ram, frame, away = game.states[start.id]
    return (bytes(game.ram), game.frame, game.away_left) == (ram, frame, away)


def test_ac4_the_count_held_keeps_the_go(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Goes()
    start = handed(game)
    book = found_book(game, seed=5)
    details = details_of(book)
    lost, end, before = details["first_end"]
    assert (details["seed"], details["frames"], details["fell_from"]) == (5, 6_000, 3)
    assert details["ended"] == len(details["go_ends"]) >= 2
    cheat = setback_hold(book)
    assert cheat is not None
    engine = CheatEngine(game)
    spied = Spied(monkeypatch, game, engine)
    test = test_setback_hold(game, engine, book, cheat, SIGN, MOVES, start=start)
    span = min(6_000, end + SETBACK_TEST_MORE)
    without = sum(1 for f in details["go_ends"] if f <= span)
    assert test.status is CheatStatus.WORKS
    assert test.reason == (
        f"with {NAMED} held at 3 the game gave control back by itself at frame {lost:,}, "
        f"where without it the go ended, and no go ended in {span:,} frames (without it: "
        f"{without})"
    )
    assert (test.frames, test.ended_without, test.ended_with) == (span, without, 0)
    assert test.backs_with > before
    # the long play: the finding's seed, span frames, from the start, the cheat on at every frame
    assert spied.calls == [{"frames": span, "seed": 5, "start": start}]
    assert len(spied.frames_on) >= span
    assert all(spied.frames_on)
    # the cheat and the test's finding
    assert test.cheat.status is CheatStatus.WORKS
    assert test.cheat.test_evidence[0].supports
    finding = book.get(SETBACK_TEST)
    assert finding is not None
    assert test.finding == finding
    assert (finding.claim, finding.confidence) == (test.reason, Confidence.CONFIRMED)
    (evidence,) = finding.evidence
    assert (evidence.kind, evidence.with_cheats, evidence.supports) == (
        EvidenceKind.EXPERIMENT,
        True,
        True,
    )
    assert evidence.details["frames"] == span
    assert evidence.details["ended_without"] == without
    assert evidence.details["ended_with"] == 0
    assert evidence.details["backs_with"] == test.backs_with
    assert evidence.details["seed"] == 5
    assert evidence.details["first_end"] == (lost, end, before)


def test_ac4_the_numbers_of_the_scripted_game() -> None:
    """The same, its numbers pinned: the first go ends at the third catch (the 6,000 frames are
    all of step 2's play, so the test plays all of them)."""
    game = Goes()
    start = handed(game)
    book = found_book(game)
    assert details_of(book)["first_end"] == (400, 1_600, 2)
    assert details_of(book)["go_ends"] == (1_600, 3_200, 4_800)
    cheat = setback_hold(book)
    assert cheat is not None
    test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
    assert test.reason == (
        "with RAM 0x0003 held at 3 the game gave control back by itself at frame 400, where "
        "without it the go ended, and no go ended in 6,000 frames (without it: 3)"
    )
    assert (test.frames, test.ended_without, test.ended_with, test.backs_with) == (6_000, 3, 0, 29)


# --- AC 5: a shown count that is a copy ---------------------------------------------------------


def test_ac5_holding_a_copy_fails_and_the_setback_finding_stands() -> None:
    game = Copy()
    start = handed(game)
    book = found_book(game)
    details = details_of(book)
    assert details["region"] == "RAM"
    assert details["address"] == COUNT
    cheat = setback_hold(book)
    assert cheat is not None
    test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
    _lost, end, _before = details["first_end"]
    span = min(details["frames"], end + SETBACK_TEST_MORE)
    without = sum(1 for f in details["go_ends"] if f <= span)
    assert test.status is CheatStatus.FAILED
    assert test.ended_with >= 1
    assert test.reason == (
        f"with {NAMED} held at 3 a go still ended ({test.ended_with} in {span:,} frames; "
        f"without it {without})"
    )
    assert test.reason == (
        "with RAM 0x0003 held at 3 a go still ended (3 in 6,000 frames; without it 3)"
    )
    assert test.cheat.status is CheatStatus.FAILED
    finding = book.get(SETBACK_TEST)
    assert finding is not None
    assert (finding.claim, finding.confidence) == (test.reason, Confidence.CONFIRMED)
    setback = book.get(SETBACK)
    assert setback is not None
    assert setback.confidence is Confidence.CONFIRMED
    assert all(e.supports for e in setback.evidence)  # not contradicted


# --- AC 6: nothing to see prevented; the third rule ---------------------------------------------


@pytest.mark.parametrize(
    "finding",
    [
        made(first_end=None, go_ends=(), ended=0),
        with_details(made(), first_end=None),
        with_details(made(), seed=None),
        with_details(made(), first_end=(400, 1_600)),
    ],
    ids=["no go ended", "no first_end", "no seed", "first_end damaged"],
)
def test_ac6_no_go_end_nothing_played_nothing_written(finding: Finding) -> None:
    game = Goes()
    start = handed(game)
    book = book_with(game, finding)
    cheat = setback_hold(book)
    assert cheat is not None
    engine = CheatEngine(game)
    asked = (len(game.advances), list(game.loads), game.made, game.writes, len(game.write_log))
    test = test_setback_hold(game, engine, book, cheat, SIGN, MOVES, start=start)
    assert test.status is CheatStatus.UNTESTED
    assert test.reason == (
        "no go ended in step 2's long play, so there is nothing to see the cheat prevent"
    )
    assert (len(game.advances), list(game.loads), game.made, game.writes) == asked[:4]
    assert len(game.write_log) == asked[4]
    assert test.cheat == cheat  # untested
    assert (test.frames, test.ended_without, test.ended_with, test.backs_with) == (0, 0, 0, 0)
    recorded = book.get(SETBACK_TEST)
    assert recorded is not None
    assert recorded.confidence is Confidence.UNKNOWN
    assert recorded.claim == test.reason
    assert recorded.evidence[0].with_cheats


def test_ac6_the_play_parts_before_frame_f_third_rule_works_or_is_untested() -> None:
    # F = 401 is no check's frame: the play with the cheat has no stretch from there
    for k, status in ((0, CheatStatus.WORKS), (10_000, CheatStatus.UNTESTED)):
        game = Goes()
        start = handed(game)
        book = book_with(game, made(first_end=(401, 1_000, k), go_ends=(1_000, 2_500)))
        cheat = setback_hold(book)
        assert cheat is not None
        test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
        assert test.status is status
        assert (test.frames, test.ended_without, test.ended_with) == (3_000, 2, 0)
        assert test.backs_with > 0
        if status is CheatStatus.WORKS:
            assert test.reason == (
                f"with RAM 0x0003 held at 3 the game gave control back by itself "
                f"{test.backs_with} times in 3,000 frames and no go ended; without it a go "
                "ended after 0"
            )
        else:
            assert test.reason == (
                f"with RAM 0x0003 held at 3 the lab lost control only {test.backs_with} "
                "time(s) in 3,000 frames, not more than the 10000 a go lasted without it"
            )
            assert test.cheat.status is CheatStatus.UNTESTED
            recorded = book.get(SETBACK_TEST)
            assert recorded is not None
            assert recorded.confidence is Confidence.UNKNOWN


def test_ac6_the_third_rule_is_more_than_k(monkeypatch: pytest.MonkeyPatch) -> None:
    """backs_with equal to K is not enough."""
    game = Goes()
    start = handed(game)
    first = test_setback_hold(
        game,
        CheatEngine(game),
        book_with(game, made(first_end=(401, 1_000, 0), go_ends=(1_000,))),
        Cheat(NO_SETBACK, CheatKind.HOLD, "RAM", COUNT, bytes([3]), SETBACK, "x"),
        SIGN,
        MOVES,
        start=start,
    )
    backs = first.backs_with
    book = book_with(game, made(first_end=(401, 1_000, backs), go_ends=(1_000,)))
    cheat = setback_hold(book)
    assert cheat is not None
    test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
    assert test.backs_with == backs
    assert test.status is CheatStatus.UNTESTED


def test_ac6_a_play_that_cannot_start_is_untested(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Goes()
    start = handed(game)
    book = book_with(game, made())
    cheat = setback_hold(book)
    assert cheat is not None
    monkeypatch.setattr(setback_cheat, "long_play", lambda *_a, **_k: None)
    test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
    assert test.status is CheatStatus.UNTESTED
    assert test.reason == (
        "with RAM 0x0003 held at 3 the lab lost control only 0 time(s) in 3,000 frames, not "
        "more than the 2 a go lasted without it"
    )


# --- AC 7: afterwards, however it ends ----------------------------------------------------------


def assert_put_back(game: Goes, engine: CheatEngine, start: StateHandle) -> None:
    assert not engine.any_on
    assert not game.frame_hooks
    assert game.held == frozenset()
    assert back_at(game, start)
    assert set(game.states) == {start.id}


@pytest.mark.parametrize("kind", ["works", "failed", "untested"])
def test_ac7_put_back_after_each_verdict(kind: str) -> None:
    game: Goes = Copy() if kind == "failed" else Goes()
    start = handed(game)
    book = found_book(game)
    if kind == "untested":
        book = book_with(game, made(first_end=(401, 1_000, 10_000), go_ends=(1_000,)))
    cheat = setback_hold(book)
    assert cheat is not None
    engine = CheatEngine(game)
    test = test_setback_hold(game, engine, book, cheat, SIGN, MOVES, start=start)
    assert test.status.value == kind
    assert_put_back(game, engine, start)
    # only the cheat wrote, and nothing writes any more
    assert {w.source for w in game.write_log.records} <= {f"cheat:{NO_SETBACK}"}
    written = len(game.write_log)
    game.advance_frames(10)
    assert len(game.write_log) == written


def failing(game: Goes, at: int) -> Iterator[None]:
    seen = [0]

    def fail(name: str, _args: tuple[Any, ...]) -> None:
        if name == "advance":
            seen[0] += 1
            if seen[0] == at:
                raise FailedError("the emulator stopped answering")

    game.fail = fail
    yield
    game.fail = None


@pytest.mark.parametrize("at", [1, 40, 400])
def test_ac7_an_emulator_that_fails_mid_play(at: int) -> None:
    game = Goes()
    start = handed(game)
    book = found_book(game)
    cheat = setback_hold(book)
    assert cheat is not None
    engine = CheatEngine(game)
    stop = failing(game, at)
    next(stop)
    with pytest.raises(AdapterError, match="the emulator stopped answering"):
        test_setback_hold(game, engine, book, cheat, SIGN, MOVES, start=start)
    assert_put_back(game, engine, start)
    assert book.get(SETBACK_TEST) is None


def test_ac7_bad_arguments_are_refused_before_anything_is_played() -> None:
    game = Goes()
    start = handed(game)
    book = found_book(game)
    cheat = setback_hold(book)
    assert cheat is not None
    engine = CheatEngine(game)
    other = Goes()
    other.connect()
    bad: list[dict[str, Any]] = [
        {"notebook": "book"},
        {"engine": CheatEngine(other)},
        {"cheat": "cheat"},
        {"start": "start"},
        {"notebook": Notebook(dataclasses.replace(game.game_id(), digest="0751d999"))},
    ]
    for changed in bad:
        args: dict[str, Any] = {"notebook": book, "engine": engine, "cheat": cheat, "start": start}
        args.update(changed)
        asked = len(game.advances)
        with pytest.raises(InvalidValueError):
            test_setback_hold(
                game,
                args["engine"],
                args["notebook"],
                args["cheat"],
                SIGN,
                MOVES,
                start=args["start"],
            )
        assert len(game.advances) == asked
    engine.switch_on(cheat)
    with pytest.raises(InvalidValueError, match="switch every other cheat off"):
        test_setback_hold(game, engine, book, cheat, SIGN, MOVES, start=start)
    engine.all_off()


def test_ac7_the_test_is_a_setback_test_and_not_collected() -> None:
    assert test_setback_hold.__test__ is False  # type: ignore[attr-defined]
    assert SetbackTest.__dataclass_fields__.keys() == {
        "cheat",
        "status",
        "reason",
        "frames",
        "ended_without",
        "ended_with",
        "backs_with",
        "finding",
    }


def test_ac7_evidence_of_the_cheat_is_an_experiment() -> None:
    game = Goes()
    start = handed(game)
    book = found_book(game)
    cheat = setback_hold(book)
    assert cheat is not None
    test = test_setback_hold(game, CheatEngine(game), book, cheat, SIGN, MOVES, start=start)
    (evidence,) = test.cheat.test_evidence
    assert isinstance(evidence, Evidence)
    assert evidence.kind is EvidenceKind.EXPERIMENT
    assert evidence.trials == 2
    assert evidence.with_cheats
