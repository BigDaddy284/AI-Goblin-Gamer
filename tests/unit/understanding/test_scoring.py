"""T-734 Part C: the game's own score value (AC C1). Every recording here is written in the
test; nothing in it is any real game's."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from ai_goblin_gamer.adapters import ScreenImage
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    GAME_SCORE,
    MIN_RISES,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    Role,
    find_candidates,
    find_game_score,
    named_values,
    score_place,
)

GAME = GameId("TEST", "crc32", "00007340")
FRAMES = 60
CUTS = (20, 40)  # the screen changes colour at these frames
SIZE = 12
SCORE, CLOCK, FALLS, NAMED, AT_CUTS = 0, 2, 4, 6, 8


def series(start: int, changes: dict[int, int]) -> list[int]:
    """A value at each frame: ``start``, then set to ``changes[k]`` from frame k on."""
    values, value = [], start
    for frame in range(FRAMES):
        value = changes.get(frame, value)
        values.append(value)
    return values


def screen_at(frame: int, cuts: Sequence[int] = CUTS) -> ScreenImage:
    scene = sum(1 for c in cuts if frame >= c)
    return ScreenImage(1, 1, bytes((scene * 80 % 256, 0, 0)))


def recording(
    columns: dict[int, list[int]], *, screens: bool = True, cuts: Sequence[int] = CUTS
) -> Recording:
    rec = Recording(GAME, ("RAM",))
    for frame in range(FRAMES):
        memory = bytearray(SIZE)
        for address, values in columns.items():
            memory[address] = values[frame]
        rec._append(
            FrameRecord(
                Frame(frame),
                frozenset(),
                {"RAM": bytes(memory)},
                screen_at(frame, cuts) if screens else None,
            )
        )
    return rec


# The score: rises 5 times by uneven steps (1, 3, 2, 5, 1), never at a scene change.
SCORE_RISES = {5: 1, 12: 4, 27: 6, 33: 11, 50: 12}
COLUMNS = {
    SCORE: series(0, SCORE_RISES),
    CLOCK: [f // 4 for f in range(FRAMES)],  # up by one every 4 frames: a clock
    FALLS: series(0, {3: 1, 9: 2, 15: 3, 30: 4, 45: 3}),  # rises 4 times, falls once
    NAMED: series(0, {2: 1, 8: 2, 14: 3, 26: 4, 35: 5, 47: 6}),  # named progress
    AT_CUTS: series(0, {20: 1, 40: 2}),  # rises only with the scene changes
}


def candidates_of(rec: Recording):  # type: ignore[no-untyped-def]
    return find_candidates(rec, "RAM")


def test_c1_the_value_that_rises_unevenly_and_never_falls_is_the_game_score() -> None:
    rec = recording(COLUMNS)
    found = find_game_score([rec], candidates_of(rec), named={"RAM 0x0006"})
    assert found.subject == GAME_SCORE == "game score"
    assert found.claim == (
        "RAM 0x0000: never went down, and went up 5 times with no scene change: it looks like "
        "the game's own score"
    )
    assert found.confidence is Confidence.HIGH
    assert [e.summary for e in found.evidence] == [
        "at frame 5 RAM 0x0000 went from 0 to 1, with no scene change",
        "at frame 12 RAM 0x0000 went from 1 to 4, with no scene change",
        "at frame 27 RAM 0x0000 went from 4 to 6, with no scene change",
        "at frame 33 RAM 0x0000 went from 6 to 11, with no scene change",
        "at frame 50 RAM 0x0000 went from 11 to 12, with no scene change",
    ]
    assert all(e.kind is EvidenceKind.RECORDING for e in found.evidence)
    assert [e.frames for e in found.evidence] == [(Frame(k),) for k in SCORE_RISES]
    assert dict(found.evidence[0].details) == {
        "kind": "game score",
        "value_subject": "RAM 0x0000",
        "region": "RAM",
        "address": 0,
        "size": 1,
        "order": None,
        "before": 0,
        "after": 1,
    }


def test_c1_without_the_named_progress_value_left_out_it_would_have_been_taken() -> None:
    """The named value rises 6 times: only being named keeps it out."""
    rec = recording(COLUMNS)
    found = find_game_score([rec], candidates_of(rec))
    assert found.claim.startswith("RAM 0x0006: never went down, and went up 6 times")


@pytest.mark.parametrize("address", [CLOCK, FALLS, AT_CUTS])
def test_c1_a_clock_a_value_that_falls_and_one_rising_only_with_scene_changes_are_not(
    address: int,
) -> None:
    rec = recording({address: COLUMNS[address]})
    found = find_game_score([rec], candidates_of(rec))
    assert [c.subject for c in candidates_of(rec)] == [f"RAM 0x{address:04X}"]
    assert found.subject == GAME_SCORE
    assert found.confidence is Confidence.UNKNOWN
    assert found.claim == "not found yet: none did"
    assert found.evidence[0].summary == (
        "looked over 59 frames for a value that never goes down and goes up at least 3 times "
        "with no scene change; none did"
    )
    assert not found.evidence[0].supports


def test_c1_rises_at_scene_changes_are_not_counted_toward_the_three() -> None:
    # two rises with no scene change and two at them: not enough
    rec = recording({SCORE: series(0, {5: 1, 12: 2, 20: 3, 40: 4})})
    assert find_game_score([rec], candidates_of(rec)).confidence is Confidence.UNKNOWN
    # three rises with no scene change (and one at one): enough, and that one isn't evidence
    rec = recording({SCORE: series(0, {5: 1, 12: 2, 20: 3, 30: 4})})
    found = find_game_score([rec], candidates_of(rec))
    assert found.confidence is Confidence.HIGH
    assert [e.details["after"] for e in found.evidence] == [1, 2, 4]
    assert MIN_RISES == 3


def test_c1_ties_go_to_the_smaller_step_then_the_subject() -> None:
    by_two = series(0, {5: 2, 10: 4, 15: 6, 25: 8})
    by_one = series(0, {6: 1, 11: 2, 16: 3, 26: 4})
    rec = recording({0: by_two, 4: by_one})
    found = find_game_score([rec], candidates_of(rec))
    assert found.claim.startswith("RAM 0x0004: never went down, and went up 4 times")
    rec = recording({0: by_one, 4: by_one})
    found = find_game_score([rec], candidates_of(rec))
    assert found.claim.startswith("RAM 0x0000:")
    # more rises beats a smaller step
    more = series(0, {5: 3, 10: 6, 15: 9, 25: 12, 30: 15})
    rec = recording({0: by_one, 4: more})
    assert find_game_score([rec], candidates_of(rec)).claim.startswith("RAM 0x0004:")


def test_c1_every_play_given_counts_and_a_fall_in_any_rules_it_out() -> None:
    first = recording({SCORE: series(0, {5: 1, 12: 2})})
    second = recording({SCORE: series(0, {7: 1})})
    found = find_game_score([first, second], candidates_of(first))
    assert found.confidence is Confidence.HIGH
    assert len(found.evidence) == 3
    falls = recording({SCORE: series(5, {7: 6, 9: 2})})
    assert find_game_score([first, falls], candidates_of(first)).confidence is Confidence.UNKNOWN


def test_without_screens_it_says_it_cant_tell_a_rise_from_a_scene_change() -> None:
    rec = recording(COLUMNS, screens=False)
    found = find_game_score([rec], candidates_of(rec))
    assert found.confidence is Confidence.UNKNOWN
    assert found.claim == (
        "not found yet: without the screen a rise can't be told apart from a scene change"
    )


def test_bad_arguments_refused() -> None:
    rec = recording(COLUMNS)
    with pytest.raises(InvalidValueError):
        find_game_score(["x"], ())  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        find_game_score([rec], ("x",))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        find_game_score([rec], (), named="RAM 0x0000")
    short = Recording(GAME, ("RAM",))
    short._append(FrameRecord(Frame(0), frozenset(), {"RAM": bytes(SIZE)}))
    with pytest.raises(InvalidValueError, match="two frames"):
        find_game_score([short], ())
    with pytest.raises(InvalidValueError):
        named_values("book")  # type: ignore[arg-type]


def named_finding(subject: str, details: dict[str, object]) -> Finding:
    evidence = tuple(
        Evidence(EvidenceKind.RECORDING, "seen", frames=(Frame(k),), details=details)
        for k in (1, 2)
    )
    return Finding(subject, "named", Confidence.HIGH, evidence)


def test_named_values_are_lives_health_continues_and_progress() -> None:
    book = Notebook(GAME)
    for role, address in ((Role.LIVES, 1), (Role.HEALTH, 3), (Role.CONTINUES, 5)):
        book.record(named_finding(role.subject, {"named": f"RAM 0x{address:04X}"}))
    book.record(named_finding("progress: RAM 0x0007", {"kind": "progress"}))
    book.record(named_finding(Role.POSITION.subject, {"named": "RAM 0x0009"}))
    assert named_values(book) == {"RAM 0x0001", "RAM 0x0003", "RAM 0x0005", "RAM 0x0007"}


def test_score_place_reads_the_found_value_only() -> None:
    book = Notebook(GAME)
    assert score_place(book) is None
    rec = recording(COLUMNS)
    book.record(find_game_score([rec], candidates_of(rec), named={"RAM 0x0006"}))
    found = score_place(book)
    assert found is not None
    subject, place = found
    assert subject == "RAM 0x0000"
    assert (place["region"], place["address"], place["size"]) == ("RAM", 0, 1)
    book.record(find_game_score([recording({CLOCK: COLUMNS[CLOCK]})], ()))
    assert score_place(book) is None  # not found: no place
    book.record(
        find_game_score([rec], candidates_of(rec), named={"RAM 0x0006"}).marked_with_cheats()
    )
    assert score_place(book) is None  # seen only with cheats on: not used
