"""T-729 Parts C and D: a switch is not a count, and a value's range comes from plays without
cheats (C1 to C3, D1 to D3). Numbers written out by hand; no fact of any game."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from ai_goblin_gamer.cheats import infinite_lives
from ai_goblin_gamer.cheats import running_out as running_out_module
from ai_goblin_gamer.cheats.running_out import _down_bytes, _spent_bytes, _steps, _value_finding
from ai_goblin_gamer.core import Frame, GameId
from ai_goblin_gamer.observation.recording import FrameRecord, Recording
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    Finding,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    name_values,
    record_roles,
    role_place,
)
from ai_goblin_gamer.understanding import starting as starting_module
from ai_goblin_gamer.understanding.relationships import Support
from ai_goblin_gamer.understanding.roles import is_count

GAME = GameId("TEST", "crc32", "00000c29")
HEALTH, LIVES = "RAM 0x0001", "RAM 0x0002"


# --- C1 --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "changes", "expected"),
    [
        ([0, 255], None, False),
        ([255, 0, 255, 0], None, False),
        ([0, 1], 2, False),
        ([0, 1], 1, True),
        ([3, 2, 1], None, True),
        ([0, 255, 254], None, True),
        ([5], None, False),
        ([], None, False),
    ],
)
def test_c1_is_count_written_out_by_hand(
    values: list[int], changes: int | None, expected: bool
) -> None:
    assert is_count(values, changes) is expected


def test_c1_more_details() -> None:
    assert is_count((0, 255), 1) is False  # both ends of a byte, even changing once
    assert is_count([3, 2], None) is True  # changes not known: as a count moving once
    assert is_count(iter([7, 7, 7])) is False  # one value, however often seen
    assert is_count([2, 3], 5) is False  # back and forth


# --- C2 --------------------------------------------------------------------------------------


def bounded(address: int, values: Sequence[int], changes: int) -> Finding:
    details: dict[str, Any] = {
        "min": min(values),
        "max": max(values),
        "distinct": len(set(values)),
        "changes": changes,
        "values": sorted(set(values)),
    }
    return Candidate(
        CandidateKind.BOUNDED, "RAM", address, 1, None, "moves", (), 900, details
    ).to_finding()


def at_limit(source: str, *downs: str) -> Finding:
    """ "<downs> go down when <source> is at its lowest", seen twice (high)."""
    effect = tuple(sorted((who, "goes down") for who in downs))
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=0) for k in range(2))
    return Relationship(
        RelationKind.AT_LIMIT, effect, None, source, "lowest", 0, supports
    ).to_finding()


def named(*findings: Finding) -> Notebook:
    book = Notebook(GAME)
    for finding in findings:
        book.record(finding)
    record_roles(book)
    return book


def test_c2_a_lives_value_that_switches_between_0_and_255_isnt_named() -> None:
    book = named(
        bounded(1, [0, 1, 2, 3, 4], 4),
        bounded(2, [0, 255], 1),
        at_limit(HEALTH, LIVES),
    )
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.confidence is Confidence.UNKNOWN
    assert (
        lives.claim
        == f"not sure: {LIVES} only switches between 0 and 255, so it is not counted as lives"
    )
    assert lives.evidence[0].summary == (
        f"{LIVES} only switches between 0 and 255 in play without cheats, changing 1 time(s); a "
        "count is seen at more than two values, or at two (not both ends of a byte) changing once"
    )
    assert role_place(book, Role.LIVES) is None
    assert infinite_lives(book) is None
    # Health is a count and is named as before; the lives value keeps its own finding.
    health = book.get(Role.HEALTH.subject)
    assert health is not None
    assert health.claim == f"{HEALTH} is health: when it runs out, {LIVES} goes down"
    held = book.get(LIVES)
    assert held is not None
    assert held.claim == "it moves"


def test_c2_a_lives_value_that_counts_down_is_named_as_now() -> None:
    book = named(
        bounded(1, [0, 1, 2, 3, 4], 4),
        bounded(2, [3, 2, 1], 2),
        at_limit(HEALTH, LIVES),
    )
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.claim == f"{LIVES} is lives: it goes down when {HEALTH} runs out"
    assert lives.confidence is Confidence.HIGH
    cheat = infinite_lives(book)
    assert cheat is not None
    assert cheat.data == bytes([3])


def test_c2_a_switch_does_not_stop_another_chain_naming_the_role() -> None:
    """A switch that a chain would name leaves the role to a count named by another."""
    other = "RAM 0x0003"
    book = named(
        bounded(1, [0, 1, 2, 3, 4], 4),
        bounded(2, [0, 255], 1),
        bounded(3, [5, 4, 3], 2),
        bounded(4, [0, 1, 2, 3, 4, 5], 5),
        at_limit(HEALTH, LIVES),
        at_limit("RAM 0x0004", other),
    )
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.claim == f"{other} is lives: it goes down when RAM 0x0004 runs out"


# --- recordings for C3 and D ---------------------------------------------------------------


def play(column: Sequence[int], *, at: int = 2) -> Recording:
    """A recording of 4 bytes of RAM whose byte ``at`` takes ``column`` frame by frame."""
    recording = Recording(GAME, ("RAM",))
    for i, v in enumerate(column):
        ram = bytearray(4)
        ram[at] = v
        recording._append(FrameRecord(Frame(i), frozenset(), {"RAM": bytes(ram)}))
    return recording


def details(finding: Finding) -> dict[str, Any]:
    return dict(finding.evidence[0].details)


# --- C3 --------------------------------------------------------------------------------------


def test_c3_held_still_at_3_and_fell_through_3_2_1_is_named_lives() -> None:
    without = [play([3] * 9), play([3] * 9)]
    with_ = [play([3, 3, 2, 2, 2, 1, 1, 1, 1]), play([3, 3, 2, 2, 2, 1, 1, 1, 1])]
    value = _value_finding(LIVES, "RAM", 2, with_, without, HEALTH)
    assert value is not None
    found = details(value)
    assert found["max"] == 3
    assert found["values"] == (3,)
    assert found["fell_through"] == (1, 2, 3)
    assert found["changes_fell"] == 2
    assert found["changes_without"] == 0
    book = named(bounded(1, [0, 1, 2, 3, 4], 4), value, at_limit(HEALTH, LIVES))
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.claim == f"{LIVES} is lives: it goes down when {HEALTH} runs out"
    cheat = infinite_lives(book)
    assert cheat is not None
    assert cheat.data == bytes([3])  # its highest seen in plain play


def test_c3_held_still_and_fell_through_0_and_255_only_isnt_named() -> None:
    without = [play([0] * 9), play([0] * 9)]
    with_ = [play([0, 0, 0, 255, 255, 255, 255, 255, 255])] * 2
    value = _value_finding(LIVES, "RAM", 2, with_, without, HEALTH)
    assert value is not None
    assert details(value)["fell_through"] == (0, 255)
    book = named(bounded(1, [0, 1, 2, 3, 4], 4), value, at_limit(HEALTH, LIVES))
    lives = book.get(Role.LIVES.subject)
    assert lives is not None
    assert lives.confidence is Confidence.UNKNOWN
    assert lives.claim == (
        f"not sure: {LIVES} only switches between 0 and 255, so it is not counted as lives"
    )
    assert lives.evidence[0].summary.startswith(
        f"{LIVES} only switches between 0 and 255 while another value was held at its limit "
        "(it held still in play without cheats), changing 1 time(s)"
    )
    assert infinite_lives(book) is None


def test_c3_held_still_with_no_falls_listed_only_took_one_value() -> None:
    finding = bounded(2, [4], 0)
    roles = {
        f.subject: f
        for f in name_values(named(bounded(1, [0, 1, 2, 3], 3), finding, at_limit(HEALTH, LIVES)))
    }
    assert roles[Role.LIVES.subject].claim == (
        f"not sure: {LIVES} only took the value 4, so it is not counted as lives"
    )


# --- D1 to D3 --------------------------------------------------------------------------------


def test_d1_the_range_comes_only_from_plays_without_the_cheat() -> None:
    without = [play([3, 3, 2, 2, 1, 1]), play([3, 3, 2, 2, 1, 1])]
    with_ = [play([3, 255, 255, 255, 255, 255])]
    value = _value_finding(LIVES, "RAM", 2, with_, without, HEALTH)
    assert value is not None
    found = details(value)
    assert found["values"] == (1, 2, 3)
    assert (found["min"], found["max"], found["distinct"]) == (1, 3, 3)
    assert found["fell_through"] == (3, 255)
    assert value.claim == (
        f"it held still in play and went down only when {HEALTH} ran out (values seen 1, 2, 3)"
    )
    assert value.evidence[0].trials == 1  # the play with the cheat still counted
    assert value.evidence[1].trials == 2
    book = named(bounded(1, [0, 1, 2, 3, 4], 4), value, at_limit(HEALTH, LIVES))
    cheat = infinite_lives(book)
    assert cheat is not None
    assert cheat.data == bytes([3])
    assert cheat.description == f"infinite lives: keep {LIVES} (lives) at 3, its highest seen value"


def test_d2_a_byte_that_goes_1_0_255_is_read_as_falling_twice() -> None:
    recording = play([1, 0, 255])
    assert _steps(recording, "RAM")[:, 2].tolist() == [-1, -1]
    assert _down_bytes([recording], "RAM") == [{2}]
    assert _spent_bytes([recording], "RAM") == [{2}]
    rising = play([255, 0, 1])  # 255 to 0 is a rise of one
    assert _steps(rising, "RAM")[:, 2].tolist() == [1, 1]
    assert _down_bytes([rising], "RAM") == [set()]
    assert _spent_bytes([rising], "RAM") == [set()]


def test_d2_the_step_is_t724s_step_for_every_pair_of_bytes() -> None:
    before = np.repeat(np.arange(256, dtype=np.int16), 256)
    after = np.tile(np.arange(256, dtype=np.int16), 256)
    steps = running_out_module._signed_step(before, after)
    expected = [starting_module._step(int(b), int(a)) for b, a in zip(before, after, strict=True)]
    assert steps.tolist() == expected


def test_d3_with_no_play_without_the_cheat_no_finding(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=running_out_module.LOG.name):
        assert _value_finding(LIVES, "RAM", 2, [play([3, 2, 1])], [], HEALTH) is None
    assert (
        f"running out: {LIVES} went down only with {HEALTH} held, but no play without the cheat "
        "was seen, so it is not recorded"
    ) in caplog.messages
