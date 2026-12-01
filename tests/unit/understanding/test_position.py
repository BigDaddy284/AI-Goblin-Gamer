"""Naming the position from the lab's own control experiments (T-512b3)."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.core import Button, Frame, GameId
from ai_goblin_gamer.observation.memory_changes import ByteChange
from ai_goblin_gamer.observation.recording import Recorder
from ai_goblin_gamer.player import explore_inputs
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    EvidenceKind,
    Finding,
    MappingSettings,
    Notebook,
    Role,
    learn_controls,
    map_game,
    name_values,
    reach_play,
    record_roles,
)
from ai_goblin_gamer.understanding.controls import INPUT_COPY, ControlEffect, Press
from practice_adapter import PracticeAdapter

GAME = GameId("TEST", "crc32", "512b3000")
X, FACING, PAD, SCROLL = 0x10, 0x11, 0x12, 0x14


def value(address: int, distinct: int = 40, size: int = 1, order: str | None = None) -> Finding:
    low = 0
    return Candidate(
        CandidateKind.BOUNDED,
        "RAM",
        address,
        size,
        order,  # type: ignore[arg-type]
        "moves",
        (),
        100,
        {"min": low, "max": distinct - 1, "distinct": distinct},
    ).to_finding()


def held(button: str, *changes: tuple[int, int, int], start: int = 100) -> Finding:
    return ControlEffect(
        Button(button),
        Press.HOLD,
        Frame(start),
        "s1",
        20,
        2,
        True,
        tuple(ByteChange("RAM", a, idle, pressed) for a, idle, pressed in changes),
        tuple(("RAM", a) for a, _, _ in changes),
        0.1,
        1,
    ).to_finding()


def notebook(*findings: Finding) -> Notebook:
    book = Notebook(GAME)
    for finding in (value(X), value(FACING, distinct=2), value(SCROLL), *findings):
        book.record(finding)
    return book


def position(book: Notebook) -> Finding:
    found = {f.subject: f for f in name_values(book)}
    return found[Role.POSITION.subject]


RIGHT = held("P1 Right", (X, 40, 80), (FACING, 1, 0), (PAD, 0, 2))
LEFT = held("P1 Left", (X, 40, 0), (FACING, 0, 1), (PAD, 0, 1))


def test_the_value_two_buttons_move_opposite_ways_is_position() -> None:
    found = position(notebook(RIGHT, LEFT, held("P1 A", (PAD, 0, 4))))
    assert found.claim == (
        "RAM 0x0010 is position: holding P1 Right moves it up and holding P1 Left moves it down"
    )
    assert found.confidence is Confidence.HIGH
    assert {e.details["via"] for e in found.evidence} == {RIGHT.subject, LEFT.subject}
    assert all(e.kind is EvidenceKind.EXPERIMENT for e in found.evidence)
    details = found.evidence[0].details
    assert (details["named"], details["region"], details["address"], details["size"]) == (
        "RAM 0x0010",
        "RAM",
        X,
        1,
    )
    assert (details["up"], details["down"]) == (("P1 Right",), ("P1 Left",))


def test_a_two_state_flag_is_not_position() -> None:
    # The facing flag flips with the same buttons, but it only ever takes two values.
    book = notebook(held("P1 Right", (FACING, 1, 0)), held("P1 Left", (FACING, 0, 1)))
    assert position(book).confidence is Confidence.UNKNOWN


def test_a_copy_of_the_pad_is_never_position() -> None:
    copy = Finding(
        f"{INPUT_COPY}RAM 0x0012",
        "every button changes it",
        Confidence.CONFIRMED,
        RIGHT.evidence,
    )
    book = notebook(value(PAD), held("P1 Right", (PAD, 4, 9)), held("P1 Left", (PAD, 4, 1)), copy)
    assert position(book).confidence is Confidence.UNKNOWN


def test_a_button_that_moves_it_both_ways_does_not_steer_it() -> None:
    later_right = held("P1 Right", (X, 90, 60), start=400)  # pushed back somewhere
    assert position(notebook(RIGHT, LEFT, later_right)).confidence is Confidence.UNKNOWN


def test_one_direction_only_is_not_enough() -> None:
    assert position(notebook(RIGHT)).confidence is Confidence.UNKNOWN
    assert position(notebook(RIGHT, held("P1 B", (X, 40, 90)))).confidence is Confidence.UNKNOWN


def test_two_fitting_values_is_not_sure() -> None:
    right = held("P1 Right", (X, 40, 80), (SCROLL, 5, 9))
    left = held("P1 Left", (X, 40, 0), (SCROLL, 5, 2))
    found = position(notebook(right, left))
    assert found.confidence is Confidence.UNKNOWN
    assert found.claim == "not sure: RAM 0x0010, RAM 0x0014 could each be the position"
    assert found.evidence[0].details["candidates"] == ("RAM 0x0010", "RAM 0x0014")


def test_nothing_fitting_is_not_found() -> None:
    found = position(notebook())
    assert found.claim == "not found: no value seen to be position"
    assert "held button" in found.evidence[0].summary


def test_imported_or_cheat_only_controls_are_not_used() -> None:
    imported = Finding(LEFT.subject, LEFT.claim, LEFT.confidence, LEFT.evidence, imported=True)
    assert position(notebook(RIGHT, imported)).confidence is Confidence.UNKNOWN
    cheats = LEFT.marked_with_cheats()
    assert position(notebook(RIGHT, cheats)).confidence is Confidence.UNKNOWN


@pytest.mark.parametrize(("order", "low", "high"), [("little", X, X + 1), ("big", X + 1, X)])
def test_a_wide_value_follows_its_most_significant_byte(order: str, low: int, high: int) -> None:
    # Holding right carried into the high byte while the low byte wrapped round to less.
    book = Notebook(GAME)
    book.record(value(X, distinct=600, size=2, order=order))
    right = held("P1 Right", (low, 250, 4), (high, 0, 1))
    left = held("P1 Left", (low, 250, 200))
    book.record(right)
    book.record(left)
    found = position(book)
    assert found.claim.startswith("RAM 0x0010-0x0011 is position")


def test_a_named_position_is_kept_when_later_unsure() -> None:
    book = notebook(RIGHT, LEFT)
    record_roles(book)
    named = book.get(Role.POSITION.subject)
    assert named is not None
    assert named.confidence is Confidence.HIGH
    book.record(held("P1 Right", (X, 40, 80), (SCROLL, 5, 9), start=300))
    book.record(held("P1 Left", (X, 40, 0), (SCROLL, 5, 2), start=300))
    record_roles(book)
    kept = book.get(Role.POSITION.subject)
    assert kept is not None
    assert kept.claim == named.claim


@pytest.mark.parametrize("seed", [13, 99, 7])
def test_practice_game_position_named(seed: int) -> None:
    adapter = PracticeAdapter(seed)
    adapter.connect()
    adapter.power_on()
    reach_play(adapter)
    book = Notebook(adapter.game_id())
    for effect in learn_controls(adapter, frames=20):
        book.record(effect.to_finding())
    frames = 600
    plays = [explore_inputs(adapter, book, frames) for _ in range(2)]
    map_game(adapter, book, MappingSettings(play_frames=frames, plays=2), inputs=plays)
    found = book.get(Role.POSITION.subject)
    assert found is not None
    assert found.confidence is Confidence.HIGH, found.claim
    details = found.evidence[0].details
    copies = {f.subject.removeprefix(INPUT_COPY) for f in book if f.subject.startswith(INPUT_COPY)}
    assert details["named"] not in copies
    # A fresh play: holding the button that raised it raises it again; the other lowers it.
    start = adapter.save_state()
    region, address = str(details["region"]), int(details["address"])

    def after_holding(name: str) -> tuple[int, int]:
        adapter.load_state(start)
        recorder = Recorder(adapter, [region], screen=False)
        recorder.start()
        for _ in range(20):
            recorder.step([Button(name)])
        records = recorder.recording.records
        return records[0].memory[region][address], records[-1].memory[region][address]

    adapter.load_state(start)
    first, last = after_holding(details["up"][0])
    assert last > first
    first, last = after_holding(details["down"][0])
    assert last < first or first == 0
    adapter.load_state(start)
    adapter.release_state(start)
