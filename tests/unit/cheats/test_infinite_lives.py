"""The infinite-lives cheat, made from the lab's own lives value (T-512c1)."""

from __future__ import annotations

import pytest

from ai_goblin_gamer.cheats import INFINITE_LIVES, CheatKind, CheatStatus, infinite_lives
from ai_goblin_gamer.core import Frame, GameId, InvalidValueError
from ai_goblin_gamer.understanding import (
    Candidate,
    CandidateKind,
    Confidence,
    Evidence,
    EvidenceKind,
    Finding,
    Notebook,
    RelationKind,
    Relationship,
    Role,
    record_roles,
)
from ai_goblin_gamer.understanding.relationships import Support

GAME = GameId("TEST", "crc32", "512c1001")
LIVES, LEVEL = 0x30, 0x20


def value(address: int, low: int, high: int, size: int = 1, order: str | None = None) -> Finding:
    return Candidate(
        CandidateKind.BOUNDED if size == 1 else CandidateKind.NUMBER,
        "RAM",
        address,
        size,
        order,  # type: ignore[arg-type]
        "moves",
        (),
        100,
        {"min": low, "max": high},
    ).to_finding()


def notebook(lives: Finding, *, times: int = 2) -> Notebook:
    book = Notebook(GAME)
    book.record(lives)
    book.record(value(LEVEL, 0, 1))
    book.record(
        Finding(
            "progress: RAM 0x0020",
            "goes up only when the screen changes scene",
            Confidence.MEDIUM,
            (Evidence(EvidenceKind.RECORDING, "went up", frames=(Frame(5),)),),
        )
    )
    supports = tuple(Support((Frame(10 * (k + 1)),), "seen", value=0) for k in range(times))
    book.record(
        Relationship(
            RelationKind.AT_LIMIT,
            (("RAM 0x0020", "goes down"),),
            None,
            lives.subject,
            "lowest",
            0,
            supports,
        ).to_finding()
    )
    record_roles(book)
    return book


def test_made_from_the_named_lives_value() -> None:
    cheat = infinite_lives(notebook(value(LIVES, 1, 4)))
    assert cheat is not None
    assert (cheat.id, cheat.kind, cheat.address, cheat.data) == (
        INFINITE_LIVES,
        CheatKind.HOLD,
        LIVES,
        bytes([4]),
    )
    assert cheat.status is CheatStatus.UNTESTED
    assert cheat.finding == Role.LIVES.subject
    assert "infinite lives" in cheat.description


@pytest.mark.parametrize(("order", "data"), [("little", b"\x2c\x01"), ("big", b"\x01\x2c")])
def test_a_wide_lives_value_is_written_in_its_byte_order(order: str, data: bytes) -> None:
    book = notebook(value(LIVES, 1, 300, size=2, order=order))
    cheat = infinite_lives(book)
    assert cheat is not None
    assert cheat.data == data


def test_lives_named_only_at_medium_gives_no_cheat() -> None:
    book = notebook(value(LIVES, 1, 4), times=1)  # seen once: medium
    found = book.get(Role.LIVES.subject)
    assert found is not None
    assert found.confidence is Confidence.MEDIUM
    assert infinite_lives(book) is None


def test_no_lives_gives_no_cheat() -> None:
    assert infinite_lives(Notebook(GAME)) is None


def test_a_notebook_is_required() -> None:
    with pytest.raises(InvalidValueError):
        infinite_lives("notebook")  # type: ignore[arg-type]
